"""Offline matched-loss and 2x2 propagation/center study on original benchmark caches.
Use PYTHONPATH=src:experiments/benchmark with the original kernel. See design.json.
No production code or archived fits are written. Each completed panel is immutable.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import time
import types
import numpy as np
import torch
import torch.nn.functional as F
import run_matched_controls as ref

ms = ref.ms
sha = ref.sha256


def isolated_kernel(name, *, matched=False, uniform=False):
    """Apply two exact, guarded edits to a private copy of the frozen kernel in memory."""
    source = Path(ms.__file__)
    assert sha(source) == "fb67162acfd00441faf76dafaaff6269c567b70f54c6aaf16c641af82edc9e1c"
    if not (matched or uniform):
        return ms
    code = source.read_text(encoding="utf8")
    if matched:
        # Both the loss and its gradient use dense_weight. Leave eta at 1/4.
        line = "dense_weight = eta * (n_norm / len(y_clip)) if normalize_by_all_clips else eta"
        assert code.count(line) == 2
        code = code.replace(line, "dense_weight = 0.0")
    if uniform:
        line = "w = (-ss).softmax(dim=0)"
        assert code.count(line) == 1
        code = code.replace(line, "w = torch.full_like(sm, 1.0 / sm.numel())")
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(code, str(source), "exec"), mod.__dict__)
    return mod


def geometry(sem, mot, use_motion):
    if use_motion:
        return ref.geometry(sem, mot)
    # W changes for both semantic states and the prompt. Motion has its own kernel.
    semantic = ref.geometry(sem, None)
    mu, sd = ref.moment(mot)
    def transform(xs, xm):
        us, _, w = semantic(xs, None)
        z = ((xm - mu) / sd).clamp(-10.0, 10.0)
        wm = ms.ms_bilateral_affinity(z, None, 2.0, 0.45, causal=False)
        um = F.normalize(wm @ z, dim=-1, eps=1e-6) * math.sqrt(z.shape[1])
        return us, um, w
    return transform


def fit_heads(kernel, sem, bank, geom, labels, folds, device):
    ps, pm, _ = zip(*geom)
    grads = []
    def head(data, indices, n):
        xs = [data[i] for i in indices]
        fit = kernel.fit_asym_mil_fp64(torch.cat(xs), [len(x) for x in xs], labels[indices],
                                       device=str(device), maxiter=n, eta=0.25)
        if not fit.converged:
            raise RuntimeError(f"Nonconverged stream gradient {fit.grad_norm}")
        grads.append(float(fit.grad_norm))
        return torch.as_tensor(fit.w, device=device), fit.b
    all_rows = list(range(len(labels)))
    ws, bs = head(ps, all_rows, 1000)
    wm, bm = head(pm, all_rows, 1000)
    gate = ms.NormalWhitenedPriorGate.fit(sem, [x @ ws + bs for x in ps], labels, bank)
    prior = ref.prior_scores(gate, sem, bank, geom)
    so, mo = [None]*len(labels), [None]*len(labels)
    for fit, hold in folds:
        sw, sb = head(ps, fit, 500)
        mw, mb = head(pm, fit, 500)
        logits = {i: ps[i] @ sw + sb for i in fit}
        gate_i = replace(gate, q95_vis=ref.normal_q95(logits, labels, fit))
        for i in hold:
            so[i] = gate_i.apply_gate(ps[i] @ sw + sb, prior[i])
            mo[i] = pm[i] @ mw + mb
    return (ws, bs, wm, bm, gate), so, mo, grads


def run(key, route, output, reference, lock, split, master, finish, kernels):
    device = master.DEVICE
    bb, suffix = key.split("__")
    ds = "sh" if suffix == "sh_reencoded" else suffix
    layer = lock["selected_layers"][key]
    train = finish.load_train_subset_layers(bb, ds, [layer], reenc=ds == "sh")
    labels, rows = train["y"], train["rows"]
    if ds == "sh":
        assert sorted(r["id"] for r in rows) == split["train_ids"]
    bank = F.normalize(master.load_banks(bb)["G"][master.rd.COMMON[bb].index(layer)], dim=-1)
    folds = master.build_inner_group_folds(rows, n_splits=4)
    ref.check_folds(folds, ref.groups_for(rows))
    sem = [ref.tensor(x[:,0], device) for x in train["mllm"]]
    mot = [ref.tensor(x, device) for x in train["vmae"]]
    stats = dict(layer=layer, train=len(rows), test=None, folds=[hold for _,hold in folds],
                 training_manifest=sha(route/"splits"/f"admitted_train_{ds}.json"),
                 bank=hashlib.sha256(bank.cpu().numpy().tobytes()).hexdigest(), fits={})
    meta = ref.test_metadata(master, finish, ds)
    keep = ref.holdout_indices(meta, ds, split)
    axis = ref.axis_from(meta, keep)
    stats["test"] = len(keep)
    for field, x in axis.items():
        assert np.array_equal(x, reference[f"{key}/{field}"]), (key,field)
    test = finish.load_test_subset_layers(bb, ds, [layer], reenc=ds=="sh")
    assert test["ids"] == meta["ids"]
    data = dict(axis)
    for use_motion, pairs in ((True, (("D","C"),("M",))), (False,(("B","A"),))):
        view = geometry(sem, mot, use_motion)
        geom = [view(xs, xm) for xs, xm in zip(sem, mot)]
        for twins in pairs:
            params, so, mo, grads = fit_heads(kernels[twins[0]], sem, bank, geom, labels, folds, device)
            ws, bs, wm, bm, gate = params
            trained = {}
            for arm in twins:
                fusion = kernels[arm].OOFCRGFusion.fit(so, mo, labels, device=str(device), eta=0.25)
                if not fusion.converged:
                    raise RuntimeError(f"{key} {arm} fusion convergence")
                trained[arm] = fusion
                stats["fits"][arm] = dict(stream_gradients=grads, converged=fusion.converged,
                    weights=fusion.w.tolist(), b=fusion.b, tau99=fusion.tau99_oof,
                    q95=gate.q95_vis, mu_r=fusion.mu_r, sd_r=fusion.sd_r)
                print(key, arm, "fit", max(grads), fusion.tau99_oof, flush=True)
            preds = {arm: [] for arm in twins}
            unsmoothed = {arm: [] for arm in twins}
            shifts, diffs = [], []
            for i in keep:
                xs = ref.tensor(test["mllm"][i][:,0], device)
                xm = ref.tensor(test["vmae"][i], device)
                us, um, w = view(xs, xm)
                s = gate.apply_gate(us @ ws + bs, gate.prior_z(xs, bank, w))
                m = um @ wm + bm
                for arm, f in trained.items():
                    logits = f.predict_logits(s, m)
                    unsmoothed[arm].append(logits.cpu().numpy())
                    preds[arm].append(ms.causal_denoise_1d(logits.sigmoid(), causal=False).cpu().numpy())
                    if arm == "D":
                        center = (m * (-s).softmax(dim=0)).sum()
                        # Swap the center only, retaining D's statistics, slopes and intercept.
                        feat = f._features_one(s, m)
                        feat[:,2] = (m - m.mean() - f.mu_r) / f.sd_r
                        alt = feat @ torch.as_tensor(f.w, device=device) + f.b
                        diffs.append(float(((alt-logits) - f.w[2]*(center-m.mean())/f.sd_r).abs().max()))
                        shifts.append(alt.cpu().numpy())
            if shifts:
                stats["max_center_shift_error"] = max(diffs)
                assert max(diffs) < 1e-10
                data["fixed_raw"] = np.concatenate(shifts)
                data["fixed"] = np.concatenate([ms.causal_denoise_1d(torch.as_tensor(x).sigmoid(), causal=False).numpy() for x in shifts])
            for arm in twins:
                data[arm] = scores = np.concatenate(preds[arm])
                data[arm+"_raw"] = np.concatenate(unsmoothed[arm])
                assert np.isfinite(scores).all() and scores.shape == axis["positive_frames"].shape
                if arm == "D":
                    old = reference[f"{key}/AsymNormal"]
                    err = float(np.max(np.abs(old-scores)))
                    stats["replay_max_error"] = err
                    assert err <= 1e-5, (key,err)
                    replay = ref.weighted_rank(scores, axis)
                    prev = ref.weighted_rank(old, axis)
                    assert max(abs(replay[k]-prev[k]) for k in prev) < .005
            del so, mo, trained
        del geom
    return stats, data


def main():
    parser = argparse.ArgumentParser()
    for name in ("route","reference","output","design"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    out,route = args.output.resolve(),args.route.resolve()
    out.mkdir(exist_ok=True,parents=True)
    spec = ref.read_json(args.design)
    kernel = Path(ms.__file__)
    paths = [kernel,Path(ref.__file__),Path(__file__),args.design,args.reference]
    files = [route/"stage4_corrected"/name for name in ("protocol_lock.json","sh_content_split.json")]
    for p, k in zip(files+[args.reference], ("protocol","split","reference")):
        assert sha(p)==spec[k], p
    assert sha(Path(ref.__file__))=="f61dca2deb2a8a17ff9de94ea78d7f1d9a9af5e3bfd9b2fd81ed7d8a52751a0d"
    lock,split = map(ref.read_json, files)
    master, finish = ref.configure(route,out)
    ext = [Path(ref.__file__).parent / name for name in ("run_stage4_master.py","route_data.py",
            "run_stage4_correction.py","run_stage4_finish.py")]
    hashes = {p.name:sha(p) for p in paths+files+ext}
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert master.DEVICE.type == "cuda"
    kernels = dict(D=ms,B=ms,M=isolated_kernel("matched_revision",matched=True),
                   C=isolated_kernel("uniform_revision",uniform=True))
    kernels["A"] = kernels["C"]
    print(hashes,torch.cuda.get_device_name(),torch.__version__,flush=True)
    with np.load(args.reference,allow_pickle=False) as reference:
        for key in ref.CELLS:
            p = out/(key+".json")
            ar = out/(key+".npz")
            if p.exists():
                saved=ref.read_json(p)
                assert saved["inputs"] == hashes and saved["archive"] == sha(ar)
                continue
            t = time.monotonic()
            print("START",key,flush=True)
            stats, data = run(key,route,out,reference,lock,split,master,finish,kernels)
            with ar.open("xb") as stream:
                np.savez_compressed(stream,**data)
            stats.update(inputs=hashes,archive=sha(ar),seconds=time.monotonic()-t,
                         device=torch.cuda.get_device_name(),torch=str(torch.__version__))
            with p.open("x") as stream:
                json.dump(stats,stream,indent=2,allow_nan=False)
            print("DONE",key,stats["replay_max_error"],stats["seconds"],flush=True)
            del data
            torch.cuda.empty_cache()
    print("COMPLETED",len(ref.CELLS),flush=True)


if __name__=="__main__":
    main()
