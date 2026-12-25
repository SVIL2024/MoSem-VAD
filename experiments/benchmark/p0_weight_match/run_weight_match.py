"""P0-1. Reuse the byte-pinned revision pipeline, with one new matched bag objective."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
import types

import numpy as np
import scipy
import torch
import torch.nn.functional as F
from mosem_vad import solvers
import run_revision_controls as rev

ref, ms, sha = rev.ref, rev.ms, rev.sha
read = ref.read_json


def weighted_bags(x, buckets, tau, lam, eta, normal_clips, log=None):
    """Mean bag BCE times .75 plus .25 times a length-weighted normal bag BCE."""
    assert tau == 2 and eta == 0.25 and lam in (0.05, 0.02)
    idx, mask, flat, log_l, y = (buckets[k] for k in
        ("s_idx", "s_msk", "s_idx_flat", "s_logL", "y_short"))
    n = buckets["N"]
    lengths = mask.sum(1).to(torch.float64)
    extra = eta * lengths * (1.0 - y) / normal_clips
    coef = (1.0 - eta) / n + extra
    long_rows = []
    extra_long = 0.
    for a, b, size, target in buckets["long_info"]:
        add = eta * size * (1.0 - target) / normal_clips
        extra_long += add
        long_rows.append((a, b, np.log(size), x.new_tensor(target), (1.0 - eta) / n + add))
    mass = float(extra.sum()) + extra_long
    assert abs(mass - eta) < 1e-12
    if log is not None:
        n0 = int((y == 0).sum()) + sum(row[3] == 0 for row in buckets["long_info"])
        log.append(dict(stage="fusion" if lam == 0.02 else "head", n=int(n), n0=int(n0),
                        clips=len(x), normal_clips=int(normal_clips), extra=mass,
                        total_normal=(1-eta)*n0/n+mass, features=int(x.shape[1])))
    def obj(theta):
        w = torch.as_tensor(theta[:-1], device=x.device, dtype=torch.float64)
        s = x @ w + float(theta[-1])
        ds = torch.zeros_like(s)
        val = 0.5 * lam * w.dot(w)
        if buckets["Ns"]:
            k = (tau*s[idx]).masked_fill(~mask, -torch.inf)
            lse = k.logsumexp(dim=1)
            z = (lse - log_l) / tau
            val = val + coef.dot(F.binary_cross_entropy_with_logits(z, y, reduction="none"))
            bg = coef * (z.sigmoid() - y)
            ds[flat] = (bg[:,None] * (k - lse[:,None]).exp())[mask]
        for a, b, log_size, target, weight in long_rows:
            k = tau*s[a:b]
            z = (k.logsumexp(0)-log_size) / tau
            val = val + weight*F.binary_cross_entropy_with_logits(z, target)
            ds[a:b] = weight*(z.sigmoid()-target)*k.softmax(0)
        grad = torch.cat((x.T @ ds + lam*w, ds.sum().view(1)))
        return float(val), grad.cpu().numpy()
    return obj


def test_objective(device):
    """Reference formula in autograd, independent of bucket packing and analytic gradient."""
    rng = np.random.default_rng(20261222)
    errs = []
    for sizes, labels in [([1, 7, 3, 13], [0, 0, 1, 1]), ([514, 5, 2, 513], [0, 0, 1, 1]),
                          ([517, 519], [0, 1])]:
        for lam, d in [(0.05, 8), (0.02, 4)]:
            x = torch.tensor(rng.normal(size=(sum(sizes),d)),device=device)
            denom = sum(l for l,y in zip(sizes,labels) if not y)
            buckets = solvers.build_bag_buckets(sizes, labels, device=str(device))
            theta = rng.normal(size=d+1)
            val, grad = weighted_bags(x,buckets,2.,lam,.25,denom)(theta)
            u = torch.tensor(theta, device=device, requires_grad=True)
            scores = (x@u[:-1]+u[-1]).split(sizes)
            z = torch.stack([torch.exp(2*s).mean().log()/2 for s in scores])
            loss = .75*F.binary_cross_entropy_with_logits(z, x.new_tensor(labels))
            loss += .25*sum(l*F.softplus(a) for a,l,y in zip(z,sizes,labels) if not y)/denom
            loss += .5*lam*u[:-1].square().sum()
            loss.backward()
            errs.append([abs(val-loss.item()),float(np.max(abs(grad-u.grad.cpu().numpy())))])
    assert np.max(errs) < 1e-10, errs
    return errs


def build_r_kernel():
    # Preserve the original optimizer, stopping/restart policy, constraints and transforms.
    # The two local objective closures are the only replaced parts of this private module.
    src = Path(ms.__file__).read_text(encoding="utf8")
    begin = "dense_weight = eta * (n_norm / len(y_clip)) if normalize_by_all_clips else eta"
    assert src.count(begin) == 2
    for width, matrix in [(4, "xt"), (8, "x_oof")]:
        indent = " "*width
        i = src.index("\n" + indent + begin) + 1
        # Fusion defines the original bounds and start point after its closure.
        end = "res = minimize(" if matrix == "xt" else "bounds = ["
        j = src.index("\n" + indent + end, i)
        assert src[i:j].count("def obj(") == 1
        src = (src[:i] + indent + "assert not normalize_by_all_clips\n" + indent +
               f"obj = weighted_bags({matrix}, buckets, tau, lam, eta, n_norm, weight_log)\n" + src[j:])
    assert "dense_weight" not in src
    module = types.ModuleType("p0_r_kernel")
    sys.modules[module.__name__] = module
    module.weighted_bags, module.weight_log = weighted_bags, []
    exec(compile(src, str(ms.__file__), "exec"), module.__dict__)
    return module


def matched_runner():
    # Use the old train/infer procedure, skipping A/B/C and fitting R in their place.
    src = inspect.getsource(rev.run)
    previous = 'for use_motion, pairs in ((True, (("D","C"),("M",))), (False,(("B","A"),))):'
    assert src.count(previous) == 1
    src = src.replace(previous, 'for use_motion, pairs in ((True, (("D",),("M",),("R",))),):')
    scope = vars(rev).copy()
    exec(compile(src, "<P0 matching>", "exec"), scope)
    return scope["run"]


def main():
    if not __debug__:
        raise RuntimeError("Use python without -O")
    parser = argparse.ArgumentParser()
    for name in ("route","reference","prior","protocol","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    out, route = args.output.resolve(), args.route.resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = read(args.protocol)
    cells = tuple(bb+"__"+ds for ds in spec["panels"] for bb in spec["backbones"])
    assert cells == ref.CELLS and len(cells)==9
    protocol, split = [route/"stage4_corrected"/p for p in ("protocol_lock.json","sh_content_split.json")]
    base = Path(ref.__file__).parent
    sources = [Path(ms.__file__),Path(ref.__file__),Path(rev.__file__),args.reference,protocol,split]
    sources += [base/name for name in ("run_stage4_master.py","route_data.py",
                                       "run_stage4_correction.py","run_stage4_finish.py")]
    digest = {p.name:sha(p) for p in sources}
    digest["design.json"] = spec["reference_inputs_sha256"]
    assert sha(Path(solvers.__file__)) == spec["solver_sha256"]
    for key in cells:
        old = read(args.prior/(key+".json"))
        assert old["inputs"] == digest, (key, digest)
        assert sha(args.prior/(key+".npz")) == old["archive"]
    inputs = dict(**digest, trainer=sha(Path(__file__)), protocol=sha(args.protocol),
                  solver=spec["solver_sha256"])
    lock, sh = read(protocol), read(split)
    master, finish = ref.configure(route, out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert master.DEVICE.type == "cuda"
    env = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
               python=sys.version, numpy=np.__version__,scipy=scipy.__version__)
    checks = test_objective(master.DEVICE)
    print("ENV",env,"AUTOGRAD",np.max(checks,axis=0),"LOCK",inputs["protocol"],flush=True)
    r = build_r_kernel()
    # Exercise the private kernel including the actual constrained solver before feature loading.
    x = torch.arange(20, dtype=torch.float64, device=master.DEVICE).reshape(10,2)/10.
    labels = np.array([0,1,0,1])
    sizes = [2,3,1,4]
    assert r.fit_asym_mil_fp64(x, sizes, labels, device=str(master.DEVICE)).converged
    smoke = r.OOFCRGFusion.fit(list(x[:,0].split(sizes)), list(x.flip(0)[:,1].split(sizes)),
                               labels, device=str(master.DEVICE))
    assert smoke.converged and len(r.weight_log)==2
    print("SMOKE OK",flush=True)
    runner = matched_runner()
    kernels = dict(D=ms,M=rev.isolated_kernel("p0_m",matched=True),R=r)
    with np.load(args.reference,allow_pickle=False) as reference:
        for key in cells:
            file, receipt = out/(key+".npz"),out/(key+".json")
            old = read(args.prior/(key+".json"))
            if receipt.exists():
                saved = read(receipt)
                assert (saved["inputs"] == inputs and saved["archive"] == sha(file)
                        and saved["prior_archive"] == old["archive"] and saved["env"] == env)
                continue
            assert not file.exists(),file
            start = time.monotonic()
            r.weight_log.clear()
            print("START",key,flush=True)
            stats,data = runner(key,route,out,reference,lock,sh,master,finish,kernels)
            for f in ("bank","layer","train","test","training_manifest","folds"):
                assert stats[f]==old[f],(key,f)
            assert len(r.weight_log)==11 and r.weight_log[-1]["stage"]=="fusion"
            assert [v["n"] for v in r.weight_log]==[stats["train"]]*2+[
                stats["train"]-len(fold) for fold in stats["folds"] for _ in range(2)]+[stats["train"]]
            for i,j in [(0,1),(2,3),(4,5),(6,7),(8,9),(0,10)]:
                for f in ("n0","normal_clips","n","clips","total_normal"):
                    assert abs(r.weight_log[i][f]-r.weight_log[j][f]) < 1.e-10
            for fit in stats["fits"].values():
                assert fit["converged"] and len(fit["stream_gradients"])==10
                assert max(fit["stream_gradients"])<1e-5
            replay = {}
            axis = {k:data[k] for k in ("ids","clip_counts","positive_frames","negative_frames")}
            with np.load(args.prior/(key+".npz"),allow_pickle=False) as prior:
                for k in axis:
                    assert np.array_equal(axis[k],prior[k])
                for arm in ("D","M"):
                    diff = float(np.max(abs(data[arm]-prior[arm])))
                    a,b = [ref.weighted_rank(scores,axis) for scores in (data[arm],prior[arm])]
                    md = max(abs(a[k]-b[k]) for k in a)
                    assert diff<=1e-5 and md<.005, (key,arm,diff,md)
                    replay[arm]=dict(max_abs=diff,max_metric_pp=float(md))
            with file.open("xb") as h:
                np.savez_compressed(h,**axis,**{k:data[k] for k in ("D","M","R","R_raw")})
            stats.update(inputs=inputs,env=env,autograd=checks,weights=r.weight_log,
                         prior_archive=old["archive"],archive=sha(file),replay=replay,
                         seconds=time.monotonic()-start)
            with receipt.open("x") as h:
                json.dump(stats,h,indent=2,allow_nan=False)
            print("DONE",key,replay,stats["seconds"],flush=True)
            del data
            torch.cuda.empty_cache()
    print("COMPLETED",len(cells),flush=True)


if __name__ == "__main__":
    main()
