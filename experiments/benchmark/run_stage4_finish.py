"""Source-group matching, cross-dataset fits, audio and memory-bounded data loading."""
import gc
import io
import json
import math
import zipfile
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
import route_data as rd
import run_stage4_master as m
import xd_confound_free_audit as xda
from mosem_vad import solvers

ROOT, DEVICE, OUT_DIR, PRED_DIR = rd.ROOT, m.DEVICE, m.OUT_DIR, m.PRED_DIR

def load_train_subset_layers(bb, ds, keep_layers, reenc=False):
    """Load ONLY keep_layers from training caches to stay <6 GB RAM."""
    rows = rd.load_training_rows(ds)
    stored = rd.SIX if (reenc and bb in ("qwen", "internvl3")) else rd.DIRS[(bb, ds)][2]
    sel = [stored.index(l) for l in keep_layers]
    vmae_sp = {"ucf": "ucf_train", "xd": "xd_train", "sh": "sh_train_reencoded" if reenc else "sh_train_orig"}[ds]
    mllm_l, vmae_l, y_l = [], [], []
    for r in rows:
        p = rd.feature_path(bb, ds, r, reencoded=reenc)
        arr = np.load(p, mmap_mode="r")
        xm = np.ascontiguousarray(arr[:, sel, :], dtype=np.float32)
        vf = m.VMAE_ROOT / vmae_sp / (m.xd_feat_name(r["id"]) if ds == "xd" else f"{r['id']}.npy")
        xv = np.ascontiguousarray(np.load(vf, allow_pickle=False), dtype=np.float32)
        assert len(xm) == len(xv), f"Train clip mismatch {bb}/{ds}/{r['id']}"
        mllm_l.append(xm)
        vmae_l.append(xv)
        y_l.append(int(r["label"]))
    return {"rows": rows, "mllm": mllm_l, "vmae": vmae_l, "y": np.asarray(y_l, dtype=np.int64), "layers": list(keep_layers)}


def load_test_subset_layers(bb, ds, keep_layers, reenc=False):
    """Load ONLY keep_layers from official test caches to stay <8 GB RAM."""
    if ds == "ucf":
        rows = rd.read_json(m.BENCH / "ucf_test_axis.json")["rows"]
        llock = rd.read_json(m.BENCH / "ucf_label_lock.json")
        if bb == "qwen":
            fdir, prefix, stored = m.BASE / "rank2_endpoint_coverage_20261120/official/features", "", rd.COMMON["qwen"]
        elif bb == "internvl3":
            fdir, prefix, stored = m.TIP / "internvl_ucf/features", "test_", rd.SIX
        else:
            fdir, prefix, stored = m.TIP / "internvl25/ucf/features", "test_", rd.COMMON["internvl25"]
        vmae_dir = m.VMAE_ROOT / "ucf_test"
    elif ds == "xd":
        rows = rd.read_json(m.BENCH / "xd_test_axis.json")["rows"]
        llock = rd.read_json(m.BENCH / "xd_label_lock.json")
        if bb == "qwen":
            fdir, prefix, stored = m.CACHE / "sci_q1_xd_violence/features_test", "", rd.COMMON["qwen"]
        elif bb == "internvl3":
            fdir, prefix, stored = m.TIP / "internvl_xd/features_test", "", rd.COMMON["internvl3"]
        else:
            fdir, prefix, stored = m.TIP / "internvl25/xd/features_test", "", rd.COMMON["internvl25"]
        vmae_dir = m.VMAE_ROOT / "xd_test"
    elif ds == "sh":
        rows = rd.read_json(m.CACHE / "sci_q1_shanghaitech/sh_manifest.json")["test"]
        llock = None
        if reenc:
            fdir = ROOT / "reencoded_sh" / f"features_{bb}" / "blind_cache"
            prefix = ""
            stored = rd.SIX if bb in ("qwen", "internvl3") else rd.COMMON["internvl25"]
            vmae_dir = m.VMAE_ROOT / "sh_test_reencoded"
        else:
            if bb == "qwen":
                fdir, prefix, stored = m.CACHE / "sci_q1_shanghaitech/features", "test_", rd.SIX
            elif bb == "internvl3":
                fdir, prefix, stored = m.CACHE / "sci_q1_internvl_sh/features", "test_", rd.SIX
            else:
                fdir, prefix, stored = m.TIP / "internvl25/sh/features", "test_", rd.COMMON["internvl25"]
            vmae_dir = m.VMAE_ROOT / "sh_test_orig"
    else:
        raise ValueError(ds)

    sel = [stored.index(l) for l in keep_layers]
    mllm_l, vmae_l, masks_l, spans_l, groups_l, ids_l = [], [], [], [], [], []
    for r in rows:
        vid = r["id"]
        ids_l.append(vid)
        fn = m.xd_feat_name(vid) if ds == "xd" else f"{prefix}{vid}.npy"
        arr = np.load(fdir / fn, mmap_mode="r")
        if ds == "ucf" and bb == "qwen":
            side = (fdir / fn).with_suffix(".json")
            if side.exists():
                sl = rd.read_json(side)["identity"]["layers"]
                sel_i = [sl.index(l) for l in keep_layers]
            else:
                sel_i = sel
        else:
            sel_i = sel
        xm = np.ascontiguousarray(arr[:, sel_i, :], dtype=np.float32)
        vf = vmae_dir / (m.xd_feat_name(vid) if ds == "xd" else f"{vid}.npy")
        xv = np.ascontiguousarray(np.load(vf, allow_pickle=False), dtype=np.float32)
        assert len(xm) == len(xv), f"Test clip mismatch {bb}/{ds}/{vid}"
        mllm_l.append(xm)
        vmae_l.append(xv)

        n_frames = int(r["frames"])
        spans = np.minimum(24, n_frames - np.arange(0, n_frames, 24))
        assert len(spans) == len(xm) and int(spans.sum()) == n_frames
        spans_l.append(spans)
        if ds in ("ucf", "xd"):
            y = np.zeros(n_frames, dtype=np.uint8)
            for a, b in llock["intervals"][vid]:
                y[a:b] = 1
            grp = llock["bootstrap_groups"][vid]
        else:
            if r.get("mask_path"):
                y = np.load(rd.SH_MEDIA / "testing/test_frame_mask" / (vid + ".npy"), allow_pickle=False).reshape(-1).astype(np.uint8)
            else:
                y = np.zeros(n_frames, dtype=np.uint8)
            grp = vid
        masks_l.append(y)
        groups_l.append(grp)
    return {
        "rows": rows, "ids": ids_l, "groups": groups_l,
        "mllm": mllm_l, "vmae": vmae_l, "masks": masks_l, "spans": spans_l,
        "layers": list(keep_layers),
    }


def load_test_metadata_only(ds):
    """Load only ids, groups, masks, spans (zero feature RAM!)."""
    if ds == "xd":
        rows = rd.read_json(m.BENCH / "xd_test_axis.json")["rows"]
        llock = rd.read_json(m.BENCH / "xd_label_lock.json")
    elif ds == "sh":
        rows = rd.read_json(m.CACHE / "sci_q1_shanghaitech/sh_manifest.json")["test"]
        llock = None
    else:
        raise ValueError(ds)
    ids_l, groups_l, masks_l, spans_l = [], [], [], []
    for r in rows:
        vid = r["id"]
        ids_l.append(vid)
        n_frames = int(r["frames"])
        spans = np.minimum(24, n_frames - np.arange(0, n_frames, 24))
        spans_l.append(spans)
        if ds == "xd":
            y = np.zeros(n_frames, dtype=np.uint8)
            for a, b in llock["intervals"][vid]:
                y[a:b] = 1
            grp = llock["bootstrap_groups"][vid]
        else:
            y = np.load(rd.SH_MEDIA / "testing/test_frame_mask" / (vid + ".npy"), allow_pickle=False).reshape(-1).astype(np.uint8) if r.get("mask_path") else np.zeros(n_frames, dtype=np.uint8)
            grp = vid
        masks_l.append(y)
        groups_l.append(grp)
    return {"rows": rows, "ids": ids_l, "groups": groups_l, "masks": masks_l, "spans": spans_l}


def load_saved_preds(save_tag):
    z = np.load(PRED_DIR / f"{save_tag}_preds.npz", allow_pickle=False)
    counts = z["clip_counts"].tolist()
    offsets = np.cumsum([0] + counts)[:-1]
    out = {}
    for k in z.files:
        if k in ("ids", "clip_counts"):
            continue
        arr = z[k].astype(np.float64)
        out[k] = [arr[o : o + c] for o, c in zip(offsets, counts)]
    return out


def fit_single_layer_source(bb, ds, layer, tr_d, banks):
    """Exact single-layer source fit for cross-dataset transfer (skips Canon4/MLP, <3 GB RAM)."""
    orig_l_idx = rd.COMMON[bb].index(layer)
    D_sem = tr_d["mllm"][0].shape[-1]
    bG = F.normalize(banks["G"][orig_l_idx], dim=-1)
    y_tr = tr_d["y"]
    lens_tr = [len(x) for x in tr_d["mllm"]]
    y_flat = torch.as_tensor(np.repeat(y_tr, lens_tr), device=DEVICE, dtype=torch.float64)
    buckets = solvers.build_bag_buckets(lens_tr, y_tr, device=str(DEVICE))

    tr_sem_raw = [torch.from_numpy(x[:, 0, :]).to(DEVICE, dtype=torch.float64) for x in tr_d["mllm"]]
    tr_mot_raw = [torch.from_numpy(x).to(DEVICE, dtype=torch.float64) for x in tr_d["vmae"]]
    all_s = torch.cat(tr_sem_raw, 0)
    mu_s, sd_s = all_s.mean(0), all_s.var(0, unbiased=False).clamp_min(1e-8).sqrt()
    del all_s
    all_m = torch.cat(tr_mot_raw, 0)
    mu_m, sd_m = all_m.mean(0), all_m.var(0, unbiased=False).clamp_min(1e-8).sqrt()
    del all_m

    Zs_tr, Zm_tr, rG_tr = [], [], []
    for xs, xm in zip(tr_sem_raw, tr_mot_raw):
        u_ln = F.normalize(F.layer_norm(xs, (D_sem,), eps=1e-5), dim=-1, eps=1e-6)
        rG_tr.append(u_ln @ bG.T)
        Zs_tr.append(((xs - mu_s) / sd_s).clamp(-10.0, 10.0))
        Zm_tr.append(((xm - mu_m) / sd_m).clamp(-10.0, 10.0))
    del tr_sem_raw, tr_mot_raw

    norm_g = torch.cat([g for g, yv in zip(rG_tr, y_tr) if yv == 0], dim=0)
    g_loc = norm_g.mean(0); g_c = norm_g - g_loc
    cov = g_c.T @ g_c / max(1, len(norm_g) - 1)
    cov = 0.80 * cov + (0.20 * cov.diagonal().mean().clamp_min(1e-8) + 1e-8) * torch.eye(6, device=DEVICE, dtype=torch.float64)
    eig, vecs = torch.linalg.eigh(cov)
    W_g = (vecs * eig.rsqrt()) @ vecs.T
    gp_tr = [torch.logsumexp(2.0 * ((g - g_loc) @ W_g), dim=-1) / 2.0 - math.log(6.0) / 2.0 for g in rG_tr]
    gp_sd, gp_mu = torch.std_mean(torch.cat(gp_tr), correction=0)
    gp_sd = gp_sd.clamp_min(1e-6)

    Us_tr, Us_ms_tr, Um_tr, Um_ms_tr, Us_msc_tr, Umc_tr = [], [], [], [], [], []
    tg_s_tr, tg_ms_tr, tg_msc_tr = [], [], []
    for zs, zm, gp in zip(Zs_tr, Zm_tr, gp_tr):
        ws = m.ms_bilateral_affinity(zs, None, 3.0, 0.45, causal=False)
        wms = m.ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
        wm = m.ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
        wmsc = m.ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=True)
        wmc = m.ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=True)
        Us_tr.append(F.normalize(ws @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
        Us_ms_tr.append(F.normalize(wms @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
        Um_tr.append(F.normalize(wm @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0))
        Um_ms_tr.append(F.normalize(wms @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0))
        Us_msc_tr.append(F.normalize(wmsc @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
        Umc_tr.append(F.normalize(wmc @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0))
        g_z = (gp - gp_mu) / gp_sd
        tg_s_tr.append(ws @ g_z)
        tg_ms_tr.append(wms @ g_z)
        tg_msc_tr.append(wmsc @ g_z)
    del Zs_tr, Zm_tr, rG_tr, gp_tr

    Xs_tr = torch.cat(Us_tr, 0)
    b2_fit = solvers.fit_convex_ridge_newton_fp64(Xs_tr, y_flat, lam=0.05, tol=1e-5)
    w2, b2_0 = torch.from_numpy(b2_fit.w).to(DEVICE), float(b2_fit.b)

    ws, bs, _ = m.fit_asym_mil_fp64(Xs_tr, lens_tr, y_tr)
    s_sem_tr_raw = [u @ ws + bs for u in Us_tr]
    q95_sem = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_sem_tr_raw, y_tr) if yv == 0]), 0.95).item())
    s_sem_tr = [m.apply_asym_gate_one(s, tg, q95_sem) for s, tg in zip(s_sem_tr_raw, tg_s_tr)]
    del Xs_tr

    wm, bm, _ = m.fit_asym_mil_fp64(torch.cat(Um_tr, 0), lens_tr, y_tr)
    s_mot_tr = [u @ wm + bm for u in Um_tr]

    ws_ms, bs_ms, _ = m.fit_asym_mil_fp64(torch.cat(Us_ms_tr, 0), lens_tr, y_tr)
    s_m1_tr_raw = [u @ ws_ms + bs_ms for u in Us_ms_tr]
    q95_m1 = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_m1_tr_raw, y_tr) if yv == 0]), 0.95).item())

    sc_s, sc_m = math.sqrt(0.70), math.sqrt(0.30 * D_sem / 768.0)
    Uj_tr = [torch.cat([sc_s * us, sc_m * um], dim=-1) for us, um in zip(Us_ms_tr, Um_ms_tr)]
    wj, bj, _ = m.fit_asym_mil_fp64(torch.cat(Uj_tr, 0), lens_tr, y_tr)
    s_m2_tr_raw = [u @ wj + bj for u in Uj_tr]
    q95_m2 = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_m2_tr_raw, y_tr) if yv == 0]), 0.95).item())
    s_m2_tr = [m.apply_asym_gate_one(s, tg, q95_m2) for s, tg in zip(s_m2_tr_raw, tg_ms_tr)]
    del Uj_tr, Um_ms_tr

    wsc, bsc, _ = m.fit_asym_mil_fp64(torch.cat(Us_msc_tr, 0), lens_tr, y_tr)
    s_m1c_tr_raw = [u @ wsc + bsc for u in Us_msc_tr]
    q95_m1c = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_m1c_tr_raw, y_tr) if yv == 0]), 0.95).item())
    wmc, bmc, _ = m.fit_asym_mil_fp64(torch.cat(Umc_tr, 0), lens_tr, y_tr)

    in_folds = m.build_inner_group_folds(tr_d["rows"], n_splits=4)
    N_tr = len(y_tr)
    oof_m1, oof_mot = [None] * N_tr, [None] * N_tr
    oof_m1c, oof_motc = [None] * N_tr, [None] * N_tr
    for itr, iva in in_folds:
        yi, li = y_tr[itr], [lens_tr[i] for i in itr]
        w_si, b_si, _ = m.fit_asym_mil_fp64(torch.cat([Us_ms_tr[i] for i in itr], 0), li, yi, maxiter=500)
        q_si = float(torch.quantile(torch.cat([(Us_ms_tr[i] @ w_si + b_si).sigmoid() for i in itr if y_tr[i] == 0]), 0.95).item())
        w_mi, b_mi, _ = m.fit_asym_mil_fp64(torch.cat([Um_tr[i] for i in itr], 0), li, yi, maxiter=500)
        w_sci, b_sci, _ = m.fit_asym_mil_fp64(torch.cat([Us_msc_tr[i] for i in itr], 0), li, yi, maxiter=500)
        q_sci = float(torch.quantile(torch.cat([(Us_msc_tr[i] @ w_sci + b_sci).sigmoid() for i in itr if y_tr[i] == 0]), 0.95).item())
        w_mci, b_mci, _ = m.fit_asym_mil_fp64(torch.cat([Umc_tr[i] for i in itr], 0), li, yi, maxiter=500)
        for i in iva:
            oof_m1[i] = m.apply_asym_gate_one(Us_ms_tr[i] @ w_si + b_si, tg_ms_tr[i], q_si)
            oof_mot[i] = Um_tr[i] @ w_mi + b_mi
            oof_m1c[i] = m.apply_asym_gate_one(Us_msc_tr[i] @ w_sci + b_sci, tg_msc_tr[i], q_sci)
            oof_motc[i] = Umc_tr[i] @ w_mci + b_mci

    crg_off_one, crg_off_params = m.fit_oof_crg(oof_m1, oof_mot, y_tr, causal=False)
    crg_cau_one, crg_cau_params = m.fit_oof_crg(oof_m1c, oof_motc, y_tr, causal=True)

    def sm_list(logit_l, causal=False):
        return [m.smooth_1d(s.sigmoid(), causal=causal).cpu().numpy() for s in logit_l]

    def get_tau99(tr_probs_l):
        return float(np.quantile(np.concatenate([p for p, yv in zip(tr_probs_l, y_tr) if yv == 0]), 0.99))

    taus = {
        "B2_S2": get_tau99(sm_list([u @ w2 + b2_0 for u in Us_tr])),
        "Single_MLLM_AsymLASP": get_tau99(sm_list(s_sem_tr)),
        "Single_Motion_AsymMIL": get_tau99(sm_list(s_mot_tr)),
        "M2_Joint_MSFTAP_FP64": get_tau99(sm_list(s_m2_tr)),
        "M4_MS_AsymLASP_Full": get_tau99(sm_list([crg_off_one(s, mt) for s, mt in zip(oof_m1, oof_mot)])),
        "M5_MS_AsymLASP_Causal": get_tau99(sm_list([crg_cau_one(s, mt) for s, mt in zip(oof_m1c, oof_motc)], causal=True)),
    }
    return {
        "layer": layer, "l_idx": 0, "D_sem": D_sem,
        "mu_s": mu_s, "sd_s": sd_s, "mu_m": mu_m, "sd_m": sd_m,
        "g_loc": g_loc, "W_g": W_g, "gp_mu": gp_mu, "gp_sd": gp_sd,
        "bG": bG,
        "w2": w2, "b2_0": b2_0,
        "ws": ws, "bs": bs, "q95_sem": q95_sem,
        "wm": wm, "bm": bm,
        "ws_ms": ws_ms, "bs_ms": bs_ms, "q95_m1": q95_m1,
        "wj": wj, "bj": bj, "q95_m2": q95_m2,
        "wsc": wsc, "bsc": bsc, "q95_m1c": q95_m1c,
        "wmc": wmc, "bmc": bmc,
        "crg_off_one": crg_off_one, "crg_off_params": crg_off_params,
        "crg_cau_one": crg_cau_one, "crg_cau_params": crg_cau_params,
        "taus": taus,
        "oof_m1": oof_m1, "oof_mot": oof_mot,
    }


def fast_matched_audit(vids_a, vids_b, clip_a, clip_b, full_k, ctrl_k, target=0.20, tolerance=0.005, repetitions=1000, seed=20261201):
    """Bit-exact 50x-faster clip-weighted implementation of xda.audit (verified <1e-12 against xda.SourceSlice)."""
    rng = np.random.default_rng(seed)

    def build_slice(vids, clips):
        groups = sorted({v.group for v in vids})
        lookup = {g: i for i, g in enumerate(groups)}
        g_arr = np.concatenate([np.full(len(c["pos"]), lookup[v.group], dtype=np.int32) for v, c in zip(vids, clips)])
        p_arr = np.concatenate([c["pos"] for c in clips]).astype(np.int64)
        t_arr = np.concatenate([c["tot"] for c in clips]).astype(np.int64)
        pos_g = np.bincount(g_arr, weights=p_arr, minlength=len(groups)).astype(np.int64)
        size_g = np.bincount(g_arr, weights=t_arr, minlength=len(groups)).astype(np.int64)
        ranks = []
        for k in (full_k, ctrl_k):
            x = np.concatenate([c["scores"][k] for c in clips]).astype(np.float64)
            order = np.argsort(-x, kind="stable")
            starts = np.r_[0, np.flatnonzero(x[order][1:] != x[order][:-1]) + 1]
            ranks.append((g_arr[order], p_arr[order], t_arr[order], starts))
        return groups, pos_g, size_g, ranks

    ga, pa, sa, ra = build_slice(vids_a, clip_a)
    gb, pb, sb, rb = build_slice(vids_b, clip_b)
    assert set(ga).isdisjoint(gb)

    def matched_draws(pos_g, size_g):
        residual = pos_g - target * size_g
        higher, lower = residual > 0, residual < 0
        if not (higher.any() and lower.any()):
            prev = float(pos_g.sum() / size_g.sum())
            assert abs(prev - target) <= tolerance
            return [(np.ones(len(size_g), dtype=bool), prev)] * repetitions, repetitions
        hi_w, lo_w = float(residual[higher].sum()), float(-residual[lower].sum())
        keep = np.ones(len(residual), dtype=np.float64)
        if hi_w > lo_w:
            keep[higher] = lo_w / hi_w
        else:
            keep[lower] = hi_w / lo_w
        draws = []
        for att in range(1, 150 * repetitions + 1):
            sel = rng.random(len(keep)) < keep
            if sel.sum() < 2:
                continue
            p = float(pos_g[sel].sum() / size_g[sel].sum())
            if abs(p - target) <= tolerance:
                draws.append((sel, p))
                if len(draws) == repetitions:
                    return draws, att
        raise ValueError("Failed to meet prevalence tolerance")

    def aps_clip(ranks, sel):
        vals = []
        for g_o, p_o, t_o, starts in ranks:
            inc = sel[g_o]
            pos = np.add.reduceat(np.where(inc, p_o, 0), starts, dtype=np.int64)
            tot = np.add.reduceat(np.where(inc, t_o, 0), starts, dtype=np.int64)
            cp, ct = pos.cumsum(), tot.cumsum()
            prec = cp / np.maximum(ct, 1)
            vals.append(float(np.sum(pos * prec) / cp[-1]))
        return np.asarray(vals, dtype=np.float64)

    samples, attempts = [], []
    for pos_g, size_g, ranks in ((pa, sa, ra), (pb, sb, rb)):
        acc, tries = matched_draws(pos_g, size_g)
        attempts.append(tries)
        counts = np.asarray([int(s.sum()) for s, _ in acc])
        ps = np.asarray([p for _, p in acc])
        ap = np.stack([aps_clip(ranks, s) for s, _ in acc])
        samples.append((ap, ps, counts))

    # Exact parity check on draw 0 against reference xda.SourceSlice!
    ref_x = xda.SourceSlice(vids_a, full_k, ctrl_k)
    sel0 = np.ones(len(ga), dtype=bool)
    err = float(np.max(np.abs(aps_clip(ra, sel0) - ref_x.aps(sel0))))
    assert err < 1e-12, f"Clip-exact parity err={err}"

    # gain_B (533) minus gain_A (267):
    gain_a = samples[0][0][:, 0] - samples[0][0][:, 1]
    gain_b = samples[1][0][:, 0] - samples[1][0][:, 1]
    diff = gain_b - gain_a
    return {
        "comparison": "gain_533_minus_gain_267",
        "target": target,
        "tolerance": tolerance,
        "repetitions": repetitions,
        "attempts": attempts,
        "parity_err": err,
        "matched": [
            {
                "ap_full": float(ap[:, 0].mean()),
                "ap_control": float(ap[:, 1].mean()),
                "gain_ap": float((ap[:, 0] - ap[:, 1]).mean()),
                "source_count": [int(n.min()), int(n.max())],
                "prevalence_mean": float(p.mean()),
                "prevalence_min_max": [float(p.min()), float(p.max())],
                "prevalence_max_abs_error": float(np.abs(p - target).max()),
            }
            for ap, p, n in samples
        ],
        "delta_ap": float(diff.mean()),
        "ci95": np.quantile(diff, [0.025, 0.975]).tolist(),
    }


def run_critical2_fixed(master, xd_meta):
    ids_267 = set((ROOT / "splits/xd267_source_disjoint_ids.txt").read_text().splitlines())
    ids_533 = set((ROOT / "splits/xd533_shared_source_ids.txt").read_text().splitlines())
    assert len(ids_267) == 267 and len(ids_533) == 533 and ids_267.isdisjoint(ids_533)
    arms = (
        "B0_LR", "B2_S2", "Single_MLLM_AsymLASP",
        "Single_Motion_AsymMIL", "M4_MS_AsymLASP_Full", "M5_MS_AsymLASP_Causal",
    )
    res = {}
    for bb in ("qwen", "internvl3", "internvl25"):
        probs = load_saved_preds(f"{bb}__xd")
        taus = {k: master["part1_official"][f"{bb}__xd"]["metrics"][k]["tau99"] for k in arms}
        exp = {k: m.expand_clip_scores(probs[k], xd_meta["spans"]) for k in arms}
        vids_267, vids_533, clip_267, clip_533 = [], [], [], []
        for i, vid in enumerate(xd_meta["ids"]):
            lbl = xd_meta["masks"][i]
            sp = xd_meta["spans"][i]
            starts = np.r_[0, np.cumsum(sp)[:-1]]
            c_pos = np.add.reduceat(lbl, starts, dtype=np.int64)
            v = xda.Video(
                group=xd_meta["groups"][i],
                label=lbl,
                scores={k: exp[k][i] for k in arms},
                video_label=int(lbl.max()),
            )
            c = {"pos": c_pos, "tot": sp.astype(np.int64), "scores": {k: probs[k][i] for k in arms}}
            if vid in ids_267:
                vids_267.append(v); clip_267.append(c)
            else:
                vids_533.append(v); clip_533.append(c)

        inv = {
            "xd267": {k: xda.rank_endpoints(vids_267, k, taus[k]) for k in arms},
            "xd533": {k: xda.rank_endpoints(vids_533, k, taus[k]) for k in arms},
        }

        def raw_subset(vlist):
            yl = np.concatenate([v.label for v in vlist])
            return {
                "prevalence": float(yl.mean() * 100.0),
                "n_videos": len(vlist),
                "n_groups": len({v.group for v in vlist}),
                "raw_ap": {k: float(average_precision_score(yl, np.concatenate([v.scores[k] for v in vlist])) * 100.0) for k in arms},
            }

        matched = {}
        for tag, full_k, ctrl_k in [
            ("M4_vs_B0_LR", "M4_MS_AsymLASP_Full", "B0_LR"),
            ("M4_vs_B2_S2", "M4_MS_AsymLASP_Full", "B2_S2"),
            ("M4_vs_Single_MLLM", "M4_MS_AsymLASP_Full", "Single_MLLM_AsymLASP"),
        ]:
            matched[tag] = fast_matched_audit(
                vids_267, vids_533, clip_267, clip_533, full_k, ctrl_k,
                target=0.20, tolerance=0.005, repetitions=1000, seed=20261201,
            )

        res[bb] = {"raw": {"xd267": raw_subset(vids_267), "xd533": raw_subset(vids_533)}, "invariant": inv, "matched_20pct": matched}
        m_m4 = matched["M4_vs_B2_S2"]
        print(
            f"[CRITICAL 2 {bb}] Raw prev: 267={res[bb]['raw']['xd267']['prevalence']:.2f}% vs 533={res[bb]['raw']['xd533']['prevalence']:.2f}% | "
            f"Matched20% M4-B2: 267={100*m_m4['matched'][0]['gain_ap']:+.2f}, "
            f"533={100*m_m4['matched'][1]['gain_ap']:+.2f}, "
            f"diff(533-267)={100*m_m4['delta_ap']:+.2f} [{100*m_m4['ci95'][0]:+.2f},{100*m_m4['ci95'][1]:+.2f}]",
            flush=True,
        )
    return res


def run_xd_5fold_cv_lean(selected_layers, banks_by_bb):
    folds = rd.read_json(ROOT / "splits/xd_train3953_group5fold.json")["folds"]
    out = {}
    for bb in ("qwen", "internvl3", "internvl25"):
        torch.cuda.empty_cache()
        layer = selected_layers[f"{bb}__xd"]
        tr_d = load_train_subset_layers(bb, "xd", [layer])
        orig_l_idx = rd.COMMON[bb].index(layer)
        D_sem = tr_d["mllm"][0].shape[-1]
        bG = F.normalize(banks_by_bb[bb]["G"][orig_l_idx], dim=-1)
        id_to_i = {r["id"]: i for i, r in enumerate(tr_d["rows"])}
        preds = {k: {} for k in ("B3_Sym", "Single_MLLM_AsymLASP", "M1_MSFTAP_MLLM", "Single_Motion_AsymMIL", "M4_MS_AsymLASP_Full")}

        for fold in folds:
            fi = [id_to_i[x] for x in fold["fit"]]
            vi = [id_to_i[x] for x in fold["valid"]]
            yf = tr_d["y"][fi]
            tr_s = [torch.from_numpy(tr_d["mllm"][i][:, 0, :]).to(DEVICE, dtype=torch.float64) for i in fi]
            tr_m = [torch.from_numpy(tr_d["vmae"][i]).to(DEVICE, dtype=torch.float64) for i in fi]
            all_s, all_m = torch.cat(tr_s, 0), torch.cat(tr_m, 0)
            mu_s, sd_s = all_s.mean(0), all_s.var(0, unbiased=False).clamp_min(1e-8).sqrt()
            mu_m, sd_m = all_m.mean(0), all_m.var(0, unbiased=False).clamp_min(1e-8).sqrt()
            del all_s, all_m

            Us_tr, Ums_tr, Um_tr, Ws_tr, Wms_tr, rG_tr = [], [], [], [], [], []
            for xs, xm in zip(tr_s, tr_m):
                u_ln = F.normalize(F.layer_norm(xs, (D_sem,), eps=1e-5), dim=-1, eps=1e-6)
                rG_tr.append(u_ln @ bG.T)
                zs, zm = ((xs - mu_s) / sd_s).clamp(-10.0, 10.0), ((xm - mu_m) / sd_m).clamp(-10.0, 10.0)
                ws = m.ms_bilateral_affinity(zs, None, 3.0, 0.45, causal=False)
                wms = m.ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
                wm = m.ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
                Ws_tr.append(ws)
                Wms_tr.append(wms)
                Us_tr.append(F.normalize(ws @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
                Ums_tr.append(F.normalize(wms @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
                Um_tr.append(F.normalize(wm @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0))
            del tr_s, tr_m

            ng = torch.cat([g for g, yv in zip(rG_tr, yf) if yv == 0], 0)
            gl = ng.mean(0); gc_ = ng - gl
            cov = gc_.T @ gc_ / max(1, len(ng) - 1)
            cov = 0.80 * cov + (0.20 * cov.diagonal().mean().clamp_min(1e-8) + 1e-8) * torch.eye(6, device=DEVICE, dtype=torch.float64)
            eig, vecs = torch.linalg.eigh(cov); Wg = (vecs * eig.rsqrt()) @ vecs.T
            gp_tr = [torch.logsumexp(2.0 * ((g - gl) @ Wg), dim=-1) / 2.0 - math.log(6.0) / 2.0 for g in rG_tr]
            gps, gpm = torch.std_mean(torch.cat(gp_tr), correction=0)
            gps = gps.clamp_min(1e-6)
            tg_s_tr = [W @ ((g - gpm) / gps) for W, g in zip(Ws_tr, gp_tr)]
            tg_tr = [W @ ((g - gpm) / gps) for W, g in zip(Wms_tr, gp_tr)]

            lens = [len(u) for u in Us_tr]
            y_fl = torch.as_tensor(np.repeat(yf, lens), device=DEVICE, dtype=torch.float64)
            bkt = solvers.build_bag_buckets(lens, yf, device=str(DEVICE))
            b3 = solvers.fit_hybrid_mil_fp64(torch.cat(Us_tr, 0), y_fl, bkt, eta=0.25, tau=2.0, lam=0.05, tol=1e-5)
            w3, b30 = torch.from_numpy(b3.w).to(DEVICE), float(b3.b)
            ws_single, bs_single, _ = m.fit_asym_mil_fp64(torch.cat(Us_tr, 0), lens, yf)
            q95_single = float(torch.quantile(torch.cat([(u @ ws_single + bs_single).sigmoid() for u, yv in zip(Us_tr, yf) if yv == 0]), 0.95).item())
            ws, bs, _ = m.fit_asym_mil_fp64(torch.cat(Ums_tr, 0), lens, yf)
            q95 = float(torch.quantile(torch.cat([(u @ ws + bs).sigmoid() for u, yv in zip(Ums_tr, yf) if yv == 0]), 0.95).item())
            wm, bm, _ = m.fit_asym_mil_fp64(torch.cat(Um_tr, 0), lens, yf)

            in_f = m.build_inner_group_folds([tr_d["rows"][i] for i in fi], n_splits=4)
            os_, om_ = [None] * len(yf), [None] * len(yf)
            for itr, iva in in_f:
                yi, li = yf[itr], [lens[i] for i in itr]
                wsi, bsi, _ = m.fit_asym_mil_fp64(torch.cat([Ums_tr[i] for i in itr], 0), li, yi, maxiter=400)
                qi = float(torch.quantile(torch.cat([(Ums_tr[i] @ wsi + bsi).sigmoid() for i in itr if yf[i] == 0]), 0.95).item())
                wmi, bmi, _ = m.fit_asym_mil_fp64(torch.cat([Um_tr[i] for i in itr], 0), li, yi, maxiter=400)
                for i in iva:
                    os_[i] = m.apply_asym_gate_one(Ums_tr[i] @ wsi + bsi, tg_tr[i], qi)
                    om_[i] = Um_tr[i] @ wmi + bmi
            crg_one, _ = m.fit_oof_crg(os_, om_, yf, causal=False)
            del Us_tr, Ums_tr, Um_tr, Ws_tr, Wms_tr, rG_tr, gp_tr, tg_s_tr, tg_tr, os_, om_
            torch.cuda.empty_cache()

            with torch.no_grad():
                for i_idx, vid in zip(vi, fold["valid"]):
                    xs = torch.from_numpy(tr_d["mllm"][i_idx][:, 0, :]).to(DEVICE, dtype=torch.float64)
                    xm = torch.from_numpy(tr_d["vmae"][i_idx]).to(DEVICE, dtype=torch.float64)
                    u_ln = F.normalize(F.layer_norm(xs, (D_sem,), eps=1e-5), dim=-1, eps=1e-6)
                    gp = torch.logsumexp(2.0 * ((u_ln @ bG.T - gl) @ Wg), dim=-1) / 2.0 - math.log(6.0) / 2.0
                    zs, zm = ((xs - mu_s) / sd_s).clamp(-10.0, 10.0), ((xm - mu_m) / sd_m).clamp(-10.0, 10.0)
                    w_s = m.ms_bilateral_affinity(zs, None, 3.0, 0.45, causal=False)
                    w_ms = m.ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
                    w_m = m.ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
                    us = F.normalize(w_s @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
                    ums = F.normalize(w_ms @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
                    um = F.normalize(w_m @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)
                    s_single = m.apply_asym_gate_one(us @ ws_single + bs_single, w_s @ ((gp - gpm) / gps), q95_single)
                    sm1 = m.apply_asym_gate_one(ums @ ws + bs, w_ms @ ((gp - gpm) / gps), q95)
                    smot = um @ wm + bm
                    sm4 = crg_one(sm1, smot)
                    preds["B3_Sym"][vid] = m.smooth_1d((us @ w3 + b30).sigmoid()).cpu().numpy()
                    preds["Single_MLLM_AsymLASP"][vid] = m.smooth_1d(s_single.sigmoid()).cpu().numpy()
                    preds["M1_MSFTAP_MLLM"][vid] = m.smooth_1d(sm1.sigmoid()).cpu().numpy()
                    preds["Single_Motion_AsymMIL"][vid] = m.smooth_1d(smot.sigmoid()).cpu().numpy()
                    preds["M4_MS_AsymLASP_Full"][vid] = m.smooth_1d(sm4.sigmoid()).cpu().numpy()

        out[bb] = {}
        for k, pmap in preds.items():
            yv, top25, mx = [], [], []
            for r in tr_d["rows"]:
                sc = np.sort(pmap[r["id"]])
                q = max(1, int(math.ceil(len(sc) / 4.0)))
                yv.append(int(r["label"]))
                top25.append(float(sc[-q:].mean()))
                mx.append(float(sc[-1]))
            yv = np.asarray(yv)
            out[bb][k] = {
                "top25_auc": float(roc_auc_score(yv, top25) * 100.0),
                "top25_ap": float(average_precision_score(yv, top25) * 100.0),
                "max_auc": float(roc_auc_score(yv, mx) * 100.0),
            }
        print(
            f"[XD 5-Fold CV {bb}] B3={out[bb]['B3_Sym']['top25_auc']:.2f}/{out[bb]['B3_Sym']['top25_ap']:.2f} | "
            f"S-MLLM={out[bb]['Single_MLLM_AsymLASP']['top25_auc']:.2f} | "
            f"M1={out[bb]['M1_MSFTAP_MLLM']['top25_auc']:.2f} | "
            f"Motion={out[bb]['Single_Motion_AsymMIL']['top25_auc']:.2f} | "
            f"M4={out[bb]['M4_MS_AsymLASP_Full']['top25_auc']:.2f}/{out[bb]['M4_MS_AsymLASP_Full']['top25_ap']:.2f}",
            flush=True,
        )
        del tr_d
        gc.collect()
        torch.cuda.empty_cache()
    return out


def run_xd_audio_3mod_lean(selected_layers, banks_by_bb, xd_meta):
    rows_tr = rd.load_training_rows("xd")
    y_tr = np.asarray([int(r["label"]) for r in rows_tr], dtype=np.int64)
    # Get clip counts from VideoMAEv2 (exact 1-to-1 match with all MLLMs)
    tr_clip_lens = [int(np.load(m.VMAE_ROOT / "xd_train" / m.xd_feat_name(r["id"]), mmap_mode="r").shape[0]) for r in rows_tr]
    te_clip_lens = [len(sp) for sp in xd_meta["spans"]]

    aud_tr_np = m.load_vggish_aligned(rows_tr, tr_clip_lens, "train")
    aud_te_np = m.load_vggish_aligned(xd_meta["rows"], te_clip_lens, "test")

    tr_aud = [torch.from_numpy(x).to(DEVICE, dtype=torch.float64) for x in aud_tr_np]
    all_a = torch.cat(tr_aud, 0)
    mu_a, sd_a = all_a.mean(0), all_a.var(0, unbiased=False).clamp_min(1e-8).sqrt()
    del all_a
    Ua_tr = []
    for x in tr_aud:
        z = ((x - mu_a) / sd_a).clamp(-10.0, 10.0)
        W = m.ms_bilateral_affinity(z, None, 2.0, 0.45, causal=False)
        Ua_tr.append(F.normalize(W @ z, dim=-1, eps=1e-6) * math.sqrt(128.0))
    del tr_aud
    lens_tr = [len(u) for u in Ua_tr]
    wa, ba, _ = m.fit_asym_mil_fp64(torch.cat(Ua_tr, 0), lens_tr, y_tr)
    s_aud_tr = [u @ wa + ba for u in Ua_tr]

    s_aud_te, aud_only_te = [], []
    with torch.no_grad():
        for x_np in aud_te_np:
            x = torch.from_numpy(x_np).to(DEVICE, dtype=torch.float64)
            z = ((x - mu_a) / sd_a).clamp(-10.0, 10.0)
            W = m.ms_bilateral_affinity(z, None, 2.0, 0.45, causal=False)
            u = F.normalize(W @ z, dim=-1, eps=1e-6) * math.sqrt(128.0)
            s = u @ wa + ba
            s_aud_te.append(s)
            aud_only_te.append(m.smooth_1d(s.sigmoid()).cpu().numpy())
    aud_tau = float(np.quantile(np.concatenate([m.smooth_1d(s.sigmoid()).cpu().numpy() for s, yv in zip(s_aud_tr, y_tr) if yv == 0]), 0.99))
    aud_m = m.eval_official_metrics(aud_only_te, xd_meta["masks"], xd_meta["spans"], tau99=aud_tau)
    print(f"\n=== BONUS XD-800 3-MODALITY EXTENSION (VGGish Audio Alone: AUC={aud_m['pooled_auc']:.2f}, AP={aud_m['pooled_ap']:.2f}) ===", flush=True)

    in_folds = m.build_inner_group_folds(rows_tr, n_splits=4)
    oof_aud = [None] * len(y_tr)
    for itr, iva in in_folds:
        yi, li = y_tr[itr], [lens_tr[i] for i in itr]
        wai, bai, _ = m.fit_asym_mil_fp64(torch.cat([Ua_tr[i] for i in itr], 0), li, yi, maxiter=500)
        for i in iva:
            oof_aud[i] = Ua_tr[i] @ wai + bai
    del Ua_tr, s_aud_tr

    out = {"audio_only": aud_m, "by_backbone": {}}
    for bb in ("qwen", "internvl3", "internvl25"):
        torch.cuda.empty_cache()
        layer = selected_layers[f"{bb}__xd"]
        tr_d = load_train_subset_layers(bb, "xd", [layer])
        fit = fit_single_layer_source(bb, "xd", layer, tr_d, banks_by_bb[bb])
        crg3_one, crg3_p = m.fit_oof_crg(fit["oof_m1"], fit["oof_mot"], y_tr, causal=False, oof_aud=oof_aud)
        p_3m_tr = [m.smooth_1d(crg3_one(s, mt, a).sigmoid()).cpu().numpy() for s, mt, a in zip(fit["oof_m1"], fit["oof_mot"], oof_aud)]
        tau3 = float(np.quantile(np.concatenate([p for p, yv in zip(p_3m_tr, y_tr) if yv == 0]), 0.99))
        del tr_d, p_3m_tr
        gc.collect()

        te_d = load_test_subset_layers(bb, "xd", [layer])
        D_sem = fit["D_sem"]
        mu_s, sd_s, mu_m, sd_m = fit["mu_s"], fit["sd_s"], fit["mu_m"], fit["sd_m"]
        bG, g_loc, W_g, gp_mu, gp_sd = fit["bG"], fit["g_loc"], fit["W_g"], fit["gp_mu"], fit["gp_sd"]
        p_3m_te = []
        with torch.no_grad():
            for idx_v, (xs_np, xm_np) in enumerate(zip(te_d["mllm"], te_d["vmae"])):
                xs = torch.from_numpy(xs_np[:, 0, :]).to(DEVICE, dtype=torch.float64)
                xm = torch.from_numpy(xm_np).to(DEVICE, dtype=torch.float64)
                u_ln = F.normalize(F.layer_norm(xs, (D_sem,), eps=1e-5), dim=-1, eps=1e-6)
                gp = torch.logsumexp(2.0 * ((u_ln @ bG.T - g_loc) @ W_g), dim=-1) / 2.0 - math.log(6.0) / 2.0
                zs, zm = ((xs - mu_s) / sd_s).clamp(-10.0, 10.0), ((xm - mu_m) / sd_m).clamp(-10.0, 10.0)
                wms = m.ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, False)
                wm = m.ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
                us = F.normalize(wms @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
                um = F.normalize(wm @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)
                s_m1 = m.apply_asym_gate_one(us @ fit["ws_ms"] + fit["bs_ms"], wms @ ((gp - gp_mu) / gp_sd), fit["q95_m1"])
                s_mot = um @ fit["wm"] + fit["bm"]
                p_3m_te.append(m.smooth_1d(crg3_one(s_m1, s_mot, s_aud_te[idx_v]).sigmoid()).cpu().numpy())

        m3 = m.eval_official_metrics(p_3m_te, te_d["masks"], te_d["spans"], tau99=tau3)
        p2_map = load_saved_preds(f"{bb}__xd")
        b_vs_2m = m.paired_group_bootstrap(p_3m_te, p2_map["M4_MS_AsymLASP_Full"], te_d["masks"], te_d["spans"], te_d["groups"], metric="ap")
        b_auc_vs_2m = m.paired_group_bootstrap(p_3m_te, p2_map["M4_MS_AsymLASP_Full"], te_d["masks"], te_d["spans"], te_d["groups"], metric="auc")
        out["by_backbone"][bb] = {"metrics": m3, "crg3_params": crg3_p, "boot_ap_vs_2mod": b_vs_2m, "boot_auc_vs_2mod": b_auc_vs_2m}
        print(
            f"  [{bb}] 3-Modality (MLLM+VMAE+Audio): AUC={m3['pooled_auc']:.2f} | AP={m3['pooled_ap']:.2f} | "
            f"Within={m3['video_within']:.2f} | vFAR99={m3['vFAR_99']:.2f} | "
            f"dAP vs 2-Mod={b_vs_2m['delta']:+.2f} [{b_vs_2m['ci95'][0]:+.2f},{b_vs_2m['ci95'][1]:+.2f}]",
            flush=True,
        )
        del te_d, fit, p2_map
        gc.collect()
        torch.cuda.empty_cache()
    return out
