"""Training, prediction and paired evaluation of the benchmark arms."""
import hashlib
import io
import math
import time
import os
import zipfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from mosem_vad import solvers, ms_asymlasp as ms
from mosem_vad.baselines import train_locked_layer_mlp
from mosem_vad.ms_asymlasp import (causal_denoise_1d as smooth_1d, ms_bilateral_affinity, rel_motion_surge)
import route_data as rd

ROOT, BASE, CACHE, TIP = rd.ROOT, rd.BASE, rd.CACHE, rd.TIP
BENCH = BASE / "rank2_paper_benchmark_20261119"
VMAE_ROOT = ROOT / "dual_stream/videomaev2_features"
VGGISH_ZIP = Path(os.environ.get("MS_ASYMLASP_AUDIO", ROOT / "vggish-features.zip"))
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(os.environ["MS_ASYMLASP_OUTPUT"])
CKPT_DIR, PRED_DIR = OUT_DIR / "checkpoints", OUT_DIR / "predictions"

def fit_asym_mil_fp64(x, lens, y, **kwargs):
    fit = ms.fit_asym_mil_fp64(x, lens, y, device=str(DEVICE), **kwargs)
    return torch.as_tensor(fit.w, device=DEVICE), float(fit.b), fit.grad_norm

def fit_oof_crg(sem, mot, labels, causal=False, oof_aud=None):
    fit = ms.OOFCRGFusion.fit(sem, mot, labels, causal=causal,
                              oof_aud=oof_aud, device=str(DEVICE))
    params = {attr: getattr(fit, attr) for attr in (
        "b", "mu_s", "sd_s", "q95_s", "mu_m", "sd_m", "q95_m", "mu_r", "sd_r",
        "tau99_oof", "converged",
    )}
    params["w"] = fit.w.tolist()
    if oof_aud is not None:
        params.update(mu_a=fit.mu_a, sd_a=fit.sd_a, q95_a=fit.q95_a)
    return fit.predict_logits, params



def xd_feat_name(vid):
    key = hashlib.sha1(vid.encode("utf-8")).hexdigest()[:12]
    cleaned = "".join(c if c.isalnum() or c in "._-" else "_" for c in vid)[:80]
    return f"{key}__{cleaned}.npy"








def build_inner_group_folds(train_rows, n_splits=4):
    groups = {}
    for i, r in enumerate(train_rows):
        g = r.get("scene", r["group"])
        groups.setdefault(g, []).append(i)
    g_items = sorted(
        groups.items(),
        key=lambda kv: (int(any(train_rows[i]["label"] == 1 for i in kv[1])), len(kv[1]), kv[0]),
        reverse=True,
    )
    k = min(n_splits, len(g_items))
    buckets = [[] for _ in range(k)]
    abn_c, tot_c = [0] * k, [0] * k
    for _, idxs in g_items:
        na = sum(int(train_rows[i]["label"] == 1) for i in idxs)
        tgt = min(range(k), key=lambda f: (abn_c[f], tot_c[f]) if na > 0 else (tot_c[f], abn_c[f]))
        buckets[tgt].extend(idxs)
        abn_c[tgt] += na
        tot_c[tgt] += len(idxs)
    all_set = set(range(len(train_rows)))
    folds = []
    for f in range(k):
        va = sorted(buckets[f])
        tr = sorted(all_set - set(va))
        if va and tr and len({train_rows[i]["label"] for i in tr}) == 2:
            folds.append((tr, va))
    return folds






def load_banks(bb):
    priors = torch.load(ROOT / "results" / f"generic_priors_{bb}.pt", map_location="cpu", weights_only=True)
    return {key: priors[key].to(DEVICE, dtype=torch.float64) for key in ("D", "G")}


def load_official_test_dataset(bb, ds, reenc=False):
    layers = rd.COMMON[bb]
    if ds == "ucf":
        rows = rd.read_json(BENCH / "ucf_test_axis.json")["rows"]
        llock = rd.read_json(BENCH / "ucf_label_lock.json")
        if bb == "qwen":
            fdir, prefix, stored = BASE / "rank2_endpoint_coverage_20261120/official/features", "", rd.COMMON["qwen"]
        elif bb == "internvl3":
            fdir, prefix, stored = TIP / "internvl_ucf/features", "test_", rd.SIX
        else:
            fdir, prefix, stored = TIP / "internvl25/ucf/features", "test_", rd.COMMON["internvl25"]
        vmae_dir = VMAE_ROOT / "ucf_test"
    elif ds == "xd":
        rows = rd.read_json(BENCH / "xd_test_axis.json")["rows"]
        llock = rd.read_json(BENCH / "xd_label_lock.json")
        if bb == "qwen":
            fdir, prefix, stored = CACHE / "sci_q1_xd_violence/features_test", "", rd.COMMON["qwen"]
        elif bb == "internvl3":
            fdir, prefix, stored = TIP / "internvl_xd/features_test", "", rd.COMMON["internvl3"]
        else:
            fdir, prefix, stored = TIP / "internvl25/xd/features_test", "", rd.COMMON["internvl25"]
        vmae_dir = VMAE_ROOT / "xd_test"
    elif ds == "sh":
        rows = rd.read_json(CACHE / "sci_q1_shanghaitech/sh_manifest.json")["test"]
        llock = None
        if reenc:
            fdir = ROOT / "reencoded_sh" / f"features_{bb}" / "blind_cache"
            prefix = ""
            stored = rd.SIX if bb in ("qwen", "internvl3") else rd.COMMON["internvl25"]
            vmae_dir = VMAE_ROOT / "sh_test_reencoded"
        else:
            if bb == "qwen":
                fdir, prefix, stored = CACHE / "sci_q1_shanghaitech/features", "test_", rd.SIX
            elif bb == "internvl3":
                fdir, prefix, stored = CACHE / "sci_q1_internvl_sh/features", "test_", rd.SIX
            else:
                fdir, prefix, stored = TIP / "internvl25/sh/features", "test_", rd.COMMON["internvl25"]
            vmae_dir = VMAE_ROOT / "sh_test_orig"
    else:
        raise ValueError(ds)

    sel = [stored.index(l) for l in layers]
    mllm_l, vmae_l, masks_l, spans_l, groups_l, ids_l = [], [], [], [], [], []
    for r in rows:
        vid = r["id"]
        ids_l.append(vid)
        fn = xd_feat_name(vid) if ds == "xd" else f"{prefix}{vid}.npy"
        arr = np.load(fdir / fn, allow_pickle=False)
        if ds == "ucf" and bb == "qwen":
            side = (fdir / fn).with_suffix(".json")
            if side.exists():
                sl = rd.read_json(side)["identity"]["layers"]
                sel_i = [sl.index(l) for l in layers]
            else:
                sel_i = sel
        else:
            sel_i = sel
        xm = np.ascontiguousarray(arr[:, sel_i, :], dtype=np.float32)
        vf = vmae_dir / (xd_feat_name(vid) if ds == "xd" else f"{vid}.npy")
        xv = np.ascontiguousarray(np.load(vf, allow_pickle=False), dtype=np.float32)
        assert len(xm) == len(xv), f"Clip mismatch {bb}/{ds}/{vid}: {len(xm)} vs {len(xv)}"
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
                assert len(y) == n_frames
            else:
                y = np.zeros(n_frames, dtype=np.uint8)
            grp = vid
        masks_l.append(y)
        groups_l.append(grp)
    return {
        "rows": rows, "ids": ids_l, "groups": groups_l,
        "mllm": mllm_l, "vmae": vmae_l, "masks": masks_l, "spans": spans_l,
    }


def load_train_dataset(bb, ds, reenc=False):
    layers = rd.COMMON[bb]
    rows = rd.load_training_rows(ds)
    stored = rd.SIX if (reenc and bb in ("qwen", "internvl3")) else rd.DIRS[(bb, ds)][2]
    sel = [stored.index(l) for l in layers]
    vmae_sp = {"ucf": "ucf_train", "xd": "xd_train", "sh": "sh_train_reencoded" if reenc else "sh_train_orig"}[ds]
    mllm_l, vmae_l, y_l = [], [], []
    for r in rows:
        p = rd.feature_path(bb, ds, r, reencoded=reenc)
        xm = np.ascontiguousarray(np.load(p, allow_pickle=False)[:, sel, :], dtype=np.float32)
        vf = VMAE_ROOT / vmae_sp / (xd_feat_name(r["id"]) if ds == "xd" else f"{r['id']}.npy")
        xv = np.ascontiguousarray(np.load(vf, allow_pickle=False), dtype=np.float32)
        assert len(xm) == len(xv), f"Train clip mismatch {bb}/{ds}/{r['id']}: {len(xm)} vs {len(xv)}"
        mllm_l.append(xm)
        vmae_l.append(xv)
        y_l.append(int(r["label"]))
    return {"rows": rows, "mllm": mllm_l, "vmae": vmae_l, "y": np.asarray(y_l, dtype=np.int64)}


def expand_clip_scores(clip_scores_list, spans_list):
    return [np.repeat(np.asarray(cs, dtype=np.float64), sp) for cs, sp in zip(clip_scores_list, spans_list)]


def eval_official_metrics(clip_scores_list, masks_list, spans_list, tau99=None):
    exp_list = expand_clip_scores(clip_scores_list, spans_list)
    y_all = np.concatenate(masks_list)
    s_all = np.concatenate(exp_list)
    assert np.isfinite(s_all).all()
    pooled_auc = float(roc_auc_score(y_all, s_all) * 100.0)
    pooled_ap = float(average_precision_score(y_all, s_all) * 100.0)

    within_list = []
    norm_f, abn_pos, abn_neg = [], [], []
    norm_v_fire, abn_v_fire = [], []
    for y, s in zip(masks_list, exp_list):
        if y.sum() == 0:
            norm_f.append(s)
            if tau99 is not None:
                norm_v_fire.append(float((s >= tau99).any()))
        else:
            abn_pos.append(s[y == 1])
            abn_neg.append(s[y == 0])
            if (y == 0).any() and (y == 1).any():
                within_list.append(float(roc_auc_score(y, s) * 100.0))
            if tau99 is not None:
                abn_v_fire.append(float((s >= tau99).any()))

    y_nb = np.concatenate([np.ones(sum(len(a) for a in abn_pos)), np.zeros(sum(len(a) for a in norm_f))])
    s_nb = np.concatenate(abn_pos + norm_f)
    norm_bg = float(roc_auc_score(y_nb, s_nb) * 100.0)

    y_ao = np.concatenate([np.ones(sum(len(a) for a in abn_pos)), np.zeros(sum(len(a) for a in abn_neg))])
    s_ao = np.concatenate(abn_pos + abn_neg)
    abn_only = float(roc_auc_score(y_ao, s_ao) * 100.0)

    out = {
        "pooled_auc": pooled_auc, "pooled_ap": pooled_ap,
        "video_within": float(np.mean(within_list)), "n_mixed": len(within_list),
        "norm_bg": norm_bg, "abn_only": abn_only,
    }
    if tau99 is not None:
        nf_all = np.concatenate(norm_f)
        ap_all = np.concatenate(abn_pos)
        out.update({
            "tau99": float(tau99),
            "vFAR_99": float(np.mean(norm_v_fire) * 100.0),
            "vRec_99": float(np.mean(abn_v_fire) * 100.0),
            "fFPR_99": float(np.mean(nf_all >= tau99) * 100.0),
            "fRec_99": float(np.mean(ap_all >= tau99) * 100.0),
        })
    return out


def paired_group_bootstrap(scores_a, scores_b, masks_list, spans_list, groups_list, metric="auc", n_boot=1000, seed=20261201):
    gmap = {}
    for i, g in enumerate(groups_list):
        gmap.setdefault(g, []).append(i)
    gkeys = sorted(gmap.keys())
    g_pos = [np.concatenate([np.add.reduceat(masks_list[i], np.r_[0, np.cumsum(spans_list[i])[:-1]]) for i in gmap[g]]).astype(np.int64) for g in gkeys]
    g_tot = [np.concatenate([spans_list[i] for i in gmap[g]]).astype(np.int64) for g in gkeys]
    g_neg = [t - p for t, p in zip(g_tot, g_pos)]
    g_ca = [np.concatenate([np.asarray(scores_a[i], dtype=np.float64) for i in gmap[g]]) for g in gkeys]
    g_cb = [np.concatenate([np.asarray(scores_b[i], dtype=np.float64) for i in gmap[g]]) for g in gkeys]

    def fast_weighted_metric(s_arr, p_arr, n_arr, kind):
        order = np.argsort(-s_arr, kind="stable")
        so, po, no = s_arr[order], p_arr[order], n_arr[order]
        starts = np.r_[0, np.flatnonzero(so[1:] != so[:-1]) + 1]
        tp_b = np.add.reduceat(po, starts).astype(np.float64)
        fp_b = np.add.reduceat(no, starts).astype(np.float64)
        P, N = tp_b.sum(), fp_b.sum()
        if P == 0 or N == 0:
            return np.nan
        if kind == "ap":
            cp = np.cumsum(tp_b)
            ct = np.cumsum(tp_b + fp_b)
            return float(np.sum(tp_b * (cp / np.maximum(ct, 1.0))) / P) * 100.0
        cp_prev = np.r_[0.0, np.cumsum(tp_b)[:-1]]
        return float(np.sum(fp_b * (cp_prev + 0.5 * tp_b)) / (P * N)) * 100.0

    full_a_fast = fast_weighted_metric(np.concatenate(g_ca), np.concatenate(g_pos), np.concatenate(g_neg), metric)
    y_full = np.concatenate(masks_list)
    ea_full = np.concatenate(expand_clip_scores(scores_a, spans_list))
    full_a_sk = float((average_precision_score(y_full, ea_full) if metric == "ap" else roc_auc_score(y_full, ea_full)) * 100.0)
    assert abs(full_a_fast - full_a_sk) < 1e-6, f"Parity mismatch {metric}: {full_a_fast} vs {full_a_sk}"

    full_b_fast = fast_weighted_metric(np.concatenate(g_cb), np.concatenate(g_pos), np.concatenate(g_neg), metric)
    point = full_a_fast - full_b_fast

    rng = np.random.default_rng(seed)
    G = len(gkeys)
    all_ca = np.concatenate(g_ca)
    all_cb = np.concatenate(g_cb)
    all_pos = np.concatenate(g_pos)
    all_neg = np.concatenate(g_neg)
    g_ids = np.concatenate([np.full(len(g_ca[i]), i, dtype=np.int32) for i in range(G)])

    ord_a = np.argsort(-all_ca, kind="stable")
    st_a = np.r_[0, np.flatnonzero(all_ca[ord_a][1:] != all_ca[ord_a][:-1]) + 1]
    pa_o, na_o, ga_o = all_pos[ord_a], all_neg[ord_a], g_ids[ord_a]

    ord_b = np.argsort(-all_cb, kind="stable")
    st_b = np.r_[0, np.flatnonzero(all_cb[ord_b][1:] != all_cb[ord_b][:-1]) + 1]
    pb_o, nb_o, gb_o = all_pos[ord_b], all_neg[ord_b], g_ids[ord_b]

    def eval_mult(mult, po, no, go, st):
        w = mult[go]
        tp = np.add.reduceat(po * w, st).astype(np.float64)
        fp = np.add.reduceat(no * w, st).astype(np.float64)
        P, N = tp.sum(), fp.sum()
        if P == 0 or N == 0:
            return np.nan
        if metric == "ap":
            cp = np.cumsum(tp)
            ct = np.cumsum(tp + fp)
            return float(np.sum(tp * (cp / np.maximum(ct, 1.0))) / P) * 100.0
        cp_prev = np.r_[0.0, np.cumsum(tp)[:-1]]
        return float(np.sum(fp * (cp_prev + 0.5 * tp)) / (P * N)) * 100.0

    deltas = []
    for _ in range(n_boot):
        draw = rng.integers(0, G, size=G)
        mult = np.bincount(draw, minlength=G).astype(np.int64)
        va = eval_mult(mult, pa_o, na_o, ga_o, st_a)
        vb = eval_mult(mult, pb_o, nb_o, gb_o, st_b)
        if np.isfinite(va) and np.isfinite(vb):
            deltas.append(va - vb)
    deltas = np.asarray(deltas)
    return {
        "delta": float(point),
        "ci95": np.quantile(deltas, [0.025, 0.975]).tolist(),
        "valid_draws": int(len(deltas)),
        "parity_err_pp": float(abs(full_a_fast - full_a_sk)),
    }


def apply_asym_gate_one(s, tg, q95):
    p = s.sigmoid()
    up = ((p - q95) / max(1e-6, 1.0 - q95)).clamp_min(0.0)
    return s + 1.5 * (up * tg.clamp_min(0.0) + p * (1.0 - p) * tg.clamp_max(0.0))


def fit_and_predict_cell(bb, ds, reenc, layer, tr_data, te_data, banks, save_tag=None):
    """Memory-bounded fitting + 1-video-at-a-time official test evaluation."""
    t0 = time.time()
    torch.cuda.empty_cache()
    layers = rd.COMMON[bb]
    l_idx = layers.index(layer)
    D_sem = tr_data["mllm"][0].shape[-1]
    bG = F.normalize(banks["G"][l_idx], dim=-1)
    y_tr = tr_data["y"]
    lens_tr = [len(x) for x in tr_data["mllm"]]
    y_flat = torch.as_tensor(np.repeat(y_tr, lens_tr), device=DEVICE, dtype=torch.float64)
    buckets = solvers.build_bag_buckets(lens_tr, y_tr, device=str(DEVICE))
    max_gn = 0.0

    # --- STEP 1: Canon4_AllLayers (4 canonical layers incl. shallow L3; stream test & free VRAM immediately!) ---
    c4_layers = (3, 11, 20, 28) if bb == "internvl25" else rd.COMMON[bb]
    c4_idx = [layers.index(l) for l in c4_layers]
    # Compute mean/std on CPU float64 in streaming pass (zero GPU spike!)
    n_tot_tr = sum(lens_tr)
    sum_c4 = np.zeros((4, D_sem), dtype=np.float64)
    sq_c4 = np.zeros((4, D_sem), dtype=np.float64)
    for x in tr_data["mllm"]:
        sub = x[:, c4_idx, :].astype(np.float64)
        sum_c4 += sub.sum(axis=0)
        sq_c4 += np.square(sub).sum(axis=0)
    mu_aL = torch.from_numpy(sum_c4 / n_tot_tr).to(DEVICE)
    sd_aL = torch.from_numpy(np.sqrt(np.maximum(sq_c4 / n_tot_tr - (sum_c4 / n_tot_tr) ** 2, 1e-8))).to(DEVICE)

    def prop_c4_one(x_np, mu_aL=mu_aL, sd_aL=sd_aL):
        x = torch.from_numpy(x_np[:, c4_idx, :]).to(DEVICE, dtype=torch.float64)
        z = ((x - mu_aL) / sd_aL).clamp(-10.0, 10.0)
        zf = z.reshape(len(x), -1)
        W = ms_bilateral_affinity(zf, None, 3.0, 0.45, causal=False)
        p = (W @ zf).reshape_as(z)
        return (F.normalize(p, dim=-1, eps=1e-6) * math.sqrt(D_sem)).reshape(len(x), -1)

    Uall_tr = [prop_c4_one(x) for x in tr_data["mllm"]]
    Xall_tr = torch.cat(Uall_tr, 0)
    c4_fit = solvers.fit_hybrid_mil_fp64(Xall_tr, y_flat, buckets, eta=0.25, tau=2.0, lam=0.05, tol=1e-5)
    wc4, bc4 = torch.from_numpy(c4_fit.w).to(DEVICE), float(c4_fit.b)
    max_gn = max(max_gn, float(c4_fit.grad_norm))
    c4_tr_probs = [smooth_1d((u @ wc4 + bc4).sigmoid()).cpu().numpy() for u in Uall_tr]
    del Uall_tr, Xall_tr
    torch.cuda.empty_cache()

    c4_te_probs = []
    with torch.no_grad():
        for x_np in te_data["mllm"]:
            u = prop_c4_one(x_np)
            c4_te_probs.append(smooth_1d((u @ wc4 + bc4).sigmoid()).cpu().numpy())
    del wc4, mu_aL, sd_aL
    torch.cuda.empty_cache()

    # --- STEP 2: Single-layer S_simple + Motion Train Prep (ONLY train tensors on GPU!) ---
    tr_sem_raw = [torch.from_numpy(x[:, l_idx, :]).to(DEVICE, dtype=torch.float64) for x in tr_data["mllm"]]
    tr_mot_raw = [torch.from_numpy(x).to(DEVICE, dtype=torch.float64) for x in tr_data["vmae"]]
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
    torch.cuda.empty_cache()

    # Normal-whitened Bank G statistics (train only)
    norm_g = torch.cat([g for g, yv in zip(rG_tr, y_tr) if yv == 0], dim=0)
    g_loc = norm_g.mean(0); g_c = norm_g - g_loc
    cov = g_c.T @ g_c / max(1, len(norm_g) - 1)
    cov = 0.80 * cov + (0.20 * cov.diagonal().mean().clamp_min(1e-8) + 1e-8) * torch.eye(6, device=DEVICE, dtype=torch.float64)
    eig, vecs = torch.linalg.eigh(cov)
    W_g = (vecs * eig.rsqrt()) @ vecs.T
    gp_tr = [torch.logsumexp(2.0 * ((g - g_loc) @ W_g), dim=-1) / 2.0 - math.log(6.0) / 2.0 for g in rG_tr]
    gp_sd, gp_mu = torch.std_mean(torch.cat(gp_tr), correction=0)
    gp_sd = gp_sd.clamp_min(1e-6)

    # Propagate train videos (train bags are short <=16 clips so W is tiny!)
    Ws_tr, Uraw_tr, Us_tr, Us_ms_tr, Um_tr, Um_ms_tr, Us_msc_tr, Umc_tr = [], [], [], [], [], [], [], []
    tg_s_tr, tg_ms_tr, tg_msc_tr = [], [], []
    for zs, zm, gp in zip(Zs_tr, Zm_tr, gp_tr):
        ws = ms_bilateral_affinity(zs, None, 3.0, 0.45, causal=False)
        wms = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
        wm = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
        wmsc = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=True)
        wmc = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=True)
        Ws_tr.append(ws)
        Uraw_tr.append(F.normalize(zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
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
    torch.cuda.empty_cache()

    # Fit visual and B4 MLP controls
    Xraw_tr = torch.cat(Uraw_tr, 0)
    b0_fit = solvers.fit_convex_ridge_newton_fp64(Xraw_tr, y_flat, lam=1.0 / len(Xraw_tr), tol=1e-5)
    w0, b0_0 = torch.from_numpy(b0_fit.w).to(DEVICE), float(b0_fit.b)
    b1_fit = solvers.fit_convex_ridge_newton_fp64(Xraw_tr, y_flat, lam=0.05, tol=1e-5)
    w1, b1_0 = torch.from_numpy(b1_fit.w).to(DEVICE), float(b1_fit.b)
    del Xraw_tr

    Xs_tr = torch.cat(Us_tr, 0)
    b2_fit = solvers.fit_convex_ridge_newton_fp64(Xs_tr, y_flat, lam=0.05, tol=1e-5)
    w2, b2_0 = torch.from_numpy(b2_fit.w).to(DEVICE), float(b2_fit.b)

    mlp_nets = [train_locked_layer_mlp(Xs_tr, y_flat, seed=s, epochs=18) for s in (42, 234, 2026)]
    with torch.no_grad():
        b4_tr_probs = [
            np.mean([smooth_1d(net(u.float()).squeeze(-1).sigmoid()).cpu().numpy() for net in mlp_nets], axis=0)
            for u in Us_tr
        ]

    # Single_MLLM_AsymLASP, Single_Motion_AsymMIL, M1, M2, Causal M1/Motion
    ws, bs, gns = fit_asym_mil_fp64(Xs_tr, lens_tr, y_tr)
    max_gn = max(max_gn, gns)
    s_sem_tr_raw = [u @ ws + bs for u in Us_tr]
    q95_sem = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_sem_tr_raw, y_tr) if yv == 0]), 0.95).item())
    s_sem_tr = [apply_asym_gate_one(s, tg, q95_sem) for s, tg in zip(s_sem_tr_raw, tg_s_tr)]
    del Xs_tr

    wm, bm, gnm = fit_asym_mil_fp64(torch.cat(Um_tr, 0), lens_tr, y_tr)
    max_gn = max(max_gn, gnm)
    s_mot_tr = [u @ wm + bm for u in Um_tr]

    ws_ms, bs_ms, gnms = fit_asym_mil_fp64(torch.cat(Us_ms_tr, 0), lens_tr, y_tr)
    max_gn = max(max_gn, gnms)
    s_m1_tr_raw = [u @ ws_ms + bs_ms for u in Us_ms_tr]
    q95_m1 = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_m1_tr_raw, y_tr) if yv == 0]), 0.95).item())
    s_m1_tr = [apply_asym_gate_one(s, tg, q95_m1) for s, tg in zip(s_m1_tr_raw, tg_ms_tr)]

    sc_s, sc_m = math.sqrt(0.70), math.sqrt(0.30 * D_sem / 768.0)
    Uj_tr = [torch.cat([sc_s * us, sc_m * um], dim=-1) for us, um in zip(Us_ms_tr, Um_ms_tr)]
    wj, bj, gnj = fit_asym_mil_fp64(torch.cat(Uj_tr, 0), lens_tr, y_tr)
    max_gn = max(max_gn, gnj)
    s_m2_tr_raw = [u @ wj + bj for u in Uj_tr]
    q95_m2 = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_m2_tr_raw, y_tr) if yv == 0]), 0.95).item())
    s_m2_tr = [apply_asym_gate_one(s, tg, q95_m2) for s, tg in zip(s_m2_tr_raw, tg_ms_tr)]
    del Uj_tr, Um_ms_tr

    wsc, bsc, gnsc = fit_asym_mil_fp64(torch.cat(Us_msc_tr, 0), lens_tr, y_tr)
    max_gn = max(max_gn, gnsc)
    s_m1c_tr_raw = [u @ wsc + bsc for u in Us_msc_tr]
    q95_m1c = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_m1c_tr_raw, y_tr) if yv == 0]), 0.95).item())
    wmc, bmc, gnmc = fit_asym_mil_fp64(torch.cat(Umc_tr, 0), lens_tr, y_tr)
    max_gn = max(max_gn, gnmc)

    # Inner 4-Fold OOF-CRG Calibration (100% train-only!)
    in_folds = build_inner_group_folds(tr_data["rows"], n_splits=4)
    N_tr = len(y_tr)
    oof_m1, oof_mot = [None] * N_tr, [None] * N_tr
    oof_m1c, oof_motc = [None] * N_tr, [None] * N_tr
    for itr, iva in in_folds:
        yi, li = y_tr[itr], [lens_tr[i] for i in itr]
        w_si, b_si, _ = fit_asym_mil_fp64(torch.cat([Us_ms_tr[i] for i in itr], 0), li, yi, maxiter=500)
        q_si = float(torch.quantile(torch.cat([(Us_ms_tr[i] @ w_si + b_si).sigmoid() for i in itr if y_tr[i] == 0]), 0.95).item())
        w_mi, b_mi, _ = fit_asym_mil_fp64(torch.cat([Um_tr[i] for i in itr], 0), li, yi, maxiter=500)
        w_sci, b_sci, _ = fit_asym_mil_fp64(torch.cat([Us_msc_tr[i] for i in itr], 0), li, yi, maxiter=500)
        q_sci = float(torch.quantile(torch.cat([(Us_msc_tr[i] @ w_sci + b_sci).sigmoid() for i in itr if y_tr[i] == 0]), 0.95).item())
        w_mci, b_mci, _ = fit_asym_mil_fp64(torch.cat([Umc_tr[i] for i in itr], 0), li, yi, maxiter=500)
        for i in iva:
            oof_m1[i] = apply_asym_gate_one(Us_ms_tr[i] @ w_si + b_si, tg_ms_tr[i], q_si)
            oof_mot[i] = Um_tr[i] @ w_mi + b_mi
            oof_m1c[i] = apply_asym_gate_one(Us_msc_tr[i] @ w_sci + b_sci, tg_msc_tr[i], q_sci)
            oof_motc[i] = Umc_tr[i] @ w_mci + b_mci

    crg_off_one, crg_off_params = fit_oof_crg(oof_m1, oof_mot, y_tr, causal=False)
    crg_cau_one, crg_cau_params = fit_oof_crg(oof_m1c, oof_motc, y_tr, causal=True)
    s_m4_tr = [crg_off_one(s, m) for s, m in zip(oof_m1, oof_mot)]
    s_m5_tr = [crg_cau_one(s, m) for s, m in zip(oof_m1c, oof_motc)]

    def sm_list(logit_l, causal=False):
        return [smooth_1d(s.sigmoid(), causal=causal).cpu().numpy() for s in logit_l]

    def get_tau99(tr_probs_l):
        return float(np.quantile(np.concatenate([p for p, yv in zip(tr_probs_l, y_tr) if yv == 0]), 0.99))

    taus = {
        "Canon4_AllLayers": get_tau99(c4_tr_probs),
        "B0_LR": get_tau99(sm_list([u @ w0 + b0_0 for u in Uraw_tr])),
        "B1_S1": get_tau99(sm_list([W @ (u @ w1 + b1_0) for W, u in zip(Ws_tr, Uraw_tr)])),
        "B2_S2": get_tau99(sm_list([u @ w2 + b2_0 for u in Us_tr])),
        "B4_MLP_4M": get_tau99(b4_tr_probs),
        "Single_MLLM_AsymLASP": get_tau99(sm_list(s_sem_tr)),
        "Single_Motion_AsymMIL": get_tau99(sm_list(s_mot_tr)),
        "M1_MSFTAP_MLLM": get_tau99(sm_list(s_m1_tr)),
        "M2_Joint_MSFTAP_FP64": get_tau99(sm_list(s_m2_tr)),
        "M4_MS_AsymLASP_Full": get_tau99(sm_list(s_m4_tr)),
        "M5_MS_AsymLASP_Causal": get_tau99(sm_list(s_m5_tr, causal=True)),
    }

    # Free ALL large train tensors before streaming test inference!
    del Uraw_tr, Us_tr, Us_ms_tr, Um_tr, Us_msc_tr, Umc_tr, Ws_tr, tg_s_tr, tg_ms_tr, tg_msc_tr
    del s_sem_tr_raw, s_sem_tr, s_mot_tr, s_m1_tr_raw, s_m1_tr, s_m2_tr_raw, s_m2_tr, s_m1c_tr_raw, s_m4_tr, s_m5_tr
    del oof_m1, oof_mot, oof_m1c, oof_motc
    torch.cuda.empty_cache()

    # --- STEP 3: 1-Video-At-A-Time Streaming Official Test Inference (<200 MB VRAM!) ---
    te_probs = {k: [] for k in taus}
    te_probs["Canon4_AllLayers"] = c4_te_probs
    with torch.no_grad():
        for xs_np, xm_np in zip(te_data["mllm"], te_data["vmae"]):
            xs = torch.from_numpy(xs_np[:, l_idx, :]).to(DEVICE, dtype=torch.float64)
            xm = torch.from_numpy(xm_np).to(DEVICE, dtype=torch.float64)
            u_ln = F.normalize(F.layer_norm(xs, (D_sem,), eps=1e-5), dim=-1, eps=1e-6)
            g_raw = u_ln @ bG.T
            gp = torch.logsumexp(2.0 * ((g_raw - g_loc) @ W_g), dim=-1) / 2.0 - math.log(6.0) / 2.0
            g_z = (gp - gp_mu) / gp_sd

            zs = ((xs - mu_s) / sd_s).clamp(-10.0, 10.0)
            zm = ((xm - mu_m) / sd_m).clamp(-10.0, 10.0)
            ws_v = ms_bilateral_affinity(zs, None, 3.0, 0.45, causal=False)
            wms_v = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
            wm_v = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
            wmsc_v = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=True)
            wmc_v = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=True)

            u_raw = F.normalize(zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
            u_s = F.normalize(ws_v @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
            u_s_ms = F.normalize(wms_v @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
            u_m = F.normalize(wm_v @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)
            u_m_ms = F.normalize(wms_v @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)
            u_s_msc = F.normalize(wmsc_v @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
            u_mc = F.normalize(wmc_v @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)
            u_j = torch.cat([sc_s * u_s_ms, sc_m * u_m_ms], dim=-1)

            tg_s = ws_v @ g_z
            tg_ms = wms_v @ g_z
            tg_msc = wmsc_v @ g_z

            s_sem_v = apply_asym_gate_one(u_s @ ws + bs, tg_s, q95_sem)
            s_mot_v = u_m @ wm + bm
            s_m1_v = apply_asym_gate_one(u_s_ms @ ws_ms + bs_ms, tg_ms, q95_m1)
            s_m2_v = apply_asym_gate_one(u_j @ wj + bj, tg_ms, q95_m2)
            s_m4_v = crg_off_one(s_m1_v, s_mot_v)
            s_m1c_v = apply_asym_gate_one(u_s_msc @ wsc + bsc, tg_msc, q95_m1c)
            s_motc_v = u_mc @ wmc + bmc
            s_m5_v = crg_cau_one(s_m1c_v, s_motc_v)

            te_probs["B0_LR"].append(smooth_1d((u_raw @ w0 + b0_0).sigmoid()).cpu().numpy())
            te_probs["B1_S1"].append(smooth_1d((ws_v @ (u_raw @ w1 + b1_0)).sigmoid()).cpu().numpy())
            te_probs["B2_S2"].append(smooth_1d((u_s @ w2 + b2_0).sigmoid()).cpu().numpy())
            te_probs["B4_MLP_4M"].append(np.mean([smooth_1d(net(u_s.float()).squeeze(-1).sigmoid()).cpu().numpy() for net in mlp_nets], axis=0))
            te_probs["Single_MLLM_AsymLASP"].append(smooth_1d(s_sem_v.sigmoid()).cpu().numpy())
            te_probs["Single_Motion_AsymMIL"].append(smooth_1d(s_mot_v.sigmoid()).cpu().numpy())
            te_probs["M1_MSFTAP_MLLM"].append(smooth_1d(s_m1_v.sigmoid()).cpu().numpy())
            te_probs["M2_Joint_MSFTAP_FP64"].append(smooth_1d(s_m2_v.sigmoid()).cpu().numpy())
            te_probs["M4_MS_AsymLASP_Full"].append(smooth_1d(s_m4_v.sigmoid()).cpu().numpy())
            te_probs["M5_MS_AsymLASP_Causal"].append(smooth_1d(s_m5_v.sigmoid(), causal=True).cpu().numpy())

    del mlp_nets
    torch.cuda.empty_cache()

    metrics = {k: eval_official_metrics(v, te_data["masks"], te_data["spans"], tau99=taus[k]) for k, v in te_probs.items()}
    pm = "ap" if ds == "xd" else "auc"
    pairs = [
        ("M4_vs_Single_MLLM", "M4_MS_AsymLASP_Full", "Single_MLLM_AsymLASP"),
        ("M4_vs_Single_Motion", "M4_MS_AsymLASP_Full", "Single_Motion_AsymMIL"),
        ("M4_vs_B4_MLP4M", "M4_MS_AsymLASP_Full", "B4_MLP_4M"),
        ("M4_vs_B2_S2", "M4_MS_AsymLASP_Full", "B2_S2"),
        ("M4_vs_Canon4", "M4_MS_AsymLASP_Full", "Canon4_AllLayers"),
        ("M1_MSFTAP_vs_Single_MLLM", "M1_MSFTAP_MLLM", "Single_MLLM_AsymLASP"),
    ]
    boot = {}
    for pname, ka, kb in pairs:
        boot[pname] = {
            pm: paired_group_bootstrap(te_probs[ka], te_probs[kb], te_data["masks"], te_data["spans"], te_data["groups"], metric=pm),
            ("auc" if pm == "ap" else "ap"): paired_group_bootstrap(
                te_probs[ka], te_probs[kb], te_data["masks"], te_data["spans"], te_data["groups"],
                metric=("auc" if pm == "ap" else "ap"),
            ),
        }

    if save_tag:
        np.savez_compressed(
            CKPT_DIR / f"{save_tag}_ms_asymlasp.npz",
            layer=np.int64(layer),
            mu_s=mu_s.cpu().numpy(), sd_s=sd_s.cpu().numpy(),
            mu_m=mu_m.cpu().numpy(), sd_m=sd_m.cpu().numpy(),
            g_loc=g_loc.cpu().numpy(), W_g=W_g.cpu().numpy(),
            gp_mu=np.float64(gp_mu.item()), gp_sd=np.float64(gp_sd.item()),
            ws_ms=ws_ms.cpu().numpy(), bs_ms=np.float64(bs_ms), q95_m1=np.float64(q95_m1),
            wm=wm.cpu().numpy(), bm=np.float64(bm),
            wsc=wsc.cpu().numpy(), bsc=np.float64(bsc), q95_m1c=np.float64(q95_m1c),
            wmc=wmc.cpu().numpy(), bmc=np.float64(bmc),
            wj=wj.cpu().numpy(), bj=np.float64(bj), q95_m2=np.float64(q95_m2),
            crg_off_w=np.asarray(crg_off_params["w"], dtype=np.float64), crg_off_b=np.float64(crg_off_params["b"]),
            crg_cau_w=np.asarray(crg_cau_params["w"], dtype=np.float64), crg_cau_b=np.float64(crg_cau_params["b"]),
        )
        np.savez_compressed(
            PRED_DIR / f"{save_tag}_preds.npz",
            ids=np.asarray(te_data["ids"]),
            **{k: np.concatenate(v).astype(np.float32) for k, v in te_probs.items()},
            clip_counts=np.asarray([len(x) for x in te_data["mllm"]], dtype=np.int32),
        )

    dt = time.time() - t0
    print(f"\n=== BENCHMARK: {bb}/{ds}{'_R' if reenc else ''} (L{layer}) max_gn={max_gn:.2e} [{dt:.1f}s] ===", flush=True)
    for k, m in metrics.items():
        print(
            f"  {k:24s} | AUC={m['pooled_auc']:6.2f} | AP={m['pooled_ap']:6.2f} | "
            f"Within={m['video_within']:6.2f} | NormBG={m['norm_bg']:6.2f} | AbnOnly={m['abn_only']:6.2f} | "
            f"vFAR99={m['vFAR_99']:5.2f} | fRec99={m['fRec_99']:5.2f}",
            flush=True,
        )

    fitted = {
        "layer": layer, "l_idx": l_idx, "D_sem": D_sem,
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
    }
    return {
        "layer": layer, "max_grad_norm": max_gn, "seconds": dt,
        "crg_off": crg_off_params, "crg_cau": crg_cau_params,
        "metrics": metrics, "bootstrap": boot,
    }, te_probs, fitted


def eval_cross_transfer(bb, src_ds, tgt_ds, fitted, tgt_data):
    """Streaming 1-video-at-a-time zero-target-label transfer."""
    l_idx, D_sem = fitted["l_idx"], fitted["D_sem"]
    mu_s, sd_s, mu_m, sd_m = fitted["mu_s"], fitted["sd_s"], fitted["mu_m"], fitted["sd_m"]
    bG = fitted["bG"]
    g_loc, W_g, gp_mu, gp_sd = fitted["g_loc"], fitted["W_g"], fitted["gp_mu"], fitted["gp_sd"]
    sc_s, sc_m = math.sqrt(0.70), math.sqrt(0.30 * D_sem / 768.0)

    probs = {k: [] for k in (
        "B2_S2", "Single_MLLM_AsymLASP", "Single_Motion_AsymMIL",
        "M2_Joint_MSFTAP_FP64", "M4_MS_AsymLASP_Full", "M5_MS_AsymLASP_Causal",
    )}
    with torch.no_grad():
        for xs_np, xm_np in zip(tgt_data["mllm"], tgt_data["vmae"]):
            xs = torch.from_numpy(xs_np[:, l_idx, :]).to(DEVICE, dtype=torch.float64)
            xm = torch.from_numpy(xm_np).to(DEVICE, dtype=torch.float64)
            u_ln = F.normalize(F.layer_norm(xs, (D_sem,), eps=1e-5), dim=-1, eps=1e-6)
            gp = torch.logsumexp(2.0 * ((u_ln @ bG.T - g_loc) @ W_g), dim=-1) / 2.0 - math.log(6.0) / 2.0
            g_z = (gp - gp_mu) / gp_sd
            zs = ((xs - mu_s) / sd_s).clamp(-10.0, 10.0)
            zm = ((xm - mu_m) / sd_m).clamp(-10.0, 10.0)

            ws = ms_bilateral_affinity(zs, None, 3.0, 0.45, causal=False)
            wms = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
            wm = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
            wmsc = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=True)
            wmc = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=True)

            u_s = F.normalize(ws @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
            u_s_ms = F.normalize(wms @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
            u_m = F.normalize(wm @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)
            u_m_ms = F.normalize(wms @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)
            u_s_msc = F.normalize(wmsc @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
            u_mc = F.normalize(wmc @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)
            u_j = torch.cat([sc_s * u_s_ms, sc_m * u_m_ms], dim=-1)

            s_sem = apply_asym_gate_one(u_s @ fitted["ws"] + fitted["bs"], ws @ g_z, fitted["q95_sem"])
            s_mot = u_m @ fitted["wm"] + fitted["bm"]
            s_m1 = apply_asym_gate_one(u_s_ms @ fitted["ws_ms"] + fitted["bs_ms"], wms @ g_z, fitted["q95_m1"])
            s_m2 = apply_asym_gate_one(u_j @ fitted["wj"] + fitted["bj"], wms @ g_z, fitted["q95_m2"])
            s_m4 = fitted["crg_off_one"](s_m1, s_mot)
            s_m1c = apply_asym_gate_one(u_s_msc @ fitted["wsc"] + fitted["bsc"], wmsc @ g_z, fitted["q95_m1c"])
            s_motc = u_mc @ fitted["wmc"] + fitted["bmc"]
            s_m5 = fitted["crg_cau_one"](s_m1c, s_motc)

            probs["B2_S2"].append(smooth_1d((u_s @ fitted["w2"] + fitted["b2_0"]).sigmoid()).cpu().numpy())
            probs["Single_MLLM_AsymLASP"].append(smooth_1d(s_sem.sigmoid()).cpu().numpy())
            probs["Single_Motion_AsymMIL"].append(smooth_1d(s_mot.sigmoid()).cpu().numpy())
            probs["M2_Joint_MSFTAP_FP64"].append(smooth_1d(s_m2.sigmoid()).cpu().numpy())
            probs["M4_MS_AsymLASP_Full"].append(smooth_1d(s_m4.sigmoid()).cpu().numpy())
            probs["M5_MS_AsymLASP_Causal"].append(smooth_1d(s_m5.sigmoid(), causal=True).cpu().numpy())

    metrics = {k: eval_official_metrics(v, tgt_data["masks"], tgt_data["spans"], tau99=fitted["taus"][k]) for k, v in probs.items()}
    pm = "ap" if tgt_ds == "xd" else "auc"
    boot = {
        "M4_vs_Single_MLLM": paired_group_bootstrap(probs["M4_MS_AsymLASP_Full"], probs["Single_MLLM_AsymLASP"], tgt_data["masks"], tgt_data["spans"], tgt_data["groups"], metric=pm),
        "M4_vs_B2_S2": paired_group_bootstrap(probs["M4_MS_AsymLASP_Full"], probs["B2_S2"], tgt_data["masks"], tgt_data["spans"], tgt_data["groups"], metric=pm),
    }
    print(f"\n=== CROSS TRANSFER: {bb} {src_ds.upper()} -> {tgt_ds.upper()} (src L{fitted['layer']}) ===", flush=True)
    for k, m in metrics.items():
        print(f"  {k:24s} | AUC={m['pooled_auc']:6.2f} | AP={m['pooled_ap']:6.2f} | Within={m['video_within']:6.2f}", flush=True)
    return {"src_layer": fitted["layer"], "metrics": metrics, "bootstrap": boot}


def load_vggish_aligned(rows, target_clips_list, split_prefix):
    feats = []
    with zipfile.ZipFile(VGGISH_ZIP, "r") as zf:
        for r, n_c in zip(rows, target_clips_list):
            name = f"vggish-features/{split_prefix}/{r['id']}__vggish.npy"
            arr = np.load(io.BytesIO(zf.read(name))).astype(np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            t_a = len(arr)
            if t_a == n_c:
                aligned = arr
            else:
                idx = np.linspace(0, max(t_a - 1, 0), n_c)
                lo = np.floor(idx).astype(int)
                hi = np.minimum(lo + 1, t_a - 1)
                frac = (idx - lo)[:, None]
                aligned = (1.0 - frac) * arr[lo] + frac * arr[hi]
            feats.append(np.ascontiguousarray(aligned, dtype=np.float32))
    return feats
