#!/usr/bin/env python3
"""Train MS-AsymLASP, run checkpoint inference, and replay ShanghaiTech intervals.

Subcommands:
  train        Fit MS-AsymLASP (M1 + Motion + 4-fold OOF-CRG offline & causal) from
               cached MLLM + VideoMAEv2 .npy features and export a self-contained .npz.
  infer        Run offline (M4) or true O(R) online causal streaming (M5) inference
               directly from a self-contained MS-AsymLASP .npz checkpoint.
  infer-video  Run both frozen backbones and the causal head on a video file.
  replay-sh196 Recompute paired AP and Within-AUC CIs from the released FP64 bundle.
  replay-sh199 Replay the historical SH-199 intervals from the float32 archive.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.nn import functional as F
import yaml

from mosem_vad.artifacts import results_root
from mosem_vad.config import BACKBONE_REGISTRY
from mosem_vad.ms_asymlasp import (
    MSAsymLASPModel,
    NormalWhitenedPriorGate,
    OOFCRGFusion,
    _resolve_device,
    build_inner_group_folds,
    fit_asym_mil_fp64,
    ms_bilateral_affinity,
)


def _expand_frames(clip_scores: List[np.ndarray], spans_list: List[np.ndarray]) -> List[np.ndarray]:
    return [np.repeat(np.asarray(cs, dtype=np.float64), np.asarray(sp, dtype=np.int64)) for cs, sp in zip(clip_scores, spans_list)]


def _clip_weighted_arrays(
    scores_list: List[np.ndarray],
    masks_list: List[np.ndarray],
    spans_list: List[np.ndarray],
    groups: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Exact clip-weighted equivalent of frame-expanded (y, score) arrays (zero approximation)."""
    gkeys = sorted(set(str(g) for g in groups))
    g2idx = {g: idx for idx, g in enumerate(gkeys)}
    ys, ss, ws, gs = [], [], [], []
    for cs, mask, sp, g in zip(scores_list, masks_list, spans_list, groups):
        gi = g2idx[str(g)]
        cs = np.asarray(cs, dtype=np.float64)
        sp = np.asarray(sp, dtype=np.int64)
        mask = np.asarray(mask, dtype=np.int64)
        ends = np.cumsum(sp)
        starts = np.concatenate([[0], ends[:-1]])
        csum = np.concatenate([[0], np.cumsum(mask)])
        pos = csum[ends] - csum[starts]
        neg = sp - pos
        p_idx = np.flatnonzero(pos > 0)
        if len(p_idx):
            ys.append(np.ones(len(p_idx), dtype=np.int8))
            ss.append(cs[p_idx])
            ws.append(pos[p_idx].astype(np.float64))
            gs.append(np.full(len(p_idx), gi, dtype=np.int32))
        n_idx = np.flatnonzero(neg > 0)
        if len(n_idx):
            ys.append(np.zeros(len(n_idx), dtype=np.int8))
            ss.append(cs[n_idx])
            ws.append(neg[n_idx].astype(np.float64))
            gs.append(np.full(len(n_idx), gi, dtype=np.int32))
    return (
        np.concatenate(ys),
        np.concatenate(ss),
        np.concatenate(ws),
        np.concatenate(gs),
        gkeys,
    )


def _fast_weighted_ap_prepped(y: np.ndarray, s: np.ndarray, w: np.ndarray, g: np.ndarray, n_groups: int):
    """Pre-sort unique descending scores so each bootstrap draw evaluates exact step AP in O(U)."""
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    w_ord = w[order]
    g_ord = g[order]
    # Group indices where score changes (handles ties identically to sklearn precision_recall_curve)
    change = np.empty(len(s_ord), dtype=bool)
    change[0] = True
    change[1:] = s_ord[1:] != s_ord[:-1]
    seg_id = np.cumsum(change) - 1
    n_seg = int(seg_id[-1]) + 1
    return seg_id, n_seg, y_ord, w_ord, g_ord, n_groups


def _eval_fast_ap(prep, mult: np.ndarray) -> float:
    seg_id, n_seg, y_ord, w_ord, g_ord, _ = prep
    eff_w = w_ord * mult[g_ord]
    tp_seg = np.bincount(seg_id, weights=eff_w * y_ord, minlength=n_seg)
    fp_seg = np.bincount(seg_id, weights=eff_w * (1 - y_ord), minlength=n_seg)
    tot_pos = tp_seg.sum()
    if tot_pos <= 0.0 or fp_seg.sum() <= 0.0:
        return float("nan")
    nz = (tp_seg + fp_seg) > 0.0
    tps = np.cumsum(tp_seg[nz])
    fps = np.cumsum(fp_seg[nz])
    prec = tps / (tps + fps)
    rec = tps / tot_pos
    drec = np.empty_like(rec)
    drec[0] = rec[0]
    drec[1:] = rec[1:] - rec[:-1]
    return float(np.sum(prec * drec) * 100.0)


def _paired_bootstrap_metric(
    scores_a: List[np.ndarray],
    scores_b: List[np.ndarray],
    masks_list: List[np.ndarray],
    spans_list: List[np.ndarray],
    groups: List[str],
    metric: str = "ap",
    n_boot: int = 1000,
    seed: int = 20261201,
) -> Dict[str, object]:
    if n_boot < 1:
        raise ValueError("The number of bootstrap draws must be positive.")
    if metric == "within":
        fa = _expand_frames(scores_a, spans_list)
        fb = _expand_frames(scores_b, spans_list)
        valid = [i for i, y in enumerate(masks_list) if 0 < int(y.sum()) < len(y)]
        aa = {i: float(roc_auc_score(masks_list[i], fa[i]) * 100.0) for i in valid}
        ab = {i: float(roc_auc_score(masks_list[i], fb[i]) * 100.0) for i in valid}
        obs_a = float(np.mean([aa[i] for i in valid]))
        obs_b = float(np.mean([ab[i] for i in valid]))
        gmap: Dict[str, List[int]] = {}
        for i in valid:
            gmap.setdefault(str(groups[i]), []).append(i)
        gkeys = sorted(gmap.keys())
        gs_a = np.array([sum(aa[i] for i in gmap[g]) for g in gkeys], dtype=np.float64)
        gs_b = np.array([sum(ab[i] for i in gmap[g]) for g in gkeys], dtype=np.float64)
        gcnt = np.array([len(gmap[g]) for g in gkeys], dtype=np.float64)
        rng = np.random.default_rng(seed)
        deltas = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            d = rng.integers(0, len(gkeys), size=len(gkeys))
            deltas[b] = (gs_a[d].sum() - gs_b[d].sum()) / gcnt[d].sum()
        return {"a": obs_a, "b": obs_b, "delta": obs_a - obs_b, "ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]}

    ya, sa, wa, ga, gkeys = _clip_weighted_arrays(scores_a, masks_list, spans_list, groups)
    yb, sb, wb, gb, _ = _clip_weighted_arrays(scores_b, masks_list, spans_list, groups)
    n_g = len(gkeys)
    ones = np.ones(n_g, dtype=np.float64)
    if metric == "ap":
        pa = _fast_weighted_ap_prepped(ya, sa, wa, ga, n_g)
        pb = _fast_weighted_ap_prepped(yb, sb, wb, gb, n_g)
        obs_a = _eval_fast_ap(pa, ones)
        obs_b = _eval_fast_ap(pb, ones)
        rng = np.random.default_rng(seed)
        deltas = []
        for _ in range(n_boot):
            d = rng.integers(0, n_g, size=n_g)
            mult = np.bincount(d, minlength=n_g).astype(np.float64)
            va = _eval_fast_ap(pa, mult)
            vb = _eval_fast_ap(pb, mult)
            if math.isfinite(va) and math.isfinite(vb):
                deltas.append(va - vb)
        if not deltas:
            raise ValueError("No bootstrap draw contained both frame classes.")
        return {"a": obs_a, "b": obs_b, "delta": obs_a - obs_b, "ci95": np.percentile(deltas, [2.5, 97.5]).tolist(), "valid_draws": len(deltas)}

    obs_a = float(roc_auc_score(ya, sa, sample_weight=wa) * 100.0)
    obs_b = float(roc_auc_score(yb, sb, sample_weight=wb) * 100.0)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        d = rng.integers(0, n_g, size=n_g)
        mult = np.bincount(d, minlength=n_g).astype(np.float64)
        wa_b = wa * mult[ga]
        wb_b = wb * mult[gb]
        if (wa_b * ya).sum() and (wa_b * (1 - ya)).sum():
            a = roc_auc_score(ya, sa, sample_weight=wa_b)
            b = roc_auc_score(yb, sb, sample_weight=wb_b)
            deltas.append((a - b) * 100.0)
    if not deltas:
        raise ValueError("No bootstrap draw contained both frame classes.")
    return {"a": obs_a, "b": obs_b, "delta": obs_a - obs_b, "ci95": np.percentile(deltas, [2.5, 97.5]).tolist(), "valid_draws": len(deltas)}


def _cached_layer(path, xs, metadata, layer_id, layer_index):
    """Map a decoder layer to a cache slot, checking every available receipt."""
    if xs.ndim not in (2, 3):
        raise ValueError(f"{path}: expected semantic features of shape [T,D] or [T,L,D]")
    width = xs.shape[1] if xs.ndim == 3 else 1
    if layer_index is not None and not 0 <= layer_index < width:
        raise ValueError(f"{path}: layer index {layer_index} outside the stored layer axis")
    if layer_id is not None and layer_id < 0:
        raise ValueError(f"{path}: decoder layer must be nonnegative")
    layers = None
    for source in (metadata, metadata.get("contract", {}), metadata.get("identity", {})):
        if not isinstance(source, dict) or "layers" not in source:
            continue
        ids = source["layers"]
        if (not isinstance(ids, list) or len(ids) != width
                or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != width):
            raise ValueError(f"{path}: expected {width} distinct nonnegative integer layer IDs")
        if layers is not None and ids != layers:
            raise ValueError(f"{path}: conflicting layer lists in semantic metadata")
        layers = ids

    verified = layers is not None and layer_id is not None
    if verified:
        if layer_id not in layers:
            raise ValueError(f"{path}: requested layer {layer_id} absent from cached layers {layers}")
        slot = layers.index(layer_id)
        if layer_index is not None and layer_index != slot:
            raise ValueError(f"{path}: --layer-index {layer_index} selects layer {layers[layer_index]}, "
                             f"but layer {layer_id} requires index {slot}")
        layer_index = slot
    if xs.ndim == 2:
        return xs, None, verified
    if layer_index is None:
        raise ValueError(f"{path}: supply --layer-index for [T,L,D] features without a verified layer list")
    return xs[:, layer_index, :], layer_index, verified


def load_aligned_features(semantic_path, motion_path, layer_index=None, *, layer_id=None, return_selection=False):
    xs = np.load(semantic_path, allow_pickle=False)
    xm = np.load(motion_path, allow_pickle=False)
    sem_meta = semantic_path.with_suffix(".json")
    a = json.loads(sem_meta.read_text(encoding="utf-8")) if sem_meta.is_file() else {}
    if not isinstance(a, dict):
        raise ValueError(f"{sem_meta}: expected a semantic metadata object")
    xs, slot, verified = _cached_layer(semantic_path, xs, a, layer_id, layer_index)
    if xs.ndim != 2 or xm.ndim != 2 or not len(xs) or min(xs.shape[1], xm.shape[1]) == 0:
        raise ValueError(f"{semantic_path} and {motion_path}: expected nonempty [clips, dim] features")
    if len(xs) != len(xm):
        raise ValueError(f"{semantic_path} and {motion_path}: clip counts differ ({len(xs)} vs {len(xm)})")
    if not np.isfinite(xs).all() or not np.isfinite(xm).all():
        raise ValueError(f"{semantic_path} and {motion_path}: feature values must be finite")
    mot_meta = motion_path.with_suffix(".meta.json")
    if sem_meta.is_file() and mot_meta.is_file():
        b = json.loads(mot_meta.read_text(encoding="utf-8"))
        if "indices" in a and "clip_indices" in b and a["indices"] != b["clip_indices"]:
            raise ValueError(f"{semantic_path} and {motion_path}: clip indices differ")
        if a.get("source_sha256") and b.get("source_sha256") and a["source_sha256"] != b["source_sha256"]:
            raise ValueError(f"{semantic_path} and {motion_path}: source content differs")
    if return_selection:
        return xs, xm, slot, verified
    return xs, xm


def complete_group_folds(groups, labels, n_splits):
    if n_splits < 2:
        raise ValueError("At least two source-group folds are required.")
    folds = build_inner_group_folds(groups, labels, n_splits=n_splits)
    covered = sorted(i for _, val in folds for i in val)
    if covered != list(range(len(labels))):
        raise ValueError("Source groups cannot be partitioned with both labels in every fitting fold.")
    return folds


def fit_model(sem_raw, mot_raw, y_arr, groups, bank_g, layer, inner_folds, dev):
    """Fit heads, transport frozen train transforms, and return the 28-key payload."""
    folds = complete_group_folds(groups, y_arr, inner_folds)
    lens = [len(x) for x in sem_raw]
    d_s = sem_raw[0].shape[-1]
    d_m = mot_raw[0].shape[-1]

    all_s = torch.cat(sem_raw, dim=0)
    mu_s, sd_s = all_s.mean(0), all_s.var(0, unbiased=False).clamp_min(1e-8).sqrt()
    del all_s
    all_m = torch.cat(mot_raw, dim=0)
    mu_m, sd_m = all_m.mean(0), all_m.var(0, unbiased=False).clamp_min(1e-8).sqrt()
    del all_m

    zs_tr = [((x - mu_s) / sd_s).clamp(-10.0, 10.0) for x in sem_raw]
    zm_tr = [((x - mu_m) / sd_m).clamp(-10.0, 10.0) for x in mot_raw]

    us_off, um_off, us_cau, um_cau = [], [], [], []
    w_off_list, w_cau_list = [], []
    for zs, zm in zip(zs_tr, zm_tr):
        wms = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
        wm = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
        wmsc = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=True)
        wmc = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=True)
        w_off_list.append(wms)
        w_cau_list.append(wmsc)
        us_off.append(F.normalize(wms @ zs, dim=-1, eps=1e-6) * math.sqrt(d_s))
        um_off.append(F.normalize(wm @ zm, dim=-1, eps=1e-6) * math.sqrt(d_m))
        us_cau.append(F.normalize(wmsc @ zs, dim=-1, eps=1e-6) * math.sqrt(d_s))
        um_cau.append(F.normalize(wmc @ zm, dim=-1, eps=1e-6) * math.sqrt(d_m))
    del zs_tr, zm_tr

    fit_s_off = fit_asym_mil_fp64(torch.cat(us_off, 0), lens, y_arr, device=str(dev))
    fit_m_off = fit_asym_mil_fp64(torch.cat(um_off, 0), lens, y_arr, device=str(dev))
    fit_s_cau = fit_asym_mil_fp64(torch.cat(us_cau, 0), lens, y_arr, device=str(dev))
    fit_m_cau = fit_asym_mil_fp64(torch.cat(um_cau, 0), lens, y_arr, device=str(dev))

    ws_off = torch.from_numpy(fit_s_off.w).to(dev)
    ws_cau = torch.from_numpy(fit_s_cau.w).to(dev)
    gate_off = NormalWhitenedPriorGate.fit(sem_raw, [u @ ws_off + fit_s_off.b for u in us_off], y_arr, bank_g)
    gate_cau = NormalWhitenedPriorGate.fit(sem_raw, [u @ ws_cau + fit_s_cau.b for u in us_cau], y_arr, bank_g)

    tg_off = [gate_off.prior_z(x, bank_g, w_mat=w) for x, w in zip(sem_raw, w_off_list)]
    tg_cau = [gate_cau.prior_z(x, bank_g, w_mat=w) for x, w in zip(sem_raw, w_cau_list)]

    del w_off_list, w_cau_list
    n_tr = len(y_arr)
    oof_s_off, oof_m_off = [None] * n_tr, [None] * n_tr
    oof_s_cau, oof_m_cau = [None] * n_tr, [None] * n_tr
    for itr, iva in folds:
        yi = y_arr[itr]
        li = [lens[i] for i in itr]
        fs_o = fit_asym_mil_fp64(torch.cat([us_off[i] for i in itr], 0), li, yi, maxiter=500, device=str(dev))
        fm_o = fit_asym_mil_fp64(torch.cat([um_off[i] for i in itr], 0), li, yi, maxiter=500, device=str(dev))
        fs_c = fit_asym_mil_fp64(torch.cat([us_cau[i] for i in itr], 0), li, yi, maxiter=500, device=str(dev))
        fm_c = fit_asym_mil_fp64(torch.cat([um_cau[i] for i in itr], 0), li, yi, maxiter=500, device=str(dev))
        wsi_o, wmi_o = torch.from_numpy(fs_o.w).to(dev), torch.from_numpy(fm_o.w).to(dev)
        wsi_c, wmi_c = torch.from_numpy(fs_c.w).to(dev), torch.from_numpy(fm_c.w).to(dev)
        g_o_i = NormalWhitenedPriorGate(gate_off.g_loc, gate_off.w_white, gate_off.gp_mu, gate_off.gp_sd, float(torch.quantile(torch.cat([(us_off[i] @ wsi_o + fs_o.b).sigmoid() for i in itr if y_arr[i] == 0]), 0.95).item()))
        g_c_i = NormalWhitenedPriorGate(gate_cau.g_loc, gate_cau.w_white, gate_cau.gp_mu, gate_cau.gp_sd, float(torch.quantile(torch.cat([(us_cau[i] @ wsi_c + fs_c.b).sigmoid() for i in itr if y_arr[i] == 0]), 0.95).item()))
        for i in iva:
            oof_s_off[i] = g_o_i.apply_gate(us_off[i] @ wsi_o + fs_o.b, tg_off[i])
            oof_m_off[i] = um_off[i] @ wmi_o + fm_o.b
            oof_s_cau[i] = g_c_i.apply_gate(us_cau[i] @ wsi_c + fs_c.b, tg_cau[i])
            oof_m_cau[i] = um_cau[i] @ wmi_c + fm_c.b

    crg_off = OOFCRGFusion.fit(oof_s_off, oof_m_off, y_arr, causal=False, device=str(dev))
    crg_cau = OOFCRGFusion.fit(oof_s_cau, oof_m_cau, y_arr, causal=True, device=str(dev))

    payload = dict(
        layer=np.int64(layer),
        mu_s=mu_s.cpu().numpy(), sd_s=sd_s.cpu().numpy(),
        mu_m=mu_m.cpu().numpy(), sd_m=sd_m.cpu().numpy(),
        bG=bank_g.cpu().numpy(),
        g_loc=gate_off.g_loc, W_g=gate_off.w_white,
        gp_mu=np.float64(gate_off.gp_mu), gp_sd=np.float64(gate_off.gp_sd),
        ws_ms=fit_s_off.w, bs_ms=np.float64(fit_s_off.b), q95_m1=np.float64(gate_off.q95_vis),
        wm=fit_m_off.w, bm=np.float64(fit_m_off.b),
        wsc=fit_s_cau.w, bsc=np.float64(fit_s_cau.b), q95_m1c=np.float64(gate_cau.q95_vis),
        wmc=fit_m_cau.w, bmc=np.float64(fit_m_cau.b),
        crg_off_w=crg_off.w, crg_off_b=np.float64(crg_off.b),
        crg_off_norm_stats=np.array([crg_off.mu_s, crg_off.sd_s, crg_off.q95_s, crg_off.mu_m, crg_off.sd_m, crg_off.q95_m, crg_off.mu_r, crg_off.sd_r], dtype=np.float64),
        tau99_off=np.float64(crg_off.tau99_oof),
        crg_cau_w=crg_cau.w, crg_cau_b=np.float64(crg_cau.b),
        crg_cau_norm_stats=np.array([crg_cau.mu_s, crg_cau.sd_s, crg_cau.q95_s, crg_cau.mu_m, crg_cau.sd_m, crg_cau.q95_m, crg_cau.mu_r, crg_cau.sd_r], dtype=np.float64),
        tau99_cau=np.float64(crg_cau.tau99_oof),
    )
    diagnostics = {
        "max_grad_norm": float(max(fit_s_off.grad_norm, fit_m_off.grad_norm, fit_s_cau.grad_norm, fit_m_cau.grad_norm)),
        "crg_off_w": crg_off.w.tolist(), "crg_off_b": crg_off.b, "tau99_off": crg_off.tau99_oof,
        "crg_cau_w": crg_cau.w.tolist(), "crg_cau_b": crg_cau.b, "tau99_cau": crg_cau.tau99_oof,
        "crg_off_converged": crg_off.converged, "crg_cau_converged": crg_cau.converged,
    }
    return payload, diagnostics


def outer_calibration(sem, mot, labels, groups, bank, layer, inner_folds, outer_folds, dev):
    """Pool normal scores from models refit entirely inside their outer fitting folds."""
    held_out = {"off": [], "cau": []}
    receipts = []
    for fit, val in complete_group_folds(groups, labels, outer_folds):
        payload, diagnostics = fit_model(
            [sem[i] for i in fit], [mot[i] for i in fit], labels[fit],
            [groups[i] for i in fit], bank, layer, inner_folds, dev,
        )
        model = MSAsymLASPModel(payload, device=str(dev))
        normal_val = [i for i in val if labels[i] == 0]
        offline = [model.predict_offline(sem[i], mot[i]) for i in normal_val]
        causal = [model.predict_online_causal(sem[i], mot[i]) for i in normal_val]
        held_out["off"].extend(offline)
        held_out["cau"].extend(causal)
        receipts.append({
            "fit_groups": sorted({groups[i] for i in fit}),
            "held_out_groups": sorted({groups[i] for i in val}),
            "held_out_normal_bags": len(normal_val),
            "held_out_normal_clips": sum(len(a) for a in offline),
            "fit": diagnostics,
        })
    taus = {mode: float(np.quantile(np.concatenate(scores), 0.99))
            for mode, scores in held_out.items()}
    return taus, receipts


def cmd_train(args: argparse.Namespace) -> None:
    raw_manifest = json.loads(args.train_manifest.read_text(encoding="utf-8"))
    rows = raw_manifest["rows"] if isinstance(raw_manifest, dict) and "rows" in raw_manifest else raw_manifest
    if not isinstance(rows, list) or not rows:
        raise ValueError("The training manifest must contain a nonempty list of videos.")
    ids = [r["id"] for r in rows]
    if any(not isinstance(v, str) or not v or Path(v).name != v or "\\" in v for v in ids):
        raise ValueError("Training video IDs must be filename stems.")
    if len(set(ids)) != len(ids) or {r["label"] for r in rows} != {0, 1}:
        raise ValueError("Training requires unique IDs and both binary labels.")
    dev = _resolve_device(args.device)
    bank = np.load(args.bank_g_npy, allow_pickle=False)
    if bank.ndim != 2 or bank.shape[0] != 6 or not np.isfinite(bank).all():
        raise ValueError("Bank G must contain six finite directions for the locked layer.")
    bank_g = F.normalize(torch.as_tensor(bank, device=dev, dtype=torch.float64), dim=-1, eps=1e-12)

    sem, mot = [], []
    selections = Counter()
    for vid in ids:
        xs, xm, slot, verified = load_aligned_features(
            args.mllm_dir / f"{vid}.npy", args.motion_dir / f"{vid}.npy",
            args.layer_index, layer_id=args.layer_id, return_selection=True,
        )
        selections[slot, verified] += 1
        if xs.shape[-1] != bank.shape[1] or (mot and xm.shape[-1] != mot[0].shape[-1]):
            raise ValueError(f"{vid}: inconsistent semantic or motion feature dimension")
        sem.append(torch.as_tensor(xs, device=dev, dtype=torch.float64))
        mot.append(torch.as_tensor(xm, device=dev, dtype=torch.float64))
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    groups = [str(r.get("scene", r.get("group", r["id"]))) for r in rows]
    payload, diagnostics = fit_model(sem, mot, labels, groups, bank_g, args.layer_id, args.inner_folds, dev)
    diagnostics["layer"] = args.layer_id
    diagnostics["layer_selections"] = [
        {"layer_index": slot, "layer_metadata_verified": verified, "videos": count}
        for (slot, verified), count in selections.items()
    ]
    diagnostics["calibration"] = "inner_head_oof"
    if args.outer_folds:
        taus, receipts = outer_calibration(
            sem, mot, labels, groups, bank_g, args.layer_id, args.inner_folds, args.outer_folds, dev,
        )
        diagnostics["calibration"] = "outer_group_crossfit"
        diagnostics["inner_head_oof_thresholds"] = {mode: diagnostics[f"tau99_{mode}"] for mode in taus}
        diagnostics["outer_folds"] = receipts
        for mode, tau in taus.items():
            key = f"tau99_{mode}"
            payload[key] = np.float64(tau)
            diagnostics[key] = tau
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_ckpt, **payload)
    print(json.dumps({"saved_checkpoint": str(args.out_ckpt), **diagnostics}, indent=2, allow_nan=False))


def cmd_infer(args: argparse.Namespace) -> None:
    model = MSAsymLASPModel.from_npz(args.ckpt, device=args.device)
    xs, xm, slot, verified = load_aligned_features(
        args.sem_npy, args.mot_npy, args.layer_index, layer_id=model.layer, return_selection=True,
    )
    if (xs.shape[-1], xm.shape[-1]) != (model.mu_s.numel(), model.mu_m.numel()):
        raise ValueError("Semantic or motion feature dimension disagrees with the checkpoint.")
    probs = model.predict_online_causal(xs, xm) if args.causal else model.predict_offline(xs, xm)
    tau = model.tau99_cau if args.causal else model.tau99_off
    out = {
        "mode": "online_causal_O_R" if args.causal else "offline",
        "layer": model.layer,
        "layer_index": slot,
        "layer_metadata_verified": verified,
        "num_clips": len(xs),
        "tau99_oof": tau,
        "video_max_score": float(probs.max()),
        "triggered_at_tau99": bool(probs.max() >= tau),
        "clip_scores": probs.tolist(),
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def cmd_infer_video(args: argparse.Namespace) -> None:
    """Decode aligned windows, run both pretrained backbones, and score each clip online."""
    from decord import VideoReader, cpu
    from mosem_vad.backbones import FrozenMLLMExtractor
    from scripts.extract_videomaev2 import (
        author_code_sha256, extract_video_features, load_author_videomaev2, selected_frames_16, sha256_file,
    )

    if args.max_clips is not None and args.max_clips <= 0:
        raise ValueError("--max-clips must be positive.")
    checkpoint_digest = sha256_file(args.ckpt)
    replicas = args.semantic_replicas
    if replicas is None:
        cfg_path = REPO / "configs/default.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        batches = cfg.get("semantic_batch_contracts", {})
        replicas = batches.get(checkpoint_digest, {}).get("batch_size", 1)
    if replicas > 1 and not args.backbone.startswith("internvl"):
        raise ValueError("Multiple semantic replicas require an InternVL backbone.")
    dev = _resolve_device(args.device)
    start = time.perf_counter()
    model = MSAsymLASPModel.from_npz(args.ckpt, device=str(dev))
    semantic = FrozenMLLMExtractor(
        args.backbone, model_path=args.mllm_model_path, layers=[model.layer], device=str(dev),
    )
    if semantic.spec.hidden_dim != model.mu_s.numel() or model.mu_m.numel() != 768:
        raise ValueError("Backbone dimensions disagree with the checkpoint.")
    motion, motion_digest = load_author_videomaev2(args.videomae_model_path, args.author_model_py, dev)
    engine = model.make_online_engine()
    model_load_seconds = time.perf_counter() - start

    pipeline_start = time.perf_counter()
    video = VideoReader(str(args.video), ctx=cpu(0), num_threads=1)
    fps = video.get_avg_fps()
    n_frames = len(video)
    if n_frames <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("The video must have a decodable frame axis and frame rate.")
    n_clips = (n_frames + 23) // 24
    n_clips = min(n_clips, args.max_clips) if args.max_clips is not None else n_clips
    records = []
    for i in range(n_clips):
        clip_start = time.perf_counter()
        frames = video.get_batch(list(range(24 * i, min(24 * (i + 1), n_frames)))).asnumpy()
        sem_input = frames[selected_frames_16(0, len(frames), num_frames=8)]
        mot_input = frames[selected_frames_16(0, len(frames))]
        decoded_at = time.perf_counter()
        # Every batch entry uses the current clip; the batch geometry can affect BF16 features.
        xs = semantic.extract_clips([sem_input] * replicas, batch_size=replicas)[0, 0]
        semantic_at = time.perf_counter()
        xm = extract_video_features(motion, mot_input[None], dev, batch_size=1)[0]
        motion_at = time.perf_counter()
        score = engine.step(torch.as_tensor(xs), torch.as_tensor(xm))
        scored_at = time.perf_counter()
        records.append({
            "clip": i, "frames": len(frames), "score": score, "alert": score >= model.tau99_cau,
            "decode_ms": (decoded_at - clip_start) * 1e3,
            "semantic_ms": (semantic_at - decoded_at) * 1e3,
            "motion_ms": (motion_at - semantic_at) * 1e3,
            "head_ms": (scored_at - motion_at) * 1e3,
            "pipeline_ms": (scored_at - clip_start) * 1e3,
            "elapsed_ms": (scored_at - pipeline_start) * 1e3,
        })
    cold, *warm = records
    first_alert = next((r for r in records if r["alert"]), None)
    out = {
        "mode": "video_online_causal", "backbone": args.backbone, "layer": model.layer,
        "inputs": {"video": args.video.name, "video_sha256": sha256_file(args.video),
                   "checkpoint": args.ckpt.name, "checkpoint_sha256": checkpoint_digest,
                   "motion_weight_sha256": motion_digest, "motion_code_sha256": author_code_sha256(args.author_model_py)},
        "semantic_replicas": replicas, "motion_attention": "stage4_sdpa",
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
        "torch_version": str(torch.__version__), "fps": fps, "clip_frames": 24,
        "model_load_seconds": model_load_seconds, "first_score_ms": cold["elapsed_ms"],
        "clip_buffer_ms_at_input_fps": 24000.0 / fps, "tau99": model.tau99_cau,
        "first_alert_ms": first_alert["elapsed_ms"] if first_alert else None,
        "median_warm_pipeline_ms": float(np.median([r["pipeline_ms"] for r in warm])) if warm else None,
        "records": records,
    }
    message = json.dumps(out, indent=2, allow_nan=False)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(message + "\n", encoding="utf-8")
    print(message)


def cmd_replay_sh(args: argparse.Namespace) -> None:
    summary = {}
    controls = {"B2": "B2_S2", "MLP": "B4_MLP_4M"}
    with np.load(args.bundle, allow_pickle=False) as archive:
        groups = archive["groups"].astype(str).tolist()
        counts = archive["clip_counts"]
        mask_lens = archive["mask_lens"]
        if counts.shape != (len(groups),) or mask_lens.shape != counts.shape:
            raise ValueError("Replay bundle axes disagree on the number of videos.")
        if np.any(counts < 1) or np.any(mask_lens < 1):
            raise ValueError("Every replay video must have clips and frame labels.")
        if args.cluster == "scene":
            ids = archive["ids"].astype(str).tolist()
            if len(ids) != len(groups) or any("_" not in vid for vid in ids):
                raise ValueError("Scene clustering requires ShanghaiTech video IDs.")
            groups = [vid.split("_", 1)[0] for vid in ids]
        clip_ends = np.cumsum(counts)
        mask_ends = np.cumsum(mask_lens)
        spans_flat = archive["spans_concat"]
        masks_flat = archive["mask_concat"]
        if len(spans_flat) != clip_ends[-1] or len(masks_flat) != mask_ends[-1]:
            raise ValueError("Replay bundle arrays are inconsistent with their declared lengths.")
        spans = np.split(spans_flat, clip_ends[:-1])
        masks = np.split(masks_flat, mask_ends[:-1])
        if np.any(spans_flat < 1) or any(s.sum() != n for s, n in zip(spans, mask_lens)):
            raise ValueError("Replay clip spans do not cover the annotated frame axes.")
        for backbone in ("qwen", "internvl3", "internvl25"):
            arms = {}
            for name, key in (*controls.items(), ("M4", "M4_MS_AsymLASP_Full")):
                scores = archive[f"{backbone}__{key}"].astype(np.float64)
                if scores.shape != spans_flat.shape or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid replay scores for {backbone}/{name}.")
                arms[name] = np.split(scores, clip_ends[:-1])
            summary[backbone] = {
                f"M4_vs_{name}_ap": _paired_bootstrap_metric(
                    arms["M4"], arms[name], masks, spans, groups, metric="ap", n_boot=args.n_boot,
                ) for name in controls
            }
    print(json.dumps(summary, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="MS-AsymLASP v2.0 end-to-end CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Fit MS-AsymLASP and export a self-contained .npz checkpoint.")
    p_tr.add_argument("--train-manifest", type=Path, required=True)
    p_tr.add_argument("--mllm-dir", type=Path, required=True)
    p_tr.add_argument("--motion-dir", type=Path, required=True)
    p_tr.add_argument("--bank-g-npy", type=Path, required=True)
    p_tr.add_argument("--layer-id", type=int, required=True)
    layer_help = ("Zero-based slot in a [T,L,D] semantic cache. Inferred from the layer list "
                  "when available, otherwise required for 3-D features.")
    p_tr.add_argument("--layer-index", type=int, help=layer_help)
    p_tr.add_argument("--inner-folds", type=int, default=4)
    p_tr.add_argument("--outer-folds", type=int, default=0, help="Refit every calibration model inside an outer group fold (e.g. 4).")
    p_tr.add_argument("--device", type=str, default="auto")
    p_tr.add_argument("--out-ckpt", type=Path, required=True)
    p_tr.set_defaults(func=cmd_train)

    p_in = sub.add_parser("infer", help="Run offline or true O(R) online causal inference from a self-contained .npz.")
    p_in.add_argument("--ckpt", type=Path, required=True)
    p_in.add_argument("--sem-npy", type=Path, required=True)
    p_in.add_argument("--mot-npy", type=Path, required=True)
    p_in.add_argument("--layer-index", type=int, help=layer_help)
    p_in.add_argument("--causal", action="store_true")
    p_in.add_argument("--device", type=str, default="cpu")
    p_in.add_argument("--out-json", type=Path, default=None)
    p_in.set_defaults(func=cmd_infer)

    p_video = sub.add_parser("infer-video", help="Run both frozen backbones on a video and time causal alerts.")
    p_video.add_argument("--video", type=Path, required=True)
    p_video.add_argument("--ckpt", type=Path, required=True)
    p_video.add_argument("--backbone", required=True, choices=BACKBONE_REGISTRY)
    p_video.add_argument("--mllm-model-path", required=True)
    p_video.add_argument("--videomae-model-path", type=Path, required=True)
    p_video.add_argument("--author-model-py", type=Path, required=True)
    p_video.add_argument("--device", default="auto")
    p_video.add_argument("--max-clips", type=int)
    p_video.add_argument("--semantic-replicas", type=int, choices=(1, 2, 4),
                         help="Copies of the current clip per InternVL forward. Defaults to the recorded "
                              "batch size for a known H.264 checkpoint, or one for other checkpoints.")
    p_video.add_argument("--out-json", type=Path)
    p_video.set_defaults(func=cmd_infer_video)

    p_rp = sub.add_parser("replay-sh199", help="Replay the historical H.264 SH-199 paired CIs on CPU.")
    p_rp.add_argument("--bundle", type=Path, default=results_root(REPO) / "development/sh199_h264_replay_bundle.npz")
    p_rp.add_argument("--n-boot", type=int, default=1000)
    p_rp.set_defaults(func=cmd_replay_sh, cluster="video")

    p_clean = sub.add_parser("replay-sh196", help="Recompute the content-disjoint H.264 SH-196 paired statistics.")
    p_clean.add_argument("--bundle", type=Path, default=results_root(REPO) / "benchmark/sh196_h264_replay_bundle.npz")
    p_clean.add_argument("--n-boot", type=int, default=1000)
    p_clean.add_argument("--cluster", choices=("video", "scene"), default="video")
    p_clean.set_defaults(func=cmd_replay_sh)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
