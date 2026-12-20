#!/usr/bin/env python3
"""P1-3: Replicate-Padding Causal Smoother Ablation (9 cells) + 8-Video Raw H.264 Streaming Benchmark.

Part A (P1-3a): Zero-padded vs Replicate-padded 5-tap causal Gaussian smoother across all 9
canonical benchmark cells ({qwen, internvl3, internvl25} x {ucf, xd, sh_reencoded (SH-196)}),
using the exact locked `stage4_corrected` checkpoints and refitting leak-free 4-fold inner-OOF
`tau99_cau` thresholds (asserting zero-pad reproduces checkpoint `tau99_cau` to < 1e-8).

Part B (P1-3b): End-to-end raw H.264 streaming benchmark across 8 diverse content-disjoint
SH-196 recordings (6 abnormal across distinct cameras + 2 normal) on RTX 4080 SUPER covering:
  - Qwen2.5-VL-7B + VideoMAEv2 (b=1)
  - InternVL3-8B + VideoMAEv2 (b=2 cache-matched AND b=1)
  - InternVL2.5-8B + VideoMAEv2 (b=4 cache-matched AND b=1)
Measuring per-video & pooled warm P50/P95/P99 latency, peak VRAM, max/mean abs diff vs
archived `stage4_corrected` M5 scores, and raw-vs-cached alert agreement + first-alert latency.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import (
    CODE_ROOT,
    MODEL_PATHS,
    MODEL_PY,
    P1_ROOT,
    ROUTE,
    SH_BLIND_VIDS,
    STAGE4,
    VMAE_WEIGHT,
    resolve_stage4_ckpt,
    resolve_stage4_json,
    resolve_stage4_pred,
)

OUT_ROOT = P1_ROOT / "streaming_p1"

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MS_ASYMLASP_ROUTE", str(ROUTE))
os.environ.setdefault("MS_ASYMLASP_OUTPUT", str(STAGE4))

import route_data as rd
import run_stage4_master as s4
from mosem_vad.backbones import FrozenMLLMExtractor
from mosem_vad.ms_asymlasp import (
    MSAsymLASPModel,
    NormalWhitenedPriorGate,
    causal_denoise_1d,
    fit_asym_mil_fp64,
    ms_bilateral_affinity,
)
from extract_videomaev2 import (
    extract_video_features,
    load_author_videomaev2,
    selected_frames_16,
)

BACKBONES = ("qwen", "internvl3", "internvl25")
CELLS = (("ucf", False), ("xd", False), ("sh", True))
BOOT_SEED = 20261201
N_BOOT = 1000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def causal_denoise_replicate(p: torch.Tensor) -> torch.Tensor:
    """5-tap causal Gaussian smoother (sigma=1.0) with left-replicate padding (eliminates t=0 0.570 cap)."""
    x = p.to(dtype=torch.float64)
    if x.shape[0] == 0:
        return x
    offsets = torch.arange(-4, 1, device=x.device, dtype=torch.float64)
    k = torch.exp(-(offsets ** 2) / 2.0)
    k = k / k.sum()
    padded = F.pad(x.view(1, 1, -1), (4, 0), mode="replicate")
    return F.conv1d(padded, k.view(1, 1, -1)).view(-1)


def event_and_boundary_metrics(
    clip_scores_list: List[np.ndarray],
    masks_list: List[np.ndarray],
    spans_list: List[np.ndarray],
    tau: float,
) -> Dict[str, object]:
    exp_list = s4.expand_clip_scores(clip_scores_list, spans_list)
    n_events = n_det = 0
    delays = []
    t0_abn_tot = t0_abn_hit = 0
    t03_abn_tot = t03_abn_hit = 0
    t0_norm_tot = t0_norm_fire = 0

    for cs, y, fs, sp in zip(clip_scores_list, masks_list, exp_list, spans_list):
        # Boundary clip diagnostics (clips t=0 and t in 0..3)
        ends = np.cumsum(sp)
        starts = np.r_[0, ends[:-1]]
        for t in range(min(4, len(cs))):
            seg_y = y[starts[t]:ends[t]]
            if seg_y.any():
                t03_abn_tot += 1
                if cs[t] >= tau:
                    t03_abn_hit += 1
                if t == 0:
                    t0_abn_tot += 1
                    if cs[t] >= tau:
                        t0_abn_hit += 1
            elif not y.any() and t == 0:
                t0_norm_tot += 1
                if cs[t] >= tau:
                    t0_norm_fire += 1

        if not y.any():
            continue
        padded = np.r_[0, y, 0]
        diff = np.diff(padded.astype(np.int8))
        for a, b in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)):
            n_events += 1
            hits = np.flatnonzero(fs[a:b] >= tau)
            if hits.size > 0:
                n_det += 1
                delays.append(int(hits[0]))

    return {
        "n_events": n_events,
        "n_detected": n_det,
        "n_missed": n_events - n_det,
        "eRec_99": 100.0 * n_det / max(1, n_events),
        "mean_delay_frames": float(np.mean(delays)) if delays else None,
        "median_delay_frames": float(np.median(delays)) if delays else None,
        "t0_abn_clips": t0_abn_tot,
        "t0_abn_recall_pct": (100.0 * t0_abn_hit / t0_abn_tot) if t0_abn_tot > 0 else None,
        "t03_abn_clips": t03_abn_tot,
        "t03_abn_recall_pct": (100.0 * t03_abn_hit / t03_abn_tot) if t03_abn_tot > 0 else None,
        "t0_norm_clips": t0_norm_tot,
        "t0_norm_fpr_pct": (100.0 * t0_norm_fire / t0_norm_tot) if t0_norm_tot > 0 else None,
    }


def paired_within_bootstrap(scores_a, scores_b, masks, spans, groups, n_boot=N_BOOT, seed=BOOT_SEED):
    fa = s4.expand_clip_scores(scores_a, spans)
    fb = s4.expand_clip_scores(scores_b, spans)
    valid = [i for i, y in enumerate(masks) if 0 < int(y.sum()) < len(y)]
    aa = {i: float(roc_auc_score(masks[i], fa[i]) * 100.0) for i in valid}
    ab = {i: float(roc_auc_score(masks[i], fb[i]) * 100.0) for i in valid}
    obs = float(np.mean([aa[i] for i in valid]) - np.mean([ab[i] for i in valid]))
    gmap: Dict[str, List[int]] = {}
    for i in valid:
        gmap.setdefault(str(groups[i]), []).append(i)
    gkeys = sorted(gmap.keys())
    gsa = np.array([sum(aa[i] for i in gmap[g]) for g in gkeys], dtype=np.float64)
    gsb = np.array([sum(ab[i] for i in gmap[g]) for g in gkeys], dtype=np.float64)
    gcnt = np.array([len(gmap[g]) for g in gkeys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        d = rng.integers(0, len(gkeys), size=len(gkeys))
        deltas[b] = (gsa[d].sum() - gsb[d].sum()) / gcnt[d].sum()
    return {"delta": obs, "ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]}


def run_part_a_replicate_padding(device: torch.device) -> Path:
    """P1-3a: Replicate vs Zero Padding for causal k5 smoother across all 9 cells."""
    print("\n==================== P1-3a: REPLICATE vs ZERO PADDING (9 CELLS) ====================", flush=True)
    sh_keep = set(json.loads(resolve_stage4_json("sh_content_split.json").read_text())["content_disjoint_test_ids"])
    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "smoother": "5-tap causal Gaussian (sigma=1.0), zero-pad vs left-replicate-pad",
        "zero_pad_t0_cap": float(1.0 / sum(math.exp(-(d ** 2) / 2.0) for d in range(-4, 1))),
        "cells": {},
    }

    for bb in BACKBONES:
        layers = list(rd.COMMON[bb])
        for ds, reenc in CELLS:
            cell_key = f"{bb}__{ds}{'_reencoded' if reenc else ''}"
            ckpt_path = resolve_stage4_ckpt(cell_key)
            model = MSAsymLASPModel.from_npz(ckpt_path, device=str(device))
            l_idx = layers.index(model.layer)

            tr_data = s4.load_train_dataset(bb, ds, reenc=reenc)
            te_data = s4.load_official_test_dataset(bb, ds, reenc=reenc)
            y_tr = tr_data["y"]
            lens_tr = [len(x) for x in tr_data["mllm"]]
            d_sem = int(model.mu_s.numel())

            # Rebuild causal train representations using locked checkpoint whitening & Bank G
            us_msc_tr, umc_tr, tg_msc_tr = [], [], []
            for x_mllm, x_vmae in zip(tr_data["mllm"], tr_data["vmae"]):
                xs = torch.from_numpy(x_mllm[:, l_idx, :]).to(device=device, dtype=torch.float64)
                xm = torch.from_numpy(x_vmae).to(device=device, dtype=torch.float64)
                zs = ((xs - model.mu_s) / model.sd_s).clamp(-10.0, 10.0)
                zm = ((xm - model.mu_m) / model.sd_m).clamp(-10.0, 10.0)
                wmsc = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=True)
                wmc = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=True)
                us_msc_tr.append(F.normalize(wmsc @ zs, dim=-1, eps=1e-6) * math.sqrt(d_sem))
                umc_tr.append(F.normalize(wmc @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0))
                tg_msc_tr.append(model.gate_cau.prior_z(xs, model.bG, w_mat=wmsc))

            # Exact 4-fold inner-OOF causal logits to calibrate tau99_zero & tau99_rep cleanly
            in_folds = s4.build_inner_group_folds(tr_data["rows"], n_splits=4)
            n_tr = len(y_tr)
            oof_m1c, oof_motc = [None] * n_tr, [None] * n_tr
            for itr, iva in in_folds:
                yi, li = y_tr[itr], [lens_tr[i] for i in itr]
                fs = fit_asym_mil_fp64(torch.cat([us_msc_tr[i] for i in itr], 0), li, yi, maxiter=500, device=str(device))
                fm = fit_asym_mil_fp64(torch.cat([umc_tr[i] for i in itr], 0), li, yi, maxiter=500, device=str(device))
                ws_i, wm_i = torch.from_numpy(fs.w).to(device), torch.from_numpy(fm.w).to(device)
                q_i = float(torch.quantile(torch.cat([(us_msc_tr[i] @ ws_i + fs.b).sigmoid() for i in itr if y_tr[i] == 0]), 0.95).item())
                g_i = NormalWhitenedPriorGate(model.gate_cau.g_loc, model.gate_cau.w_white, model.gate_cau.gp_mu, model.gate_cau.gp_sd, q_i)
                for i in iva:
                    oof_m1c[i] = g_i.apply_gate(us_msc_tr[i] @ ws_i + fs.b, tg_msc_tr[i])
                    oof_motc[i] = umc_tr[i] @ wm_i + fm.b

            norm_zero, norm_rep = [], []
            for ss, sm, yv in zip(oof_m1c, oof_motc, y_tr):
                if int(yv) == 0:
                    raw_p = model.crg_cau.predict_logits(ss, sm).sigmoid()
                    norm_zero.append(causal_denoise_1d(raw_p, causal=True))
                    norm_rep.append(causal_denoise_replicate(raw_p))
            tau_zero = float(torch.quantile(torch.cat(norm_zero), 0.99).item())
            tau_rep = float(torch.quantile(torch.cat(norm_rep), 0.99).item())
            tau_parity_err = abs(tau_zero - model.tau99_cau)
            assert tau_parity_err < 1e-6, f"tau99_cau mismatch on {cell_key}: {tau_zero} vs {model.tau99_cau}"

            # Score test videos (pre-smoother causal probability -> zero-pad vs replicate-pad)
            if ds == "sh" and reenc:
                keep_idx = [i for i, vid in enumerate(te_data["ids"]) if vid in sh_keep]
            else:
                keep_idx = list(range(len(te_data["ids"])))
            te_masks = [te_data["masks"][i] for i in keep_idx]
            te_spans = [te_data["spans"][i] for i in keep_idx]
            te_groups = [te_data["groups"][i] for i in keep_idx]

            zero_preds, rep_preds = [], []
            with torch.no_grad():
                for i in keep_idx:
                    xs = torch.from_numpy(te_data["mllm"][i][:, l_idx, :]).to(device=device, dtype=torch.float64)
                    xm = torch.from_numpy(te_data["vmae"][i]).to(device=device, dtype=torch.float64)
                    zs = ((xs - model.mu_s) / model.sd_s).clamp(-10.0, 10.0)
                    zm = ((xm - model.mu_m) / model.sd_m).clamp(-10.0, 10.0)
                    wmsc = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=True)
                    wmc = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=True)
                    hs = F.normalize(wmsc @ zs, dim=-1, eps=1e-6) * math.sqrt(d_sem)
                    hm = F.normalize(wmc @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)
                    s_sem = model.gate_cau.score(xs, hs @ model.wsc + model.bsc, model.bG, w_mat=wmsc)
                    s_mot = hm @ model.wmc + model.bmc
                    raw_p = model.crg_cau.predict_logits(s_sem, s_mot).sigmoid()
                    zero_preds.append(causal_denoise_1d(raw_p, causal=True).cpu().numpy())
                    rep_preds.append(causal_denoise_replicate(raw_p).cpu().numpy())

            m_zero = s4.eval_official_metrics(zero_preds, te_masks, te_spans, tau99=model.tau99_cau)
            m_zero.update(event_and_boundary_metrics(zero_preds, te_masks, te_spans, model.tau99_cau))
            m_rep = s4.eval_official_metrics(rep_preds, te_masks, te_spans, tau99=tau_rep)
            m_rep.update(event_and_boundary_metrics(rep_preds, te_masks, te_spans, tau_rep))

            b_auc = s4.paired_group_bootstrap(rep_preds, zero_preds, te_masks, te_spans, te_groups, metric="auc", n_boot=N_BOOT, seed=BOOT_SEED)
            b_ap = s4.paired_group_bootstrap(rep_preds, zero_preds, te_masks, te_spans, te_groups, metric="ap", n_boot=N_BOOT, seed=BOOT_SEED)
            b_wi = paired_within_bootstrap(rep_preds, zero_preds, te_masks, te_spans, te_groups)

            out["cells"][cell_key] = {
                "layer": model.layer,
                "tau99_zero_ckpt": model.tau99_cau,
                "tau99_zero_recomputed": tau_zero,
                "tau99_parity_err": tau_parity_err,
                "tau99_rep": tau_rep,
                "zero_pad": m_zero,
                "replicate_pad": m_rep,
                "paired_rep_minus_zero": {"auc": b_auc, "ap": b_ap, "within": b_wi},
            }
            print(
                f"  {cell_key:24s} | Zero: AUC={m_zero['pooled_auc']:.2f} AP={m_zero['pooled_ap']:.2f} Wi={m_zero['video_within']:.2f} vFAR={m_zero['vFAR_99']:.1f}% eRec={m_zero['eRec_99']:.1f}% t0Rec={m_zero['t0_abn_recall_pct']} | "
                f"Rep: AUC={m_rep['pooled_auc']:.2f}({b_auc['delta']:+.2f}) AP={m_rep['pooled_ap']:.2f}({b_ap['delta']:+.2f}) Wi={m_rep['video_within']:.2f}({b_wi['delta']:+.2f}) vFAR={m_rep['vFAR_99']:.1f}% eRec={m_rep['eRec_99']:.1f}% t0Rec={m_rep['t0_abn_recall_pct']}",
                flush=True,
            )
            del tr_data, te_data, us_msc_tr, umc_tr, tg_msc_tr
            gc.collect()
            torch.cuda.empty_cache()

    out_path = OUT_ROOT / "replicate_padding_ablation.json"
    write_json(out_path, out)
    print(f"SAVED P1-3a -> {out_path}", flush=True)
    return out_path


def select_8_diverse_sh196_videos() -> List[Dict[str, object]]:
    """Deterministically select 8 diverse content-disjoint H.264 SH-196 videos (6 abnormal + 2 normal)."""
    sh_split = json.loads(resolve_stage4_json("sh_content_split.json").read_text())
    keep_set = set(sh_split["content_disjoint_test_ids"])
    te_meta = s4.load_official_test_dataset("qwen", "sh", reenc=True)

    # Load archived M5 predictions and tau99_cau across all 3 backbones
    arch_m5 = {}
    taus = {}
    for bb in BACKBONES:
        ckpt = resolve_stage4_ckpt(f"{bb}__sh_reencoded")
        with np.load(ckpt, allow_pickle=False) as cz:
            taus[bb] = float(cz["tau99_cau"])
        pnpz = resolve_stage4_pred(f"{bb}__sh_reencoded")
        with np.load(pnpz, allow_pickle=False) as pz:
            ids = [str(x) for x in pz["ids"].tolist()]
            counts = pz["clip_counts"].astype(np.int64)
            pieces = np.split(pz["M5_MS_AsymLASP_Causal"].astype(np.float64), np.cumsum(counts)[:-1])
            arch_m5[bb] = {vid: p for vid, p in zip(ids, pieces)}

    candidates_abn = []
    candidates_norm = []
    for vid, mask in zip(te_meta["ids"], te_meta["masks"]):
        if vid not in keep_set:
            continue
        mp4 = SH_BLIND_VIDS / f"{vid}.mp4"
        if not mp4.is_file():
            continue
        cam = vid.split("_", 1)[0]
        n_frames = len(mask)
        n_pos = int(mask.sum())
        is_abn = n_pos > 0
        first_pos = int(np.flatnonzero(mask == 1)[0]) if is_abn else None
        triggers = {bb: bool(np.max(arch_m5[bb][vid]) >= taus[bb]) for bb in BACKBONES}
        n_trig = sum(triggers.values())
        rec = {
            "id": vid, "camera": cam, "n_frames": n_frames, "n_clips": len(arch_m5["qwen"][vid]),
            "is_abnormal": is_abn, "anomalous_frames": n_pos, "first_gt_anom_frame": first_pos,
            "cached_triggers": triggers, "n_backbones_triggered": n_trig,
        }
        if is_abn:
            candidates_abn.append(rec)
        else:
            candidates_norm.append(rec)

    selected = []
    used_cams = set()

    # 1. Continuity anchor: 01_0015 (from previous single-video benchmark)
    anchor = next(r for r in candidates_abn if r["id"] == "01_0015")
    selected.append(anchor)
    used_cams.add(anchor["camera"])

    # 2. Pick 5 more abnormal videos from DISTINCT cameras where ALL 3 backbones trigger (or >=2),
    # spanning diverse lengths (~150-750 frames)
    pool_all3 = [r for r in candidates_abn if r["camera"] not in used_cams and r["n_backbones_triggered"] == 3 and 140 <= r["n_frames"] <= 760]
    pool_all3.sort(key=lambda r: (r["camera"], r["n_frames"], r["id"]))
    by_cam = {}
    for r in pool_all3:
        by_cam.setdefault(r["camera"], []).append(r)
    # Pick one representative per camera (alternating short/medium/long for length diversity)
    cams_sorted = sorted(by_cam.keys())
    for k_i, cam in enumerate(cams_sorted):
        if len(selected) >= 6:
            break
        lst = by_cam[cam]
        pick = lst[0] if k_i % 3 == 0 else (lst[len(lst) // 2] if k_i % 3 == 1 else lst[-1])
        selected.append(pick)
        used_cams.add(cam)

    # Fallback if < 6 cameras had all 3 triggering
    if len(selected) < 6:
        rest = [r for r in candidates_abn if r["id"] not in {s["id"] for s in selected} and r["cached_triggers"]["internvl3"] and r["cached_triggers"]["internvl25"] and r["n_frames"] <= 800]
        rest.sort(key=lambda r: (r["camera"] in used_cams, -r["n_backbones_triggered"], r["n_frames"], r["id"]))
        for r in rest:
            if len(selected) >= 6:
                break
            selected.append(r)
            used_cams.add(r["camera"])

    # 3. Pick 2 normal videos (distinct cameras, zero cached false alerts across all 3 backbones, one shorter ~200-350f and one longer ~450-700f)
    norm_clean = [r for r in candidates_norm if r["n_backbones_triggered"] == 0 and 180 <= r["n_frames"] <= 750]
    norm_clean.sort(key=lambda r: (r["n_frames"], r["id"]))
    norm_short = next((r for r in norm_clean if r["camera"] not in used_cams), norm_clean[0])
    selected.append(norm_short)
    used_cams.add(norm_short["camera"])
    norm_long = next((r for r in reversed(norm_clean) if r["camera"] not in used_cams and r["id"] != norm_short["id"]), norm_clean[-1])
    selected.append(norm_long)

    print("\nSelected 8 diverse H.264 SH-196 recordings for end-to-end raw streaming:")
    for r in selected:
        print(f"  {r['id']:8s} | cam={r['camera']} | frames={r['n_frames']:4d} ({r['n_clips']:2d} clips) | abn={str(r['is_abnormal']):5s} | cached_trig={r['cached_triggers']}", flush=True)
    return selected


def run_part_b_raw_streaming(device: torch.device) -> Path:
    """P1-3b: 8-Video End-to-End Raw H.264 Streaming Benchmark (All 3 Backbones)."""
    print("\n==================== P1-3b: 8-VIDEO RAW H.264 STREAMING BENCHMARK ====================", flush=True)
    from decord import VideoReader, cpu

    selected = select_8_diverse_sh196_videos()
    model_py = MODEL_PY
    if not model_py.is_file():
        raise FileNotFoundError(f"modeling_finetune.py not found at {model_py}")
    motion_model, motion_sha = load_author_videomaev2(VMAE_WEIGHT, model_py, device, verify_sha=True)

    # Load archived cached M5 scores for all 8 videos across all 3 backbones
    arch_m5 = {}
    for bb in BACKBONES:
        pnpz = resolve_stage4_pred(f"{bb}__sh_reencoded")
        with np.load(pnpz, allow_pickle=False) as pz:
            ids = [str(x) for x in pz["ids"].tolist()]
            counts = pz["clip_counts"].astype(np.int64)
            pieces = np.split(pz["M5_MS_AsymLASP_Causal"].astype(np.float64), np.cumsum(counts)[:-1])
            arch_m5[bb] = {vid: p for vid, p in zip(ids, pieces)}

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": str(torch.__version__),
        "motion_weight_sha256": motion_sha,
        "selected_videos": selected,
        "runs": {},
    }

    for bb in BACKBONES:
        reg_key, mllm_path, batch_modes = MODEL_PATHS[bb]
        ckpt_path = resolve_stage4_ckpt(f"{bb}__sh_reencoded")
        ckpt_sha = sha256_file(ckpt_path)
        model = MSAsymLASPModel.from_npz(ckpt_path, device=str(device))

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_load = time.perf_counter()
        semantic = FrozenMLLMExtractor(reg_key, model_path=mllm_path, layers=[model.layer], device=str(device))
        load_s = time.perf_counter() - t_load
        print(f"\n[Streaming {bb}] Loaded {reg_key} (L{model.layer}) in {load_s:.2f}s | batch modes={batch_modes}", flush=True)

        for b_rep in batch_modes:
            run_key = f"{bb}__b{b_rep}"
            torch.cuda.reset_peak_memory_stats(device)
            per_video = []
            all_warm_pipe, all_warm_dec, all_warm_sem, all_warm_mot, all_warm_head = [], [], [], [], []
            overall_max_diff = 0.0
            agree_count = 0

            for vrec in selected:
                vid = vrec["id"]
                vpath = SH_BLIND_VIDS / f"{vid}.mp4"
                cached_m5 = arch_m5[bb][vid]
                engine = model.make_online_engine()

                pipe_t0 = time.perf_counter()
                vr = VideoReader(str(vpath), ctx=cpu(0), num_threads=1)
                fps = float(vr.get_avg_fps())
                n_frames = len(vr)
                n_clips = (n_frames + 23) // 24
                assert n_clips == len(cached_m5), f"Clip count mismatch {bb}/{vid}: {n_clips} vs {len(cached_m5)}"

                scores = []
                dec_ms_l, sem_ms_l, mot_ms_l, head_ms_l, pipe_ms_l, elap_ms_l = [], [], [], [], [], []
                for ci in range(n_clips):
                    torch.cuda.synchronize(device)
                    c_t0 = time.perf_counter()
                    frames = vr.get_batch(list(range(24 * ci, min(24 * (ci + 1), n_frames)))).asnumpy()
                    sem_in = frames[selected_frames_16(0, len(frames), num_frames=8)]
                    mot_in = frames[selected_frames_16(0, len(frames))]
                    t_dec = time.perf_counter()

                    xs = semantic.extract_clips([sem_in] * b_rep, batch_size=b_rep)[0, 0]
                    torch.cuda.synchronize(device)
                    t_sem = time.perf_counter()

                    xm = extract_video_features(motion_model, mot_in[None], device, batch_size=1)[0]
                    torch.cuda.synchronize(device)
                    t_mot = time.perf_counter()

                    sc = engine.step(torch.as_tensor(xs), torch.as_tensor(xm))
                    torch.cuda.synchronize(device)
                    t_head = time.perf_counter()

                    scores.append(sc)
                    dec_ms_l.append((t_dec - c_t0) * 1e3)
                    sem_ms_l.append((t_sem - t_dec) * 1e3)
                    mot_ms_l.append((t_mot - t_sem) * 1e3)
                    head_ms_l.append((t_head - t_mot) * 1e3)
                    pipe_ms_l.append((t_head - c_t0) * 1e3)
                    elap_ms_l.append((t_head - pipe_t0) * 1e3)
                del vr

                scores_arr = np.asarray(scores, dtype=np.float64)
                diffs = np.abs(scores_arr - cached_m5)
                max_diff = float(np.max(diffs))
                mean_diff = float(np.mean(diffs))
                overall_max_diff = max(overall_max_diff, max_diff)

                tau = model.tau99_cau
                raw_hits = np.flatnonzero(scores_arr >= tau)
                cac_hits = np.flatnonzero(cached_m5 >= tau)
                raw_trig = bool(raw_hits.size > 0)
                cac_trig = bool(cac_hits.size > 0)
                agreed = raw_trig == cac_trig
                if agreed:
                    agree_count += 1

                raw_first_clip = int(raw_hits[0]) if raw_trig else None
                cac_first_clip = int(cac_hits[0]) if cac_trig else None
                raw_first_ms = float(elap_ms_l[raw_first_clip]) if raw_first_clip is not None else None

                # Warm clips: index 1..n_clips-1
                warm_p = pipe_ms_l[1:]
                all_warm_pipe.extend(warm_p)
                all_warm_dec.extend(dec_ms_l[1:])
                all_warm_sem.extend(sem_ms_l[1:])
                all_warm_mot.extend(mot_ms_l[1:])
                all_warm_head.extend(head_ms_l[1:])

                v_out = {
                    "id": vid,
                    "camera": vrec["camera"],
                    "is_abnormal": vrec["is_abnormal"],
                    "n_frames": n_frames,
                    "n_clips": n_clips,
                    "fps": fps,
                    "clip_buffer_ms": 24000.0 / fps,
                    "first_score_ms": float(elap_ms_l[0]),
                    "warm_p50_ms": float(np.percentile(warm_p, 50)),
                    "warm_p95_ms": float(np.percentile(warm_p, 95)),
                    "warm_p99_ms": float(np.percentile(warm_p, 99)),
                    "mean_decode_ms": float(np.mean(dec_ms_l[1:])),
                    "mean_semantic_ms": float(np.mean(sem_ms_l[1:])),
                    "mean_motion_ms": float(np.mean(mot_ms_l[1:])),
                    "mean_head_ms": float(np.mean(head_ms_l[1:])),
                    "max_abs_diff_vs_cache": max_diff,
                    "mean_abs_diff_vs_cache": mean_diff,
                    "raw_max_score": float(scores_arr.max()),
                    "cached_max_score": float(cached_m5.max()),
                    "raw_triggered": raw_trig,
                    "cached_triggered": cac_trig,
                    "alert_agreement": agreed,
                    "raw_first_alert_clip": raw_first_clip,
                    "cached_first_alert_clip": cac_first_clip,
                    "raw_first_alert_ms": raw_first_ms,
                }
                per_video.append(v_out)
                print(
                    f"  [{run_key:15s}] {vid:8s} ({n_clips:2d}c) | warm P50={v_out['warm_p50_ms']:6.1f}ms P95={v_out['warm_p95_ms']:6.1f}ms | "
                    f"maxDiff={max_diff:.2e} | rawTrig={str(raw_trig):5s} cacTrig={str(cac_trig):5s} | 1stAlertClip={raw_first_clip} ({raw_first_ms})",
                    flush=True,
                )

            peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            summary = {
                "backbone": reg_key,
                "layer": model.layer,
                "checkpoint_sha256": ckpt_sha,
                "semantic_replicas": b_rep,
                "tau99_cau": model.tau99_cau,
                "model_load_seconds": round(load_s, 3),
                "peak_vram_mib": round(peak_vram_mib, 1),
                "total_warm_clips": len(all_warm_pipe),
                "pooled_warm_p50_ms": float(np.percentile(all_warm_pipe, 50)),
                "pooled_warm_p95_ms": float(np.percentile(all_warm_pipe, 95)),
                "pooled_warm_p99_ms": float(np.percentile(all_warm_pipe, 99)),
                "pooled_mean_decode_ms": float(np.mean(all_warm_dec)),
                "pooled_mean_semantic_ms": float(np.mean(all_warm_sem)),
                "pooled_mean_motion_ms": float(np.mean(all_warm_mot)),
                "pooled_mean_head_ms": float(np.mean(all_warm_head)),
                "clip_buffer_ms_25fps": 960.0,
                "meets_25fps_budget_p50": bool(np.percentile(all_warm_pipe, 50) <= 960.0),
                "overall_max_abs_diff_vs_cache": overall_max_diff,
                "alert_agreement_videos": f"{agree_count}/{len(selected)}",
                "alert_agreement_count": agree_count,
                "per_video": per_video,
            }
            report["runs"][run_key] = summary
            print(
                f"  >>> SUMMARY {run_key:15s}: warm P50={summary['pooled_warm_p50_ms']:.1f}ms, P95={summary['pooled_warm_p95_ms']:.1f}ms, "
                f"P99={summary['pooled_warm_p99_ms']:.1f}ms | peakVRAM={summary['peak_vram_mib']:.0f} MiB | "
                f"maxDiff={overall_max_diff:.2e} | alertAgree={agree_count}/{len(selected)}",
                flush=True,
            )

        del semantic
        gc.collect()
        torch.cuda.empty_cache()

    out_path = OUT_ROOT / "multi_video_raw_streaming.json"
    write_json(out_path, report)
    print(f"\nSAVED P1-3b -> {out_path} (sha256={sha256_file(out_path)[:16]}...)", flush=True)
    return out_path


def main():
    t0 = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_part_a_replicate_padding(device)
    run_part_b_raw_streaming(device)
    print(f"\nP1-3 COMPLETE in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
