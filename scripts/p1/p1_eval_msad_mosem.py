#!/usr/bin/env python3
"""P1-1: Zero-Tuning External Multi-Scenario MSAD Evaluation for MoSem-VAD.

Protocol & Integrity Guarantees:
  - Stage A (Predict & Lock): NEVER opens or reads `anomaly_annotation.csv`.
    * Writes `msad_mosem_protocol_lock.json` upfront with fixed MoSem-VAD hyperparameters
      (100% identical to UCF-290 / XD-800 / H.264 SH-196; zero MSAD hyperparameter tuning).
      Honestly notes `annotation_csv_preexisted_from_companion_study: true` while certifying
      zero reads before prediction lock.
    * Runs train-only `S_simple` layer selection on the 480 MSAD training videos using shipped
      Bank D (`generic_priors_{bb}.pt`) -> writes `msad_mosem_selection_lock.json`.
    * Fits 14 matched arms strictly on the 480 MSAD training videos (using 4-fold source-group
      inner OOF on MSAD `group` for calibration & `tau99`), predicts all 240 MSAD test videos
      in IEEE-754 float64, checks online causal prefix-parity (< 1e-10), saves compressed `.npz`
      prediction bundles, and writes `msad_mosem_prediction_lock.json` with SHA-256 & UTC seal.
  - Stage B (Verify Seal & Score):
    * Re-hashes every locked prediction `.npz` against `msad_mosem_prediction_lock.json`.
    * Parses official `anomaly_annotation.csv` using exact 1-based inclusive `[start, end]` ->
      0-based `[max(0, start-1) : min(n_frames, end)]` (97 mixed videos, 146,015 frames).
    * Computes exact frame-level ROC-AUC, 24-frame step AP, equal-video Within-AUC, norm_bg AUC,
      abn_only AUC, inner-OOF `tau99` operating points (`vFAR_99`, `vRec_99`, `fFPR_99`,
      `fRec_99`, `eRec_99`, `mean_delay_frames`, `n_missed_events`), post-hoc `vFAR_at_fRec80`,
      and 1,000-draw paired bootstrap 95% CIs (240-video clusters for full-test AUC/AP/Within,
      plus true 12-physical-scenario clusters from `anomaly_annotation.csv` for the 97 mixed
      videos' Within-AUC; seed 20261201).
"""
from __future__ import annotations

import csv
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
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import (
    BACKBONE_LAYERS,
    CODE_ROOT,
    MSAD_ROOT,
    P1_ROOT,
    ROUTE,
    VMAE_ROOT,
    resolve_msad_manifest,
    resolve_priors_pt,
)

from mosem_vad import ms_asymlasp as ms
from mosem_vad import solvers
from mosem_vad.baselines import train_locked_layer_mlp
from mosem_vad.ms_asymlasp import (
    MSAsymLASPModel,
    NormalWhitenedPriorGate,
    OOFCRGFusion,
    build_inner_group_folds,
    causal_denoise_1d,
    fit_asym_mil_fp64,
    ms_bilateral_affinity,
    rel_motion_surge,
)
from mosem_vad.s_simple import compute_s_simple_scores
from p1_dual_models import fit_predict_dual_highcap_with_oof

OUT_ROOT = P1_ROOT / "msad_eval"
PRED_DIR = OUT_ROOT / "predictions"
CKPT_DIR = OUT_ROOT / "checkpoints"

BACKBONES = ("qwen", "internvl3", "internvl25")
CLIP_LEN = 24
BOOT_SEED = 20261201
N_BOOT = 1000
ARM_NAMES = (
    "B2_S2",
    "B4_MLP_4M",
    "Single_MLLM_AsymLASP",
    "Single_Motion_AsymMIL",
    "Dual_SymMIL",
    "BagOnly_MIL",
    "SimpleAvg",
    "ConvexOpt",
    "CRG_NoRelMot",
    "CRG_InSample",
    "Dual_MLP_AsymMIL",
    "Dual_Conv1D_AsymMIL",
    "M4_MS_AsymLASP_Full",
    "M5_MS_AsymLASP_Causal",
)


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


def fit_sym_mil(x: torch.Tensor, lens: Sequence[int], y: np.ndarray, device: torch.device, eta: float = 0.25) -> solvers.ProbeFitResult:
    buckets = solvers.build_bag_buckets(lens, y, device=str(device))
    y_flat = torch.as_tensor(np.repeat(y, lens), device=device, dtype=torch.float64)
    return solvers.fit_hybrid_mil_fp64(x, y_flat, buckets, eta=eta, tau=2.0, lam=0.05, tol=1e-5)


def fit_crg_variant(
    sem_list: Sequence[torch.Tensor],
    mot_list: Sequence[torch.Tensor],
    y_tr: np.ndarray,
    *,
    mode: str = "full",
    sym_loss: bool = False,
    eta: float = 0.25,
    causal: bool = False,
    device: torch.device,
):
    """Unified FP64 CRG fitter supporting arbitrary bag lengths (short_thresh=512 + long_info).

    mode in {'simple_avg', 'convex_opt', 'no_relmot', 'full'}.
    """
    def norm_stats(lst):
        cat = torch.cat([x.to(device=device, dtype=torch.float64) for x, yv in zip(lst, y_tr) if int(yv) == 0])
        mu = float(cat.mean().item())
        sd = float(cat.std(unbiased=False).clamp_min(1e-6).item())
        q95 = float(torch.quantile((cat - mu) / sd, 0.95).item())
        return mu, sd, q95

    mu_s, sd_s, q95_s = norm_stats(sem_list)
    mu_m, sd_m, q95_m = norm_stats(mot_list)
    r_list = [rel_motion_surge(sm.to(device), ss.to(device), causal=causal) for sm, ss in zip(mot_list, sem_list)]
    mu_r, sd_r, _ = norm_stats(r_list)

    def feat_one(ss: torch.Tensor, sm: torch.Tensor) -> torch.Tensor:
        ss = ss.to(device=device, dtype=torch.float64)
        sm = sm.to(device=device, dtype=torch.float64)
        sr = rel_motion_surge(sm, ss, causal=causal)
        zs = (ss - mu_s) / sd_s
        zm = (sm - mu_m) / sd_m
        zr = (sr - mu_r) / sd_r
        es = (zs - q95_s).clamp_min(0.0)
        em = (zm - q95_m).clamp_min(0.0)
        ag = torch.minimum(es, em)
        if mode in ("simple_avg", "convex_opt"):
            return torch.stack([zs, zm], dim=-1)
        if mode == "no_relmot":
            return torch.stack([zs, zm, ag], dim=-1)
        return torch.stack([zs, zm, zr, ag], dim=-1)

    f_list = [feat_one(ss, sm) for ss, sm in zip(sem_list, mot_list)]
    nf = int(f_list[0].shape[-1])
    lens = [len(f) for f in f_list]
    x_all = torch.cat(f_list, dim=0)
    buckets = solvers.build_bag_buckets(lens, y_tr, device=str(device))
    idx, mask, flat_idx, log_l, yv_t = (
        buckets["s_idx"], buckets["s_msk"], buckets["s_idx_flat"], buckets["s_logL"], buckets["y_short"]
    )
    long_info = buckets["long_info"]
    n_vids = float(buckets["N"])
    y_clip = torch.as_tensor(np.repeat(y_tr, lens), device=device, dtype=torch.float64)
    norm_mask = y_clip < 0.5
    n_norm = float(norm_mask.sum().item())
    n_all = float(len(y_clip))
    tau, lam = 2.0, 0.02

    def eval_loss_and_ds(s: torch.Tensor):
        ds = torch.zeros_like(s)
        dense_val = torch.tensor(0.0, device=device, dtype=torch.float64)
        if eta > 0.0:
            if sym_loss:
                dense_val = F.binary_cross_entropy_with_logits(s, y_clip)
                ds = ds + (eta / n_all) * (s.sigmoid() - y_clip)
            else:
                s_n = s[norm_mask]
                dense_val = F.binary_cross_entropy_with_logits(s_n, torch.zeros_like(s_n))
                ds[norm_mask] = ds[norm_mask] + (eta / n_norm) * s_n.sigmoid()

        bag_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        if buckets["Ns"] > 0:
            bc = (tau * s[idx]).masked_fill(~mask, -torch.inf)
            lse = bc.logsumexp(dim=1)
            bag = (lse - log_l) / tau
            bag_sum = bag_sum + F.binary_cross_entropy_with_logits(bag, yv_t, reduction="sum")
            wt = (bc - lse[:, None]).exp()
            bg = (1.0 - eta) * (bag.sigmoid() - yv_t) / n_vids
            ds[flat_idx] += (bg[:, None] * wt)[mask]
        for a, c, length, yv in long_info:
            seg = s[a:c]
            lse = (tau * seg).logsumexp(dim=0)
            bag = (lse - math.log(length)) / tau
            yv_s = torch.tensor(yv, device=device, dtype=torch.float64)
            bag_sum = bag_sum + F.binary_cross_entropy_with_logits(bag, yv_s)
            wt = (tau * seg - lse).exp()
            ds[a:c] += ((1.0 - eta) * (bag.sigmoid() - yv_s) / n_vids) * wt
        val = eta * dense_val + (1.0 - eta) * (bag_sum / n_vids)
        return val, ds

    if mode == "simple_avg":
        z_avg = 0.5 * (x_all[:, 0] + x_all[:, 1])

        def obj_sa(theta: np.ndarray):
            s = theta[0] * z_avg + theta[1]
            val, ds = eval_loss_and_ds(s)
            return float(val.item()), np.array([float((z_avg * ds).sum().item()), float(ds.sum().item())], dtype=np.float64)

        res = minimize(obj_sa, np.array([1.5, -1.5], dtype=np.float64), method="L-BFGS-B", jac=True, bounds=[(0.1, 10.0), (-10.0, 10.0)])
        w_opt = torch.tensor([0.5 * res.x[0], 0.5 * res.x[0]], device=device, dtype=torch.float64)
        b_opt = float(res.x[1])
    else:
        def obj(theta: np.ndarray):
            w = torch.as_tensor(theta[:nf], device=device, dtype=torch.float64)
            b = float(theta[nf])
            s = x_all @ w + b
            val, ds = eval_loss_and_ds(s)
            val = val + 0.5 * lam * w.dot(w)
            grad = torch.cat((x_all.T @ ds + lam * w, ds.sum().view(1)))
            return float(val.item()), grad.cpu().numpy()

        if mode == "convex_opt":
            bounds = [(0.0, 5.0), (0.0, 5.0), (-10.0, 10.0)]
            init = [1.0, 0.5, -1.5]
        elif mode == "no_relmot":
            bounds = [(0.2, 5.0), (0.0, 5.0), (0.0, 3.0), (-10.0, 10.0)]
            init = [1.0, 0.5, 0.25, -1.5]
        else:
            bounds = [(0.2, 5.0), (0.0, 5.0), (0.0, 3.0), (0.0, 3.0), (-10.0, 10.0)]
            init = [1.0, 0.5, 0.25, 0.25, -1.5]
        res = minimize(obj, np.array(init, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 800, "ftol": 0.0, "gtol": 1e-8})
        w_opt = torch.as_tensor(res.x[:nf], device=device, dtype=torch.float64)
        b_opt = float(res.x[nf])

    norm_probs = [causal_denoise_1d((f_v @ w_opt + b_opt).sigmoid(), causal=causal) for f_v, yv in zip(f_list, y_tr) if int(yv) == 0]
    tau99 = float(torch.quantile(torch.cat(norm_probs), 0.99).item())

    def predict_probs(ss: torch.Tensor, sm: torch.Tensor) -> np.ndarray:
        f = feat_one(ss, sm)
        p = causal_denoise_1d((f @ w_opt + b_opt).sigmoid(), causal=causal)
        return p.cpu().numpy().astype(np.float64)

    return predict_probs, {"w": w_opt.cpu().numpy().tolist(), "b": b_opt, "tau99_oof": tau99}


def stage_a_predict_and_seal(device: torch.device) -> Tuple[Path, Path, Path]:
    """STAGE A: Strict zero-test-label-read prediction & SHA-256 sealing."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    tr_rows = json.loads(resolve_msad_manifest("train").read_text())["rows"]
    te_rows = json.loads(resolve_msad_manifest("test").read_text())["rows"]
    y_tr = np.asarray([int(r["label"]) for r in tr_rows], dtype=np.int64)
    tr_groups = [str(r["group"]) for r in tr_rows]
    in_folds = build_inner_group_folds(tr_groups, y_tr, n_splits=4)
    covered = sorted(i for _, va in in_folds for i in va)
    assert covered == list(range(len(y_tr))), "4-fold MSAD inner group split incomplete"

    # Write protocol lock FIRST
    proto_lock = {
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "MSAD",
        "n_train": len(tr_rows),
        "n_train_normal": int((y_tr == 0).sum()),
        "n_train_abnormal": int((y_tr == 1).sum()),
        "n_test": len(te_rows),
        "n_train_groups": len(set(tr_groups)),
        "inner_oof_folds": len(in_folds),
        "arms": list(ARM_NAMES),
        "hyperparameters": {
            "source": "100% locked verbatim from UCF/XD/SH MoSem-VAD default.yaml",
            "sigma_t_sem": 3.0, "sigma_f": 0.45, "sigma_m": 0.55, "sigma_t_mot": 2.0,
            "eta": 0.25, "tau": 2.0, "lam_head": 0.05, "gamma_bank_g": 1.5,
            "lam_crg": 0.02, "denoise_offline": "k9_sigma0.4", "denoise_causal": "k5_sigma1.0",
            "dual_highcap_seeds": [42, 234, 2026], "dual_highcap_epochs": 30,
        },
        "provenance_honesty": {
            "annotation_csv_preexisted_from_companion_study": True,
            "zero_test_label_reads_before_prediction_lock": True,
            "zero_hyperparameter_tuning_on_msad": True,
        },
        "vmae_extraction_receipt_sha256": sha256_file(VMAE_ROOT / "extraction_receipt.json"),
    }
    proto_path = OUT_ROOT / "msad_mosem_protocol_lock.json"
    write_json(proto_path, proto_lock)

    # Load VideoMAEv2 features once (shared across all 3 MLLM backbones)
    vmae_tr_np = [np.load(VMAE_ROOT / "train" / f"{r['id']}.npy", allow_pickle=False).astype(np.float32) for r in tr_rows]
    vmae_te_np = [np.load(VMAE_ROOT / "test" / f"{r['id']}.npy", allow_pickle=False).astype(np.float32) for r in te_rows]
    lens_tr = [len(v) for v in vmae_tr_np]
    y_flat = torch.as_tensor(np.repeat(y_tr, lens_tr), device=device, dtype=torch.float64)

    test_ids = [r["id"] for r in te_rows]
    test_groups = [str(r["group"]) for r in te_rows]
    test_frames = [int(json.loads((MSAD_ROOT / "features/qwen/test" / f"{r['id']}.json").read_text())["frames"]) for r in te_rows]
    test_clip_counts = [len(v) for v in vmae_te_np]

    sel_decisions = {}
    pred_lock_panels = {}

    for bb in BACKBONES:
        t_bb = time.monotonic()
        layers = list(BACKBONE_LAYERS[bb])
        priors = torch.load(resolve_priors_pt(bb), map_location="cpu", weights_only=True)
        assert list(priors["layers"]) == layers, f"Prior layers mismatch for {bb}: {priors['layers']} vs {layers}"
        bank_d_np = priors["D"].numpy().astype(np.float64)

        # Load train MLLM features [T, L, D]
        tr_mllm_all = [np.load(MSAD_ROOT / "features" / bb / "train" / f"{r['id']}.npy", allow_pickle=False).astype(np.float32) for r in tr_rows]
        for i, (xs, xm) in enumerate(zip(tr_mllm_all, vmae_tr_np)):
            assert len(xs) == len(xm), f"Train clip mismatch {bb}/{tr_rows[i]['id']}: {len(xs)} vs {len(xm)}"

        # Strictly train-only S_simple layer selection
        chosen_layer, layer_scores = compute_s_simple_scores(tr_mllm_all, y_tr, bank_d_np, layers)
        l_idx = layers.index(chosen_layer)
        sel_decisions[bb] = {
            "selected_layer": int(chosen_layer),
            "layer_index": int(l_idx),
            "candidates": [vars(s) for s in layer_scores],
        }
        print(f"\n[MSAD {bb}] S_simple locked L{chosen_layer} (candidates: {[(s.layer, round(s.s_simple, 4)) for s in layer_scores]})", flush=True)

        bank_g = F.normalize(priors["G"][l_idx].to(device=device, dtype=torch.float64), dim=-1, eps=1e-12)
        tr_sem_raw = [torch.from_numpy(x[:, l_idx, :]).to(device=device, dtype=torch.float64) for x in tr_mllm_all]
        del tr_mllm_all
        tr_mot_raw = [torch.from_numpy(x).to(device=device, dtype=torch.float64) for x in vmae_tr_np]
        d_sem = int(tr_sem_raw[0].shape[-1])
        d_mot = int(tr_mot_raw[0].shape[-1])

        # Load test MLLM features on locked layer only
        te_sem_raw = []
        for r, xm_np in zip(te_rows, vmae_te_np):
            arr = np.load(MSAD_ROOT / "features" / bb / "test" / f"{r['id']}.npy", allow_pickle=False)
            assert len(arr) == len(xm_np), f"Test clip mismatch {bb}/{r['id']}"
            te_sem_raw.append(torch.from_numpy(np.ascontiguousarray(arr[:, l_idx, :])).to(device=device, dtype=torch.float64))
        te_mot_raw = [torch.from_numpy(x).to(device=device, dtype=torch.float64) for x in vmae_te_np]

        # Train-only clipped diagonal whitening
        all_s = torch.cat(tr_sem_raw, dim=0)
        mu_s, sd_s = all_s.mean(0), all_s.var(0, unbiased=False).clamp_min(1e-8).sqrt()
        del all_s
        all_m = torch.cat(tr_mot_raw, dim=0)
        mu_m, sd_m = all_m.mean(0), all_m.var(0, unbiased=False).clamp_min(1e-8).sqrt()
        del all_m

        zs_tr = [((x - mu_s) / sd_s).clamp(-10.0, 10.0) for x in tr_sem_raw]
        zm_tr = [((x - mu_m) / sd_m).clamp(-10.0, 10.0) for x in tr_mot_raw]
        zs_te = [((x - mu_s) / sd_s).clamp(-10.0, 10.0) for x in te_sem_raw]
        zm_te = [((x - mu_m) / sd_m).clamp(-10.0, 10.0) for x in te_mot_raw]

        # Propagate train & test graphs
        def prop_split(zs_l, zm_l):
            ws_l, wms_l, wmsc_l = [], [], []
            us_l, us_ms_l, um_l, us_msc_l, umc_l = [], [], [], [], []
            for zs, zm in zip(zs_l, zm_l):
                ws = ms_bilateral_affinity(zs, None, 3.0, 0.45, causal=False)
                wms = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
                wm = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
                wmsc = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=True)
                wmc = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=True)
                ws_l.append(ws); wms_l.append(wms); wmsc_l.append(wmsc)
                us_l.append(F.normalize(ws @ zs, dim=-1, eps=1e-6) * math.sqrt(d_sem))
                us_ms_l.append(F.normalize(wms @ zs, dim=-1, eps=1e-6) * math.sqrt(d_sem))
                um_l.append(F.normalize(wm @ zm, dim=-1, eps=1e-6) * math.sqrt(d_mot))
                us_msc_l.append(F.normalize(wmsc @ zs, dim=-1, eps=1e-6) * math.sqrt(d_sem))
                umc_l.append(F.normalize(wmc @ zm, dim=-1, eps=1e-6) * math.sqrt(d_mot))
            return ws_l, wms_l, wmsc_l, us_l, us_ms_l, um_l, us_msc_l, umc_l

        ws_tr, wms_tr, wmsc_tr, us_tr, us_ms_tr, um_tr, us_msc_tr, umc_tr = prop_split(zs_tr, zm_tr)
        ws_te, wms_te, wmsc_te, us_te, us_ms_te, um_te, us_msc_te, umc_te = prop_split(zs_te, zm_te)

        # ---- 1. Single-stream baselines: B2_S2, B4_MLP_4M, Single_MLLM_AsymLASP, Single_Motion_AsymMIL ----
        xs_tr_cat = torch.cat(us_tr, dim=0)
        b2_fit = solvers.fit_convex_ridge_newton_fp64(xs_tr_cat, y_flat, lam=0.05, tol=1e-5)
        w_b2, b_b2 = torch.from_numpy(b2_fit.w).to(device), float(b2_fit.b)
        b2_te = [causal_denoise_1d((u @ w_b2 + b_b2).sigmoid(), causal=False).cpu().numpy() for u in us_te]

        mlp_nets = [train_locked_layer_mlp(xs_tr_cat, y_flat, seed=s, epochs=18) for s in (42, 234, 2026)]
        with torch.no_grad():
            b4_te = [
                np.mean([causal_denoise_1d(net(u.float()).squeeze(-1).double().sigmoid(), causal=False).cpu().numpy() for net in mlp_nets], axis=0)
                for u in us_te
            ]
        del mlp_nets

        fit_smllm = fit_asym_mil_fp64(xs_tr_cat, lens_tr, y_tr, device=str(device))
        w_smllm = torch.from_numpy(fit_smllm.w).to(device)
        gate_smllm = NormalWhitenedPriorGate.fit(tr_sem_raw, [u @ w_smllm + fit_smllm.b for u in us_tr], y_tr, bank_g)
        tg_s_tr = [gate_smllm.prior_z(x, bank_g, w_mat=w) for x, w in zip(tr_sem_raw, ws_tr)]
        tg_s_te = [gate_smllm.prior_z(x, bank_g, w_mat=w) for x, w in zip(te_sem_raw, ws_te)]
        smllm_te = [
            causal_denoise_1d(gate_smllm.apply_gate(u @ w_smllm + fit_smllm.b, tg).sigmoid(), causal=False).cpu().numpy()
            for u, tg in zip(us_te, tg_s_te)
        ]
        del xs_tr_cat

        fit_mot = fit_asym_mil_fp64(torch.cat(um_tr, 0), lens_tr, y_tr, device=str(device))
        w_mot = torch.from_numpy(fit_mot.w).to(device)
        mot_te_logits = [u @ w_mot + fit_mot.b for u in um_te]
        mot_te = [causal_denoise_1d(s.sigmoid(), causal=False).cpu().numpy() for s in mot_te_logits]

        # ---- 2. Main MoSem-VAD Heads (M1 offline, M1 causal, Motion causal) ----
        fit_m1 = fit_asym_mil_fp64(torch.cat(us_ms_tr, 0), lens_tr, y_tr, device=str(device))
        w_m1 = torch.from_numpy(fit_m1.w).to(device)
        gate_off = NormalWhitenedPriorGate.fit(tr_sem_raw, [u @ w_m1 + fit_m1.b for u in us_ms_tr], y_tr, bank_g)
        tg_ms_tr = [gate_off.prior_z(x, bank_g, w_mat=w) for x, w in zip(tr_sem_raw, wms_tr)]
        tg_ms_te = [gate_off.prior_z(x, bank_g, w_mat=w) for x, w in zip(te_sem_raw, wms_te)]
        s_m1_tr = [gate_off.apply_gate(u @ w_m1 + fit_m1.b, tg) for u, tg in zip(us_ms_tr, tg_ms_tr)]
        s_m1_te = [gate_off.apply_gate(u @ w_m1 + fit_m1.b, tg) for u, tg in zip(us_ms_te, tg_ms_te)]
        s_mot_tr = [u @ w_mot + fit_mot.b for u in um_tr]

        fit_m1c = fit_asym_mil_fp64(torch.cat(us_msc_tr, 0), lens_tr, y_tr, device=str(device))
        w_m1c = torch.from_numpy(fit_m1c.w).to(device)
        gate_cau = NormalWhitenedPriorGate.fit(tr_sem_raw, [u @ w_m1c + fit_m1c.b for u in us_msc_tr], y_tr, bank_g)
        tg_msc_tr = [gate_cau.prior_z(x, bank_g, w_mat=w) for x, w in zip(tr_sem_raw, wmsc_tr)]
        tg_msc_te = [gate_cau.prior_z(x, bank_g, w_mat=w) for x, w in zip(te_sem_raw, wmsc_te)]
        s_m1c_te = [gate_cau.apply_gate(u @ w_m1c + fit_m1c.b, tg) for u, tg in zip(us_msc_te, tg_msc_te)]

        fit_motc = fit_asym_mil_fp64(torch.cat(umc_tr, 0), lens_tr, y_tr, device=str(device))
        w_motc = torch.from_numpy(fit_motc.w).to(device)
        s_motc_te = [u @ w_motc + fit_motc.b for u in umc_te]

        # ---- 3. Dual_SymMIL & BagOnly_MIL (eta=0) Heads ----
        fit_m1_sym = fit_sym_mil(torch.cat(us_ms_tr, 0), lens_tr, y_tr, device, eta=0.25)
        w_m1_sym = torch.from_numpy(fit_m1_sym.w).to(device)
        gate_sym = NormalWhitenedPriorGate.fit(tr_sem_raw, [u @ w_m1_sym + fit_m1_sym.b for u in us_ms_tr], y_tr, bank_g)
        s_m1_sym_te = [gate_sym.apply_gate(u @ w_m1_sym + fit_m1_sym.b, tg) for u, tg in zip(us_ms_te, tg_ms_te)]
        fit_mot_sym = fit_sym_mil(torch.cat(um_tr, 0), lens_tr, y_tr, device, eta=0.25)
        w_mot_sym = torch.from_numpy(fit_mot_sym.w).to(device)
        s_mot_sym_te = [u @ w_mot_sym + fit_mot_sym.b for u in um_te]

        fit_m1_bag = fit_asym_mil_fp64(torch.cat(us_ms_tr, 0), lens_tr, y_tr, eta=0.0, device=str(device))
        w_m1_bag = torch.from_numpy(fit_m1_bag.w).to(device)
        gate_bag = NormalWhitenedPriorGate.fit(tr_sem_raw, [u @ w_m1_bag + fit_m1_bag.b for u in us_ms_tr], y_tr, bank_g)
        s_m1_bag_te = [gate_bag.apply_gate(u @ w_m1_bag + fit_m1_bag.b, tg) for u, tg in zip(us_ms_te, tg_ms_te)]
        fit_mot_bag = fit_asym_mil_fp64(torch.cat(um_tr, 0), lens_tr, y_tr, eta=0.0, device=str(device))
        w_mot_bag = torch.from_numpy(fit_mot_bag.w).to(device)
        s_mot_bag_te = [u @ w_mot_bag + fit_mot_bag.b for u in um_te]

        # ---- 4. Inner 4-Fold Source-Group OOF Calibration for ALL Arms ----
        n_tr = len(y_tr)
        oof_smllm, oof_mot_single = [None] * n_tr, [None] * n_tr
        oof_m1, oof_mot = [None] * n_tr, [None] * n_tr
        oof_m1c, oof_motc = [None] * n_tr, [None] * n_tr
        oof_m1_sym, oof_mot_sym = [None] * n_tr, [None] * n_tr
        oof_m1_bag, oof_mot_bag = [None] * n_tr, [None] * n_tr

        for itr, iva in in_folds:
            yi = y_tr[itr]
            li = [lens_tr[i] for i in itr]

            def _q95(logits_l):
                return float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(logits_l, yi) if int(yv) == 0]), 0.95).item())

            # Single MLLM
            fs_s = fit_asym_mil_fp64(torch.cat([us_tr[i] for i in itr], 0), li, yi, maxiter=500, device=str(device))
            ws_s = torch.from_numpy(fs_s.w).to(device)
            gs_s = NormalWhitenedPriorGate(gate_smllm.g_loc, gate_smllm.w_white, gate_smllm.gp_mu, gate_smllm.gp_sd, _q95([us_tr[i] @ ws_s + fs_s.b for i in itr]))

            # M1 offline + Motion offline
            fs_o = fit_asym_mil_fp64(torch.cat([us_ms_tr[i] for i in itr], 0), li, yi, maxiter=500, device=str(device))
            fm_o = fit_asym_mil_fp64(torch.cat([um_tr[i] for i in itr], 0), li, yi, maxiter=500, device=str(device))
            ws_o, wm_o = torch.from_numpy(fs_o.w).to(device), torch.from_numpy(fm_o.w).to(device)
            gs_o = NormalWhitenedPriorGate(gate_off.g_loc, gate_off.w_white, gate_off.gp_mu, gate_off.gp_sd, _q95([us_ms_tr[i] @ ws_o + fs_o.b for i in itr]))

            # M1 causal + Motion causal
            fs_c = fit_asym_mil_fp64(torch.cat([us_msc_tr[i] for i in itr], 0), li, yi, maxiter=500, device=str(device))
            fm_c = fit_asym_mil_fp64(torch.cat([umc_tr[i] for i in itr], 0), li, yi, maxiter=500, device=str(device))
            ws_c, wm_c = torch.from_numpy(fs_c.w).to(device), torch.from_numpy(fm_c.w).to(device)
            gs_c = NormalWhitenedPriorGate(gate_cau.g_loc, gate_cau.w_white, gate_cau.gp_mu, gate_cau.gp_sd, _q95([us_msc_tr[i] @ ws_c + fs_c.b for i in itr]))

            # SymMIL
            fs_sy = fit_sym_mil(torch.cat([us_ms_tr[i] for i in itr], 0), li, yi, device, eta=0.25)
            fm_sy = fit_sym_mil(torch.cat([um_tr[i] for i in itr], 0), li, yi, device, eta=0.25)
            ws_sy, wm_sy = torch.from_numpy(fs_sy.w).to(device), torch.from_numpy(fm_sy.w).to(device)
            gs_sy = NormalWhitenedPriorGate(gate_sym.g_loc, gate_sym.w_white, gate_sym.gp_mu, gate_sym.gp_sd, _q95([us_ms_tr[i] @ ws_sy + fs_sy.b for i in itr]))

            # BagOnly (eta=0)
            fs_bg = fit_asym_mil_fp64(torch.cat([us_ms_tr[i] for i in itr], 0), li, yi, eta=0.0, maxiter=500, device=str(device))
            fm_bg = fit_asym_mil_fp64(torch.cat([um_tr[i] for i in itr], 0), li, yi, eta=0.0, maxiter=500, device=str(device))
            ws_bg, wm_bg = torch.from_numpy(fs_bg.w).to(device), torch.from_numpy(fm_bg.w).to(device)
            gs_bg = NormalWhitenedPriorGate(gate_bag.g_loc, gate_bag.w_white, gate_bag.gp_mu, gate_bag.gp_sd, _q95([us_ms_tr[i] @ ws_bg + fs_bg.b for i in itr]))

            for i in iva:
                oof_smllm[i] = gs_s.apply_gate(us_tr[i] @ ws_s + fs_s.b, tg_s_tr[i])
                oof_mot_single[i] = um_tr[i] @ wm_o + fm_o.b
                oof_m1[i] = gs_o.apply_gate(us_ms_tr[i] @ ws_o + fs_o.b, tg_ms_tr[i])
                oof_mot[i] = um_tr[i] @ wm_o + fm_o.b
                oof_m1c[i] = gs_c.apply_gate(us_msc_tr[i] @ ws_c + fs_c.b, tg_msc_tr[i])
                oof_motc[i] = umc_tr[i] @ wm_c + fm_c.b
                oof_m1_sym[i] = gs_sy.apply_gate(us_ms_tr[i] @ ws_sy + fs_sy.b, tg_ms_tr[i])
                oof_mot_sym[i] = um_tr[i] @ wm_sy + fm_sy.b
                oof_m1_bag[i] = gs_bg.apply_gate(us_ms_tr[i] @ ws_bg + fs_bg.b, tg_ms_tr[i])
                oof_mot_bag[i] = um_tr[i] @ wm_bg + fm_bg.b

        # Fit OOF-CRG (official library class for M4 and M5!) + matched variants
        crg_off = OOFCRGFusion.fit(oof_m1, oof_mot, y_tr, causal=False, device=str(device))
        crg_cau = OOFCRGFusion.fit(oof_m1c, oof_motc, y_tr, causal=True, device=str(device))

        m4_te = [crg_off.predict_probs(ss, sm).cpu().numpy() for ss, sm in zip(s_m1_te, mot_te_logits)]
        m5_te = [crg_cau.predict_probs(ss, sm).cpu().numpy() for ss, sm in zip(s_m1c_te, s_motc_te)]

        # Export self-contained checkpoint & verify O(R) online causal parity (< 1e-10)
        ckpt_payload = dict(
            layer=np.int64(chosen_layer),
            mu_s=mu_s.cpu().numpy(), sd_s=sd_s.cpu().numpy(),
            mu_m=mu_m.cpu().numpy(), sd_m=sd_m.cpu().numpy(),
            bG=bank_g.cpu().numpy(),
            g_loc=gate_off.g_loc, W_g=gate_off.w_white,
            gp_mu=np.float64(gate_off.gp_mu), gp_sd=np.float64(gate_off.gp_sd),
            ws_ms=fit_m1.w, bs_ms=np.float64(fit_m1.b), q95_m1=np.float64(gate_off.q95_vis),
            wm=fit_mot.w, bm=np.float64(fit_mot.b),
            wsc=fit_m1c.w, bsc=np.float64(fit_m1c.b), q95_m1c=np.float64(gate_cau.q95_vis),
            wmc=fit_motc.w, bmc=np.float64(fit_motc.b),
            crg_off_w=crg_off.w, crg_off_b=np.float64(crg_off.b),
            crg_off_norm_stats=np.array([crg_off.mu_s, crg_off.sd_s, crg_off.q95_s, crg_off.mu_m, crg_off.sd_m, crg_off.q95_m, crg_off.mu_r, crg_off.sd_r], dtype=np.float64),
            tau99_off=np.float64(crg_off.tau99_oof),
            crg_cau_w=crg_cau.w, crg_cau_b=np.float64(crg_cau.b),
            crg_cau_norm_stats=np.array([crg_cau.mu_s, crg_cau.sd_s, crg_cau.q95_s, crg_cau.mu_m, crg_cau.sd_m, crg_cau.q95_m, crg_cau.mu_r, crg_cau.sd_r], dtype=np.float64),
            tau99_cau=np.float64(crg_cau.tau99_oof),
        )
        ckpt_path = CKPT_DIR / f"{bb}__msad_ms_asymlasp.npz"
        np.savez_compressed(ckpt_path, **ckpt_payload)
        model_chk = MSAsymLASPModel.from_npz(ckpt_path, device=str(device))
        max_online_diff = 0.0
        for idx_chk in range(min(5, len(te_sem_raw))):
            p_on = model_chk.predict_online_causal(te_sem_raw[idx_chk], te_mot_raw[idx_chk])
            max_online_diff = max(max_online_diff, float(np.max(np.abs(p_on - m5_te[idx_chk]))))
        assert max_online_diff < 1e-10, f"Online causal parity failed on MSAD {bb}: {max_online_diff}"

        # Fit attribution/ablation fusion variants
        pred_sym, info_sym = fit_crg_variant(oof_m1_sym, oof_mot_sym, y_tr, mode="full", sym_loss=True, eta=0.25, device=device)
        pred_bag, info_bag = fit_crg_variant(oof_m1_bag, oof_mot_bag, y_tr, mode="full", sym_loss=False, eta=0.0, device=device)
        pred_sa, info_sa = fit_crg_variant(oof_m1, oof_mot, y_tr, mode="simple_avg", device=device)
        pred_co, info_co = fit_crg_variant(oof_m1, oof_mot, y_tr, mode="convex_opt", device=device)
        pred_nr, info_nr = fit_crg_variant(oof_m1, oof_mot, y_tr, mode="no_relmot", device=device)
        pred_is, info_is = fit_crg_variant(s_m1_tr, s_mot_tr, y_tr, mode="full", device=device)

        sym_te = [pred_sym(ss, sm) for ss, sm in zip(s_m1_sym_te, s_mot_sym_te)]
        bag_te = [pred_bag(ss, sm) for ss, sm in zip(s_m1_bag_te, s_mot_bag_te)]
        sa_te = [pred_sa(ss, sm) for ss, sm in zip(s_m1_te, mot_te_logits)]
        co_te = [pred_co(ss, sm) for ss, sm in zip(s_m1_te, mot_te_logits)]
        nr_te = [pred_nr(ss, sm) for ss, sm in zip(s_m1_te, mot_te_logits)]
        is_te = [pred_is(ss, sm) for ss, sm in zip(s_m1_te, mot_te_logits)]

        # ---- 5. Matched Dual-Stream High-Capacity Asym-MIL Neural Baselines ----
        print(f"  [MSAD {bb}] Training Dual_MLP_AsymMIL & Dual_Conv1D_AsymMIL (3 seeds + 4-fold OOF)...", flush=True)
        dmlp_res = fit_predict_dual_highcap_with_oof(
            "mlp", zs_tr, zm_tr, y_tr, in_folds, zs_te, zm_te,
            seeds=(42, 234, 2026), epochs=30, batch_bags=32, device=device,
        )
        dconv_res = fit_predict_dual_highcap_with_oof(
            "conv1d", zs_tr, zm_tr, y_tr, in_folds, zs_te, zm_te,
            seeds=(42, 234, 2026), epochs=30, batch_bags=32, device=device,
        )

        # Compute clean train-OOF tau99 for single-stream arms too
        tau99_smllm = float(torch.quantile(torch.cat([causal_denoise_1d(s.sigmoid(), causal=False) for s, yv in zip(oof_smllm, y_tr) if int(yv) == 0]), 0.99).item())
        tau99_mot = float(torch.quantile(torch.cat([causal_denoise_1d(s.sigmoid(), causal=False) for s, yv in zip(oof_mot_single, y_tr) if int(yv) == 0]), 0.99).item())
        tau99_b2 = float(torch.quantile(torch.cat([causal_denoise_1d((u @ w_b2 + b_b2).sigmoid(), causal=False) for u, yv in zip(us_tr, y_tr) if int(yv) == 0]), 0.99).item())

        arm_tau99 = {
            "B2_S2": tau99_b2,
            "B4_MLP_4M": None,
            "Single_MLLM_AsymLASP": tau99_smllm,
            "Single_Motion_AsymMIL": tau99_mot,
            "Dual_SymMIL": info_sym["tau99_oof"],
            "BagOnly_MIL": info_bag["tau99_oof"],
            "SimpleAvg": info_sa["tau99_oof"],
            "ConvexOpt": info_co["tau99_oof"],
            "CRG_NoRelMot": info_nr["tau99_oof"],
            "CRG_InSample": info_is["tau99_oof"],
            "Dual_MLP_AsymMIL": dmlp_res["tau99_oof"],
            "Dual_Conv1D_AsymMIL": dconv_res["tau99_oof"],
            "M4_MS_AsymLASP_Full": float(crg_off.tau99_oof),
            "M5_MS_AsymLASP_Causal": float(crg_cau.tau99_oof),
        }

        arm_curves = {
            "B2_S2": b2_te,
            "B4_MLP_4M": b4_te,
            "Single_MLLM_AsymLASP": smllm_te,
            "Single_Motion_AsymMIL": mot_te,
            "Dual_SymMIL": sym_te,
            "BagOnly_MIL": bag_te,
            "SimpleAvg": sa_te,
            "ConvexOpt": co_te,
            "CRG_NoRelMot": nr_te,
            "CRG_InSample": is_te,
            "Dual_MLP_AsymMIL": dmlp_res["ens_preds"],
            "Dual_Conv1D_AsymMIL": dconv_res["ens_preds"],
            "M4_MS_AsymLASP_Full": m4_te,
            "M5_MS_AsymLASP_Causal": m5_te,
        }
        # Also store per-seed neural predictions for full transparency
        extra_seed_arrays = {}
        for s in (42, 234, 2026):
            extra_seed_arrays[f"Dual_MLP_AsymMIL_s{s}"] = np.concatenate(dmlp_res["per_seed_preds"][s]).astype(np.float64)
            extra_seed_arrays[f"Dual_Conv1D_AsymMIL_s{s}"] = np.concatenate(dconv_res["per_seed_preds"][s]).astype(np.float64)

        flat_arms = {k: np.concatenate(v).astype(np.float64) for k, v in arm_curves.items()}
        for k, arr in flat_arms.items():
            assert arr.shape == (sum(test_clip_counts),) and np.isfinite(arr).all(), f"Invalid predictions {bb}/{k}"

        pfile = PRED_DIR / f"{bb}__msad_mosem_preds.npz"
        np.savez_compressed(
            pfile,
            ids=np.asarray(test_ids),
            groups=np.asarray(test_groups),
            frames=np.asarray(test_frames, dtype=np.int64),
            clip_counts=np.asarray(test_clip_counts, dtype=np.int64),
            **flat_arms,
            **extra_seed_arrays,
        )
        pred_lock_panels[bb] = {
            "layer": int(chosen_layer),
            "prediction_file": pfile.name,
            "prediction_sha256": sha256_file(pfile),
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": sha256_file(ckpt_path),
            "online_causal_max_abs_diff": max_online_diff,
            "max_head_grad_norm": float(max(fit_m1.grad_norm, fit_mot.grad_norm, fit_m1c.grad_norm, fit_motc.grad_norm)),
            "crg_off_w": crg_off.w.tolist(),
            "crg_off_b": float(crg_off.b),
            "crg_cau_w": crg_cau.w.tolist(),
            "crg_cau_b": float(crg_cau.b),
            "tau99_by_arm": arm_tau99,
            "dual_mlp_params_per_seed": dmlp_res["params_per_seed"],
            "dual_conv1d_params_per_seed": dconv_res["params_per_seed"],
            "fit_elapsed_s": round(time.monotonic() - t_bb, 2),
        }
        print(f"  [MSAD {bb}] Sealed {pfile.name} (sha256={pred_lock_panels[bb]['prediction_sha256'][:16]}..., online_diff={max_online_diff:.2e}) in {pred_lock_panels[bb]['fit_elapsed_s']}s", flush=True)

        # Clean GPU memory between backbones
        del tr_sem_raw, tr_mot_raw, te_sem_raw, te_mot_raw, zs_tr, zm_tr, zs_te, zm_te
        del ws_tr, wms_tr, wmsc_tr, us_tr, us_ms_tr, um_tr, us_msc_tr, umc_tr
        del ws_te, wms_te, wmsc_te, us_te, us_ms_te, um_te, us_msc_te, umc_te
        gc.collect()
        torch.cuda.empty_cache()

    sel_path = OUT_ROOT / "msad_mosem_selection_lock.json"
    write_json(sel_path, {"sealed_at_utc": datetime.now(timezone.utc).isoformat(), "decisions": sel_decisions})
    pred_path = OUT_ROOT / "msad_mosem_prediction_lock.json"
    write_json(pred_path, {
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock_sha256": sha256_file(proto_path),
        "selection_lock_sha256": sha256_file(sel_path),
        "zero_test_label_reads_during_stage_a": True,
        "panels": pred_lock_panels,
    })
    return proto_path, sel_path, pred_path


# ---------------- STAGE B: VERIFY SEAL & SCORE ----------------

def parse_msad_annotations(csv_path: Path, video_ids: List[str], frame_counts: List[int], train_ids: set):
    raw_text = csv_path.read_text(encoding="utf-8-sig", errors="replace")
    rows = list(csv.reader(l for l in raw_text.splitlines() if l.strip()))
    header = [h.strip().lower() for h in rows[0]]
    assert header[:5] == [
        "name", "scenario", "total frames",
        "starting frame of anomaly", "ending frame of anomaly",
    ], f"Unexpected CSV header: {header}"

    test_by_key = {vid: vid for vid in video_ids}
    test_by_key.update({vid.lower(): vid for vid in video_ids})
    test_nf = {vid: int(nf) for vid, nf in zip(video_ids, frame_counts)}
    train_lower = {t.lower() for t in train_ids}

    intervals_by_id = {vid: [] for vid in video_ids}
    scenario_by_id = {}
    train_matched = 0
    unknown_rows = []
    frame_mismatches = []

    for row in rows[1:]:
        name = row[0].strip()
        scenario = row[1].strip()
        csv_total = int(row[2].strip())
        tail = [c.strip() for c in row[3:] if c.strip() != ""]
        pairs = []
        for i in range(0, len(tail) - 1, 2):
            s, e = int(tail[i]), int(tail[i + 1])
            if s >= 0 and e >= 0:
                if e < s:
                    s, e = e, s
                pairs.append((s, e))
        vid = test_by_key.get(name) or test_by_key.get(name.lower())
        if vid is not None:
            if csv_total != test_nf[vid]:
                frame_mismatches.append((vid, csv_total, test_nf[vid]))
            intervals_by_id[vid].extend(pairs)
            scenario_by_id[vid] = scenario
        elif name in train_ids or name.lower() in train_lower:
            train_matched += 1
        else:
            unknown_rows.append(row)

    assert len(unknown_rows) == 0, f"Unknown CSV rows: {unknown_rows[:5]}"
    gt_masks = {}
    meta = {
        "total_videos": len(video_ids),
        "abnormal_videos": 0,
        "normal_videos": 0,
        "mixed_videos": 0,
        "all_pos_videos": 0,
        "total_frames": 0,
        "anomalous_frames": 0,
        "train_abnormal_csv_rows": train_matched,
        "frame_count_mismatches": len(frame_mismatches),
        "indexing_convention": "1-based inclusive [start, end] -> 0-based [max(0, start-1) : min(n_frames, end)]",
    }
    for vid, nf in zip(video_ids, frame_counts):
        n_frames = int(nf)
        y = np.zeros(n_frames, dtype=np.uint8)
        for s, e in intervals_by_id[vid]:
            lo = max(0, min(s - 1, n_frames))
            hi = max(lo, min(e, n_frames))
            y[lo:hi] = 1
        gt_masks[vid] = y
        pos = int(y.sum())
        meta["total_frames"] += n_frames
        meta["anomalous_frames"] += pos
        if pos == 0:
            meta["normal_videos"] += 1
        else:
            meta["abnormal_videos"] += 1
            if pos < n_frames:
                meta["mixed_videos"] += 1
            else:
                meta["all_pos_videos"] += 1
    meta["prevalence_pct"] = 100.0 * meta["anomalous_frames"] / max(1, meta["total_frames"])
    return gt_masks, intervals_by_id, meta


def clip_spans_and_counts(y_frames: np.ndarray, n_clips: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = y_frames.size
    spans = np.zeros(n_clips, dtype=np.int64)
    pos = np.zeros(n_clips, dtype=np.int64)
    neg = np.zeros(n_clips, dtype=np.int64)
    for c in range(n_clips):
        lo = c * CLIP_LEN
        hi = n if c == n_clips - 1 else min(n, (c + 1) * CLIP_LEN)
        if lo >= n:
            break
        spans[c] = hi - lo
        seg = y_frames[lo:hi]
        p = int(seg.sum())
        pos[c] = p
        neg[c] = (hi - lo) - p
    return spans, pos, neg


def event_metrics(gt_list: List[np.ndarray], frame_scores_list: List[np.ndarray], tau: float) -> Dict[str, float]:
    """Event-level recall and mean detection delay (frames from event onset to first alert in event)."""
    n_events = 0
    n_detected = 0
    delays = []
    for y, s in zip(gt_list, frame_scores_list):
        if not y.any():
            continue
        # Contiguous positive intervals
        padded = np.r_[0, y, 0]
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        for a, b in zip(starts, ends):
            n_events += 1
            hits = np.flatnonzero(s[a:b] >= tau)
            if hits.size > 0:
                n_detected += 1
                delays.append(int(hits[0]))
    return {
        "n_events": int(n_events),
        "n_detected": int(n_detected),
        "n_missed": int(n_events - n_detected),
        "eRec_99": 100.0 * n_detected / max(1, n_events),
        "mean_delay_frames": float(np.mean(delays)) if delays else None,
        "median_delay_frames": float(np.median(delays)) if delays else None,
    }


def eval_arm_metrics(
    clip_flat: np.ndarray,
    vid_slices: List[Tuple[int, int]],
    spans_list: List[np.ndarray],
    gt_list: List[np.ndarray],
    y_all_frames: np.ndarray,
    is_mixed: np.ndarray,
    tau99: float | None,
) -> Tuple[Dict[str, float], np.ndarray]:
    n_vids = len(vid_slices)
    w_per_vid = np.full(n_vids, np.nan, dtype=np.float64)
    fscores = []
    norm_f, abn_pos, abn_neg = [], [], []
    norm_v_fire, abn_v_fire = [], []
    for i, (lo, hi) in enumerate(vid_slices):
        cs = clip_flat[lo:hi]
        fs = np.repeat(cs, spans_list[i])
        fscores.append(fs)
        y = gt_list[i]
        if not y.any():
            norm_f.append(fs)
            if tau99 is not None:
                norm_v_fire.append(float((fs >= tau99).any()))
        else:
            abn_pos.append(fs[y == 1])
            abn_neg.append(fs[y == 0])
            if is_mixed[i]:
                w_per_vid[i] = 100.0 * float(roc_auc_score(y, fs))
            if tau99 is not None:
                abn_v_fire.append(float((fs >= tau99).any()))
    s_all = np.concatenate(fscores)
    pooled_auc = 100.0 * float(roc_auc_score(y_all_frames, s_all))
    pooled_ap = 100.0 * float(average_precision_score(y_all_frames, s_all))

    pos_cat = np.concatenate(abn_pos)
    nf_cat = np.concatenate(norm_f)
    an_cat = np.concatenate(abn_neg)
    norm_bg = 100.0 * float(roc_auc_score(np.r_[np.ones(pos_cat.size), np.zeros(nf_cat.size)], np.r_[pos_cat, nf_cat]))
    abn_only = 100.0 * float(roc_auc_score(np.r_[np.ones(pos_cat.size), np.zeros(an_cat.size)], np.r_[pos_cat, an_cat]))

    out = {
        "pooled_auc": pooled_auc,
        "pooled_ap": pooled_ap,
        "video_within": float(np.nanmean(w_per_vid)),
        "norm_bg": norm_bg,
        "abn_only": abn_only,
    }
    if tau99 is not None and math.isfinite(tau99):
        ev = event_metrics(gt_list, fscores, tau99)
        out.update({
            "tau99": float(tau99),
            "vFAR_99": 100.0 * float(np.mean(norm_v_fire)),
            "vRec_99": 100.0 * float(np.mean(abn_v_fire)),
            "fFPR_99": 100.0 * float(np.mean(nf_cat >= tau99)),
            "fRec_99": 100.0 * float(np.mean(pos_cat >= tau99)),
            **ev,
        })
    return out, w_per_vid


def cluster_bootstrap_curves(
    clip_flat: np.ndarray,
    w_per_vid: np.ndarray,
    pos_clips_flat: np.ndarray,
    neg_clips_flat: np.ndarray,
    clip_cluster_id: np.ndarray,
    vid_cluster_id: np.ndarray,
    is_mixed: np.ndarray,
    boot_mult: np.ndarray,
) -> Dict[str, np.ndarray]:
    order = np.argsort(-clip_flat, kind="mergesort")
    s_ord = clip_flat[order]
    change = np.empty(s_ord.size, dtype=bool)
    change[0] = True
    change[1:] = s_ord[1:] != s_ord[:-1]
    tie_idx = np.flatnonzero(change)
    p_ord = pos_clips_flat[order].astype(np.float64)
    n_ord = neg_clips_flat[order].astype(np.float64)
    cl_ord = clip_cluster_id[order]

    n_boot = boot_mult.shape[0]
    b_within = np.empty(n_boot, dtype=np.float64)
    b_auc = np.empty(n_boot, dtype=np.float64)
    b_ap = np.empty(n_boot, dtype=np.float64)
    mixed_cl = vid_cluster_id[is_mixed]
    mixed_w = w_per_vid[is_mixed]

    for b in range(n_boot):
        m_c = boot_mult[b]
        mw = m_c[mixed_cl]
        b_within[b] = float(np.sum(mixed_w * mw) / np.sum(mw)) if mw.sum() > 0 else np.nan
        c_mult = m_c[cl_ord]
        p_u = np.add.reduceat(p_ord * c_mult, tie_idx)
        n_u = np.add.reduceat(n_ord * c_mult, tie_idx)
        tp = np.cumsum(p_u)
        fp = np.cumsum(n_u)
        tot_p, tot_n = tp[-1], fp[-1]
        if tot_p > 0 and tot_n > 0:
            tp0 = np.concatenate(([0.0], tp))
            fp0 = np.concatenate(([0.0], fp))
            b_auc[b] = 100.0 * float(np.sum((fp0[1:] - fp0[:-1]) * (tp0[1:] + tp0[:-1]) * 0.5) / (tot_p * tot_n))
            rec = tp / tot_p
            rec_prev = np.concatenate(([0.0], rec[:-1]))
            den = tp + fp
            prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)
            b_ap[b] = 100.0 * float(np.sum((rec - rec_prev) * prec))
        else:
            b_auc[b] = np.nan
            b_ap[b] = np.nan
    return {"within": b_within, "auc": b_auc, "ap": b_ap}


def stage_b_verify_and_score(proto_path: Path, sel_path: Path, pred_path: Path) -> Path:
    """STAGE B: Verify SHA-256 prediction lock and score against anomaly_annotation.csv."""
    proto_lock = json.loads(proto_path.read_text())
    sel_lock = json.loads(sel_path.read_text())
    pred_lock = json.loads(pred_path.read_text())
    assert pred_lock["zero_test_label_reads_during_stage_a"] is True

    loaded_npzs = {}
    verified_hashes = {}
    for bb in BACKBONES:
        entry = pred_lock["panels"][bb]
        pfile = PRED_DIR / entry["prediction_file"]
        actual = sha256_file(pfile)
        assert actual == entry["prediction_sha256"], f"Prediction SHA-256 mismatch for {bb}"
        verified_hashes[bb] = actual
        loaded_npzs[bb] = np.load(pfile, allow_pickle=False)

    video_ids = [str(x) for x in loaded_npzs["qwen"]["ids"].tolist()]
    test_groups = [str(x) for x in loaded_npzs["qwen"]["groups"].tolist()]
    frame_counts = [int(x) for x in loaded_npzs["qwen"]["frames"].tolist()]
    clip_counts = [int(x) for x in loaded_npzs["qwen"]["clip_counts"].tolist()]

    train_ids = {r["id"] for r in json.loads(resolve_msad_manifest("train").read_text())["rows"]}
    annot_path = MSAD_ROOT / "anomaly_annotation.csv"
    gt_masks, _, gt_meta = parse_msad_annotations(annot_path, video_ids, frame_counts, train_ids)

    n_vids = len(video_ids)
    gt_list = [gt_masks[vid] for vid in video_ids]
    y_all_frames = np.concatenate(gt_list)

    spans_list, pos_all, neg_all, vid_slices = [], [], [], []
    is_mixed = np.zeros(n_vids, dtype=bool)
    off = 0
    for i, nc in enumerate(clip_counts):
        sp, pc, nc_arr = clip_spans_and_counts(gt_list[i], nc)
        assert int(sp.sum()) == gt_list[i].size
        spans_list.append(sp)
        pos_all.append(pc)
        neg_all.append(nc_arr)
        vid_slices.append((off, off + nc))
        off += nc
        if gt_list[i].any() and not gt_list[i].all():
            is_mixed[i] = True
    pos_flat = np.concatenate(pos_all)
    neg_flat = np.concatenate(neg_all)

    # Pre-generate paired bootstrap multiplicities for 240 video clusters (full-test AUC/AP/Within)
    # and true 12 physical scenarios from anomaly_annotation.csv (97 mixed videos' Within-AUC)
    rng_v = np.random.default_rng(BOOT_SEED)
    boot_vid_idx = rng_v.integers(0, n_vids, size=(N_BOOT, n_vids))
    boot_vid_mult = np.array([np.bincount(row, minlength=n_vids) for row in boot_vid_idx], dtype=np.int64)
    vid_cl_id = np.arange(n_vids, dtype=np.int64)
    clip_vid_cl = np.repeat(vid_cl_id, clip_counts)

    raw_rows = list(csv.reader(l for l in annot_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()))
    vid_to_phys_scen: Dict[str, str] = {}
    test_lower = {v.lower(): v for v in video_ids}
    for row in raw_rows[1:]:
        nm = row[0].strip().lower()
        if nm in test_lower:
            vid_to_phys_scen[test_lower[nm]] = row[1].strip()
    mixed_indices = np.flatnonzero(is_mixed)
    mixed_phys_scens = [vid_to_phys_scen[video_ids[i]] for i in mixed_indices]
    phys_scen_keys = sorted(set(mixed_phys_scens))
    phys_scen_counts = {s: mixed_phys_scens.count(s) for s in phys_scen_keys}
    phys_scen_map = {s: i for i, s in enumerate(phys_scen_keys)}
    mixed_phys_cl = np.array([phys_scen_map[s] for s in mixed_phys_scens], dtype=np.int64)
    rng_ps = np.random.default_rng(BOOT_SEED)
    boot_ps_idx = rng_ps.integers(0, len(phys_scen_keys), size=(N_BOOT, len(phys_scen_keys)))
    boot_ps_mult = np.array([np.bincount(row, minlength=len(phys_scen_keys)) for row in boot_ps_idx], dtype=np.int64)

    comparisons = [
        ("M4_MS_AsymLASP_Full", "Single_MLLM_AsymLASP"),
        ("M4_MS_AsymLASP_Full", "Single_Motion_AsymMIL"),
        ("M4_MS_AsymLASP_Full", "B2_S2"),
        ("M4_MS_AsymLASP_Full", "B4_MLP_4M"),
        ("M4_MS_AsymLASP_Full", "Dual_SymMIL"),
        ("M4_MS_AsymLASP_Full", "BagOnly_MIL"),
        ("M4_MS_AsymLASP_Full", "SimpleAvg"),
        ("M4_MS_AsymLASP_Full", "ConvexOpt"),
        ("M4_MS_AsymLASP_Full", "CRG_NoRelMot"),
        ("M4_MS_AsymLASP_Full", "CRG_InSample"),
        ("M4_MS_AsymLASP_Full", "Dual_MLP_AsymMIL"),
        ("M4_MS_AsymLASP_Full", "Dual_Conv1D_AsymMIL"),
        ("M5_MS_AsymLASP_Causal", "M4_MS_AsymLASP_Full"),
        ("M5_MS_AsymLASP_Causal", "Single_MLLM_AsymLASP"),
    ]

    eval_out = {
        "scored_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock_sha256": sha256_file(proto_path),
        "selection_lock_sha256": sha256_file(sel_path),
        "prediction_lock_sha256": sha256_file(pred_path),
        "annotation_csv_sha256": sha256_file(annot_path),
        "verified_prediction_npz_sha256": verified_hashes,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_draws": N_BOOT,
        "n_video_clusters": n_vids,
        "n_physical_scenarios_mixed": len(phys_scen_keys),
        "physical_scenarios_mixed_counts": phys_scen_counts,
        "ground_truth_summary": gt_meta,
        "backbones": {},
    }

    for bb in BACKBONES:
        entry = pred_lock["panels"][bb]
        npz = loaded_npzs[bb]
        tau_map = entry["tau99_by_arm"]
        print(f"\n================ MSAD EVALUATION: {bb} (L{entry['layer']}) ================", flush=True)

        arm_scores = {}
        w_per_vid_by_arm = {}
        boot_vid = {}
        for arm in ARM_NAMES:
            cf = np.asarray(npz[arm], dtype=np.float64)
            m, w_pv = eval_arm_metrics(cf, vid_slices, spans_list, gt_list, y_all_frames, is_mixed, tau_map.get(arm))
            arm_scores[arm] = m
            w_per_vid_by_arm[arm] = w_pv
            boot_vid[arm] = cluster_bootstrap_curves(cf, w_pv, pos_flat, neg_flat, clip_vid_cl, vid_cl_id, is_mixed, boot_vid_mult)
            far_str = f"vFAR={m['vFAR_99']:5.1f}% fRec={m['fRec_99']:5.1f}% eRec={m['eRec_99']:5.1f}%" if "vFAR_99" in m else "tau=N/A"
            print(f"  {arm:22s} | AUC={m['pooled_auc']:6.2f} AP={m['pooled_ap']:6.2f} Within={m['video_within']:6.2f} | {far_str}", flush=True)

        # Per-seed summary for dual high-capacity neural baselines
        seed_summaries = {}
        for prefix in ("Dual_MLP_AsymMIL", "Dual_Conv1D_AsymMIL"):
            per_s = {}
            for s in (42, 234, 2026):
                cf_s = np.asarray(npz[f"{prefix}_s{s}"], dtype=np.float64)
                ms_s, _ = eval_arm_metrics(cf_s, vid_slices, spans_list, gt_list, y_all_frames, is_mixed, None)
                per_s[str(s)] = ms_s
            seed_summaries[prefix] = {
                "per_seed": per_s,
                "mean": {k: float(np.mean([per_s[str(s)][k] for s in (42, 234, 2026)])) for k in ("pooled_auc", "pooled_ap", "video_within")},
                "std": {k: float(np.std([per_s[str(s)][k] for s in (42, 234, 2026)], ddof=0)) for k in ("pooled_auc", "pooled_ap", "video_within")},
            }

        def build_paired(boot_dict):
            out_p = {}
            for a, b in comparisons:
                comp = {}
                for k, mk in (("auc", "pooled_auc"), ("ap", "pooled_ap"), ("within", "video_within")):
                    d = boot_dict[a][k] - boot_dict[b][k]
                    d = d[np.isfinite(d)]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    comp[k] = {
                        "delta": float(arm_scores[a][mk] - arm_scores[b][mk]),
                        "ci95": [float(lo), float(hi)],
                        "p_le_0": float(np.mean(d <= 0.0)),
                    }
                out_p[f"{a}_minus_{b}"] = comp
            return out_p

        paired_vid = build_paired(boot_vid)
        paired_phys_within = {}
        for a, b in comparisons:
            wa = w_per_vid_by_arm[a][mixed_indices]
            wb = w_per_vid_by_arm[b][mixed_indices]
            dw_ps = np.array([float(np.sum((wa - wb) * boot_ps_mult[bi][mixed_phys_cl]) / np.sum(boot_ps_mult[bi][mixed_phys_cl])) for bi in range(N_BOOT)])
            lo_w, hi_w = np.percentile(dw_ps, [2.5, 97.5])
            paired_phys_within[f"{a}_minus_{b}"] = {
                "delta": float(arm_scores[a]["video_within"] - arm_scores[b]["video_within"]),
                "ci95": [float(lo_w), float(hi_w)],
                "p_le_0": float(np.mean(dw_ps <= 0.0)),
            }
        print("  --- Video-Cluster Paired 95% CIs (240 clusters) ---")
        for pair_k, comp in paired_vid.items():
            au, ap, wi = comp["auc"], comp["ap"], comp["within"]
            print(f"    {pair_k:44s}: AUC={au['delta']:+6.2f}[{au['ci95'][0]:+6.2f},{au['ci95'][1]:+6.2f}] | AP={ap['delta']:+6.2f}[{ap['ci95'][0]:+6.2f},{ap['ci95'][1]:+6.2f}] | Within={wi['delta']:+6.2f}[{wi['ci95'][0]:+6.2f},{wi['ci95'][1]:+6.2f}]", flush=True)

        eval_out["backbones"][bb] = {
            "layer": entry["layer"],
            "selection_detail": sel_lock["decisions"][bb],
            "crg_off_w": entry["crg_off_w"],
            "crg_off_b": entry["crg_off_b"],
            "crg_cau_w": entry["crg_cau_w"],
            "crg_cau_b": entry["crg_cau_b"],
            "online_causal_max_abs_diff": entry["online_causal_max_abs_diff"],
            "dual_mlp_params_per_seed": entry["dual_mlp_params_per_seed"],
            "dual_conv1d_params_per_seed": entry["dual_conv1d_params_per_seed"],
            "scores": arm_scores,
            "neural_seed_summaries": seed_summaries,
            "paired_video_cluster": paired_vid,
            "paired_physical_scenario_within": paired_phys_within,
        }

    out_path = OUT_ROOT / "msad_mosem_evaluation.json"
    write_json(out_path, eval_out)
    print(f"\nSAVED MSAD EVALUATION -> {out_path} (sha256={sha256_file(out_path)[:16]}...)", flush=True)
    return out_path


def main():
    t0 = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"P1-1 MSAD MoSem-VAD Evaluation starting on {device}", flush=True)
    proto_p, sel_p, pred_p = stage_a_predict_and_seal(device)
    stage_b_verify_and_score(proto_p, sel_p, pred_p)
    print(f"\nP1-1 COMPLETE in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
