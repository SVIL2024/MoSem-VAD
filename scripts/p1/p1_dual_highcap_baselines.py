#!/usr/bin/env python3
"""P1-2: Matched Dual-Stream High-Capacity Asym-MIL Baselines across UCF-290, XD-800/XD-267, H.264 SH-196.

Directly tests whether nonlinear high-capacity neural heads (`Dual_MLP_AsymMIL` ~2.30M-2.57M
params/seed, `Dual_Conv1D_AsymMIL` ~0.71M-0.78M params/seed) trained on the EXACT same frozen
dual-stream features (MLLM l* + VideoMAEv2-Base), identical clipped whitening, exact same
Asym-MIL objective (tau=2.0, eta=0.25), and identical k9 smoothing match or outperform
MoSem-VAD (`M4_MS_AsymLASP_Full`, 4,353-4,865 linear head params + 5 CRG params).

Protocol:
  - 9 canonical benchmark cells: {qwen, internvl3, internvl25} x {ucf, xd, sh_reencoded (SH-196)}
  - Also evaluates XD-267 source-disjoint subset on the exact same fitted models.
  - 3 seeds (42, 234, 2026) -> reports per-seed mean +/- std AND 3-seed probability ensemble.
  - Train-only 4-fold inner-OOF tau99 operating point (`vFAR_99`, `vRec_99`, `fFPR_99`, `fRec_99`).
  - Exact 1,000-draw paired cluster-bootstrap 95% CIs (seed 20261201) vs archived `stage4_corrected` M4.
  - Saves compressed float64 prediction `.npz` files & full JSON receipt strictly inside P1_ROOT.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import (
    CODE_ROOT,
    P1_ROOT,
    ROUTE,
    STAGE4,
    resolve_stage4_ckpt,
    resolve_stage4_json,
    resolve_stage4_pred,
)

OUT_ROOT = P1_ROOT / "dual_highcap"
PRED_DIR = OUT_ROOT / "predictions"

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MS_ASYMLASP_ROUTE", str(ROUTE))
os.environ.setdefault("MS_ASYMLASP_OUTPUT", str(STAGE4))

import route_data as rd
import run_stage4_master as s4
from mosem_vad.metrics import partition_xd_source_disjoint
from p1_dual_models import fit_predict_dual_highcap_with_oof

BACKBONES = ("qwen", "internvl3", "internvl25")
CELLS = (("ucf", False), ("xd", False), ("sh", True))
SEEDS = (42, 234, 2026)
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


def paired_within_bootstrap(
    scores_a: List[np.ndarray],
    scores_b: List[np.ndarray],
    masks_list: List[np.ndarray],
    spans_list: List[np.ndarray],
    groups_list: List[str],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, object]:
    fa = s4.expand_clip_scores(scores_a, spans_list)
    fb = s4.expand_clip_scores(scores_b, spans_list)
    valid = [i for i, y in enumerate(masks_list) if 0 < int(y.sum()) < len(y)]
    aa = {i: float(roc_auc_score(masks_list[i], fa[i]) * 100.0) for i in valid}
    ab = {i: float(roc_auc_score(masks_list[i], fb[i]) * 100.0) for i in valid}
    obs_a = float(np.mean([aa[i] for i in valid]))
    obs_b = float(np.mean([ab[i] for i in valid]))
    gmap: Dict[str, List[int]] = {}
    for i in valid:
        gmap.setdefault(str(groups_list[i]), []).append(i)
    gkeys = sorted(gmap.keys())
    gs_a = np.array([sum(aa[i] for i in gmap[g]) for g in gkeys], dtype=np.float64)
    gs_b = np.array([sum(ab[i] for i in gmap[g]) for g in gkeys], dtype=np.float64)
    gcnt = np.array([len(gmap[g]) for g in gkeys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        d = rng.integers(0, len(gkeys), size=len(gkeys))
        deltas[b] = (gs_a[d].sum() - gs_b[d].sum()) / gcnt[d].sum()
    return {
        "delta": float(obs_a - obs_b),
        "ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "p_le_0": float(np.mean(deltas <= 0.0)),
    }


def load_archived_arm(npz_path: Path, arm_key: str, target_ids: List[str]) -> List[np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as z:
        ids = [str(x) for x in z["ids"].tolist()]
        counts = z["clip_counts"].astype(np.int64)
        ends = np.cumsum(counts)
        arr = z[arm_key].astype(np.float64)
        pieces = np.split(arr, ends[:-1])
        by_id = {vid: p for vid, p in zip(ids, pieces)}
    return [by_id[vid] for vid in target_ids]


def evaluate_subset(
    name_to_scores: Dict[str, List[np.ndarray]],
    tau_map: Dict[str, float | None],
    masks: List[np.ndarray],
    spans: List[np.ndarray],
    groups: List[str],
    m4_scores: List[np.ndarray],
    m4_tau99: float,
) -> Dict[str, object]:
    metrics = {"M4_archived": s4.eval_official_metrics(m4_scores, masks, spans, tau99=m4_tau99)}
    paired = {}
    for arm, sc in name_to_scores.items():
        metrics[arm] = s4.eval_official_metrics(sc, masks, spans, tau99=tau_map.get(arm))
        b_auc = s4.paired_group_bootstrap(m4_scores, sc, masks, spans, groups, metric="auc", n_boot=N_BOOT, seed=BOOT_SEED)
        b_ap = s4.paired_group_bootstrap(m4_scores, sc, masks, spans, groups, metric="ap", n_boot=N_BOOT, seed=BOOT_SEED)
        b_wi = paired_within_bootstrap(m4_scores, sc, masks, spans, groups, n_boot=N_BOOT, seed=BOOT_SEED)
        paired[f"M4_minus_{arm}"] = {"auc": b_auc, "ap": b_ap, "within": b_wi}
    return {"metrics": metrics, "paired_vs_M4": paired}


def main():
    t0 = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    selector = json.loads(resolve_stage4_json("selector_replay.json").read_text())
    sh_split = json.loads(resolve_stage4_json("sh_content_split.json").read_text())
    sh_keep = set(sh_split["content_disjoint_test_ids"])

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "seeds": list(SEEDS),
        "epochs": 30,
        "batch_bags_by_dataset": {"sh": 32, "ucf": 64, "xd": 128},
        "loss": "Asym-MIL (tau=2.0, eta=0.25) + k9 (sigma=0.4) Gaussian smoothing",
        "oof_calibration_protocol": "4-fold inner-OOF 3-seed ensemble mean (matching 3-seed test ensemble)",
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_draws": N_BOOT,
        "cells": {},
        "xd267_disjoint": {},
    }

    for bb in BACKBONES:
        layers = list(rd.COMMON[bb])
        for ds, reenc in CELLS:
            cell_key = f"{bb}__{ds}{'_reencoded' if reenc else ''}"
            t_c = time.monotonic()
            layer = int(selector[cell_key]["layer"])
            l_idx = layers.index(layer)
            print(f"\n================ P1-2 CELL: {cell_key} (L{layer}) ================", flush=True)

            tr_data = s4.load_train_dataset(bb, ds, reenc=reenc)
            te_data = s4.load_official_test_dataset(bb, ds, reenc=reenc)

            # Filter SH-196 content-disjoint test videos
            if ds == "sh" and reenc:
                keep_idx = [i for i, vid in enumerate(te_data["ids"]) if vid in sh_keep]
                assert len(keep_idx) == 196, f"Expected 196 SH videos, got {len(keep_idx)}"
            else:
                keep_idx = list(range(len(te_data["ids"])))

            te_ids = [te_data["ids"][i] for i in keep_idx]
            te_groups = [te_data["groups"][i] for i in keep_idx]
            te_masks = [te_data["masks"][i] for i in keep_idx]
            te_spans = [te_data["spans"][i] for i in keep_idx]

            # Exact Stage-4 clipped diagonal whitening (float64 stats -> float32 tensors)
            y_tr = tr_data["y"]
            tr_sem_raw = [torch.from_numpy(x[:, l_idx, :]).to(device=device, dtype=torch.float64) for x in tr_data["mllm"]]
            tr_mot_raw = [torch.from_numpy(x).to(device=device, dtype=torch.float64) for x in tr_data["vmae"]]
            all_s = torch.cat(tr_sem_raw, dim=0)
            mu_s, sd_s = all_s.mean(0), all_s.var(0, unbiased=False).clamp_min(1e-8).sqrt()
            del all_s
            all_m = torch.cat(tr_mot_raw, dim=0)
            mu_m, sd_m = all_m.mean(0), all_m.var(0, unbiased=False).clamp_min(1e-8).sqrt()
            del all_m

            zs_tr = [((x - mu_s) / sd_s).clamp(-10.0, 10.0).float().cpu() for x in tr_sem_raw]
            zm_tr = [((x - mu_m) / sd_m).clamp(-10.0, 10.0).float().cpu() for x in tr_mot_raw]
            del tr_sem_raw, tr_mot_raw

            zs_te, zm_te = [], []
            for i in keep_idx:
                xs = torch.from_numpy(te_data["mllm"][i][:, l_idx, :]).to(device=device, dtype=torch.float64)
                xm = torch.from_numpy(te_data["vmae"][i]).to(device=device, dtype=torch.float64)
                zs_te.append(((xs - mu_s) / sd_s).clamp(-10.0, 10.0).float().cpu())
                zm_te.append(((xm - mu_m) / sd_m).clamp(-10.0, 10.0).float().cpu())
            del tr_data["mllm"], tr_data["vmae"], te_data["mllm"], te_data["vmae"]
            torch.cuda.empty_cache()

            in_folds = s4.build_inner_group_folds(tr_data["rows"], n_splits=4)

            bs_bags = {"sh": 32, "ucf": 64, "xd": 128}[ds]
            t_m = time.monotonic()
            dmlp = fit_predict_dual_highcap_with_oof(
                "mlp", zs_tr, zm_tr, y_tr, in_folds, zs_te, zm_te,
                seeds=SEEDS, epochs=30, batch_bags=bs_bags, device=device,
            )
            print(f"  [{cell_key}] Dual_MLP_AsymMIL done in {time.monotonic()-t_m:.1f}s (bs={bs_bags})", flush=True)
            t_c1 = time.monotonic()
            dconv = fit_predict_dual_highcap_with_oof(
                "conv1d", zs_tr, zm_tr, y_tr, in_folds, zs_te, zm_te,
                seeds=SEEDS, epochs=30, batch_bags=bs_bags, device=device,
            )
            print(f"  [{cell_key}] Dual_Conv1D_AsymMIL done in {time.monotonic()-t_c1:.1f}s (bs={bs_bags})", flush=True)

            # Load archived stage4_corrected M4 predictions & tau99_off
            arch_npz = resolve_stage4_pred(cell_key)
            arch_ckpt = resolve_stage4_ckpt(cell_key)
            m4_scores = load_archived_arm(arch_npz, "M4_MS_AsymLASP_Full", te_ids)
            with np.load(arch_ckpt, allow_pickle=False) as cz:
                m4_tau99 = float(cz["tau99_off"])

            # Save float64 prediction bundle for reproducibility
            pred_out = PRED_DIR / f"{cell_key}_dual_highcap.npz"
            payload = {
                "ids": np.asarray(te_ids),
                "clip_counts": np.asarray([len(s) for s in te_spans], dtype=np.int64),
                "Dual_MLP_AsymMIL_Ens": np.concatenate(dmlp["ens_preds"]).astype(np.float64),
                "Dual_Conv1D_AsymMIL_Ens": np.concatenate(dconv["ens_preds"]).astype(np.float64),
            }
            for s in SEEDS:
                payload[f"Dual_MLP_AsymMIL_s{s}"] = np.concatenate(dmlp["per_seed_preds"][s]).astype(np.float64)
                payload[f"Dual_Conv1D_AsymMIL_s{s}"] = np.concatenate(dconv["per_seed_preds"][s]).astype(np.float64)
            np.savez_compressed(pred_out, **payload)

            # Evaluate full cell
            eval_arms = {
                "Dual_MLP_AsymMIL": dmlp["ens_preds"],
                "Dual_Conv1D_AsymMIL": dconv["ens_preds"],
            }
            tau_map = {
                "Dual_MLP_AsymMIL": dmlp["tau99_oof"],
                "Dual_Conv1D_AsymMIL": dconv["tau99_oof"],
            }
            full_eval = evaluate_subset(eval_arms, tau_map, te_masks, te_spans, te_groups, m4_scores, m4_tau99)

            # Per-seed summary stats
            seed_stats = {}
            for arm_name, obj in (("Dual_MLP_AsymMIL", dmlp), ("Dual_Conv1D_AsymMIL", dconv)):
                per_s = {
                    str(s): s4.eval_official_metrics(obj["per_seed_preds"][s], te_masks, te_spans)
                    for s in SEEDS
                }
                seed_stats[arm_name] = {
                    "params_per_seed": obj["params_per_seed"],
                    "params_ensemble": obj["params_ensemble"],
                    "per_seed": per_s,
                    "mean": {k: float(np.mean([per_s[str(s)][k] for s in SEEDS])) for k in ("pooled_auc", "pooled_ap", "video_within")},
                    "std": {k: float(np.std([per_s[str(s)][k] for s in SEEDS], ddof=0)) for k in ("pooled_auc", "pooled_ap", "video_within")},
                }

            results["cells"][cell_key] = {
                "layer": layer,
                "n_test_videos": len(te_ids),
                "prediction_file": pred_out.name,
                "prediction_sha256": sha256_file(pred_out),
                "elapsed_s": round(time.monotonic() - t_c, 2),
                "seed_stats": seed_stats,
                **full_eval,
            }

            m_m4 = full_eval["metrics"]["M4_archived"]
            m_mlp = full_eval["metrics"]["Dual_MLP_AsymMIL"]
            m_c1d = full_eval["metrics"]["Dual_Conv1D_AsymMIL"]
            p_mlp = full_eval["paired_vs_M4"]["M4_minus_Dual_MLP_AsymMIL"]
            p_c1d = full_eval["paired_vs_M4"]["M4_minus_Dual_Conv1D_AsymMIL"]
            print(f"  M4_archived         | AUC={m_m4['pooled_auc']:6.2f} AP={m_m4['pooled_ap']:6.2f} Within={m_m4['video_within']:6.2f} | vFAR={m_m4['vFAR_99']:5.1f}% fRec={m_m4['fRec_99']:5.1f}%", flush=True)
            print(f"  Dual_MLP_AsymMIL    | AUC={m_mlp['pooled_auc']:6.2f} AP={m_mlp['pooled_ap']:6.2f} Within={m_mlp['video_within']:6.2f} | vFAR={m_mlp['vFAR_99']:5.1f}% fRec={m_mlp['fRec_99']:5.1f}% | M4-MLP: AUC={p_mlp['auc']['delta']:+.2f}[{p_mlp['auc']['ci95'][0]:+.2f},{p_mlp['auc']['ci95'][1]:+.2f}] AP={p_mlp['ap']['delta']:+.2f}[{p_mlp['ap']['ci95'][0]:+.2f},{p_mlp['ap']['ci95'][1]:+.2f}]", flush=True)
            print(f"  Dual_Conv1D_AsymMIL | AUC={m_c1d['pooled_auc']:6.2f} AP={m_c1d['pooled_ap']:6.2f} Within={m_c1d['video_within']:6.2f} | vFAR={m_c1d['vFAR_99']:5.1f}% fRec={m_c1d['fRec_99']:5.1f}% | M4-C1D: AUC={p_c1d['auc']['delta']:+.2f}[{p_c1d['auc']['ci95'][0]:+.2f},{p_c1d['auc']['ci95'][1]:+.2f}] AP={p_c1d['ap']['delta']:+.2f}[{p_c1d['ap']['ci95'][0]:+.2f},{p_c1d['ap']['ci95'][1]:+.2f}]", flush=True)

            # XD-267 Source-Disjoint Evaluation
            if ds == "xd":
                tr_ids = [r["id"] for r in tr_data["rows"]]
                g_map = {vid: grp for vid, grp in zip(te_ids, te_groups)}
                disj_idx, _ = partition_xd_source_disjoint(tr_ids, te_ids, test_source_groups=g_map)
                assert len(disj_idx) == 267, f"Expected 267 XD disjoint videos, got {len(disj_idx)}"
                sub_arms = {k: [v[i] for i in disj_idx] for k, v in eval_arms.items()}
                xd267_eval = evaluate_subset(
                    sub_arms, tau_map,
                    [te_masks[i] for i in disj_idx],
                    [te_spans[i] for i in disj_idx],
                    [te_groups[i] for i in disj_idx],
                    [m4_scores[i] for i in disj_idx],
                    m4_tau99,
                )
                results["xd267_disjoint"][bb] = {"n_test_videos": len(disj_idx), **xd267_eval}
                d_m4 = xd267_eval["metrics"]["M4_archived"]
                d_mlp = xd267_eval["metrics"]["Dual_MLP_AsymMIL"]
                d_c1d = xd267_eval["metrics"]["Dual_Conv1D_AsymMIL"]
                dp_mlp = xd267_eval["paired_vs_M4"]["M4_minus_Dual_MLP_AsymMIL"]
                dp_c1d = xd267_eval["paired_vs_M4"]["M4_minus_Dual_Conv1D_AsymMIL"]
                print(f"  [XD-267] M4={d_m4['pooled_ap']:.2f} AP | MLP={d_mlp['pooled_ap']:.2f} (d={dp_mlp['ap']['delta']:+.2f}[{dp_mlp['ap']['ci95'][0]:+.2f},{dp_mlp['ap']['ci95'][1]:+.2f}]) | Conv1D={d_c1d['pooled_ap']:.2f} (d={dp_c1d['ap']['delta']:+.2f}[{dp_c1d['ap']['ci95'][0]:+.2f},{dp_c1d['ap']['ci95'][1]:+.2f}])", flush=True)

            del zs_tr, zm_tr, zs_te, zm_te, tr_data, te_data
            gc.collect()
            torch.cuda.empty_cache()

    results["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    out_json = OUT_ROOT / "dual_highcap_results.json"
    write_json(out_json, results)
    print(f"\nP1-2 COMPLETE in {results['total_elapsed_s']}s -> {out_json} (sha256={sha256_file(out_json)[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
