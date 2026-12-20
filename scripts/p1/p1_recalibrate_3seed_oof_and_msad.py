#!/usr/bin/env python3
"""Recalibrate 3-seed matched inner-OOF tau99 for Dual-MLP / Dual-Conv1D across all 12 cells
(UCF-290, XD-800, H.264 SH-196, MSAD), add threshold-free vFAR@80%fRec across all 12 cells,
and repair MSAD scenario-cluster statistics (removing the invalid normal_test mega-cluster
12-group AUC/AP bootstrap and adding true 12-physical-scenario clustering on the 97 mixed
videos' Within-AUC from anomaly_annotation.csv).

Supports parallel per-backbone execution (`--backbone qwen|internvl3|internvl25`) followed by
`--merge` to write final `dual_highcap_results.json` and `msad_mosem_evaluation.json`.
Preserves 100% of SHA-256 locked test predictions.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import (
    BACKBONE_LAYERS,
    CODE_ROOT,
    MSAD_ROOT,
    P1_ROOT,
    ROUTE,
    STAGE4,
    VMAE_ROOT,
    resolve_msad_manifest,
    resolve_stage4_ckpt,
    resolve_stage4_json,
    resolve_stage4_pred,
)

PARTIAL_DIR = P1_ROOT / "recal_partials"

os.environ.setdefault("MS_ASYMLASP_ROUTE", str(ROUTE))
os.environ.setdefault("MS_ASYMLASP_OUTPUT", str(STAGE4))

import route_data as rd
import run_stage4_master as s4
from mosem_vad.ms_asymlasp import build_inner_group_folds
from p1_dual_models import predict_dual_model_probs, train_dual_asym_mil_model
import p1_eval_msad_mosem as msad_mod

BACKBONES = ("qwen", "internvl3", "internvl25")
CELLS = (("sh", True), ("ucf", False), ("xd", False))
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


def vfar_at_frec80(clip_scores: Sequence[np.ndarray], masks: Sequence[np.ndarray], spans: Sequence[np.ndarray]) -> Dict[str, float]:
    pos_frames = []
    norm_max = []
    for cs, y, sp in zip(clip_scores, masks, spans):
        fs = np.repeat(np.asarray(cs, dtype=np.float64), sp)
        if y.any():
            pos_frames.append(fs[y == 1])
        else:
            norm_max.append(float(fs.max()))
    pos_cat = np.concatenate(pos_frames)
    tau = float(np.quantile(pos_cat, 0.20))
    vfar = 100.0 * float(np.mean([m >= tau for m in norm_max]))
    frec = 100.0 * float(np.mean(pos_cat >= tau))
    return {"tau80": tau, "vFAR_at_fRec80": vfar, "fRec_at_tau80": frec}


def compute_3seed_oof_tau99(
    arch: str,
    zs_tr: Sequence[torch.Tensor],
    zm_tr: Sequence[torch.Tensor],
    y_tr: np.ndarray,
    in_folds: Sequence[Tuple[Sequence[int], Sequence[int]]],
    *,
    seeds: Sequence[int] = SEEDS,
    epochs: int = 30,
    batch_bags: int = 32,
    device: torch.device,
) -> Tuple[float, float]:
    oof_ens: List[np.ndarray] = []
    oof_s0: List[np.ndarray] = []
    for itr, iva in in_folds:
        va_norm = [i for i in iva if int(y_tr[i]) == 0]
        if not va_norm:
            continue
        fold_preds: List[List[np.ndarray]] = []
        for s in seeds:
            net = train_dual_asym_mil_model(
                arch,
                [zs_tr[i] for i in itr],
                [zm_tr[i] for i in itr],
                y_tr[itr],
                seed=int(s),
                epochs=epochs,
                batch_bags=batch_bags,
                device=device,
            )
            fold_preds.append(
                predict_dual_model_probs(
                    net, arch,
                    [zs_tr[i] for i in va_norm],
                    [zm_tr[i] for i in va_norm],
                    device=device, denoise=True,
                )
            )
            del net
        oof_s0.extend(fold_preds[0])
        for vi in range(len(va_norm)):
            oof_ens.append(np.mean([fold_preds[si][vi] for si in range(len(seeds))], axis=0).astype(np.float64))
    return float(np.quantile(np.concatenate(oof_ens), 0.99)), float(np.quantile(np.concatenate(oof_s0), 0.99))


def load_npz_arm(npz_path: Path, key: str, target_ids: List[str]) -> List[np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as z:
        ids = [str(x) for x in z["ids"].tolist()]
        cc = z["clip_counts"].astype(np.int64)
        pieces = np.split(z[key].astype(np.float64), np.cumsum(cc)[:-1])
        by_id = dict(zip(ids, pieces))
    return [by_id[vid] for vid in target_ids]


def run_backbone_worker(bb: str, device: torch.device) -> None:
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    dh = json.loads((P1_ROOT / "dual_highcap" / "dual_highcap_results.json").read_text())
    selector = json.loads(resolve_stage4_json("selector_replay.json").read_text())
    layers = list(rd.COMMON[bb])
    out_bb = {"backbone": bb, "canonical": {}, "msad": {}}

    # 1. MSAD first (fast, ~60s)
    msad_cache = PARTIAL_DIR / f"{bb}__msad.json"
    if msad_cache.is_file():
        out_bb["msad"] = json.loads(msad_cache.read_text())
        print(f"[{bb}] MSAD loaded from cache", flush=True)
    else:
        out_root = P1_ROOT / "msad_eval"
        sel_lock = json.loads((out_root / "msad_mosem_selection_lock.json").read_text())
        pred_lock = json.loads((out_root / "msad_mosem_prediction_lock.json").read_text())
        tr_rows = json.loads(resolve_msad_manifest("train").read_text())["rows"]
        y_tr = np.asarray([int(r["label"]) for r in tr_rows], dtype=np.int64)
        in_folds = build_inner_group_folds([str(r["group"]) for r in tr_rows], y_tr, n_splits=4)

        msad_layers = list(BACKBONE_LAYERS[bb])
        l_idx = msad_layers.index(int(sel_lock["decisions"][bb]["selected_layer"]))
        tr_sem_raw = [torch.from_numpy(np.load(MSAD_ROOT / "features" / bb / "train" / f"{r['id']}.npy", allow_pickle=False).astype(np.float32)[:, l_idx, :]).to(device=device, dtype=torch.float64) for r in tr_rows]
        tr_mot_raw = [torch.from_numpy(np.load(VMAE_ROOT / "train" / f"{r['id']}.npy", allow_pickle=False).astype(np.float32)).to(device=device, dtype=torch.float64) for r in tr_rows]
        all_s = torch.cat(tr_sem_raw, dim=0)
        mu_s, sd_s = all_s.mean(0), all_s.var(0, unbiased=False).clamp_min(1e-8).sqrt()
        del all_s
        all_m = torch.cat(tr_mot_raw, dim=0)
        mu_m, sd_m = all_m.mean(0), all_m.var(0, unbiased=False).clamp_min(1e-8).sqrt()
        del all_m
        zs_tr = [((x - mu_s) / sd_s).clamp(-10.0, 10.0) for x in tr_sem_raw]
        zm_tr = [((x - mu_m) / sd_m).clamp(-10.0, 10.0) for x in tr_mot_raw]
        del tr_sem_raw, tr_mot_raw

        t0 = time.monotonic()
        t_mlp_3s, t_mlp_s0 = compute_3seed_oof_tau99("mlp", zs_tr, zm_tr, y_tr, in_folds, batch_bags=32, device=device)
        t_c1d_3s, t_c1d_s0 = compute_3seed_oof_tau99("conv1d", zs_tr, zm_tr, y_tr, in_folds, batch_bags=32, device=device)
        stored_mlp = float(pred_lock["panels"][bb]["tau99_by_arm"]["Dual_MLP_AsymMIL"])
        stored_c1d = float(pred_lock["panels"][bb]["tau99_by_arm"]["Dual_Conv1D_AsymMIL"])
        err_mlp_s0, err_c1d_s0 = abs(t_mlp_s0 - stored_mlp), abs(t_c1d_s0 - stored_c1d)
        err_mlp_3s, err_c1d_3s = abs(t_mlp_3s - stored_mlp), abs(t_c1d_3s - stored_c1d)
        if err_mlp_s0 < 5e-3 and err_c1d_s0 < 5e-3:
            mode = "legacy-seed0"
            err_mlp, err_c1d = err_mlp_s0, err_c1d_s0
            old_mlp_t, old_c1d_t = stored_mlp, stored_c1d
        elif err_mlp_3s < 5e-3 and err_c1d_3s < 5e-3:
            mode = "already-3seed"
            err_mlp, err_c1d = err_mlp_3s, err_c1d_3s
            old_mlp_t, old_c1d_t = t_mlp_s0, t_c1d_s0
        else:
            raise AssertionError(
                f"MSAD parity failed on {bb}: seed0=({err_mlp_s0:.4g},{err_c1d_s0:.4g}), "
                f"3seed=({err_mlp_3s:.4g},{err_c1d_3s:.4g})"
            )
        out_bb["msad"] = {
            "Dual_MLP_AsymMIL": {"tau99_3seed": t_mlp_3s, "tau99_seed0": t_mlp_s0, "tau99_old": old_mlp_t, "source_mode": mode},
            "Dual_Conv1D_AsymMIL": {"tau99_3seed": t_c1d_3s, "tau99_seed0": t_c1d_s0, "tau99_old": old_c1d_t, "source_mode": mode},
        }
        write_json(msad_cache, out_bb["msad"])
        print(f"[{bb}] MSAD [{mode:13s}] ({time.monotonic()-t0:5.1f}s, err={err_mlp:.1e}/{err_c1d:.1e}) MLP {old_mlp_t:.4f}->{t_mlp_3s:.4f} | C1D {old_c1d_t:.4f}->{t_c1d_3s:.4f}", flush=True)
        del zs_tr, zm_tr
        gc.collect()
        torch.cuda.empty_cache()

    # 2. 3 canonical datasets for this backbone (incremental cache per cell)
    for ds, reenc in CELLS:
        cell_key = f"{bb}__{ds}{'_reencoded' if reenc else ''}"
        cell_cache = PARTIAL_DIR / f"{cell_key}.json"
        if cell_cache.is_file():
            out_bb["canonical"][cell_key] = json.loads(cell_cache.read_text())
            print(f"[{bb}] {cell_key:24s} loaded from cache", flush=True)
            continue
        cell = dh["cells"][cell_key]
        layer = int(selector[cell_key]["layer"])
        l_idx = layers.index(layer)
        bs_bags = {"sh": 32, "ucf": 64, "xd": 128}[ds]
        pred_npz = P1_ROOT / "dual_highcap" / "predictions" / cell["prediction_file"]
        assert sha256_file(pred_npz) == cell["prediction_sha256"]

        tr_data = s4.load_train_dataset(bb, ds, reenc=reenc)
        y_tr = tr_data["y"]
        tr_sem_raw = [torch.from_numpy(x[:, l_idx, :]).to(device=device, dtype=torch.float64) for x in tr_data["mllm"]]
        tr_mot_raw = [torch.from_numpy(x).to(device=device, dtype=torch.float64) for x in tr_data["vmae"]]
        all_s = torch.cat(tr_sem_raw, dim=0)
        mu_s, sd_s = all_s.mean(0), all_s.var(0, unbiased=False).clamp_min(1e-8).sqrt()
        del all_s
        all_m = torch.cat(tr_mot_raw, dim=0)
        mu_m, sd_m = all_m.mean(0), all_m.var(0, unbiased=False).clamp_min(1e-8).sqrt()
        del all_m
        zs_tr = [((x - mu_s) / sd_s).clamp(-10.0, 10.0).float() for x in tr_sem_raw]
        zm_tr = [((x - mu_m) / sd_m).clamp(-10.0, 10.0).float() for x in tr_mot_raw]
        del tr_sem_raw, tr_mot_raw, tr_data["mllm"], tr_data["vmae"]
        in_folds = s4.build_inner_group_folds(tr_data["rows"], n_splits=4)

        t0 = time.monotonic()
        tau_mlp_3s, tau_mlp_s0 = compute_3seed_oof_tau99("mlp", zs_tr, zm_tr, y_tr, in_folds, batch_bags=bs_bags, device=device)
        tau_c1d_3s, tau_c1d_s0 = compute_3seed_oof_tau99("conv1d", zs_tr, zm_tr, y_tr, in_folds, batch_bags=bs_bags, device=device)
        m_mlp = cell["metrics"]["Dual_MLP_AsymMIL"]
        m_c1d = cell["metrics"]["Dual_Conv1D_AsymMIL"]
        stored_mlp = float(m_mlp["tau99"])
        stored_c1d = float(m_c1d["tau99"])
        already_3seed = (
            "tau99_single_seed_legacy" in m_mlp
            or str(dh.get("oof_calibration_protocol", "")).startswith("4-fold inner-OOF 3-seed")
        )
        if already_3seed:
            err = max(abs(tau_mlp_3s - stored_mlp), abs(tau_c1d_3s - stored_c1d))
            assert err < 1e-4, f"3-seed parity failed on {cell_key}: {err}"
            if "tau99_single_seed_legacy" in m_mlp and "tau99_single_seed_legacy" in m_c1d:
                old_mlp_t = float(m_mlp["tau99_single_seed_legacy"])
                old_c1d_t = float(m_c1d["tau99_single_seed_legacy"])
                s0_err = max(abs(tau_mlp_s0 - old_mlp_t), abs(tau_c1d_s0 - old_c1d_t))
                assert s0_err < 1e-4, f"Legacy seed-0 parity failed on {cell_key}: {s0_err}"
            else:
                old_mlp_t, old_c1d_t = tau_mlp_s0, tau_c1d_s0
            mode = "already-3seed"
        else:
            old_mlp_t, old_c1d_t = stored_mlp, stored_c1d
            err = max(abs(tau_mlp_s0 - old_mlp_t), abs(tau_c1d_s0 - old_c1d_t))
            assert err < 1e-4, f"Seed-0 parity failed on {cell_key}: {err}"
            mode = "legacy-seed0"

        rec = {
            "Dual_MLP_AsymMIL": {"tau99_3seed": tau_mlp_3s, "tau99_seed0": tau_mlp_s0, "tau99_old": old_mlp_t, "source_mode": mode},
            "Dual_Conv1D_AsymMIL": {"tau99_3seed": tau_c1d_3s, "tau99_seed0": tau_c1d_s0, "tau99_old": old_c1d_t, "source_mode": mode},
        }
        out_bb["canonical"][cell_key] = rec
        write_json(cell_cache, rec)
        print(f"[{bb}] {cell_key:24s} [{mode:13s}] ({time.monotonic()-t0:5.1f}s, err={err:.1e}) MLP {old_mlp_t:.4f}->{tau_mlp_3s:.4f} | C1D {old_c1d_t:.4f}->{tau_c1d_3s:.4f}", flush=True)
        del zs_tr, zm_tr
        gc.collect()
        torch.cuda.empty_cache()

    write_json(PARTIAL_DIR / f"{bb}_taus.json", out_bb)


def merge_and_rescore() -> None:
    print("\n================ MERGING 3-SEED OOF TAUS + RESCORING 12 CELLS + MSAD STATS ================", flush=True)
    partials = {bb: json.loads((PARTIAL_DIR / f"{bb}_taus.json").read_text()) for bb in BACKBONES}

    # 1. Update dual_highcap_results.json
    dh_path = P1_ROOT / "dual_highcap" / "dual_highcap_results.json"
    dh = json.loads(dh_path.read_text())
    sh_keep = set(json.loads(resolve_stage4_json("sh_content_split.json").read_text())["content_disjoint_test_ids"])
    dh["oof_calibration_protocol"] = "4-fold inner-OOF 3-seed ensemble mean (matching 3-seed test ensemble; legacy single-seed tau99 preserved in tau99_single_seed_legacy)"
    dh["recalibrated_at_utc"] = datetime.now(timezone.utc).isoformat()

    for bb in BACKBONES:
        for ds, reenc in CELLS:
            cell_key = f"{bb}__{ds}{'_reencoded' if reenc else ''}"
            cell = dh["cells"][cell_key]
            pred_npz = P1_ROOT / "dual_highcap" / "predictions" / cell["prediction_file"]
            assert sha256_file(pred_npz) == cell["prediction_sha256"]

            te_data = s4.load_official_test_dataset(bb, ds, reenc=reenc)
            keep_idx = [i for i, vid in enumerate(te_data["ids"]) if vid in sh_keep] if (ds == "sh" and reenc) else list(range(len(te_data["ids"])))
            te_ids = [te_data["ids"][i] for i in keep_idx]
            te_masks = [te_data["masks"][i] for i in keep_idx]
            te_spans = [te_data["spans"][i] for i in keep_idx]
            del te_data["mllm"], te_data["vmae"]

            m4_scores = load_npz_arm(resolve_stage4_pred(cell_key), "M4_MS_AsymLASP_Full", te_ids)
            mlp_scores = load_npz_arm(pred_npz, "Dual_MLP_AsymMIL_Ens", te_ids)
            c1d_scores = load_npz_arm(pred_npz, "Dual_Conv1D_AsymMIL_Ens", te_ids)
            with np.load(resolve_stage4_ckpt(cell_key), allow_pickle=False) as cz:
                m4_tau99 = float(cz["tau99_off"])

            t_info = partials[bb]["canonical"][cell_key]
            m4_m = s4.eval_official_metrics(m4_scores, te_masks, te_spans, tau99=m4_tau99)
            mlp_m = s4.eval_official_metrics(mlp_scores, te_masks, te_spans, tau99=t_info["Dual_MLP_AsymMIL"]["tau99_3seed"])
            c1d_m = s4.eval_official_metrics(c1d_scores, te_masks, te_spans, tau99=t_info["Dual_Conv1D_AsymMIL"]["tau99_3seed"])
            for nm, new_m in (("M4_archived", m4_m), ("Dual_MLP_AsymMIL", mlp_m), ("Dual_Conv1D_AsymMIL", c1d_m)):
                for mk in ("pooled_auc", "pooled_ap", "video_within"):
                    assert abs(new_m[mk] - cell["metrics"][nm][mk]) < 1e-10
            m4_m.update(vfar_at_frec80(m4_scores, te_masks, te_spans))
            mlp_m.update(vfar_at_frec80(mlp_scores, te_masks, te_spans))
            c1d_m.update(vfar_at_frec80(c1d_scores, te_masks, te_spans))
            mlp_m["tau99_single_seed_legacy"] = t_info["Dual_MLP_AsymMIL"]["tau99_old"]
            c1d_m["tau99_single_seed_legacy"] = t_info["Dual_Conv1D_AsymMIL"]["tau99_old"]
            cell["metrics"]["M4_archived"] = m4_m
            cell["metrics"]["Dual_MLP_AsymMIL"] = mlp_m
            cell["metrics"]["Dual_Conv1D_AsymMIL"] = c1d_m
            if ds == "xd" and not reenc and bb in dh.get("xd267_disjoint", {}):
                tr_groups = {str(r["group"]) for r in s4.load_train_dataset(bb, "xd", reenc=False)["rows"]}
                sub_idx = [i for i, g in enumerate(te_data["groups"]) if str(g) not in tr_groups]
                sub_masks = [te_masks[i] for i in sub_idx]
                sub_spans = [te_spans[i] for i in sub_idx]
                sub_m4 = [m4_scores[i] for i in sub_idx]
                sub_mlp = [mlp_scores[i] for i in sub_idx]
                sub_c1d = [c1d_scores[i] for i in sub_idx]
                sub_cell = dh["xd267_disjoint"][bb]
                sm4 = s4.eval_official_metrics(sub_m4, sub_masks, sub_spans, tau99=m4_tau99)
                smlp = s4.eval_official_metrics(sub_mlp, sub_masks, sub_spans, tau99=t_info["Dual_MLP_AsymMIL"]["tau99_3seed"])
                sc1d = s4.eval_official_metrics(sub_c1d, sub_masks, sub_spans, tau99=t_info["Dual_Conv1D_AsymMIL"]["tau99_3seed"])
                for nm, new_m in (("M4_archived", sm4), ("Dual_MLP_AsymMIL", smlp), ("Dual_Conv1D_AsymMIL", sc1d)):
                    for mk in ("pooled_auc", "pooled_ap", "video_within"):
                        assert abs(new_m[mk] - sub_cell["metrics"][nm][mk]) < 1e-10
                sm4.update(vfar_at_frec80(sub_m4, sub_masks, sub_spans))
                smlp.update(vfar_at_frec80(sub_mlp, sub_masks, sub_spans))
                sc1d.update(vfar_at_frec80(sub_c1d, sub_masks, sub_spans))
                smlp["tau99_single_seed_legacy"] = t_info["Dual_MLP_AsymMIL"]["tau99_old"]
                sc1d["tau99_single_seed_legacy"] = t_info["Dual_Conv1D_AsymMIL"]["tau99_old"]
                sub_cell["metrics"]["M4_archived"] = sm4
                sub_cell["metrics"]["Dual_MLP_AsymMIL"] = smlp
                sub_cell["metrics"]["Dual_Conv1D_AsymMIL"] = sc1d
            print(
                f"  {cell_key:24s} | M4 vFAR={m4_m['vFAR_99']:5.2f} (fR={m4_m['fRec_99']:5.1f}, @80={m4_m['vFAR_at_fRec80']:5.2f}) | "
                f"MLP vFAR={mlp_m['vFAR_99']:5.2f} (fR={mlp_m['fRec_99']:5.1f}, @80={mlp_m['vFAR_at_fRec80']:5.2f}) | "
                f"C1D vFAR={c1d_m['vFAR_99']:5.2f} (fR={c1d_m['fRec_99']:5.1f}, @80={c1d_m['vFAR_at_fRec80']:5.2f})",
                flush=True,
            )
    write_json(dh_path, dh)
    print(f"SAVED {dh_path} (sha256={sha256_file(dh_path)[:16]}...)", flush=True)

    # 2. Update msad_mosem_evaluation.json cleanly from SHA-256 locked Stage A predictions
    out_root = P1_ROOT / "msad_eval"
    proto_path = out_root / "msad_mosem_protocol_lock.json"
    sel_path = out_root / "msad_mosem_selection_lock.json"
    pred_path = out_root / "msad_mosem_prediction_lock.json"
    eval_path = out_root / "msad_mosem_evaluation.json"
    sel_lock = json.loads(sel_path.read_text())
    pred_lock = json.loads(pred_path.read_text())
    old_eval = json.loads(eval_path.read_text())
    tr_rows = json.loads(resolve_msad_manifest("train").read_text())["rows"]

    loaded_npzs, verified_hashes = {}, {}
    for bb in BACKBONES:
        entry = pred_lock["panels"][bb]
        pfile = out_root / "predictions" / entry["prediction_file"]
        actual = sha256_file(pfile)
        assert actual == entry["prediction_sha256"]
        verified_hashes[bb] = actual
        loaded_npzs[bb] = np.load(pfile, allow_pickle=False)

    video_ids = [str(x) for x in loaded_npzs["qwen"]["ids"].tolist()]
    frame_counts = [int(x) for x in loaded_npzs["qwen"]["frames"].tolist()]
    clip_counts = [int(x) for x in loaded_npzs["qwen"]["clip_counts"].tolist()]
    annot_path = MSAD_ROOT / "anomaly_annotation.csv"
    gt_masks, _, gt_meta = msad_mod.parse_msad_annotations(annot_path, video_ids, frame_counts, {r["id"] for r in tr_rows})

    raw_rows = list(csv.reader(l for l in annot_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()))
    vid_to_phys_scen: Dict[str, str] = {}
    test_lower = {v.lower(): v for v in video_ids}
    for row in raw_rows[1:]:
        nm = row[0].strip().lower()
        if nm in test_lower:
            vid_to_phys_scen[test_lower[nm]] = row[1].strip()

    n_vids = len(video_ids)
    gt_list = [gt_masks[vid] for vid in video_ids]
    y_all_frames = np.concatenate(gt_list)
    spans_list, pos_all, neg_all, vid_slices = [], [], [], []
    is_mixed = np.zeros(n_vids, dtype=bool)
    off = 0
    for i, nc in enumerate(clip_counts):
        sp, pc, nc_arr = msad_mod.clip_spans_and_counts(gt_list[i], nc)
        spans_list.append(sp); pos_all.append(pc); neg_all.append(nc_arr)
        vid_slices.append((off, off + nc)); off += nc
        if gt_list[i].any() and not gt_list[i].all():
            is_mixed[i] = True
    pos_flat, neg_flat = np.concatenate(pos_all), np.concatenate(neg_all)

    rng_v = np.random.default_rng(BOOT_SEED)
    boot_vid_mult = np.array([np.bincount(row, minlength=n_vids) for row in rng_v.integers(0, n_vids, size=(N_BOOT, n_vids))], dtype=np.int64)
    vid_cl_id = np.arange(n_vids, dtype=np.int64)
    clip_vid_cl = np.repeat(vid_cl_id, clip_counts)

    mixed_indices = np.flatnonzero(is_mixed)
    mixed_phys_scens = [vid_to_phys_scen[video_ids[i]] for i in mixed_indices]
    phys_scen_keys = sorted(set(mixed_phys_scens))
    phys_scen_counts = dict(sorted(Counter(mixed_phys_scens).items()))
    phys_scen_map = {s: idx for idx, s in enumerate(phys_scen_keys)}
    mixed_phys_cl = np.array([phys_scen_map[s] for s in mixed_phys_scens], dtype=np.int64)
    rng_ps = np.random.default_rng(BOOT_SEED)
    boot_ps_mult = np.array([np.bincount(row, minlength=len(phys_scen_keys)) for row in rng_ps.integers(0, len(phys_scen_keys), size=(N_BOOT, len(phys_scen_keys)))], dtype=np.int64)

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
        "clustering_note": (
            "Full-test AUC/AP/Within CIs use 240-video clustering because MSAD's official "
            "MSAD_normal_testing_videos folder omits physical-scenario labels. Mixed-video Within-AUC "
            "is additionally clustered across the 12 true physical scenarios annotated in "
            "anomaly_annotation.csv (97 mixed videos). Dual-MLP and Dual-Conv1D use exact 3-seed "
            "ensemble inner-OOF tau99 matching their 3-seed test ensembles."
        ),
        "ground_truth_summary": gt_meta,
        "backbones": {},
    }

    for bb in BACKBONES:
        entry = pred_lock["panels"][bb]
        npz = loaded_npzs[bb]
        tau_map = dict(entry["tau99_by_arm"])
        t_m = partials[bb]["msad"]
        tau_map["Dual_MLP_AsymMIL"] = t_m["Dual_MLP_AsymMIL"]["tau99_3seed"]
        tau_map["Dual_Conv1D_AsymMIL"] = t_m["Dual_Conv1D_AsymMIL"]["tau99_3seed"]

        arm_scores, w_per_vid_by_arm, boot_vid = {}, {}, {}
        for arm in msad_mod.ARM_NAMES:
            cf = np.asarray(npz[arm], dtype=np.float64)
            m, w_pv = msad_mod.eval_arm_metrics(cf, vid_slices, spans_list, gt_list, y_all_frames, is_mixed, tau_map.get(arm))
            m.update(vfar_at_frec80([cf[lo:hi] for lo, hi in vid_slices], gt_list, spans_list))
            if arm in t_m:
                m["tau99_single_seed_legacy"] = t_m[arm]["tau99_old"]
            for mk in ("pooled_auc", "pooled_ap", "video_within"):
                assert abs(m[mk] - old_eval["backbones"][bb]["scores"][arm][mk]) < 1e-10
            arm_scores[arm] = m
            w_per_vid_by_arm[arm] = w_pv
            boot_vid[arm] = msad_mod.cluster_bootstrap_curves(cf, w_pv, pos_flat, neg_flat, clip_vid_cl, vid_cl_id, is_mixed, boot_vid_mult)

        paired_vid, paired_phys_within = {}, {}
        for a, b in comparisons:
            comp = {}
            for k, mk in (("auc", "pooled_auc"), ("ap", "pooled_ap"), ("within", "video_within")):
                d = boot_vid[a][k] - boot_vid[b][k]
                d = d[np.isfinite(d)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                comp[k] = {"delta": float(arm_scores[a][mk] - arm_scores[b][mk]), "ci95": [float(lo), float(hi)], "p_le_0": float(np.mean(d <= 0.0))}
            paired_vid[f"{a}_minus_{b}"] = comp

            wa, wb = w_per_vid_by_arm[a][mixed_indices], w_per_vid_by_arm[b][mixed_indices]
            dw_ps = np.array([float(np.sum((wa - wb) * boot_ps_mult[bi][mixed_phys_cl]) / np.sum(boot_ps_mult[bi][mixed_phys_cl])) for bi in range(N_BOOT)])
            lo_w, hi_w = np.percentile(dw_ps, [2.5, 97.5])
            paired_phys_within[f"{a}_minus_{b}"] = {"delta": float(arm_scores[a]["video_within"] - arm_scores[b]["video_within"]), "ci95": [float(lo_w), float(hi_w)], "p_le_0": float(np.mean(dw_ps <= 0.0))}

        eval_out["backbones"][bb] = {
            "layer": entry["layer"],
            "selection_detail": sel_lock["decisions"][bb],
            "crg_off_w": entry["crg_off_w"], "crg_off_b": entry["crg_off_b"],
            "crg_cau_w": entry["crg_cau_w"], "crg_cau_b": entry["crg_cau_b"],
            "online_causal_max_abs_diff": entry["online_causal_max_abs_diff"],
            "dual_mlp_params_per_seed": entry["dual_mlp_params_per_seed"],
            "dual_conv1d_params_per_seed": entry["dual_conv1d_params_per_seed"],
            "scores": arm_scores,
            "neural_seed_summaries": old_eval["backbones"][bb]["neural_seed_summaries"],
            "paired_video_cluster": paired_vid,
            "paired_physical_scenario_within": paired_phys_within,
        }
        m4, dmlp, dc1d = arm_scores["M4_MS_AsymLASP_Full"], arm_scores["Dual_MLP_AsymMIL"], arm_scores["Dual_Conv1D_AsymMIL"]
        w_sm = paired_phys_within["M4_MS_AsymLASP_Full_minus_Single_MLLM_AsymLASP"]
        print(
            f"  MSAD {bb:10s} | M4 vFAR={m4['vFAR_99']:4.2f} (@80={m4['vFAR_at_fRec80']:4.2f}) | "
            f"MLP vFAR={dmlp['vFAR_99']:4.2f} fR={dmlp['fRec_99']:5.1f} (@80={dmlp['vFAR_at_fRec80']:4.2f}) | "
            f"C1D vFAR={dc1d['vFAR_99']:4.2f} fR={dc1d['fRec_99']:5.1f} (@80={dc1d['vFAR_at_fRec80']:4.2f}) | "
            f"12-PhysScen Within M4-SMLLM={w_sm['delta']:+.2f}[{w_sm['ci95'][0]:+.2f},{w_sm['ci95'][1]:+.2f}]",
            flush=True,
        )
    write_json(eval_path, eval_out)
    print(f"SAVED {eval_path} (sha256={sha256_file(eval_path)[:16]}...)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=BACKBONES, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.backbone:
        run_backbone_worker(args.backbone, device)
    elif args.merge:
        merge_and_rescore()
    else:
        for bb in BACKBONES:
            run_backbone_worker(bb, device)
        merge_and_rescore()


if __name__ == "__main__":
    main()
