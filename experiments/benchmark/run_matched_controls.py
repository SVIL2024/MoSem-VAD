"""Refit matched threshold and loss controls using the frozen benchmark inputs."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.nn import functional as F

from mosem_vad import ms_asymlasp as ms
from run_stage4_correction import (
    BACKBONES, CAUSAL, FULL, configure, read_json, sha256, test_metadata,
)

SINGLE = "Single_MLLM_AsymLASP"
CELLS = tuple(f"{bb}__{ds}" for ds in ("ucf", "xd", "sh_reencoded") for bb in BACKBONES)
ARMS = {
    "AsymNormal": {"eta": 0.25, "normalize_by_all_clips": False},
    "Asym1S": {"eta": 0.25, "normalize_by_all_clips": True},
    "BagOnly": {"eta": 0.0, "normalize_by_all_clips": False},
}


def moment(values):
    flat = torch.cat(values)
    return flat.mean(0), flat.var(0, unbiased=False).clamp_min(1e-8).sqrt()


def geometry(sem, mot):
    mu_s, sd_s = moment(sem)
    mu_m, sd_m = moment(mot) if mot is not None else (None, None)
    dim = math.sqrt(sem[0].shape[1])

    def transform(xs, xm):
        zs = ((xs - mu_s) / sd_s).clamp(-10.0, 10.0)
        zm = ((xm - mu_m) / sd_m).clamp(-10.0, 10.0) if xm is not None else None
        w = ms.ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
        us = F.normalize(w @ zs, dim=-1, eps=1e-6) * dim
        um = None
        if zm is not None:
            wm = ms.ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
            um = F.normalize(wm @ zm, dim=-1, eps=1e-6) * math.sqrt(zm.shape[1])
        return us, um, w

    return transform


def fit_head(features, labels, indices, options, maxiter):
    selected = [features[i] for i in indices]
    device = features[0].device
    fit = ms.fit_asym_mil_fp64(
        torch.cat(selected), [len(x) for x in selected], labels[indices],
        device=str(device), maxiter=maxiter, **options,
    )
    if not fit.converged:
        raise RuntimeError(f"Stream head gradient {fit.grad_norm:g} exceeds tolerance")
    return torch.as_tensor(fit.w, device=device), fit.b, fit.grad_norm


def normal_q95(logits, labels, fitting):
    return float(torch.quantile(torch.cat([
        logits[i].sigmoid() for i in fitting if labels[i] == 0
    ]), 0.95))


def groups_for(rows):
    return [str(row.get("scene", row["group"])) for row in rows]


def check_folds(folds, groups):
    assert len(folds) == 4
    assert sorted(i for _, hold in folds for i in hold) == list(range(len(groups)))
    for fit, hold in folds:
        assert not {groups[i] for i in fit} & {groups[i] for i in hold}


def fold_receipt(fit, hold, groups, labels, features, **fit_info):
    normal = [i for i in hold if labels[i] == 0]
    return {
        "fit_groups": sorted({groups[i] for i in fit}),
        "held_out_groups": sorted({groups[i] for i in hold}),
        "held_out_normal_bags": len(normal),
        "held_out_normal_clips": sum(len(features[i]) for i in normal),
        **fit_info,
    }


def tensor(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float64)


def prior_scores(gate, sem, bank, geometry_rows):
    return [gate.prior_z(xs, bank, geom[2]) for xs, geom in zip(sem, geometry_rows)]


def single_fit(sem, labels, bank):
    transform = geometry(sem, None)
    geom = [transform(xs, None) for xs in sem]
    prop = [g[0] for g in geom]
    w, b, grad = fit_head(prop, labels, list(range(len(labels))), {}, 1000)
    gate = ms.NormalWhitenedPriorGate.fit(sem, [u @ w + b for u in prop], labels, bank)
    return transform, prop, geom, gate, w, b, grad


def smoothed(logits):
    return ms.causal_denoise_1d(logits.sigmoid()).cpu().numpy()


def single_thresholds(train, bank, master, archived):
    labels, rows = train["y"], train["rows"]
    groups = groups_for(rows)
    sem = [tensor(x[:, 0], master.DEVICE) for x in train["mllm"]]
    _, prop, geom, gate, w, b, grad = single_fit(sem, labels, bank)
    prior = prior_scores(gate, sem, bank, geom)
    normal = np.flatnonzero(labels == 0)
    legacy_scores = np.concatenate([smoothed(gate.apply_gate(prop[i] @ w + b, prior[i])) for i in normal])

    # The original M4 fit shares transforms across inner folds. Refit only the
    # head and gate quantile inside each inner fitting fold, as for M4.
    inner = master.build_inner_group_folds(rows, n_splits=4)
    outer = ms.build_inner_group_folds(groups, labels, n_splits=4)
    check_folds(inner, groups)
    check_folds(outer, groups)
    assert inner == outer
    inner_scores, outer_scores = [], []
    inner_receipts, outer_receipts = [], []
    for fitting, held_out in inner:
        wi, bi, gi = fit_head(prop, labels, fitting, {}, 500)
        logits = {i: prop[i] @ wi + bi for i in fitting}
        q95 = normal_q95(logits, labels, fitting)
        fold_gate = replace(gate, q95_vis=q95)
        inner_scores.extend(smoothed(fold_gate.apply_gate(prop[i] @ wi + bi, prior[i]))
                            for i in held_out if labels[i] == 0)
        inner_receipts.append(fold_receipt(
            fitting, held_out, groups, labels, sem, q95=q95, stream_grad_norm=gi,
        ))

    # Each outer fold fits standardization, prior whitening, gate and head
    # on its training groups. Its held-out normal clips are used only to score.
    for (fitting, held_out), comparison in zip(outer, archived):
        transform, _, _, fold_gate, wi, bi, gi = single_fit(
            [sem[i] for i in fitting], labels[fitting], bank,
        )
        for i in held_out:
            if labels[i] == 0:
                ui, _, ai = transform(sem[i], None)
                ti = fold_gate.prior_z(sem[i], bank, ai)
                outer_scores.append(smoothed(fold_gate.apply_gate(ui @ wi + bi, ti)))
        receipt = fold_receipt(
            fitting, held_out, groups, labels, sem,
            q95=fold_gate.q95_vis, stream_grad_norm=gi,
        )
        for field in ("fit_groups", "held_out_groups", "held_out_normal_bags", "held_out_normal_clips"):
            assert receipt[field] == comparison[field], field
        outer_receipts.append(receipt)

    return (
        {"in_sample_legacy": legacy_scores,
         "inner_head_oof": np.concatenate(inner_scores),
         "outer_group_crossfit": np.concatenate(outer_scores)},
        {"inner_head_oof": inner_receipts, "outer_group_crossfit": outer_receipts},
        grad,
    )


def axis_from(meta, keep):
    spans = [np.asarray(meta["spans"][i]) for i in keep]
    pos = [np.add.reduceat(meta["masks"][i].astype(np.int64), np.r_[0, np.cumsum(sp)[:-1]])
           for i, sp in zip(keep, spans)]
    return {
        "ids": np.array([meta["ids"][i] for i in keep]),
        "clip_counts": np.array([len(s) for s in spans], dtype=np.int32),
        "positive_frames": np.concatenate(pos).astype(np.uint8),
        "negative_frames": np.concatenate([s - p for s, p in zip(spans, pos)]).astype(np.uint8),
    }


def operating_point(scores, axis, tau):
    # An event is a contiguous run of clips overlapping positive frames.
    # First-alarm delay is measured in clips within a detected event.
    positive = axis["positive_frames"]
    cuts = np.cumsum(axis["clip_counts"])[:-1]
    alarm = scores >= tau
    normal_fires, delays = [], []
    n_events = 0
    for pos, fired in zip(np.split(positive, cuts), np.split(alarm, cuts)):
        if not pos.any():
            normal_fires.append(bool(fired.any()))
            continue
        on = (pos > 0).astype(np.int8)
        change = np.diff(np.r_[0, on, 0])
        for start, stop in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1)):
            n_events += 1
            hits = np.flatnonzero(fired[start:stop])
            if len(hits):
                delays.append(int(hits[0]))
    return {
        "tau99": float(tau),
        "vFAR_99": float(np.mean(normal_fires) * 100),
        "fRec_99": float(positive[alarm].sum() / positive.sum() * 100),
        "event_recall": float(len(delays) / n_events * 100),
        "detected_events": len(delays),
        "n_events": n_events,
        "mean_delay_clips": float(np.mean(delays)) if delays else None,
        "median_delay_clips": float(np.median(delays)) if delays else None,
    }


def holdout_indices(meta, ds, split):
    selected = set(split["content_disjoint_test_ids"]) if ds == "sh" else set(meta["ids"])
    keep = [i for i, vid in enumerate(meta["ids"]) if vid in selected]
    assert len(keep) == len(selected) == {"ucf": 290, "xd": 800, "sh": 196}[ds]
    return keep


def calibrate_cell(key, layer, train, bank, master, meta, keep, fit_root):
    cal_path = fit_root / "calibration" / f"{key}.json"
    cell_path = fit_root / "cells" / f"{key}.json"
    pred_path = fit_root / "predictions" / f"{key}_preds.npz"
    archived = read_json(cal_path)
    cell = read_json(cell_path)
    axis = axis_from(meta, keep)
    normal_scores, receipts, grad = single_thresholds(train, bank, master, archived["folds"])

    with np.load(pred_path, allow_pickle=False) as pred:
        assert list(pred["ids"]) == meta["ids"]
        lengths = [len(s) for s in meta["spans"]]
        assert list(pred["clip_counts"]) == lengths
        cuts = np.cumsum(lengths)[:-1]
        scores = {}
        for arm in (SINGLE, FULL, CAUSAL):
            per_video = np.split(pred[arm], cuts)
            scores[arm] = np.concatenate([per_video[i] for i in keep])
    legacy_tau = float(np.quantile(normal_scores["in_sample_legacy"], 0.99))
    assert abs(legacy_tau - cell["taus"][SINGLE]) < 2e-7, (key, legacy_tau, cell["taus"][SINGLE])
    assert all(len(values) == len(normal_scores["in_sample_legacy"]) for values in normal_scores.values())
    checks = {
        "in_sample_legacy": {"S-MLLM": operating_point(scores[SINGLE], axis, cell["taus"][SINGLE])},
        "equal_fRec_80_post_hoc": {},
    }
    for protocol in ("inner_head_oof", "outer_group_crossfit"):
        tau = float(np.quantile(normal_scores[protocol], 0.99))
        comparison = archived["scores"]["off"][protocol]
        reference = operating_point(scores[FULL], axis, comparison["tau99"])
        for metric in ("vFAR_99", "fRec_99"):
            assert abs(reference[metric] - comparison[metric]) < 1e-9, (key, protocol, metric)
        checks[protocol] = {
            "S-MLLM": operating_point(scores[SINGLE], axis, tau),
            "M4": reference,
        }
    for arm, label in ((SINGLE, "S-MLLM"), (FULL, "M4")):
        tau = float(np.quantile(np.repeat(scores[arm], axis["positive_frames"]), 1.0 - 0.80))
        checks["equal_fRec_80_post_hoc"][label] = operating_point(scores[arm], axis, tau)
    checks["causal_inner_head_oof"] = {
        "M5": operating_point(scores[CAUSAL], axis, cell["taus"][CAUSAL]),
    }
    return {
        "layer": layer, "videos": len(keep), "normal_clips": len(normal_scores["inner_head_oof"]),
        "folds": receipts, "full_fit_gradient_norm": grad, "points": checks,
        "input_sha256": {p.name: sha256(p) for p in (cal_path, cell_path, pred_path)},
    }, {**axis, **normal_scores, **scores}


def weighted_rank(scores, axis):
    positives, negatives = axis["positive_frames"], axis["negative_frames"]
    cuts = np.cumsum(axis["clip_counts"])[:-1]

    def weighted(p, n, s, metric):
        return float(metric(np.repeat([1, 0], len(s)), np.tile(s, 2),
                            sample_weight=np.r_[p, n]) * 100)

    within = [weighted(p, n, s, roc_auc_score)
              for p, n, s in zip(np.split(positives, cuts), np.split(negatives, cuts), np.split(scores, cuts))
              if p.any() and n.any()]
    return {
        "pooled_auc": weighted(positives, negatives, scores, roc_auc_score),
        "pooled_ap": weighted(positives, negatives, scores, average_precision_score),
        "video_within": float(np.mean(within)), "n_mixed": len(within),
    }


def ablate_cell(key, ds, layer, train, bank, master, finish, meta, keep, fit_root):
    labels, rows, device = train["y"], train["rows"], master.DEVICE
    sem = [tensor(x[:, 0], device) for x in train["mllm"]]
    mot = [tensor(x, device) for x in train["vmae"]]
    view = geometry(sem, mot)
    geom = [view(xs, xm) for xs, xm in zip(sem, mot)]
    prop_s, prop_m, _ = zip(*geom)
    all_rows = list(range(len(labels)))
    folds = master.build_inner_group_folds(rows, n_splits=4)
    check_folds(folds, groups_for(rows))
    models, receipts = {}, {}
    for arm, options in ARMS.items():
        ws, bs, gs = fit_head(prop_s, labels, all_rows, options, 1000)
        wm, bm, gm = fit_head(prop_m, labels, all_rows, options, 1000)
        gate = ms.NormalWhitenedPriorGate.fit(sem, [u @ ws + bs for u in prop_s], labels, bank)
        prior = prior_scores(gate, sem, bank, geom)
        oof_s, oof_m = [None] * len(labels), [None] * len(labels)
        gradients = [gs, gm]
        for fitting, held_out in folds:
            wsi, bsi, gsi = fit_head(prop_s, labels, fitting, options, 500)
            wmi, bmi, gmi = fit_head(prop_m, labels, fitting, options, 500)
            gradients.extend((gsi, gmi))
            logits = {i: prop_s[i] @ wsi + bsi for i in fitting}
            fold_gate = replace(gate, q95_vis=normal_q95(logits, labels, fitting))
            for i in held_out:
                oof_s[i] = fold_gate.apply_gate(prop_s[i] @ wsi + bsi, prior[i])
                oof_m[i] = prop_m[i] @ wmi + bmi
        crg = ms.OOFCRGFusion.fit(oof_s, oof_m, labels, device=str(device), **options)
        models[arm] = (ws, bs, wm, bm, gate, crg)
        receipts[arm] = {
            "max_stream_gradient_norm": max(gradients),
            "fusion_converged": crg.converged,
            "fusion_weights": crg.w.tolist(), "fusion_bias": crg.b,
        }
        print(f"{key} {arm} fit {receipts[arm]}", flush=True)

    test = finish.load_test_subset_layers(key.split("__")[0], ds, [layer], reenc=ds == "sh")
    assert test["ids"] == meta["ids"]
    scores = {arm: [] for arm in models}
    for i in keep:
        xs = tensor(test["mllm"][i][:, 0], device)
        xm = tensor(test["vmae"][i], device)
        us, um, affinity = view(xs, xm)
        for arm, (ws, bs, wm, bm, gate, crg) in models.items():
            gated = gate.apply_gate(us @ ws + bs, gate.prior_z(xs, bank, affinity))
            scores[arm].append(crg.predict_probs(gated, um @ wm + bm).cpu().numpy())
    flat = {arm: np.concatenate(parts) for arm, parts in scores.items()}

    archive_scores = fit_root / "attribution" / f"{key}_scores.npz"
    archive_json = archive_scores.with_name(f"{key}.json")
    archive_metrics = read_json(archive_json)["metrics"]
    axis = axis_from(meta, keep)
    with np.load(archive_scores, allow_pickle=False) as z:
        assert np.array_equal(z["ids"], axis["ids"])
        assert np.array_equal(z["clip_counts"], axis["clip_counts"])
        flat["Sym"] = z["Dual_SymMIL"]
        flat["AsymPublished"] = z["CRG_Full"]
    metrics = {arm: weighted_rank(value, axis) for arm, value in flat.items()}
    for arm, archived_arm in (("Sym", "Dual_SymMIL"), ("AsymPublished", "CRG_Full"), ("AsymNormal", "CRG_Full")):
        for metric in ("pooled_auc", "pooled_ap", "video_within"):
            tolerance = 0.005 if arm == "AsymNormal" else 1e-9
            assert abs(metrics[arm][metric] - archive_metrics[archived_arm][metric]) < tolerance, (key, arm, metric)
    return {
        "layer": layer, "videos": len(keep), "metrics": metrics, "fit": receipts,
        "asym_replay_max_probability_difference": float(np.max(np.abs(flat["AsymNormal"] - flat["AsymPublished"]))),
        "input_sha256": {p.name: sha256(p) for p in (archive_scores, archive_json)},
    }, {**axis, **flat}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("calibration", "ablation"))
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--fit-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stem = {"calibration": "symmetric_tau99_calibration", "ablation": "asym_normalization_ablation"}[args.experiment]
    report, arrays = (args.output / f"{stem}{suffix}" for suffix in (".json", "_scores.npz"))
    if report.exists() or arrays.exists():
        raise FileExistsError(stem)
    master, finish = configure(args.route.resolve(), args.output.resolve())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if master.DEVICE.type != "cuda":
        raise RuntimeError("Run this controlled refit on the frozen-cache GPU environment.")
    fit_root = args.fit_reference.resolve()
    lock_path, split_path = (fit_root / name for name in ("protocol_lock.json", "sh_content_split.json"))
    lock, split = read_json(lock_path), read_json(split_path)
    result = {
        "protocol": "Retrospective fixed-feature controls, four source-disjoint folds.",
        "environment": {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__)},
        "source_sha256": {p.name: sha256(p) for p in (Path(__file__), Path(ms.__file__))},
        "reference_sha256": {p.name: sha256(p) for p in (lock_path, split_path)},
        "cells": {},
    }
    print(json.dumps(result, allow_nan=False), flush=True)
    evidence = {}
    for key in CELLS:
        start = time.perf_counter()
        bb, suffix = key.split("__")
        ds = "sh" if suffix == "sh_reencoded" else suffix
        layer = lock["selected_layers"][key]
        train = finish.load_train_subset_layers(bb, ds, [layer], reenc=ds == "sh")
        if ds == "sh":
            assert sorted(row["id"] for row in train["rows"]) == split["train_ids"]
        bank = F.normalize(master.load_banks(bb)["G"][master.rd.COMMON[bb].index(layer)], dim=-1)
        meta = test_metadata(master, finish, ds)
        keep = holdout_indices(meta, ds, split)
        if args.experiment == "calibration":
            record, data = calibrate_cell(key, layer, train, bank, master, meta, keep, fit_root)
        else:
            record, data = ablate_cell(key, ds, layer, train, bank, master, finish, meta, keep, fit_root)
        result["cells"][key] = record
        evidence.update({f"{key}/{field}": value for field, value in data.items()})
        print(f"{key} L{layer}, {time.perf_counter() - start:.2f}s "
              + json.dumps(record.get("points", record.get("metrics")), allow_nan=False), flush=True)
        del train, meta
        torch.cuda.empty_cache()
    with arrays.open("xb") as stream:
        np.savez_compressed(stream, **evidence)
    result["scores_sha256"] = sha256(arrays)
    with report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{report.name} sha256={sha256(report)}", flush=True)
    print(f"{arrays.name} sha256={result['scores_sha256']}", flush=True)


if __name__ == "__main__":
    main()
