#!/usr/bin/env python3
"""Check released artifacts and named manuscript table rows against their source results."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from statistics import median
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mosem_vad.artifacts import checkpoints_root, results_root
from mosem_vad.baselines import mlp_parameter_count
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_benchmark import order_and_ties, rank_counts, read_axis

RESULTS = results_root(REPO)
CURRENT = RESULTS / "benchmark"
ARCHIVE = RESULTS / "development"
REFIT = RESULTS / "refit"
CKPT_ROOT = checkpoints_root(REPO)
REFIT_INPUTS = CURRENT / "refit_inputs.zip"
BACKBONES = {
    "qwen": ("Qwen", "Qwen2.5-VL-7B"),
    "internvl3": ("IVL3", "InternVL3-8B"),
    "internvl25": ("IVL2.5", "InternVL2.5-8B"),
}
DATASETS = {"ucf": "UCF", "xd": "XD", "sh": "SH-196 Orig", "sh_reencoded": "SH-196 H.264"}
PRIMARY_SETS = ("ucf", "xd", "sh_reencoded")
B2, MLP = "B2_S2", "B4_MLP_4M"
SINGLE, MOTION, JOINT = "Single_MLLM_AsymLASP", "Single_Motion_AsymMIL", "M2_Joint_MSFTAP_FP64"
FULL, CAUSAL, CANON = "M4_MS_AsymLASP_Full", "M5_MS_AsymLASP_Causal", "Canon4_AllLayers"
CORE_METRICS = ("pooled_auc", "pooled_ap", "video_within")
DEV_ARMS = ("B1_MLLM_AsymLASP", "B2_Motion_AsymMIL",
            "M1_MSFTAP_MLLM_Only", "M4_Full_MS_AsymLASP", "M5_Full_Causal")
NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?")
EMPHASIS = re.compile(r"\\(textbf|underline)\{([^{}]*)\}")


def load(path: Path):
    def invalid(value):
        raise ValueError(f"{path}: invalid JSON number {value}")

    return json.loads(path.read_bytes(), parse_constant=invalid)


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def f(value, digits=2):
    return f"{value:.{digits}f}"


def signed(value, digits=2):
    return f"{value:+.{digits}f}"


def tex_contains(text, token):
    """Match equivalent TeX spacing around interval brackets."""
    return token in text or token.replace(r"\,[", r"\,\allowbreak[") in text


def interval(record):
    return [signed(x, 3 if 0 < abs(x) < 0.005 else 2)
            for x in (record["delta"], *record["ci95"])]


def metric_values(row, keys=CORE_METRICS, digits=2):
    return [f(row[key], digits) for key in keys]


class Ledger:
    def __init__(self):
        self.section = ""
        self.attempted = Counter()
        self.matched = Counter()
        self.errors = []

    def equal(self, at, actual, expected):
        self.attempted[self.section] += 1
        if actual == expected:
            self.matched[self.section] += 1
        else:
            self.errors.append(f"{self.section} {at}: found {actual!r}, expected {expected!r}")

    def cells(self, row, index, values, styles=None):
        line, columns = row
        cell = columns[index]
        scan = cell.replace(r"\multirow{2}{*}", "").replace("--", "  ")
        scan = re.sub(r"(?<=\d),(?=\d{3}\b)", "", scan)
        numbers = list(NUMBER.finditer(scan))
        actual = [n.group() for n in numbers]
        where = f"line {line}, col {index + 1}"
        if len(actual) != len(values):
            self.equal(where, actual, values)
            return
        for idx, (value, target) in enumerate(zip(actual, values), 1):
            self.equal(f"{where}, value {idx}", value, target)
        if styles is not None:
            wrappers = list(EMPHASIS.finditer(scan))
            for idx, (token, style) in enumerate(zip(numbers, styles), 1):
                found = next((match.group(1) for match in wrappers
                              if match.start(2) <= token.start() < match.end(2)), "")
                self.equal(f"{where}, style {idx}", found, style)

    def ci(self, row, index, data, check_style=True, allow_dagger=False):
        self.cells(row, index, interval(data), None)
        if check_style:
            line, cols = row
            cell = cols[index]
            where = f"line {line}, col {index + 1}"
            has_star = ("^*" in cell) or (r"\textbf{" in cell)
            self.equal(f"{where}, positive marker", has_star, data["ci95"][0] > 0)
            if allow_dagger:
                self.equal(f"{where}, negative marker", r"\dagger" in cell, data["ci95"][1] < 0)

    def plain_ci(self, row, index, data):
        """Main tables print the full signed interval without significance markers."""
        delta, low, high = interval(data)
        self.equal(f"line {row[0]}, col {index + 1} signed interval",
                   row[1][index], rf"${delta}\,[{low},{high}]$")

    def report(self):
        for section, attempted in self.attempted.items():
            print(f"{section}: {self.matched[section]}/{attempted}")
        print(f"TOTAL: {self.matched.total()}/{self.attempted.total()} checks matched")
        for error in self.errors:
            print(f"  {error}")
        return not self.errors


def rows(path, label):
    """Read one labelled table, preserving row/column position and emphasis."""
    source = path.read_text(encoding="utf-8")
    anchor = rf"\label{{{label}}}"
    if source.count(anchor) != 1:
        raise ValueError(f"{path}: expected one {anchor}")
    start = source.index(anchor)
    end = re.search(r"\\end\{table\*?\}", source[start:]).start() + start
    first_line = source[:start].count("\n") + 1
    return [(line, re.split(r" (?<!\\)& ", text.rstrip().removesuffix(r"\\").rstrip()))
            for line, text in enumerate(source[start:end].splitlines(), first_line)
            if (" & " in text or "Locked Layers:" in text)
            and text.rstrip().endswith(r"\\")]


def select(table, prefix, column=0):
    hits = [row for row in table if row[1][column].startswith(prefix)]
    if len(hits) != 1:
        raise ValueError(f"Expected exactly one row starting with {prefix!r}: {hits}")
    return hits[0]


def group_rows(sets=PRIMARY_SETS):
    for ds in sets:
        for bb, (short, _) in BACKBONES.items():
            yield ds, bb, f"{bb}__{ds}", f"{DATASETS[ds]} {short}"


def metric_cell(data, bb, ds):
    key = f"{bb}__{ds}"
    section = "part1_content_disjoint" if ds.startswith("sh") else "part1_official"
    return data[section][key]


def stage_stats(data, bb, ds, arm):
    return metric_cell(data, bb, ds)["metrics"][arm]


def best_styles(values, actual, second=False):
    ranks = [sorted(set(column), key=float, reverse=True) for column in zip(*values)]
    return ["textbf" if value == rank[0] else "underline" if second and value == rank[1] else ""
            for value, rank in zip(actual, ranks)]


def close(checks, name, found, expected, tolerance=1e-9):
    if found is None or expected is None:
        checks.equal(name, found, expected)
    else:
        checks.equal(name, math.isclose(found, expected, rel_tol=0, abs_tol=tolerance), True)


def check_streaming(checks):
    checks.section = "Streaming benchmark and stdout"
    path = RESULTS / "streaming_head_benchmark.json"
    run = load(path)
    metadata = run["metadata"]
    log = path.with_suffix(".log").read_text(encoding="utf-8").splitlines()
    checks.equal("final JSON digest in stdout", log[-1].split()[-1], sha(path))
    for key, value in json.loads(log[0].removeprefix("METADATA ")).items():
        checks.equal(f"stdout {key}", metadata[key], value)
    checks.equal("benchmark source", sha(REPO / "scripts/analysis/bench_streaming_head.py"), metadata["script_sha256"])
    provenance = load(CURRENT / "streaming_provenance.json")
    checks.equal("sanitized streaming JSON", sha(path), provenance["sanitized_json_sha256"])
    checks.equal("sanitized streaming log", sha(path.with_suffix(".log")), provenance["sanitized_log_sha256"])
    checks.equal("as-run engine source", metadata["engine_source_sha256"], provenance["engine_as_run_sha256"])
    checks.equal("release engine source", sha(REPO / "src/mosem_vad/ms_asymlasp.py"),
                 provenance["engine_release_sha256"])
    checks.equal("as-run UCF axis", metadata["axis_sha256"], provenance["axis_as_run_sha256"])
    with zipfile.ZipFile(REFIT_INPUTS) as inputs:
        release_axis = inputs.read(provenance["axis_release_member"])
    checks.equal("release UCF axis", hashlib.sha256(release_axis).hexdigest(), provenance["axis_release_sha256"])
    ordered_rows = json.loads(release_axis)["rows"]
    fields = ("id", "frames", "label", "group")
    canonical_rows = [[row[field] for field in fields] for row in ordered_rows]
    canonical_axis = json.dumps(canonical_rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    checks.equal("ordered UCF ID, frames, label and group",
                 hashlib.sha256(canonical_axis).hexdigest(), provenance["axis_ordered_rows_sha256"])
    checkpoint = REPO / "checkpoints/ms_asymlasp/internvl3__ucf_ms_asymlasp.npz"
    checks.equal("benchmark checkpoint", sha(checkpoint), metadata["checkpoint_sha256"])
    checks.equal("arithmetic", metadata["dtype"], "float64")
    checks.equal("memory unit", run["memory"]["unit"], "MiB")

    axis = load(CURRENT / "replay/ucf_axis.json")
    parity = run["equivalence"]
    videos = parity["per_video"]
    expected_clips = {vid: (row["frames"] + 23) // 24 for vid, row in axis.items()}
    checks.equal("official ordered video IDs", [row["id"] for row in videos], [row["id"] for row in ordered_rows])
    checks.equal("official clip axis", {r["id"]: r["clips"] for r in videos}, expected_clips)
    checks.equal("video count", len(videos), 290)
    checks.equal("reported video count", parity["videos"], len(videos))
    checks.equal("clip count", parity["clips"], sum(expected_clips.values()))
    checks.equal("longest", parity["longest_clips"], max(expected_clips.values()))
    checks.equal("global maximum", parity["max_abs_diff"], max(r["max_abs_diff"] for r in videos))
    n_passed = sum(r["max_abs_diff"] <= parity["tolerance"] for r in videos)
    checks.equal("reported parity count", parity["videos_passed"], n_passed)
    checks.equal("all videos passed", n_passed, len(videos))
    parity_lines = [line.split() for line in log if line.startswith("PARITY ")]
    checks.equal("stdout parity rows", len(parity_lines), len(videos))
    for i, (fields, row) in enumerate(zip(parity_lines, videos), 1):
        checks.equal(f"stdout parity {i}", (int(fields[1]), fields[2], int(fields[3]), float(fields[4])),
                     (i, row["id"], row["clips"], row["max_abs_diff"]))

    latency = run["latency"]
    for device in ("cpu", "gpu"):
        timing = latency[device]
        samples = timing["samples_ms"]
        checks.equal(f"{device} pure-step sample count", len(samples), latency["repeats"] * latency["prefix_clips"])
        fields = next(line.split() for line in log if line.startswith(f"TIMING {device} "))
        for i, (field, percentile) in enumerate((("p50_ms_clip", 0.50), ("p95_ms_clip", 0.95)), 2):
            close(checks, f"{device} {field}", float(np.quantile(samples, percentile)), timing[field], 1e-12)
            checks.equal(f"stdout {device} {field}", float(fields[i]), timing[field])
    memory = run["memory"]["by_length"]
    checks.equal("memory lengths", set(memory), {"100", "500", "2000"})
    for length, arms in memory.items():
        fields = next(line.split(maxsplit=2) for line in log if line.startswith(f"MEMORY {length} "))
        checks.equal(f"stdout memory T={length}", json.loads(fields[2]), arms)
        checks.equal(f"memory arms T={length}", set(arms), {"stateful", "banded_batch", "dense_batch"})
        for arm, record in arms.items():
            checks.equal(f"{length} {arm} repeats", len(record["peaks_bytes"]), 3)
            checks.equal(f"{length} {arm} MiB", record["peak_mib"], median(record["peaks_bytes"]) / 2**20)
            checks.equal(f"{length} {arm} parity", record["max_abs_diff"] <= parity["tolerance"], True)
    return run


def rank_from_clip_counts(scores, positive, negative, counts):
    def metric(score, p, n, measure):
        return 100 * float(measure(np.r_[np.ones(len(score)), np.zeros(len(score))],
                                   np.r_[score, score], sample_weight=np.r_[p, n]))

    stops = np.cumsum(counts)
    within = []
    for a, b in zip(np.r_[0, stops[:-1]], stops):
        if positive[a:b].any() and negative[a:b].any():
            within.append(metric(scores[a:b], positive[a:b], negative[a:b], roc_auc_score))
    return (metric(scores, positive, negative, roc_auc_score),
            metric(scores, positive, negative, average_precision_score), float(np.mean(within)), len(within))


def check_loso(checks, mask_dir=None):
    checks.section = "Independent SH-238 B4 MLP"
    path = CURRENT / "sh238_loso_b4_mlp.json"
    result = load(path)
    log = path.with_suffix(".log").read_text(encoding="utf-8").splitlines()
    meta = result["metadata"]
    checks.equal("stdout metadata", json.loads(log[0].removeprefix("METADATA ")), meta)
    checks.equal("final JSON digest in stdout", log[-1].split()[-1], sha(path))
    b4_prov = load(CURRENT / "sh238_loso_provenance.json")
    checks.equal("B4 as-run script", meta["script_sha256"], b4_prov["script_as_run_sha256"])
    checks.equal("B4 release script", sha(REPO / "experiments/loso/bench_sh238_loso_b4.py"), b4_prov["script_release_sha256"])
    checks.equal("sanitized B4 log", sha(path.with_suffix(".log")), b4_prov["sanitized_log_sha256"])
    fold_path = REPO / "splits/sh_train238_loso.json"
    checks.equal("SH-238 fold manifest", sha(fold_path), meta["folds_sha256"])
    folds = load(fold_path)["folds"]
    with zipfile.ZipFile(REFIT_INPUTS) as inputs:
        checks.equal("packaged SH-238 fold manifest",
                     hashlib.sha256(inputs.read("benchmark/splits/sh_train238_loso.json")).hexdigest(),
                     meta["folds_sha256"])
        manifest = inputs.read("benchmark/splits/admitted_train_sh.json")
        checks.equal("SH-238 training manifest", hashlib.sha256(manifest).hexdigest(), meta["rows_sha256"])
    admitted = {row["id"]: row for row in json.loads(manifest)["rows"]}
    clip_axis = {}
    positive_axis = {}
    mask_digest = hashlib.sha256()
    for vid, row in admitted.items():
        frames = row["frames"]
        clip_axis[vid] = [min(24, frames - i * 24) for i in row["indices"]]
        if mask_dir is not None:
            mask = (np.load(mask_dir / f"{vid}.npy", allow_pickle=False).reshape(-1)
                    if row["label"] else np.zeros(frames, dtype=np.uint8))
            checks.equal(f"{vid} binary frame mask", len(mask) == frames and np.isin(mask, (0, 1)).all(), True)
            mask_digest.update(vid.encode("utf-8"))
            mask_digest.update(mask.astype(np.uint8).tobytes())
            positive_axis[vid] = [int(mask[i * 24:(i + 1) * 24].sum()) for i in row["indices"]]
        elif not row["label"]:
            positive_axis[vid] = [0] * len(clip_axis[vid])
    if mask_dir is not None:
        checks.equal("as-run SH-238 mask axis", mask_digest.hexdigest(), meta["mask_axis_sha256"])
    checks.equal("held-out scene count", len(folds), meta["folds"])
    checks.equal("seeds", meta["seeds"], [42, 234, 2026])
    checks.equal("locked layer", meta["layer"], 24)
    checks.equal("MLP params", meta["parameters_per_seed"], mlp_parameter_count(3584))
    for bb, record in result["backbones"].items():
        per_video = record["per_video"]
        expected_ids = set(per_video)
        checks.equal(f"{bb} admitted video IDs", expected_ids, set(admitted))
        seen = set()
        for fold in folds:
            fields = next(line.split() for line in log if line.startswith(f"FOLD {bb} {fold['fold']} "))
            fit, held = set(fold["fit"]), set(fold["valid"])
            checks.equal(f"{bb} fold {fold['fold']} log counts", list(map(int, fields[-2:])), [len(fit), len(held)])
            checks.equal(f"{bb} fold {fold['fold']} coverage", fit | held, expected_ids)
            checks.equal(f"{bb} fold {fold['fold']} isolation", bool(fit & held or seen & held), False)
            seen.update(held)
        checks.equal(f"{bb} unique held-out IDs", len(seen), meta["videos"])
        pos, neg, scores = [], [], []
        for vid, row in per_video.items():
            checks.equal(f"{bb} {vid} clip frame counts", row["frames_by_clip"], clip_axis[vid])
            expected_positive = positive_axis.setdefault(vid, row["positive_frames_by_clip"])
            checks.equal(f"{bb} {vid} positive clip frame counts", row["positive_frames_by_clip"], expected_positive)
            frames = np.array(row["frames_by_clip"])
            positive = np.array(row["positive_frames_by_clip"])
            probs = np.array(row["probabilities_by_seed"])
            if positive.shape != frames.shape or np.any((positive < 0) | (positive > frames)):
                raise ValueError(f"invalid B4 frame-count evidence for {bb}/{vid}")
            if probs.shape != (len(meta["seeds"]), len(frames)) or not np.all((0 <= probs) & (probs <= 1)):
                raise ValueError(f"invalid B4 probability evidence for {bb}/{vid}")
            pos.append(positive)
            neg.append(frames - positive)
            scores.append(probs.mean(axis=0))
        _, ap, within, mixed = rank_from_clip_counts(np.concatenate(scores), np.concatenate(pos),
                                                     np.concatenate(neg), list(map(len, scores)))
        close(checks, f"{bb} AP recomputed", ap, record["pooled_ap"])
        close(checks, f"{bb} Within-AUC recomputed", within, record["within_macro_auc"])
        checks.equal(f"{bb} scored frames", sum(x.sum() for x in pos + neg), record["scored_frames"])
        checks.equal(f"{bb} mixed videos", mixed, record["mixed_videos"])
        metric_line = next(line.split(maxsplit=2)[2] for line in log if line.startswith(f"METRICS {bb} "))
        checks.equal(f"{bb} metrics in stdout", json.loads(metric_line),
                     {k: record[k] for k in ("pooled_ap", "within_macro_auc", "scored_frames", "mixed_videos")})


def evaluate_threshold(scores, per_clip_positive, counts, threshold):
    cuts = np.cumsum(counts)[:-1]
    fired = scores >= threshold
    normal_flags, detected_delays = [], []
    total_events = 0
    for alarms, positives in zip(np.split(fired, cuts), np.split(per_clip_positive, cuts)):
        indices = np.flatnonzero(positives)
        if not len(indices):
            normal_flags.append(alarms.any())
            continue
        for event in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            total_events += 1
            hits = np.flatnonzero(alarms[event])
            if len(hits):
                detected_delays.append(int(hits[0]))
    return {
        "tau99": threshold,
        "vFAR_99": 100 * float(np.mean(normal_flags)),
        "fRec_99": 100 * float(per_clip_positive[fired].sum() / per_clip_positive.sum()),
        "event_recall": 100 * len(detected_delays) / total_events,
        "detected_events": len(detected_delays),
        "n_events": total_events,
        "mean_delay_clips": float(np.mean(detected_delays)) if detected_delays else None,
        "median_delay_clips": float(np.median(detected_delays)) if detected_delays else None,
    }


def reference_axis(ds):
    if ds == "sh_reencoded":
        with np.load(CURRENT / "sh196_h264_replay_bundle.npz", allow_pickle=False) as bundle:
            return dict(zip(bundle["ids"].tolist(),
                            np.split(bundle["mask_concat"], np.cumsum(bundle["mask_lens"])[:-1])))
    axis = load(CURRENT / "replay" / f"{ds}_axis.json")
    masks = {}
    for vid, record in axis.items():
        mask = np.zeros(record["frames"], dtype=np.uint8)
        for a, b in record["intervals"]:
            mask[a:b] = 1
        masks[vid] = mask
    return masks


def check_control_axis(checks, tag, arrays, masks, record):
    ids = arrays[f"{tag}/ids"].tolist()
    counts = arrays[f"{tag}/clip_counts"]
    pos = arrays[f"{tag}/positive_frames"]
    neg = arrays[f"{tag}/negative_frames"]
    checks.equal(f"{tag} ID coverage", set(ids), set(masks))
    checks.equal(f"{tag} unique IDs", len(ids), len(masks))
    checks.equal(f"{tag} JSON video count", record["videos"], len(masks))
    video_masks = [masks[vid] for vid in ids]
    checks.equal(f"{tag} clip counts", counts.tolist(), [(len(mask) + 23) // 24 for mask in video_masks])
    expected_pos = [np.add.reduceat(mask, np.arange(0, len(mask), 24), dtype=np.int64) for mask in video_masks]
    spans = [np.minimum(24, len(mask) - np.arange(0, len(mask), 24)) for mask in video_masks]
    checks.equal(f"{tag} positive frame counts", np.array_equal(pos, np.concatenate(expected_pos)), True)
    checks.equal(f"{tag} negative frame counts", np.array_equal(neg, np.concatenate(spans) - pos), True)
    return ids, counts, pos, neg


def check_control_folds(checks, tag, record, archive, arrays):
    for mode in ("inner_head_oof", "outer_group_crossfit"):
        folds = record["folds"][mode]
        scores = arrays[f"{tag}/{mode}"]
        checks.equal(f"{tag} {mode} fold count", len(folds), 4)
        checks.equal(f"{tag} {mode} normal clips", len(scores), record["normal_clips"])
        checks.equal(f"{tag} {mode} fold-score coverage", sum(row["held_out_normal_clips"] for row in folds), len(scores))
        for i, (fold, groups) in enumerate(zip(folds, archive["folds"]), 1):
            for field in ("fit_groups", "held_out_groups", "held_out_normal_bags", "held_out_normal_clips"):
                checks.equal(f"{tag} {mode} fold {i} {field}", fold[field], groups[field])
            checks.equal(f"{tag} {mode} fold {i} converged", fold["stream_grad_norm"] < 1e-5, True)


def check_control_points(checks, tag, record, arrays, masks):
    ids, counts, pos, _ = check_control_axis(checks, tag, arrays, masks, record)
    archive = load(CURRENT / "calibration" / f"{tag}.json")
    check_control_folds(checks, tag, record, archive, arrays)
    arms = {"S-MLLM": SINGLE, "M4": FULL, "M5": CAUSAL}
    with np.load(CURRENT / "replay" / f"{tag}_preds.npz", allow_pickle=False) as replay:
        index = {vid: i for i, vid in enumerate(replay["ids"].tolist())}
        cut = np.cumsum(replay["clip_counts"])[:-1]
        for label, arm in arms.items():
            flat = np.split(replay[arm], cut)
            target = np.concatenate([flat[index[vid]] for vid in ids])
            checks.equal(f"{tag} {label} fixed test probabilities", np.array_equal(arrays[f"{tag}/{arm}"], target), True)
    for mode, entries in record["points"].items():
        for label, metrics in entries.items():
            scores = arrays[f"{tag}/{arms[label]}"]
            if mode == "equal_fRec_80_post_hoc":
                tau = float(np.quantile(np.repeat(scores, pos), 1 - 0.80))
            elif label == "S-MLLM":
                tau = float(np.quantile(arrays[f"{tag}/{mode}"], 0.99))
            elif label == "M4":
                tau = archive["scores"]["off"][mode]["tau99"]
            else:
                tau = archive["scores"]["cau"]["inner_head_oof"]["tau99"]
            at = f"{tag} {mode} {label}"
            close(checks, at + " threshold", metrics["tau99"], tau,
                  tolerance=2e-7 if mode == "in_sample_legacy" else 1e-12)
            calc = evaluate_threshold(scores, pos, counts, metrics["tau99"])
            for field, value in calc.items():
                close(checks, f"{at} {field}", value, metrics[field])


def check_loss_points(checks, tag, record, arrays, masks):
    _, counts, pos, neg = check_control_axis(checks, tag, arrays, masks, record)
    # Table V(b): pool clips from wholly normal test videos. This is distinct
    # from a percentile of video maxima and from the training OOF threshold.
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    normal = np.repeat(np.add.reduceat(pos, starts) == 0, counts)
    p99 = {arm: np.quantile(arrays[f"{tag}/{arm}"][normal], 0.99)
           for arm in ("AsymPublished", "BagOnly")}
    checks.equal(f"{tag} pooled normal test-clip P99 below Bag-Only",
                 bool(p99["AsymPublished"] < p99["BagOnly"]), True)
    archive = load(CURRENT / "attribution" / f"{tag}.json")["metrics"]
    for arm, values in record["metrics"].items():
        scores = arrays[f"{tag}/{arm}"]
        calc = rank_from_clip_counts(scores, pos, neg, counts)
        for field, value in zip((*CORE_METRICS, "n_mixed"), calc):
            close(checks, f"{tag} {arm} {field}", value, values[field])
        if arm in ("Sym", "AsymPublished", "AsymNormal"):
            old_arm = "Dual_SymMIL" if arm == "Sym" else "CRG_Full"
            for field in CORE_METRICS:
                close(checks, f"{tag} {arm} archived {field}", values[field], archive[old_arm][field],
                      tolerance=0.005 if arm == "AsymNormal" else 1e-9)
        if arm in record["fit"]:
            fit = record["fit"][arm]
            checks.equal(f"{tag} {arm} head gradient", fit["max_stream_gradient_norm"] < 1e-5, True)
            checks.equal(f"{tag} {arm} fusion convergence", fit["fusion_converged"], True)
    delta = float(np.max(np.abs(arrays[f"{tag}/AsymNormal"] - arrays[f"{tag}/AsymPublished"])))
    checks.equal(f"{tag} Asym replay max probability difference", delta, record["asym_replay_max_probability_difference"])


def check_controls(checks):
    masks = {ds: reference_axis(ds) for ds in PRIMARY_SETS}
    locked_layers = load(CURRENT / "protocol_lock.json")["selected_layers"]
    experiments = (
        ("symmetric_tau99_calibration", check_control_points),
        ("asym_normalization_ablation", check_loss_points),
    )
    results = []
    for stem, check_points in experiments:
        checks.section = stem
        path = RESULTS / f"{stem}.json"
        bundle = RESULTS / f"{stem}_scores.npz"
        result = load(path)
        log = path.with_suffix(".log").read_text(encoding="utf-8").splitlines()
        metadata = {k: v for k, v in result.items() if k not in ("cells", "scores_sha256")}
        checks.equal("stdout metadata", json.loads(log[0]), {**metadata, "cells": {}})
        checks.equal("stdout JSON checksum", log[-2].split("=")[-1], sha(path))
        checks.equal("stdout evidence checksum", log[-1].split("=")[-1], sha(bundle))
        checks.equal("JSON evidence checksum", result["scores_sha256"], sha(bundle))
        for source, parent in (("run_matched_controls.py", "experiments/benchmark"),
                               ("ms_asymlasp.py", "src/mosem_vad")):
            checks.equal(source, sha(REPO / parent / source), result["source_sha256"][source])
        for name, digest in result["reference_sha256"].items():
            checks.equal(name, sha(REFIT / name), digest)
        checks.equal("record count", len(result["cells"]), 9)
        with np.load(bundle, allow_pickle=False) as arrays:
            for ds, _, tag, _ in group_rows():
                record = result["cells"][tag]
                checks.equal(f"{tag} frozen layer", record["layer"], locked_layers[tag])
                check_points(checks, tag, record, arrays, masks[ds])
                content = next(line.split(" ", 3)[3] for line in log if line.startswith(f"{tag} L"))
                checks.equal(f"{tag} stdout result", json.loads(content), record.get("points", record.get("metrics")))
        results.append(result["cells"])
    return tuple(results)


def check_release(d, checks):
    checks.section = "Protocol and checkpoint receipts"
    lock_path = CURRENT / "protocol_lock.json"
    lock = load(lock_path)
    archive_lock = ARCHIVE / "initial_protocol_lock.json"
    split_path = CURRENT / "sh_content_split.json"
    selector_path = CURRENT / "selector_replay.json"
    checks.equal(lock_path.name, sha(lock_path), d["protocol_lock_sha256"])
    for path, key in (
        (archive_lock, "archived_lock_sha256"),
        (split_path, "content_split_sha256"),
        (selector_path, "selector_sha256"),
    ):
        checks.equal(path.name, sha(path), lock[key])
    kernel_receipt = load(CURRENT / "kernel_provenance.json")
    kernel = gzip.decompress((CURRENT / "benchmark_kernel.py.gz").read_bytes())
    checks.equal("release kernel snapshot", hashlib.sha256(kernel).hexdigest(), kernel_receipt["release_sha256"])
    checks.equal("original kernel at evaluation lock", kernel_receipt["original_sha256"], lock["production_kernel_sha256"])
    metadata_digest, metadata_filename = REFIT_INPUTS.with_suffix(".sha256").read_text().split()
    checks.equal("refit metadata filename", REFIT_INPUTS.name, metadata_filename)
    checks.equal("refit metadata checksum", sha(REFIT_INPUTS), metadata_digest)
    old_lock = load(archive_lock)
    for name, key in (("train_s_simple_prelock.json", "prelock_sha256"),
                      ("ivl25_shr_s_simple.json", "ivl25_shr_prelock_sha256")):
        checks.equal(name, sha(ARCHIVE / name), old_lock[key])
    checks.equal("archived layer choices", lock["selected_layers"], old_lock["selected_layers"])
    checks.equal("layer choices", d["selected_layers"], lock["selected_layers"])
    checks.equal("panel count", len(lock["selected_layers"]), 12)
    selections = load(selector_path)
    split = load(split_path)
    manifest_path = ARCHIVE / "sh_reencode_437_manifest.json"
    checks.equal(manifest_path.name, sha(manifest_path), split["archive_manifest_sha256"])
    manifest = load(manifest_path)["videos"]
    checks.equal("frame-matching re-encodes", sum(v["frames"] == v["original_frames"] and v["exact_match"]
                                                for v in manifest), 437)
    checks.equal("unique media IDs", len({(v["split"], v["id"]) for v in manifest}), 437)
    kept, archived = set(split["content_disjoint_test_ids"]), set(split["official_test_ids"])
    checks.equal("SH retained ID count", len(kept), 196)
    checks.equal("SH exclusions", archived - kept, {"06_011", "08_0058", "08_0158"})
    with np.load(CURRENT / "sh196_h264_replay_bundle.npz", allow_pickle=False) as scores:
        checks.equal("SH replay IDs", set(scores["ids"].tolist()), kept)

    ckpt = REPO / "checkpoints"
    hashes = [line.split(maxsplit=1) for line in (ckpt / "SHA256SUMS.txt").read_text().splitlines()
              if line and not line.startswith("#")]
    checks.equal("checksum entries", len(hashes), 12)
    checks.equal("unique checksum entries", len({name for _, name in hashes}), 12)
    for digest, name in hashes:
        checks.equal(name, sha(ckpt / name), digest)
    for key, layer in lock["selected_layers"].items():
        top = min(selections[key]["scores"], key=lambda item: (-item["s_simple"], item["layer"]))
        checks.equal(f"{key} selected layer", top["layer"], layer)
        cell = d["part1_official"][key]
        with np.load(ckpt / "ms_asymlasp" / f"{key}_ms_asymlasp.npz", allow_pickle=False) as arrays:
            checks.equal(f"{key} array count", len(arrays.files), 28)
            checks.equal(f"{key} checkpoint layer", int(arrays["layer"]), layer)
            checks.equal(f"{key} finite arrays", all(np.isfinite(arrays[k]).all() for k in arrays.files), True)
            for mode in ("off", "cau"):
                checks.equal(f"{key} {mode} fusion coefficients", arrays[f"crg_{mode}_w"].tolist(),
                             cell[f"crg_{mode}"]["w"])
                checks.equal(f"{key} {mode} threshold", float(arrays[f"tau99_{mode}"]),
                             cell[f"crg_{mode}"]["tau99_oof"])
                checks.equal(f"{key} {mode} fusion convergence", cell[f"crg_{mode}"]["converged"], True)
        checks.equal(f"{key} gradient < 1e-5", cell["max_grad_norm"] < 1e-5, True)

    checks.section = "Attribution, calibration and XD receipts"
    for ds, bb, key, _ in group_rows():
        result = load(CURRENT / "attribution" / f"{key}.json")["metrics"]["CRG_Full"]
        expected = stage_stats(d, bb, ds, FULL)
        for m in CORE_METRICS:
            checks.equal(f"{key} {m} matches full arm", result[m], expected[m])
        fold_rows = load(CURRENT / "calibration" / f"{key}.json")["folds"]
        val_seen = set()
        checks.equal(f"{key} outer folds", len(fold_rows), 4)
        for idx, fold in enumerate(fold_rows, 1):
            fit = set(fold["fit_groups"])
            val = set(fold["held_out_groups"])
            checks.equal(f"{key} fold {idx} group overlap", fit & val, set())
            checks.equal(f"{key} fold {idx} repeated holdouts", val_seen & val, set())
            val_seen.update(val)
        for idx, fold in enumerate(fold_rows, 1):
            checks.equal(f"{key} fold {idx} complete axis", set(fold["fit_groups"]) | set(fold["held_out_groups"]),
                         val_seen)
    for bb, result in d["part3_critical2_xd_audit"].items():
        for arm, experiment in result["matched_20pct"].items():
            if "matched" not in experiment:
                continue
            at = f"{bb} {arm}"
            checks.equal(f"{at} draws", experiment["repetitions"], 1000)
            checks.equal(f"{at} AP parity", experiment["parity_err"] <= 1e-12, True)
            for group in experiment["matched"]:
                lo, hi = group["prevalence_min_max"]
                checks.equal(f"{at} prevalence band", 0.195 <= lo <= hi <= 0.205, True)


def check_readme(d, calibration, checks):
    checks.section = "README benchmark metrics"
    source = (REPO / "README.md").read_text(encoding="utf-8").splitlines()
    readme = [(n, line.strip("|").split(" | ")) for n, v in enumerate(source, 1)
              if (line := v.strip()).startswith("| ") and line.split(" | ")[0][2:] in {bb[1] for bb in BACKBONES.values()}]
    checks.equal("row count", len(readme), 15)
    for bb, (_, long) in BACKBONES.items():
        table = [(n, [c.strip() for c in v]) for n, v in readme if v[0].strip() == long]
        for name, arm in (("B4 MLP", MLP), ("Single-MLLM", SINGLE), ("M5", CAUSAL), ("M4", FULL)):
            row = next(row for row in table if row[1][1] == name)
            if arm == MLP:
                dims = len(np.load(REPO / "checkpoints/ms_asymlasp" / f"{bb}__ucf_ms_asymlasp.npz")["mu_s"])
                checks.equal(f"{bb} B4 parameters per seed", row[1][2], f"{mlp_parameter_count(dims)/1e6:.2f}M")
            for col, ds, fields in (
                (3, "ucf", ("pooled_auc", "video_within")),
                (4, "xd", ("pooled_ap", "pooled_auc")),
                (5, "sh_reencoded", ("video_within", "pooled_ap")),
                (6, "sh_reencoded", ("vFAR_99", "fRec_99")),
            ):
                metrics = stage_stats(d, bb, ds, arm)
                if col == 6 and arm == SINGLE:
                    metrics = calibration[f"{bb}__{ds}"]["points"]["inner_head_oof"]["S-MLLM"]
                checks.cells(row, col, metric_values(metrics, fields))
        audio_row = next(row for row in table if row[1][1] == "M4 + Audio")
        audio = d["part5_xd_audio_3mod"]["by_backbone"][bb]["metrics"]
        checks.cells(audio_row, 4, metric_values(audio, ("pooled_ap", "pooled_auc")))


def main_benchmarks(path, d, checks, supp_path=None):
    def endpoints(bb, arm):
        return [f(stage_stats(d, bb, ds, arm)[key]) for ds, key in (
            ("ucf", "pooled_auc"), ("ucf", "video_within"), ("xd", "pooled_ap"),
            ("xd", "pooled_auc"), ("sh_reencoded", "video_within"), ("sh_reencoded", "pooled_ap"),
        )]

    def primary_endpoints(bb, arm):
        return [f(stage_stats(d, bb, ds, arm)[key]) for ds, key in (
            ("ucf", "pooled_auc"), ("xd", "pooled_ap"),
            ("sh_reencoded", "pooled_ap"), ("sh_reencoded", "video_within"),
        )]

    if supp_path is not None and supp_path.is_file():
        checks.section = "Main II (clean SOTA table)"
        table = rows(path, "tab:main_sota")
        motion_row = select(table, "Motion-Only")
        for i, v in enumerate(primary_endpoints("qwen", MOTION), 4):
            checks.cells(motion_row, i, [v])
        causal_rows = [r for r in table if r[1][0] == "MoSem-VAD (Causal)"]
        full_rows = [r for r in table if r[1][0] == "MoSem-VAD (Offline)"]
        checks.equal("causal row count", len(causal_rows), 3)
        checks.equal("full row count", len(full_rows), 3)
        for row, (bb, (_, name)) in zip(causal_rows, BACKBONES.items()):
            checks.equal(f"{bb} causal backbone", name in row[1][1], True)
            for i, v in enumerate(primary_endpoints(bb, CAUSAL), 4):
                checks.cells(row, i, [v])
        full_scores = [primary_endpoints(bb, FULL) for bb in BACKBONES]
        for row, (bb, (_, name)), vals in zip(full_rows, BACKBONES.items(), full_scores):
            checks.equal(f"{bb} full backbone", name in row[1][1], True)
            for i, v in enumerate(vals, 4):
                checks.cells(row, i, [v], [""])

    sota_path = supp_path if (supp_path is not None and supp_path.is_file()) else path
    sota_label = "tab:supp_sota" if (supp_path is not None and supp_path.is_file()) else "tab:main_sota"
    checks.section = "Supp S-I (full local arms)" if sota_label == "tab:supp_sota" else "Main II (local arms)"
    table = rows(sota_path, sota_label)
    sections = [i for i, (_, cols) in enumerate(table) if "Locked Layers:" in cols[0]]
    checks.equal("backbone groups", len(sections), 3)
    plans = ((CANON, "Four-layer concatenation"), (MLP, "4M MLP"),
             (B2, "Logistic probe"), (SINGLE, "Single-MLLM"),
             (JOINT, "Joint concatenation"), (CAUSAL, "MoSem-VAD (Causal)"),
             (FULL, "MoSem-VAD (Offline)"))

    motion_row = select(table, "Motion-Only")
    for i, v in enumerate(endpoints("qwen", MOTION), 4):
        checks.cells(motion_row, i, [v])
    for index, (bb, (_, name)) in zip(sections, BACKBONES.items()):
        header = table[index][1][0]
        checks.equal(f"{bb} group identity", name in header, True)
        checks.equal(f"{bb} layers", re.findall(r"L_\{(\d+)\}", header),
                     [str(d["selected_layers"][f"{bb}__{ds}"]) for ds in PRIMARY_SETS])
        scores = [endpoints(bb, arm) for arm, _ in plans]
        for (arm, ref), row, values in zip(plans, table[index + 1:index + 8], scores):
            checks.equal(f"{bb} line {row[0]} method", ref in row[1][0], True)
            if arm == MLP:
                dim = 4096 if bb == "internvl25" else 3584
                checks.cells(row, 3, [f(mlp_parameter_count(dim)/1e6)])
            for i, (v, style) in enumerate(zip(values, best_styles(scores, values, second=False)), 4):
                checks.cells(row, i, [v], [style])
        audio = table[index + 8]
        checks.equal(f"{bb} audio identity", "(+Audio)" in audio[1][0], True)
        for i, v in enumerate(metric_values(d["part5_xd_audio_3mod"]["by_backbone"][bb]["metrics"],
                                           ("pooled_ap", "pooled_auc")), 6):
            checks.cells(audio, i, [v])


def check_delta_marker(checks, row, col, record, allow_dagger=False):
    cell = row[1][col]
    checks.cells(row, col, [signed(record["delta"])], [""])
    has_star = "*" in cell
    checks.equal(f"line {row[0]}, col {col + 1} star", has_star, record["ci95"][0] > 0)
    if allow_dagger:
        has_dag = r"\dagger" in cell
        checks.equal(f"line {row[0]}, col {col + 1} dagger", has_dag, record["ci95"][1] < 0)


def main_bootstraps(path, d, sc, calibration, checks, supp_path=None):
    shorthand = {B2: "M4_vs_B2_S2", MLP: "M4_vs_B4_MLP4M"}
    if supp_path is not None and supp_path.is_file():
        checks.section = "Main III (matched local comparison with joint concatenation & 95% CIs)"
        table = rows(path, "tab:paired_stage4")
        cases = [row for row in table if len(row[1]) == 9 and not row[1][0].startswith(r"\textbf{")]
        checks.equal("case count", len(cases), 9)
        for row, (ds, bb, tag, _) in zip(cases, group_rows()):
            backbone = "Qwen" if bb == "qwen" else BACKBONES[bb][1].removesuffix("-8B")
            layer = d["selected_layers"][tag]
            checks.equal(f"{row[0]} backbone and layer", row[1][1], rf"{backbone} ($L_{{{layer}}}$)")
            cell = metric_cell(d, bb, ds)
            metric_key = "pooled_auc" if ds == "ucf" else "pooled_ap"
            bkey = "auc" if ds == "ucf" else "ap"
            arm_vals = [f(cell["metrics"][arm][metric_key]) for arm in (B2, MLP, SINGLE, JOINT, FULL)]
            for i, val in enumerate(arm_vals, 2):
                checks.cells(row, i, [val], ["textbf" if val == max(arm_vals, key=float) else ""])
            checks.plain_ci(row, 7, sc[tag]["pooled_bootstrap_M4_vs_Single_MLLM"][bkey])
            checks.plain_ci(row, 8, sc[tag]["paired_within_bootstrap_M4_vs_Single_MLLM"])

    boot_path = supp_path if (supp_path is not None and supp_path.is_file()) else path
    boot_label = "tab:supp_paired_stage4" if (supp_path is not None and supp_path.is_file()) else "tab:paired_stage4"
    checks.section = "Supp S-II (full paired CIs & ops)" if boot_label == "tab:supp_paired_stage4" else "Main II"
    table = rows(boot_path, boot_label)
    names = {"ucf": "UCF-290 (AUC)", "xd": "XD-800 (AP)", "sh_reencoded": "SH-196 H.264 (AP)"}
    cases = [row for row in table if row[1][0] in names.values()]
    checks.equal("case count", len(cases), 9)
    for row, (ds, bb, tag, _) in zip(cases, group_rows()):
        checks.equal(f"{row[0]} benchmark", row[1][0], names[ds])
        backbone = "Qwen" if bb == "qwen" else BACKBONES[bb][1].removesuffix("-8B")
        layer = d["selected_layers"][tag]
        checks.equal(f"{row[0]} backbone and layer", row[1][1], rf"{backbone} ($L_{{{layer}}}$)")
        cell = metric_cell(d, bb, ds)
        metric = "auc" if ds == "ucf" else "ap"
        checks.ci(row, 2, cell["bootstrap"][B2 if ds == "sh_reencoded" else shorthand[B2]][metric])
        checks.ci(row, 3, sc[tag]["pooled_bootstrap_M4_vs_Single_MLLM"][metric])
        checks.ci(row, 4, cell["bootstrap"][MLP if ds == "sh_reencoded" else shorthand[MLP]][metric])
        checks.ci(row, 5, sc[tag]["paired_within_bootstrap_M4_vs_Single_MLLM"])
        points = calibration[tag]["points"]
        labels = ("S-MLLM", "M4")
        for i, metric in enumerate(("vFAR_99", "fRec_99", "event_recall"), 6):
            checks.cells(row, i, [f(points["inner_head_oof"][label][metric]) for label in labels])
        checks.cells(row, 9, [f(points["equal_fRec_80_post_hoc"][label]["vFAR_99"]) for label in labels])


def check_development(main, checks):
    dev = load(ARCHIVE / "ms_asymlasp_dev_summary.json")
    comil = load(ARCHIVE / "asym_comil_dev_summary.json")
    loso = load(CURRENT / "sh238_loso_b4_mlp.json")["backbones"]
    checks.section = "Main IV (Development ablation)"
    table = rows(main, "tab:capacity_ablation")
    dev_table_arms = (
        "B1_MLLM_AsymLASP", "B2_Motion_AsymMIL", "M1_MSFTAP_MLLM_Only",
        "M2_Joint_MSFTAP_FP64", "M4_Full_MS_AsymLASP", "M5_Full_Causal",
    )
    row_pairs = [next(row for row in table if row[1][0].startswith(ref))
                 for ref in ("Single-MLLM", "Motion-Only", "Motion-guided MLLM", "Joint concatenation", "MoSem-VAD (Offline)", "MoSem-VAD (Causal)")]
    fields = (("qwen_dev208", "pooled_ap"), ("qwen_dev208", "video_within"),
              ("qwen_sh_R", "pooled_ap"), ("qwen_sh_R", "video_within"), ("internvl3_sh_R", "pooled_ap"))
    matrix = [[f(dev[panel]["metrics"][arm][metric]) for panel, metric in fields] for arm in dev_table_arms]
    for row, expected in zip(row_pairs, matrix):
        for i, (v, style) in enumerate(zip(expected, best_styles(matrix, expected)), 1):
            checks.cells(row, i, [v], [style])
    for prefix, arm in (("Temporal motion head", "A3_Motion_MCTE"), ("Joint temporal head", "A8_AsymCoMIL_Full")):
        row = select(table, prefix)
        for i, (panel, metric) in enumerate(fields, 1):
            checks.cells(row, i, [f(comil[panel]["metrics"][arm][metric])])
    row = select(table, "4M MLP")
    for i, bb, m in ((3, "qwen", "pooled_ap"), (4, "qwen", "within_macro_auc"), (5, "internvl3", "pooled_ap")):
        checks.cells(row, i, [f(loso[bb][m])])


def check_attribution(path, sc, calibration, ablation, checks, supp_path=None):
    arms = ("SimpleAvg", "ConvexOpt", "CRG_NoRelMot", "CRG_Full")
    if supp_path is not None and supp_path.is_file():
        checks.section = "Main V (fusion & MIL normalization attribution with 95% CIs)"
        table = rows(path, "tab:attribution")
        cases = [row for row in table if len(row[1]) == 8 and not row[1][0].startswith(r"\textbf{")]
        checks.equal("attribution row count", len(cases), 18)
        for row, (ds, _, tag, _) in zip(cases[:9], group_rows()):
            source = load(CURRENT / "attribution" / f"{tag}.json")
            fits, boot = source["metrics"], source["paired_bootstrap"]
            field = "pooled_auc" if ds == "ucf" else "pooled_ap"
            vals = [f(fits[arm][field]) for arm in arms]
            for i, val in enumerate(vals, 2):
                checks.cells(row, i, [val], ["textbf" if val == max(vals, key=float) else ""])
            checks.plain_ci(row, 6, boot["CRG_Full_vs_SimpleAvg_primary"])
            checks.plain_ci(row, 7, boot["CRG_Full_vs_DualSymMIL_within"])
        an_scores_path = RESULTS / "asym_normalization_ablation_scores.npz"
        an_npz = np.load(an_scores_path, allow_pickle=False) if an_scores_path.is_file() else None
        for row, (ds, _, tag, _) in zip(cases[9:], group_rows()):
            source = load(CURRENT / "attribution" / f"{tag}.json")
            boot = source["paired_bootstrap"]
            field = "pooled_auc" if ds == "ucf" else "pooled_ap"
            bkey = "auc" if ds == "ucf" else "ap"
            am = ablation[tag]["metrics"]
            vals = [f(am[arm][field]) for arm in ("Sym", "Asym1S", "AsymPublished", "BagOnly")]
            for i, val in enumerate(vals, 2):
                checks.cells(row, i, [val], ["textbf" if val == max(vals, key=float) else ""])
            if an_npz is not None:
                ax = read_axis(ds)
                ids_a = an_npz[f"{tag}/ids"].tolist()
                grp_a = [ax[vid][1] for vid in ids_a] if ds != "sh_reencoded" else ids_a
                masks_a = [ax[vid][0] for vid in ids_a]
                spans_a = [np.minimum(24, len(y) - np.arange(0, len(y), 24)) for y in masks_a]
                cnts_a = np.array([len(s) for s in spans_a])
                pos_a = np.concatenate([np.add.reduceat(y.astype(np.int64), np.arange(0, len(y), 24)) for y in masks_a])
                neg_a = np.concatenate(spans_a) - pos_a
                _, g_ids_a = np.unique(grp_a, return_inverse=True)
                clip_g_a = np.repeat(g_ids_a, cnts_a)
                n_g_a = int(g_ids_a.max()) + 1
                oa, ea = order_and_ties(an_npz[f"{tag}/Asym1S"])
                ob, eb = order_and_ties(an_npz[f"{tag}/Sym"])
                pa, na, ga = pos_a[oa], neg_a[oa], clip_g_a[oa]
                pb, nb, gb = pos_a[ob], neg_a[ob], clip_g_a[ob]
                m_idx = 0 if bkey == "auc" else 1
                va = rank_counts(pa, na, ea)[m_idx]
                vb = rank_counts(pb, nb, eb)[m_idx]
                rng_a = np.random.default_rng(20261201)
                draws_a = [np.bincount(r, minlength=n_g_a) for r in rng_a.integers(n_g_a, size=(1000, n_g_a))]
                deltas_a = np.array([rank_counts(pa * w[ga], na * w[ga], ea)[m_idx]
                                     - rank_counts(pb * w[gb], nb * w[gb], eb)[m_idx] for w in draws_a])
                lo_a, hi_a = np.nanpercentile(deltas_a, [2.5, 97.5])
                checks.plain_ci(row, 6, {"delta": float(va - vb), "ci95": [float(lo_a), float(hi_a)]})
            else:
                checks.cells(row, 6, [signed(am["Asym1S"][field] - am["Sym"][field])])
            checks.plain_ci(row, 7, boot[f"CRG_Full_vs_DualSymMIL_{bkey}"])

    attr_path = supp_path if (supp_path is not None and supp_path.is_file()) else path
    label = "tab:supp_attribution" if (supp_path is not None and supp_path.is_file()) else "tab:attribution"
    checks.section = "Supp S-III (full attribution)" if label == "tab:supp_attribution" else "Main IV"
    table = rows(attr_path, label)
    for ds, _, tag, title in group_rows():
        top = [row for row in table if row[1][0].startswith(title) and len(row[1]) == 10]
        if len(top) != 1:
            raise ValueError(f"{label}: ambiguous row for {title}")
        row = top[0]
        source = load(CURRENT / "attribution" / f"{tag}.json")
        fits, boot = source["metrics"], source["paired_bootstrap"]
        field = "pooled_auc" if ds == "ucf" else "pooled_ap"
        vals = [f(fits[arm][field]) for arm in arms]
        for i, val in enumerate(vals, 1):
            checks.cells(row, i, [val], ["textbf" if val == max(vals, key=float) else ""])
        checks.ci(row, 5, boot["CRG_Full_vs_SimpleAvg_primary"], allow_dagger=True)
        checks.ci(row, 6, boot["CRG_Full_vs_DualSymMIL_within"])
        pair = sc[tag]["pooled_auc_pair_decomposition"]
        checks.cells(row, 7, [f(pair[arm][k], 1) for k in ("within_pair_auc", "cross_norm_pair_auc")
                                  for arm in (SINGLE, FULL)])
        checks.cells(row, 8, [signed(fits[a]["video_within"] - fits[b]["video_within"])
                              for a,b in (("K_MSFTAP", "K_SemOnly"), ("Gate_BankG_Asym", "Gate_BankG_Old"))])
        outer = calibration[tag]["points"]["outer_group_crossfit"]
        checks.cells(row, 9, [f(outer[arm][metric])
                              for metric in ("vFAR_99", "fRec_99", "event_recall") for arm in ("S-MLLM", "M4")])

    checks.section = "Supp S-III (normalization and bag-only controls)"
    table = rows(attr_path, "tab:supp_loss_normalization")
    cases = [row for row in table if not row[1][0].startswith(r"\textbf{")]
    checks.equal("ablation row count", len(cases), 9)
    for row, (_, _, tag, title) in zip(cases, group_rows()):
        checks.equal(f"{tag} ablation label", row[1][0], title)
        for i, arm in enumerate(("Sym", "Asym1S", "AsymPublished", "BagOnly"), 1):
            checks.cells(row, i, metric_values(ablation[tag]["metrics"][arm]))


def transfers_and_audio(path, d, checks, supp_path=None):
    if supp_path is not None and supp_path.is_file():
        checks.section = "Main VIII (cross-dataset transfer with 95% CIs)"
        t_table = rows(path, "tab:cross_transfer")
        t_cases = [row for row in t_table if not row[1][0].startswith(r"\textbf{")]
        checks.equal("transfer row count", len(t_cases), 6)
        idx = 0
        for src, dst in (("ucf", "xd"), ("xd", "ucf")):
            mkey = "pooled_ap" if dst == "xd" else "pooled_auc"
            for bb in BACKBONES:
                row = t_cases[idx]
                idx += 1
                tag = f"{bb}__{src}_to_{dst}"
                exp = d["part2_cross_transfer"][tag]
                vals = [f(exp["metrics"][arm][mkey]) for arm in (B2, SINGLE, CAUSAL, FULL)]
                for i, val in enumerate(vals, 2):
                    checks.cells(row, i, [val], ["textbf" if val == max(vals, key=float) else ""])
                checks.plain_ci(row, 6, exp["bootstrap"]["M4_vs_B2_S2"])
                checks.plain_ci(row, 7, exp["bootstrap"]["M4_vs_Single_MLLM"])

        checks.section = "Main IX (XD audio extension with 95% CIs)"
        a_table = rows(path, "tab:audio_ext")
        a_cases = [row for row in a_table if not row[1][0].startswith(r"\textbf{")]
        checks.equal("audio row count", len(a_cases), 3)
        for row, bb in zip(a_cases, BACKBONES):
            exp = d["part5_xd_audio_3mod"]["by_backbone"][bb]
            m = exp["metrics"]
            rgb = stage_stats(d, bb, "xd", FULL)
            checks.cells(row, 1, [f(rgb["pooled_ap"])])
            checks.cells(row, 2, [f(m["pooled_ap"])])
            checks.plain_ci(row, 3, exp["boot_ap_vs_2mod"])
            checks.cells(row, 4, [f(rgb["pooled_auc"])])
            checks.cells(row, 5, [f(m["pooled_auc"])])
            checks.plain_ci(row, 6, exp["boot_auc_vs_2mod"])
            checks.cells(row, 7, [f(m["video_within"])])
            checks.cells(row, 8, [f(m["vFAR_99"])])

    ca_path = supp_path if (supp_path is not None and supp_path.is_file()) else path
    ca_label = "tab:supp_cross_audio" if (supp_path is not None and supp_path.is_file()) else "tab:cross_audio"
    checks.section = "Supp S-IV (full transfer & audio)" if ca_label == "tab:supp_cross_audio" else "Main V"
    table = rows(ca_path, ca_label)
    for src, dst in (("ucf", "xd"), ("xd", "ucf")):
        for bb, (short, _) in BACKBONES.items():
            tag = f"{bb}__{src}_to_{dst}"
            exp = d["part2_cross_transfer"][tag]
            cells = [row for row in table if row[1][0] == src.upper() + r"$\to$" + dst.upper()
                     and row[1][1].startswith(short + " (")]
            if len(cells) != 1:
                raise ValueError(f"Missing or repeated transfer row {tag}")
            row = cells[0]
            order = ("pooled_ap", "pooled_auc", "video_within") if dst == "xd" else CORE_METRICS
            matrix = [metric_values(exp["metrics"][arm], order) for arm in (B2, SINGLE, FULL, CAUSAL)]
            for i, values in enumerate(matrix, 2):
                checks.cells(row, i, values, best_styles(matrix, values))
            checks.ci(row, 6, exp["bootstrap"]["M4_vs_B2_S2"])
            checks.ci(row, 7, exp["bootstrap"]["M4_vs_Single_MLLM"])
    for bb, (short, _) in BACKBONES.items():
        row = select(table, short + " (")
        exp = d["part5_xd_audio_3mod"]["by_backbone"][bb]
        m = exp["metrics"]
        rgb = stage_stats(d, bb, "xd", FULL)
        checks.cells(row, 1, metric_values(rgb, ("pooled_ap", "pooled_auc")))
        for i, metric in ((2, "pooled_ap"), (3, "pooled_auc"), (5, "vFAR_99")):
            checks.cells(row, i, [f(m[metric])])
        checks.cells(row, 4, [f(m["video_within"]), signed(m["video_within"] - rgb["video_within"])])
        checks.ci(row, 6, exp["boot_ap_vs_2mod"])
        checks.ci(row, 7, exp["boot_auc_vs_2mod"])


def runtimes(path, streaming, calibration, checks):
    checks.section = "Main X (deployment)"
    table = rows(path, "tab:runtime")
    checks.cells(select(table, "4M MLP"), 1,
                 [f(mlp_parameter_count(d)/1e6) for d in (3584, 4096)])
    timing = load(CURRENT / "infer_video_latency.json")
    memory = streaming["memory"]["by_length"]["2000"]
    checks.cells(select(table, "InternVL3"), 1,
                 [f(median(r["semantic_ms"] for r in timing["records"][1:]), 1)])
    checks.cells(select(table, "VideoMAEv2 motion encoder"), 1,
                 [f(median(r["motion_ms"] for r in timing["records"][1:]), 1)])
    for device in ("CPU", "GPU"):
        measurements = streaming["latency"][device.lower()]
        checks.cells(select(table, f"$O(R)$ online head ({device}"), 1,
                     [f(measurements[field], 3) for field in ("p50_ms_clip", "p95_ms_clip")])
    for label, arms in (("Peak memory (stateful)", ("stateful",)),
                        ("Peak memory (banded / dense", ("banded_batch", "dense_batch"))):
        row = select(table, label)
        checks.cells(row, 1, [f(memory[arm]["peak_mib"]) for arm in arms])
        checks.equal(label + " MiB", r"\,MiB" in row[1][1], True)
    checks.cells(select(table, "H.264 raw video"), 1, [f(timing[k], 1) for k in
                 ("median_warm_pipeline_ms", "first_score_ms")])

    source = path.read_text(encoding="utf-8")
    for ds, tag in ((("ucf", "xd"), "UCF / XD"), (("sh_reencoded",), "SH-196")):
        points = [calibration[key]["points"]["causal_inner_head_oof"]["M5"]
                  for key in calibration if key.split("__")[1] in ds]
        delays = [p["mean_delay_clips"] for p in points]
        label = f"Clip-index delay (clip runs, {tag})"
        checks.cells(select(table, label), 1, [f(min(delays)), f(max(delays))])
        recall = [r["event_recall"] for r in points]
        tag_prose = tag.replace(" / ", "/")
        claim = f"{f(min(recall))}--{f(max(recall))}" + r"\%" + f" on {tag_prose}"
        checks.equal(f"{tag} event-recall prose", claim in source, True)

    peak = memory["stateful"]["peak_mib"]
    memory_claims = [
        f"At 2,000 clips it uses {f(peak)}" + r"\,MiB",
        rf"$\frac{{1}}{{{memory['banded_batch']['peak_mib'] / peak:.0f}}}$",
        rf"$\frac{{1}}{{{memory['dense_batch']['peak_mib'] / peak:.0f}}}$",
    ]
    checks.equal("abstract peak and ratios", all(item in source for item in memory_claims), True)
    parity = streaming["equivalence"]
    value, exponent = f"{parity['max_abs_diff']:.4e}".split("e")
    parity_claim = (rf"\${value}\times10^{{{int(exponent)}}}\$ across all "
                    f"{parity['videos_passed']} test videos ({parity['clips']:,} clips, "
                    f"at most {parity['longest_clips']:,} per video).").replace(r"\$", "$")
    checks.equal("Proposition 3 parity", parity_claim in source, True)

    components = load(RESULTS / "refit/raw_components.json")["posteriors"]
    semantic = components["sem_b1_cached_motion"]["max_abs"]
    motion = components["cached_sem_motion_b1"]["max_abs"]
    mat, power = f"{motion:.2e}".split("e")
    drift_claim = (f"by up to {semantic:.3f}, versus "
                   + rf"\${mat}\times10^{{{int(power)}}}\$ for motion alone").replace(r"\$", "$")
    checks.equal("stream-specific attribution", drift_claim in source, True)
    warm_claim = (f"warm median was {timing['median_warm_pipeline_ms']:.1f}"
                  + r"\,ms/clip, below the "
                  + f"{timing['clip_buffer_ms_at_input_fps']:.0f}"
                  + r"\,ms acquisition interval")
    first_claim = f"first score took {timing['first_score_ms']:,.1f}" + r"\,ms"
    checks.equal("warm-pipeline latency claim", warm_claim in source, True)
    checks.equal("first scoring latency claim", first_claim in source, True)


def check_inline_results(path, d, calibration, ablation, checks):
    """Check the numerical claims retained in the main text at their printed precision."""
    lines = path.read_text(encoding="utf-8").splitlines()
    checks.section = "Main selector, development and alert operating points"

    def excerpt(pattern, expected):
        hits = [(n, match) for n, line in enumerate(lines, 1)
                for match in re.finditer(pattern, line)]
        if len(hits) != 1:
            raise ValueError(f"{path}: expected exactly one paragraph matching {pattern!r}")
        n, match = hits[0]
        checks.cells((n, [" ".join(match.groups())]), 0, expected)

    replay = load(ARCHIVE / "rebuttal_audit_results.json")["section1_s_simple_replay"]["panels"]
    locked = d["selected_layers"]
    for key, item in replay.items():
        checks.equal(f"{key} replayed historical layer", item["replay_top25"], locked[key])
    matches = sum(item["replay_top25"] == locked[key] for key, item in replay.items())
    excerpt(r"independently reproduced the (\d+) layer choices", [str(matches)])
    layer = r"\$L_\{(\d+)\}\$"
    for clause, method in ((r"top-quartile pooling selects ", "replay_top25"),
                           (r"Max pooling on the same training bags instead selects ", "replay_max")):
        excerpt(clause + layer + r".*? and " + layer,
                [str(replay[k][method]) for k in ("qwen__xd", "internvl25__xd")])

    dev = load(ARCHIVE / "ms_asymlasp_dev_summary.json")
    baseline, full = DEV_ARMS[0], DEV_ARMS[3]
    def dev_gain(panel, metric="pooled_ap"):
        scores = dev[panel]["metrics"]
        return scores[full][metric] - scores[baseline][metric]

    # Verify the named effects (including the reversal), not a win count.
    excerpt(r"Offline MoSem-VAD has point-estimate differences of \$([+.0-9]+)\$\\,pp AP and \$([+.0-9]+)\$\\,pp Within-AUC relative to Single-MLLM on Dev-208",
            [signed(dev_gain("qwen_dev208", m)) for m in ("pooled_ap", "video_within")])
    excerpt(r"On original-encoding SH LOSO, the AP point-estimate difference reaches \$([+.0-9]+)\$\\,pp on InternVL2\.5",
            [signed(dev_gain("internvl25_sh"))])
    excerpt(r"On H\.264 InternVL3 LOSO, MoSem-VAD trails Single-MLLM by ([.0-9]+)\\,pp AP",
            [f(-dev_gain("internvl3_sh_R"))])
    cv = load(CURRENT / "xd_5fold_cv_corrected.json")["results"]
    triple = r"([.0-9]+)/([.0-9]+)/([.0-9]+)\\%"
    triple_tuple = r"\$\(([.0-9]+),([.0-9]+),([.0-9]+)\)\$"
    excerpt(r"We report video AUC \(\\%\) in the order Qwen2\.5-VL, InternVL3, and InternVL2\.5\. Offline MoSem-VAD has values "
            + triple_tuple + r" on UCF and " + triple_tuple + r" on XD",
            [f(dev[f"{bb}_ucf"]["metrics"][full]["top25_auc"]) for bb in BACKBONES]
            + [f(cv[bb][FULL]["top25_auc"]) for bb in BACKBONES])
    excerpt(r"The XD scores are " + triple_tuple + r" for Single-MLLM, " + triple_tuple + r" for the motion-guided MLLM, and " + triple_tuple + r" for semantic-only symmetric MIL",
            [f(cv[bb][arm]["top25_auc"]) for arm in (SINGLE, "M1_MSFTAP_MLLM", "B3_Sym")
             for bb in BACKBONES])

    xd = [ablation[f"{bb}__xd"]["metrics"] for bb in BACKBONES]
    changes = [[cell[after]["pooled_ap"] - cell[before]["pooled_ap"] for cell in xd]
               for before, after in (("Sym", "Asym1S"), ("Asym1S", "AsymPublished"))]
    excerpt(r"With the dense loss weighted at \$\\eta/S\$ per normal clip, removing dense positive targets reproduces most of the observed XD AP difference \(\$([+\d.-]+)\$ to \$([+\d.-]+)\$\\,pp.*?"
            r"gives point-estimate differences of \$([+\d.-]+)\$ to \$([+\d.-]+)\$\\,pp",
            [signed(value) for change in changes for value in (min(change), max(change))])


def check_sensitivities(path, sc, checks):
    scenes = [sc[f"{bb}__sh_reencoded"]["scene_cluster_sensitivity_M4_vs_Single_MLLM"]
              for bb in BACKBONES]
    scene_intervals = [signed(bound) for metric in ("within", "ap") for cell in scenes
                       for bound in cell[metric]["ci95"]]
    checks.section = "Main scene sensitivity"
    lines = path.read_text(encoding="utf-8").splitlines()
    line_no, paragraph = next(
        (i, line) for i, line in enumerate(lines, 1)
        if "For camera-scene sensitivity," in line
    )
    values = " ".join(re.findall(r"\\\((.*?)\\\)", paragraph))
    checks.cells((line_no, [values]), 0, scene_intervals)


def check_raw_media(main_path, checks):
    checks.section = "Raw-video scores and clip alerts"
    folder = CURRENT.parent / "refit"
    recording = "01_0015"
    runs = []
    with np.load(CURRENT / "sh196_h264_replay_bundle.npz", allow_pickle=False) as labels:
        axis = labels["ids"].tolist().index(recording)
        mask = np.split(labels["mask_concat"], np.cumsum(labels["mask_lens"])[:-1])[axis]
    for backbone, suffix in (("internvl3", ""), ("internvl25", "_internvl25")):
        summary = load(folder / f"raw_validation{suffix}.json")
        trace = load(folder / f"raw_clip_trace{suffix}.json")
        checks.equal(backbone + " video", summary["video_id"], recording)
        records = trace["records"]
        scores = np.array([row["score"] for row in records])
        with np.load(CURRENT / "replay" / f"{backbone}__sh_reencoded_preds.npz", allow_pickle=False) as predictions:
            axis = predictions["ids"].tolist().index(recording)
            cached = np.split(predictions["M5_MS_AsymLASP_Causal"], np.cumsum(predictions["clip_counts"])[:-1])[axis]
        checks.equal(backbone + " frame coverage", sum(row["frames"] for row in records), len(mask))
        checks.equal(backbone + " positive frames", summary["positive_frames"], int(mask.sum()))
        checks.equal(backbone + " clip count", len(scores), len(cached))
        checks.equal(backbone + " alert flags", [r["alert"] for r in records], (scores >= trace["tau99"]).tolist())
        checks.equal(backbone + " alert count", int(np.count_nonzero(scores >= trace["tau99"])), summary["alerts"])
        checks.equal(backbone + " cache agreement", float(np.max(abs(scores-cached))), summary["max_abs_raw_vs_archived_cache"])
        checks.equal(backbone + " stated tolerance", bool(np.max(abs(scores-cached)) < 1e-7), True)
        runs.append(summary)
    if main_path.is_file():
        manuscript = main_path.read_text(encoding="utf-8")
        a, b = runs
        for claim in (f"({len(mask)} frames, {int(mask.sum())} anomalous)",
                      f"flagged {a['alerts']} and {b['alerts']} of {a['clips']} clips",
                      r"within $10^{-7}$",
                      f"{a['median_warm_pipeline_ms']/1000:.2f} and {b['median_warm_pipeline_ms']/1000:.2f}" + r"\,s/clip"):
            checks.equal(claim, claim in manuscript, True)


def check_new_replay_bundles(d, checks):
    """Independently verify provenance receipts, transfer/audio per-clip replays, OOF calibration scores, and XD 5-fold CV."""
    checks.section = "Provenance, transfer/audio per-clip replays & OOF thresholds"
    # 1. Independent Bank D & Bank G provenance
    priors_prov = load(CURRENT / "provenance" / "priors_provenance.json")
    for bb in BACKBONES:
        rec = priors_prov["backbones"][bb]
        checks.equal(f"{bb} priors script sha", sha(REPO / "scripts/extract_generic_priors.py"), rec["script_sha256"])
        checks.equal(f"{bb} shipped priors pt sha", sha(REPO / f"checkpoints/priors/generic_priors_{bb}.pt"), rec["shipped_pt_sha256"])
        checks.equal(f"{bb} priors D max_diff", rec["max_abs_diff_D_vs_shipped"], 0.0)
        checks.equal(f"{bb} priors G max_diff", rec["max_abs_diff_G_vs_shipped"], 0.0)
    # 2. Independent ShanghaiTech H.264 media & split provenance
    sh_prov = load(CURRENT / "provenance" / "sh_media_provenance.json")
    checks.equal("SH reencode script sha", sha(REPO / "scripts/data/reencode_shanghaitech.py"), sh_prov["reencode_script_sha256"])
    checks.equal("SH verified H.264 videos", sh_prov["verified_h264_videos"], 437)
    checks.equal("SH retained test videos", sh_prov["retained_test_videos"], 196)
    checks.equal("SH conflict frames", sh_prov["conflict_pair_08_0058_vs_08_0158"]["disagreeing_mask_frames"], 83)
    # 3. Cross-dataset transfer per-clip replay (Table V / S-IV(a))
    t_rec = load(CURRENT / "replay" / "cross_transfer_receipt.json")
    t_npz = CURRENT / "replay" / t_rec["npz_filename"]
    checks.equal("cross_transfer_preds.npz sha", sha(t_npz), t_rec["npz_sha256"])
    with np.load(t_npz, allow_pickle=False) as arr:
        for src, tgt in (("ucf", "xd"), ("xd", "ucf")):
            for bb in BACKBONES:
                tag = f"{bb}__{src}_to_{tgt}"
                counts = arr[f"{tag}/clip_counts"]
                pos = arr[f"{tag}/positive_frames"]
                neg = arr[f"{tag}/negative_frames"]
                ref = d["part2_cross_transfer"][tag]["metrics"]
                for arm in (B2, SINGLE, MOTION, JOINT, FULL, CAUSAL):
                    auc, ap, within, _ = rank_from_clip_counts(arr[f"{tag}/{arm}"], pos, neg, counts)
                    close(checks, f"transfer {tag} {arm} AUC", auc, ref[arm]["pooled_auc"], 1e-8)
                    close(checks, f"transfer {tag} {arm} AP", ap, ref[arm]["pooled_ap"], 1e-8)
                    close(checks, f"transfer {tag} {arm} Within", within, ref[arm]["video_within"], 1e-8)
    # 4. XD-800 3-modality audio per-clip replay (Table VI / S-IV(b))
    a_rec = load(CURRENT / "replay" / "xd_audio_3mod_receipt.json")
    a_npz = CURRENT / "replay" / a_rec["npz_filename"]
    checks.equal("xd_audio_3mod_preds.npz sha", sha(a_npz), a_rec["npz_sha256"])
    with np.load(a_npz, allow_pickle=False) as arr:
        counts, pos, neg = arr["clip_counts"], arr["positive_frames"], arr["negative_frames"]
        ref_a = d["part5_xd_audio_3mod"]
        auc, ap, within, _ = rank_from_clip_counts(arr["Audio_Only"], pos, neg, counts)
        close(checks, "audio_only AUC", auc, ref_a["audio_only"]["pooled_auc"], 1e-8)
        close(checks, "audio_only AP", ap, ref_a["audio_only"]["pooled_ap"], 1e-8)
        close(checks, "audio_only Within", within, ref_a["audio_only"]["video_within"], 1e-8)
        close(checks, "audio_only tau99", float(np.quantile(arr["Audio_Only_train_normal_scores"], 0.99)), ref_a["audio_only"]["tau99"], 1e-10)
        for bb in BACKBONES:
            auc, ap, within, _ = rank_from_clip_counts(arr[f"{bb}__3mod"], pos, neg, counts)
            ref_bb = ref_a["by_backbone"][bb]["metrics"]
            close(checks, f"audio3 {bb} AUC", auc, ref_bb["pooled_auc"], 1e-8)
            close(checks, f"audio3 {bb} AP", ap, ref_bb["pooled_ap"], 1e-8)
            close(checks, f"audio3 {bb} Within", within, ref_bb["video_within"], 1e-8)
            close(checks, f"audio3 {bb} tau99", float(np.quantile(arr[f"{bb}__3mod_train_normal_oof"], 0.99)), ref_bb["tau99"], 1e-10)
    # 5. M4 / M5 normal OOF calibration thresholds (36 thresholds across 9 cells)
    c_rec = load(CURRENT / "calibration" / "m4_m5_oof_receipt.json")
    c_npz = CURRENT / "calibration" / c_rec["npz_filename"]
    checks.equal("m4_m5_oof_normal_scores.npz sha", sha(c_npz), c_rec["npz_sha256"])
    with np.load(c_npz, allow_pickle=False) as arr:
        for _, _, tag, _ in group_rows():
            cal = load(CURRENT / "calibration" / f"{tag}.json")["scores"]
            for key, mode, proto in (
                ("M4_inner_oof_normal", "off", "inner_head_oof"),
                ("M5_inner_oof_normal", "cau", "inner_head_oof"),
                ("M4_outer_crossfit_normal", "off", "outer_group_crossfit"),
                ("M5_outer_crossfit_normal", "cau", "outer_group_crossfit"),
            ):
                close(checks, f"OOF tau99 {tag} {key}", float(np.quantile(arr[f"{tag}/{key}"], 0.99)), cal[mode][proto]["tau99"], 1e-10)
    # 6. Corrected XD 5-fold CV (true Single-MLLM vs M1 vs M4)
    cv = load(CURRENT / "xd_5fold_cv_corrected.json")["results"]
    for bb in BACKBONES:
        m4_auc = cv[bb]["M4_MS_AsymLASP_Full"]["top25_auc"]
        sm_auc = cv[bb]["Single_MLLM_AsymLASP"]["top25_auc"]
        m1_auc = cv[bb]["M1_MSFTAP_MLLM"]["top25_auc"]
        checks.equal(f"XD 5-fold CV {bb} M4 > true Single-MLLM", m4_auc > sm_auc, True)
        checks.equal(f"XD 5-fold CV {bb} M4 > M1", m4_auc > m1_auc, True)


def _paired_rank_subset(scores_a, scores_b, pos, neg, counts, groups, mask_videos, *, metric=1, repetitions=1000):
    """Paired cluster bootstrap for ROC-AUC (metric=0) or step AP (metric=1)."""
    keep_clips = np.repeat(mask_videos, counts)
    sa, sb = scores_a[keep_clips], scores_b[keep_clips]
    p, n = pos[keep_clips], neg[keep_clips]
    sub_counts = counts[mask_videos]
    sub_groups = [g for g, keep in zip(groups, mask_videos) if keep]
    _, g_ids = np.unique(sub_groups, return_inverse=True)
    clip_g = np.repeat(g_ids, sub_counts)
    n_g = int(g_ids.max()) + 1
    oa, ea = order_and_ties(sa)
    ob, eb = order_and_ties(sb)
    pa, na, ga = p[oa], n[oa], clip_g[oa]
    pb, nb, gb = p[ob], n[ob], clip_g[ob]
    score_a = rank_counts(pa, na, ea)[metric]
    score_b = rank_counts(pb, nb, eb)[metric]
    rng = np.random.default_rng(20261201)
    draws = [np.bincount(r, minlength=n_g) for r in rng.integers(n_g, size=(repetitions, n_g))]
    deltas = np.array([rank_counts(pa * w[ga], na * w[ga], ea)[metric]
                       - rank_counts(pb * w[gb], nb * w[gb], eb)[metric] for w in draws])
    lo, hi = np.nanpercentile(deltas, [2.5, 97.5])
    return {"delta": float(score_a - score_b), "ci95": [float(lo), float(hi)]}


def check_sh_camera_panel(main_path, checks):
    """Check Table III's paired Qwen comparisons on the original video axis."""
    checks.section = "Main III (SH-196 paired video and camera intervals)"
    neural_dir = RESULTS / "p1_experiments_20261207" / "dual_highcap" / "predictions"
    with np.load(CURRENT / "sh196_h264_replay_bundle.npz", allow_pickle=False) as base, \
            np.load(REFIT / "attribution" / "qwen__sh_reencoded_scores.npz", allow_pickle=False) as refit, \
            np.load(neural_dir / "qwen__sh_reencoded_dual_highcap.npz", allow_pickle=False) as neural:
        for other in (refit, neural):
            for key in ("ids", "clip_counts"):
                np.testing.assert_array_equal(base[key], other[key])
        ids = base["ids"].tolist()
        cameras = [vid.split("_")[0] for vid in ids]
        counts, spans = base["clip_counts"], base["spans_concat"]
        first = np.r_[0, np.cumsum(spans, dtype=np.int64)[:-1]]
        pos = np.add.reduceat(base["mask_concat"].astype(np.int64), first)
        neg = spans - pos
        use = np.ones(len(ids), dtype=bool)
        full = base["qwen__" + FULL]
        comparators = (base["qwen__" + JOINT], neural["Dual_Conv1D_AsymMIL_Ens"],
                       neural["Dual_MLP_AsymMIL_Ens"], refit["CRG_NoRelMot"])
        estimates = []
        for groups in (ids, cameras):
            pairs = [_paired_rank_subset(full, other, pos, neg, counts, groups, use)
                     for other in comparators]
            estimates.append(["$" + signed(p["delta"]) + r"\,[" + signed(p["ci95"][0])
                              + "," + signed(p["ci95"][1]) + "]$" for p in pairs])
    for path, labels in (
        (main_path, ("Resampling unit", "Joint concatenation", "Without relative motion", "videos", "cameras")),
        (main_path.with_name("MoSem-VAD_ZH.tex"), ("重采样单位", "联合拼接", "去除相对运动", "段视频", "个机位")),
    ):
        if path != main_path and not path.is_file():
            continue
        panel = [cols for _, cols in rows(path, "tab:paired_stage4") if len(cols) == 5]
        checks.equal(f"{path.name} SH-196 interval panel size", len(panel), 3)
        if len(panel) != 3:
            continue
        headers = (labels[0], labels[1], "Dual-Conv1D", "Dual-MLP", labels[2])
        checks.equal(f"{path.name} SH-196 interval columns", panel[0],
                     [rf"\textbf{{{name}}}" for name in headers])
        for row, groups, unit, expected in zip(panel[1:], (ids, cameras), labels[3:], estimates):
            checks.equal(f"{path.name} SH-196 unit {unit}", row[0], f"{len(set(groups))} {unit}")
            for header, actual, value in zip(headers[1:], row[1:], expected):
                checks.equal(f"{path.name} SH-196 {unit} {header}", actual, value)


def _within_mil_intervals(scores, counts, pos, neg, ids):
    """Compare paired video AUCs. A sampled camera contributes all its mixed videos."""
    paired, cameras = [], []
    for vid, end, size in zip(ids, np.cumsum(counts), counts):
        sl = slice(end - size, end)
        if not (pos[sl].any() and neg[sl].any()):
            continue
        auc = []
        for arm in ("CRG_Full", "Dual_SymMIL"):
            order, ends = order_and_ties(scores[arm][sl])
            auc.append(rank_counts(pos[sl][order], neg[sl][order], ends)[0])
        paired.append(auc[0] - auc[1])
        cameras.append(vid.split("_")[0])
    if (len(paired), len(set(cameras))) != (41, 10):
        raise ValueError("Unexpected mixed-label SH-196 population")
    yield [signed(np.mean(paired))]
    for units in (np.arange(len(paired)), cameras):
        names, group = np.unique(units, return_inverse=True)
        totals = np.bincount(group, weights=paired)
        sizes = np.bincount(group)
        draws = np.random.default_rng(20261201).integers(len(names), size=(100000, len(names)))
        diffs = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        for n in (1000, 100000):
            yield [signed(q) for q in np.percentile(diffs[:n], [2.5, 97.5])]


def check_supplementary_intervals(main_path, supp_path, checks):
    """Replay the printed cells of S-III(d,e) from clip scores and frame labels."""
    checks.section = "Supp S-III(d,e) supervision and consensus intervals"
    # Both panels share a float. Stop at the next panel before matching row labels.
    panel_e = rows(supp_path, "tab:supp_consensus")
    panel_d = [row for row in rows(supp_path, "tab:supp_camera_mil") if row[0] < panel_e[0][0]]
    manuscript = main_path.read_text(encoding="utf-8")
    supplement = supp_path.read_text(encoding="utf-8")
    for col, ds in enumerate(PRIMARY_SETS, 1):
        axis = read_axis(ds)
        for bb, (_, name) in BACKBONES.items():
            title = name.rsplit("-", 1)[0]
            tag = f"{bb}__{ds}"
            with np.load(REFIT / "attribution" / f"{tag}_scores.npz", allow_pickle=False) as archive:
                ids = archive["ids"].tolist()
                scores = {arm: archive[arm] for arm in ("CRG_Full", "CRG_NoConsensus", "Dual_SymMIL")}
                masks = [axis[vid][0] for vid in ids]
                spans = [np.minimum(24, len(y) - np.arange(0, len(y), 24)) for y in masks]
                counts = np.array([len(span) for span in spans])
                checks.equal(tag + " clip counts", counts.tolist(), archive["clip_counts"].tolist())
            pos = np.concatenate([np.add.reduceat(y.astype(np.int64), np.arange(0, len(y), 24))
                                  for y in masks])
            neg = np.concatenate(spans) - pos
            groups = [axis[vid][1] for vid in ids]
            checks.equal(tag + " resampling units", len(set(groups)), (289, 447, 196)[col - 1])
            row = select(panel_e, title)
            args = (scores["CRG_NoConsensus"], scores["CRG_Full"], pos, neg, counts)
            use = np.ones(len(ids), dtype=bool)
            record = _paired_rank_subset(*args, groups, use, metric=0 if ds == "ucf" else 1)
            checks.cells(row, col, interval(record))
            if ds == "xd":
                mid, lo, hi = interval(record)
                checks.equal(tag + " consensus in main", tex_contains(manuscript, rf"{mid}\,[{lo},{hi}]"), True)
            if ds != "sh_reencoded":
                continue
            camera_row = select(panel_d, title)
            for idx, values in enumerate(_within_mil_intervals(scores, counts, pos, neg, ids), 1):
                checks.cells(camera_row, idx, values)
            cameras = [vid.split("_")[0] for vid in ids]
            checks.equal(tag + " cameras", len(set(cameras)), 13)
            camera = _paired_rank_subset(*args, cameras, use)
            checks.cells(row, 4, interval(camera))
            if bb == "qwen":
                sensitivity = _paired_rank_subset(*args, cameras, use, repetitions=100000)
                lo, hi = [signed(x, 3) for x in sensitivity["ci95"]]
                checks.equal("Qwen 100k-camera sensitivity", f"[{lo},{hi}]" in supplement, True)


def check_extended_manuscript(main_path, supp_path, sc, checks):
    """Verify Table S-III(c), main.tex subgroup sensitivity, and abstract bounds."""
    checks.section = "Extended Supp S-III(c) & Main subgroup/abstract"
    # 1. Abstract word count bound (IEEE TCSVT 150-200 words)
    mtex = main_path.read_text(encoding="utf-8")
    abs_m = re.search(r"\\begin\{abstract\}([\s\S]*?)\\end\{abstract\}", mtex)
    checks.equal("abstract present", abs_m is not None, True)
    if abs_m:
        plain = re.sub(r"\\url\{([^}]*)\}", r"\1", abs_m.group(1))
        plain = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", plain)
        plain = re.sub(r"\\[a-zA-Z]+\*?", " ", plain)
        plain = re.sub(r"[{}$~\\]", " ", plain)
        wcount = len(plain.split())
        checks.equal("abstract word count in [150, 200]", 150 <= wcount <= 200, True)

    # 2. Table S-III(c): Other-Abn pair AUC+weight, 18 4-kernel blocks (+uniform bolding), gate factorial
    if supp_path is not None and supp_path.is_file():
        stex = supp_path.read_text(encoding="utf-8")
        c_table = rows(supp_path, "tab:supp_kernel_gate_factorial")
        c_cases = [row for row in c_table if not row[1][0].startswith(r"\textbf{")]
        checks.equal("S-III(c) row count", len(c_cases), 9)
        kernels = ("K_Gaussian", "K_SemOnly", "K_MotOnly", "K_MSFTAP")
        gates = ("Gate_NoGate", "Gate_BankD_Old", "Gate_BankD_Asym", "Gate_BankG_Old", "Gate_BankG_Asym")
        for row, (ds, _, tag, title) in zip(c_cases, group_rows()):
            checks.equal(f"{tag} S-III(c) label", row[1][0], title.replace(" H.264", ""))
            pair = sc[tag]["pooled_auc_pair_decomposition"]
            wt_digits = 2 if ds == "sh_reencoded" else 1
            checks.cells(row, 1, [
                f(pair[SINGLE]["cross_abnbg_pair_auc"], 1),
                f(pair[FULL]["cross_abnbg_pair_auc"], 1),
                f(pair[FULL]["cross_abnbg_pair_weight_pct"], wt_digits),
            ])
            fits = load(CURRENT / "attribution" / f"{tag}.json")["metrics"]
            for col_idx, mkey in ((2, "video_within"), (3, "boundary_auc_r3")):
                kvals = [f(fits[k][mkey]) for k in kernels]
                best = max(kvals, key=float)
                checks.cells(row, col_idx, kvals, ["textbf" if v == best else "" for v in kvals])
            g_vals = ([f(fits[g]["video_within"]) for g in gates]
                      + [f(fits[g]["vFAR_99"], 1) for g in gates])
            checks.cells(row, 4, g_vals)

        # 3. Recompute XD-267 disjoint, XD-533 shared, and SH-196 13-camera cluster CIs
        attr_dir = REFIT / "attribution"
        if (attr_dir / "qwen__xd_scores.npz").is_file():
            with zipfile.ZipFile(REFIT_INPUTS) as zf:
                disjoint_ids = set(zf.read("benchmark/splits/xd267_source_disjoint_ids.txt").decode().splitlines())
                shared_ids = set(zf.read("benchmark/splits/xd533_shared_source_ids.txt").decode().splitlines())
            xd_axis = read_axis("xd")
            sh_axis = read_axis("sh_reencoded")

            xd_dis_crg, xd_dis_asym, xd_shd_crg, xd_shd_asym = [], [], [], []
            for bb in BACKBONES:
                with np.load(attr_dir / f"{bb}__xd_scores.npz", allow_pickle=False) as b:
                    ids = b["ids"].tolist()
                    masks = [xd_axis[vid][0] for vid in ids]
                    groups = [xd_axis[vid][1] for vid in ids]
                    spans = [np.minimum(24, len(y) - np.arange(0, len(y), 24)) for y in masks]
                    counts = np.array([len(s) for s in spans])
                    pos = np.concatenate([np.add.reduceat(y.astype(np.int64), np.arange(0, len(y), 24)) for y in masks])
                    neg = np.concatenate(spans) - pos
                    m_dis = np.array([vid in disjoint_ids for vid in ids])
                    m_shd = np.array([vid in shared_ids for vid in ids])
                    xd_dis_crg.append(_paired_rank_subset(b["CRG_Full"], b["SimpleAvg"], pos, neg, counts, groups, m_dis))
                    xd_dis_asym.append(_paired_rank_subset(b["CRG_Full"], b["Dual_SymMIL"], pos, neg, counts, groups, m_dis))
                    xd_shd_crg.append(_paired_rank_subset(b["CRG_Full"], b["SimpleAvg"], pos, neg, counts, groups, m_shd))
                    xd_shd_asym.append(_paired_rank_subset(b["CRG_Full"], b["Dual_SymMIL"], pos, neg, counts, groups, m_shd))

            sh_cam_crg = []
            for bb in BACKBONES:
                with np.load(attr_dir / f"{bb}__sh_reencoded_scores.npz", allow_pickle=False) as b:
                    ids = b["ids"].tolist()
                    masks = [sh_axis[vid][0] for vid in ids]
                    scenes = [vid.split("_")[0] for vid in ids]
                    spans = [np.minimum(24, len(y) - np.arange(0, len(y), 24)) for y in masks]
                    counts = np.array([len(s) for s in spans])
                    pos = np.concatenate([np.add.reduceat(y.astype(np.int64), np.arange(0, len(y), 24)) for y in masks])
                    neg = np.concatenate(spans) - pos
                    m_all = np.ones(len(ids), dtype=bool)
                    sh_cam_crg.append(_paired_rank_subset(b["CRG_Full"], b["SimpleAvg"], pos, neg, counts, scenes, m_all))

            def fmt_tri(rec):
                return f"{signed(rec['delta'])}\\,[{signed(rec['ci95'][0])},{signed(rec['ci95'][1])}]"

            def fmt_ci(rec):
                return f"[{signed(rec['ci95'][0])},{signed(rec['ci95'][1])}]"

            for tag_name, recs in (
                ("XD-267 OOF-CRG-Avg", xd_dis_crg),
                ("XD-267 Asym-Sym", xd_dis_asym),
                ("XD-533 OOF-CRG-Avg", xd_shd_crg),
                ("XD-533 Asym-Sym", xd_shd_asym),
                ("SH-196 13-cam OOF-CRG-Avg", sh_cam_crg),
            ):
                for bb, rec in zip(BACKBONES, recs):
                    tok = fmt_tri(rec)
                    checks.equal(f"Supp S-III subgroup {tag_name} {bb}", tok in stex, True)

            for bb, rec in zip(BACKBONES, sh_cam_crg):
                checks.equal(f"Main subgroup SH 13-cam {bb}", tex_contains(mtex, fmt_ci(rec)), True)
            for tag_name, recs in (("XD-267 OOF-CRG-Avg", xd_dis_crg), ("XD-267 Asym-Sym", xd_dis_asym)):
                for bb, rec in zip(BACKBONES, recs):
                    checks.equal(f"Main subgroup {tag_name} {bb}", tex_contains(mtex, fmt_tri(rec)), True)

        # 4. Main Table V(c): recompute motion-guided minus semantic-only
        # propagation and check each printed interval in its dataset/backbone cell.
        propagation_tables = {}
        for path in (main_path, main_path.with_name("MoSem-VAD_ZH.tex")):
            if path != main_path and not path.is_file():
                continue
            panel = [cols for _, cols in rows(path, "tab:attribution") if len(cols) == 4]
            checks.equal(f"{path.name} V(c) header and three benchmarks", len(panel), 4)
            if len(panel) != 4:
                continue
            checks.equal(f"{path.name} V(c) backbone order", panel[0][1:],
                         [rf"\textbf{{{bb}}}" for bb in ("Qwen2.5-VL", "InternVL3", "InternVL2.5")])
            labels = ["UCF-290 (AUC)", "XD-800 (AP)", "SH-196 (AP)"]
            checks.equal(f"{path.name} V(c) benchmark order", [row[0] for row in panel[1:]], labels)
            propagation_tables[path.name] = dict(zip(PRIMARY_SETS, panel[1:]))
        for ds in PRIMARY_SETS:
            ax_m1 = read_axis(ds)
            m_idx = 0 if ds == "ucf" else 1
            for column, bb in enumerate(BACKBONES, start=1):
                with np.load(CURRENT / "replay" / f"{bb}__{ds}_preds.npz", allow_pickle=False) as sc_m1:
                    ids_all = sc_m1["ids"].tolist()
                    keep_v = np.array([vid in ax_m1 for vid in ids_all])
                    sel = [vid for vid in ids_all if vid in ax_m1]
                    masks_m1 = [ax_m1[vid][0] for vid in sel]
                    grps_m1 = sel if ds == "sh_reencoded" else [ax_m1[vid][1] for vid in sel]
                    spans_m1 = [np.minimum(24, len(y) - np.arange(0, len(y), 24)) for y in masks_m1]
                    cnts_m1 = np.array([len(s) for s in spans_m1])
                    pos_m1 = np.concatenate([np.add.reduceat(y.astype(np.int64), np.arange(0, len(y), 24)) for y in masks_m1])
                    neg_m1 = np.concatenate(spans_m1) - pos_m1
                    _, g_ids_m1 = np.unique(grps_m1, return_inverse=True)
                    clip_g_m1 = np.repeat(g_ids_m1, cnts_m1)
                    n_g_m1 = int(g_ids_m1.max()) + 1
                    take_m1 = np.repeat(keep_v, sc_m1["clip_counts"])
                    oa, ea = order_and_ties(sc_m1["M1_MSFTAP_MLLM"][take_m1])
                    ob, eb = order_and_ties(sc_m1["Single_MLLM_AsymLASP"][take_m1])
                    pa, na, ga = pos_m1[oa], neg_m1[oa], clip_g_m1[oa]
                    pb, nb, gb = pos_m1[ob], neg_m1[ob], clip_g_m1[ob]
                    va = rank_counts(pa, na, ea)[m_idx]
                    vb = rank_counts(pb, nb, eb)[m_idx]
                    rng_m1 = np.random.default_rng(20261201)
                    draws_m1 = [np.bincount(r, minlength=n_g_m1) for r in rng_m1.integers(n_g_m1, size=(1000, n_g_m1))]
                    deltas_m1 = np.array([rank_counts(pa * w[ga], na * w[ga], ea)[m_idx]
                                          - rank_counts(pb * w[gb], nb * w[gb], eb)[m_idx] for w in draws_m1])
                    lo_m1, hi_m1 = np.nanpercentile(deltas_m1, [2.5, 97.5])
                    d_m1 = float(va - vb)
                    d_str = signed(d_m1, 3 if 0 < abs(d_m1) < 0.005 else 2)
                    tok_m1 = f"{d_str}\\,[{signed(float(lo_m1))},{signed(float(hi_m1))}]"
                    for filename, panels in propagation_tables.items():
                        checks.equal(f"{filename} V(c) propagation {ds}/{bb}",
                                     panels[ds][column], f"${tok_m1}$")


def _norm_p1_cell(cell: str) -> str:
    """Normalize LaTeX math signs and thousands commas for exact number/style extraction."""
    s = cell.replace(r"\multirow{2}{*}", "").replace("--", "  ")
    s = s.replace("$+$", "+").replace("$-$", "-").replace(r"$\pm$", " ").replace(r"$\to$", " ")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s


def _check_p1_nums(checks: Ledger, row, col: int, expected: list[str], bold_flags: list[bool] | None = None):
    line, cols = row
    scan = _norm_p1_cell(cols[col])
    matches = list(NUMBER.finditer(scan))
    actual = [m.group() for m in matches]
    where = f"line {line}, col {col + 1}"
    if len(actual) != len(expected):
        checks.equal(where, actual, expected)
        return
    for idx, (val, tgt) in enumerate(zip(actual, expected), 1):
        checks.equal(f"{where}, value {idx}", val, tgt)
    if bold_flags is not None:
        wrappers = list(re.finditer(r"\\textbf\{([^{}]*)\}", scan))
        for idx, (tok, want_bold) in enumerate(zip(matches, bold_flags), 1):
            is_bold = any(w.start(1) <= tok.start() < w.end(1) for w in wrappers)
            checks.equal(f"{where}, bold {idx}", is_bold, want_bold)


def _fmt_sci_tex(val: float) -> tuple[str, str]:
    mant, exp = f"{val:.2e}".split("e")
    return mant, str(int(exp))


def check_p1_receipts(d, checks):
    """Verify P1 external MSAD, dual-stream high-capacity Asym-MIL, replicate-padding, and 8-video streaming receipts."""
    p1 = RESULTS / "p1_experiments_20261207"
    checks.section = "P1 receipts, SHA-256 locks & independent NPZ replays"
    checks.equal("p1_experiments_20261207 present", p1.is_dir(), True)
    if not p1.is_dir():
        return None

    # 1. MSAD fixed-hyperparameter Stage A / Stage B locks + NPZ ensemble parity
    msad_dir = p1 / "msad_eval"
    msad_eval = load(msad_dir / "msad_mosem_evaluation.json")
    msad_pred_lock = load(msad_dir / "msad_mosem_prediction_lock.json")
    checks.equal("MSAD protocol lock sha", sha(msad_dir / "msad_mosem_protocol_lock.json"), msad_eval["protocol_lock_sha256"])
    checks.equal("MSAD selection lock sha", sha(msad_dir / "msad_mosem_selection_lock.json"), msad_eval["selection_lock_sha256"])
    checks.equal("MSAD prediction lock sha", sha(msad_dir / "msad_mosem_prediction_lock.json"), msad_eval["prediction_lock_sha256"])
    checks.equal("MSAD zero test label reads in Stage A", msad_pred_lock["zero_test_label_reads_during_stage_a"], True)
    checks.equal("MSAD physical scenarios (97 mixed)", msad_eval["n_physical_scenarios_mixed"], 12)
    checks.equal("MSAD invalid 12-group scenario key absent", all("paired_scenario_cluster" not in b for b in msad_eval["backbones"].values()), True)
    for bb in BACKBONES:
        panel = msad_pred_lock["panels"][bb]
        pred_path = msad_dir / "predictions" / panel["prediction_file"]
        ckpt_path = msad_dir / "checkpoints" / panel["checkpoint_file"]
        checks.equal(f"MSAD {bb} pred npz sha (lock)", sha(pred_path), panel["prediction_sha256"])
        checks.equal(f"MSAD {bb} pred npz sha (eval)", sha(pred_path), msad_eval["verified_prediction_npz_sha256"][bb])
        checks.equal(f"MSAD {bb} ckpt npz sha", sha(ckpt_path), panel["checkpoint_sha256"])
        checks.equal(f"MSAD {bb} online causal parity < 1e-12", panel["online_causal_max_abs_diff"] < 1e-12, True)
        checks.equal(f"MSAD {bb} head grad norm < 1e-5", panel["max_head_grad_norm"] < 1e-5, True)
        with np.load(pred_path, allow_pickle=False) as z:
            checks.equal(f"MSAD {bb} test video count", len(z["ids"]), 240)
            for arm in ("Dual_MLP_AsymMIL", "Dual_Conv1D_AsymMIL"):
                seed_mean = np.mean([z[f"{arm}_s42"], z[f"{arm}_s234"], z[f"{arm}_s2026"]], axis=0)
                close(checks, f"MSAD {bb} {arm} ens=mean(seeds)", float(np.max(np.abs(z[arm] - seed_mean))), 0.0, 1e-12)

    # 2. Dual-stream high-capacity Asym-MIL neural controls across 9 canonical cells
    dh_dir = p1 / "dual_highcap"
    dh = load(dh_dir / "dual_highcap_results.json")
    masks = {ds: reference_axis(ds) for ds in PRIMARY_SETS}
    for ds, bb, tag, _ in group_rows():
        cell = dh["cells"][tag]
        pred_path = dh_dir / "predictions" / cell["prediction_file"]
        checks.equal(f"DualHC {tag} npz sha", sha(pred_path), cell["prediction_sha256"])
        with np.load(pred_path, allow_pickle=False) as z:
            ids = z["ids"].tolist()
            counts = z["clip_counts"]
            video_masks = [masks[ds][vid] for vid in ids]
            pos = np.concatenate([np.add.reduceat(m.astype(np.int64), np.arange(0, len(m), 24)) for m in video_masks])
            spans = np.concatenate([np.minimum(24, len(m) - np.arange(0, len(m), 24)) for m in video_masks])
            neg = spans - pos
            for arm in ("Dual_MLP_AsymMIL", "Dual_Conv1D_AsymMIL"):
                ens = z[f"{arm}_Ens"]
                seed_mean = np.mean([z[f"{arm}_s42"], z[f"{arm}_s234"], z[f"{arm}_s2026"]], axis=0)
                close(checks, f"DualHC {tag} {arm} ens=mean(seeds)", float(np.max(np.abs(ens - seed_mean))), 0.0, 1e-12)
                auc, ap, within, _ = rank_from_clip_counts(ens, pos, neg, counts)
                ref_m = cell["metrics"][arm]
                close(checks, f"DualHC {tag} {arm} AUC replay", auc, ref_m["pooled_auc"], 1e-8)
                close(checks, f"DualHC {tag} {arm} AP replay", ap, ref_m["pooled_ap"], 1e-8)
                close(checks, f"DualHC {tag} {arm} Within replay", within, ref_m["video_within"], 1e-8)

    # 3. Replicate padding ablation receipt
    rp = load(p1 / "streaming_p1/replicate_padding_ablation.json")
    for ds, bb, tag, _ in group_rows():
        rec = rp["cells"][tag]
        checks.equal(f"RepPad {tag} tau99 parity < 1e-12", rec["tau99_parity_err"] < 1e-12, True)
        arch_m5 = stage_stats(d, bb, ds, CAUSAL)
        for mkey in CORE_METRICS:
            close(checks, f"RepPad {tag} zero_pad {mkey} vs M5", rec["zero_pad"][mkey], arch_m5[mkey], 1e-6)

    # 4. 8-video raw H.264 streaming receipt
    st = load(p1 / "streaming_p1/multi_video_raw_streaming.json")
    checks.equal("8-vid streaming run count", len(st["runs"]), 5)
    for run_key, bb in (
        ("qwen__b1", "qwen"),
        ("internvl3__b2", "internvl3"),
        ("internvl3__b1", "internvl3"),
        ("internvl25__b4", "internvl25"),
        ("internvl25__b1", "internvl25"),
    ):
        run = st["runs"][run_key]
        ckpt_path = REPO / f"checkpoints/ms_asymlasp/{bb}__sh_reencoded_ms_asymlasp.npz"
        checks.equal(f"Stream8 {run_key} ckpt sha", run["checkpoint_sha256"], sha(ckpt_path))
        checks.equal(f"Stream8 {run_key} warm clips", run["total_warm_clips"], 140)
        checks.equal(f"Stream8 {run_key} alert agreement", run["alert_agreement_count"], 8)
    return {"msad": msad_eval, "dh": dh, "rp": rp, "st": st}


def check_alert_summary(row, ds, dh, checks):
    """Replay Table VI(b) with one common source-cluster draw across all backbones."""
    label = {"ucf": "UCF-290", "xd": "XD-800"}[ds]
    checks.equal(f"{ds} summary label", row[1][0], rf"\multicolumn{{2}}{{l}}{{{label}}}")
    arms = ("Dual_MLP_AsymMIL", "Dual_Conv1D_AsymMIL", "M4_archived")
    axis = read_axis(ds)
    normal = np.array([not mask.any() for mask, _ in axis.values()])
    _, groups = np.unique([group for _, group in axis.values()], return_inverse=True)
    flags = []
    metrics = []
    for bb in BACKBONES:
        tag = f"{bb}__{ds}"
        cell = dh["cells"][tag]
        metrics.append([cell["metrics"][arm] for arm in arms])
        path = RESULTS / "p1_experiments_20261207" / "dual_highcap" / "predictions" / cell["prediction_file"]
        with np.load(path, allow_pickle=False) as neural, np.load(
                CURRENT / "replay" / f"{tag}_preds.npz", allow_pickle=False) as base:
            triggered = []
            for arm in arms:
                pred, key = (base, FULL) if arm == "M4_archived" else (neural, f"{arm}_Ens")
                starts = np.r_[0, np.cumsum(pred["clip_counts"])[:-1]]
                peak = np.maximum.reduceat(pred[key], starts)
                alarms = dict(zip(pred["ids"].tolist(), peak >= cell["metrics"][arm]["tau99"]))
                checks.equal(f"{tag} {arm} video coverage", set(alarms), set(axis))
                triggered.append([alarms[vid] for vid in axis])
            flags.append(triggered)
    means = np.mean(flags, axis=0)
    for i in range(3):
        checks.cells(row, 1 + i, [f(100 * means[i, normal].mean())])
        for col, metric in ((6, "fRec_99"), (9, "fFPR_99")):
            checks.cells(row, col + i, [f(np.mean([m[i][metric] for m in metrics]))])
    # A shared draw preserves pairing of systems and the dependence between backbones.
    changes = 100 * (means[2] - means[:2]) * normal
    counts = np.stack([np.bincount(groups, weights=w) for w in (*changes, normal)])
    rng = np.random.default_rng(20261201)
    n = counts.shape[1]
    draws = []
    for _ in range(10):
        sums = counts[:, rng.integers(n, size=(1000, n))].sum(axis=2)
        draws.append(sums[:2] / sums[2])
    limits = np.percentile(np.hstack(draws), [2.5, 97.5], axis=1).T
    for i, bounds in enumerate(limits):
        checks.plain_ci(row, 4 + i, {"delta": changes[i, normal].mean(), "ci95": bounds})


def check_p1_manuscript(main_path, supp_path, p1_data, checks):
    """Verify main Tables VI, VII and X and supplementary Tables S-V through S-VIII."""
    if p1_data is None:
        return
    msad, dh, rp, st = p1_data["msad"], p1_data["dh"], p1_data["rp"], p1_data["st"]

    # --- Main Table VI: tab:dual_highcap ---
    checks.section = "Main VI (Dual-stream high-capacity Asym-MIL controls with 95% CIs)"
    t_dh = rows(main_path, "tab:dual_highcap")
    dh_cases = [r for r in t_dh if len(r[1]) == 13 and not r[1][0].startswith(r"\textbf{")]
    checks.equal("tab:dual_highcap row count", len(dh_cases), 12)
    idx = 0
    for ds in ("ucf", "xd", "sh_reencoded", "msad"):
        pkey = "pooled_auc" if ds in ("ucf", "msad") else "pooled_ap"
        bkey = "auc" if ds in ("ucf", "msad") else "ap"
        for bb in BACKBONES:
            row = dh_cases[idx]
            idx += 1
            if ds == "msad":
                bb_d = msad["backbones"][bb]
                layer = bb_d["layer"]
                m_mlp = bb_d["scores"]["Dual_MLP_AsymMIL"]
                m_c1d = bb_d["scores"]["Dual_Conv1D_AsymMIL"]
                m_m4 = bb_d["scores"]["M4_MS_AsymLASP_Full"]
                p_mlp = bb_d["paired_video_cluster"]["M4_MS_AsymLASP_Full_minus_Dual_MLP_AsymMIL"]
                p_c1d = bb_d["paired_video_cluster"]["M4_MS_AsymLASP_Full_minus_Dual_Conv1D_AsymMIL"]
            else:
                cell = dh["cells"][f"{bb}__{ds}"]
                layer = cell["layer"]
                m_mlp = cell["metrics"]["Dual_MLP_AsymMIL"]
                m_c1d = cell["metrics"]["Dual_Conv1D_AsymMIL"]
                m_m4 = cell["metrics"]["M4_archived"]
                p_mlp = cell["paired_vs_M4"]["M4_minus_Dual_MLP_AsymMIL"]
                p_c1d = cell["paired_vs_M4"]["M4_minus_Dual_Conv1D_AsymMIL"]
            bb_name = "Qwen" if bb == "qwen" else BACKBONES[bb][1].removesuffix("-8B")
            checks.equal(f"dh {ds}/{bb} backbone+layer", row[1][1], rf"{bb_name} ($L_{{{layer}}}$)")
            p_vals = [f(m_mlp[pkey]), f(m_c1d[pkey]), f(m_m4[pkey])]
            best_p = max(p_vals, key=float)
            for offset, val in enumerate(p_vals):
                _check_p1_nums(checks, row, 2 + offset, [val], [val == best_p])
            checks.plain_ci(row, 5, p_mlp[bkey])
            checks.plain_ci(row, 6, p_c1d[bkey])
            for col, key in ((7, "video_within"), (10, "vFAR_99")):
                for offset, arm in enumerate((m_mlp, m_c1d, m_m4)):
                    checks.cells(row, col + offset, [f(arm[key])], [""])

    aggregate = [r for r in t_dh if len(r[1]) == 12 and r"\textbf" not in r[1][0]]
    checks.equal("tab:dual_highcap aggregate rows", len(aggregate), 2)
    for row, ds in zip(aggregate, ("ucf", "xd")):
        check_alert_summary(row, ds, dh, checks)

    # --- Main Table VII: tab:msad ---
    checks.section = "Main VII (Fixed-hyperparameter external MSAD)"
    t_msad = rows(main_path, "tab:msad")
    msad_cases = [r for r in t_msad if not r[1][0].startswith(r"\textbf{")]
    checks.equal("tab:msad row count", len(msad_cases), 9)
    arm_cols = ("B2_S2", "Single_MLLM_AsymLASP", "Single_Motion_AsymMIL", "Dual_SymMIL",
                "BagOnly_MIL", "SimpleAvg", "CRG_NoRelMot", "CRG_InSample")
    for b_idx, bb in enumerate(BACKBONES):
        r_auc, r_ap, r_wv = msad_cases[3 * b_idx : 3 * b_idx + 3]
        bb_d = msad["backbones"][bb]
        sc_m = bb_d["scores"]
        boot_sm = bb_d["paired_video_cluster"]["M4_MS_AsymLASP_Full_minus_Single_MLLM_AsymLASP"]
        checks.equal(f"msad {bb} layer", f"L_{{{bb_d['layer']}}}" in r_ap[1][0], True)
        for row, mkey, bk in ((r_auc, "pooled_auc", "auc"), (r_ap, "pooled_ap", "ap")):
            for c_i, arm in enumerate(arm_cols, 2):
                _check_p1_nums(checks, row, c_i, [f(sc_m[arm][mkey])])
            _check_p1_nums(checks, row, 10, [f(sc_m["M5_MS_AsymLASP_Causal"][mkey]), f(sc_m["M4_MS_AsymLASP_Full"][mkey])])
            checks.equal(f"msad {bb} {bk} star", "*" in row[1][10], boot_sm[bk]["ci95"][0] > 0)
        for c_i, arm in enumerate(arm_cols, 2):
            _check_p1_nums(checks, r_wv, c_i, [f(sc_m[arm]["video_within"]), f(sc_m[arm]["vFAR_99"], 1)])
        _check_p1_nums(checks, r_wv, 10, [
            f(sc_m["M5_MS_AsymLASP_Causal"]["video_within"]),
            f(sc_m["M4_MS_AsymLASP_Full"]["video_within"]),
            f(sc_m["M4_MS_AsymLASP_Full"]["vFAR_99"], 1),
        ])
        pv_sm = boot_sm["auc"]
        tok_sm = f"{signed(pv_sm['delta'])}\\,[{signed(pv_sm['ci95'][0])},{signed(pv_sm['ci95'][1])}]"
        mtex_msad = main_path.read_text(encoding="utf-8")
        checks.equal(f"Main V MSAD Single-MLLM AUC CI {bb}", tex_contains(mtex_msad, tok_sm), True)
        pv_nr = bb_d["paired_video_cluster"]["M4_MS_AsymLASP_Full_minus_CRG_NoRelMot"]["auc"]
        tok_nr = f"{signed(pv_nr['delta'])}\\,[{signed(pv_nr['ci95'][0])},{signed(pv_nr['ci95'][1])}]"
        checks.equal(f"Main V MSAD No-RelMot AUC CI {bb}", tex_contains(mtex_msad, tok_nr), True)

    # --- Main Table X: tab:runtime new P1 streaming & dual-param rows ---
    checks.section = "Main X (P1 8-video streaming & dual-head params)"
    t_rt = rows(main_path, "tab:runtime")
    _check_p1_nums(checks, select(t_rt, "Dual-MLP"), 1, [
        f(dh["cells"]["qwen__ucf"]["seed_stats"]["Dual_MLP_AsymMIL"]["params_per_seed"] / 1e6),
        f(dh["cells"]["internvl25__ucf"]["seed_stats"]["Dual_MLP_AsymMIL"]["params_per_seed"] / 1e6),
        f(dh["cells"]["qwen__ucf"]["seed_stats"]["Dual_Conv1D_AsymMIL"]["params_per_seed"] / 1e6),
        f(dh["cells"]["internvl25__ucf"]["seed_stats"]["Dual_Conv1D_AsymMIL"]["params_per_seed"] / 1e6),
    ])
    raw_ivl3 = load(REFIT / "raw_validation.json")
    raw_ivl25 = load(REFIT / "raw_validation_internvl25.json")
    _check_p1_nums(checks, select(t_rt, "Batch-matched raw"), 1, [
        f(raw_ivl3["median_warm_pipeline_ms"], 1),
        f(raw_ivl25["median_warm_pipeline_ms"], 1),
    ])
    _check_p1_nums(checks, select(t_rt, "Eight-video P50"), 1, [
        f(st["runs"]["qwen__b1"]["pooled_warm_p50_ms"], 1),
        f(st["runs"]["internvl3__b1"]["pooled_warm_p50_ms"], 1),
        f(st["runs"]["internvl25__b1"]["pooled_warm_p50_ms"], 1),
    ])
    _check_p1_nums(checks, select(t_rt, "Eight-video matched P50"), 1, [
        f(st["runs"]["internvl3__b2"]["pooled_warm_p50_ms"], 1),
        f(st["runs"]["internvl25__b4"]["pooled_warm_p50_ms"], 1),
    ])
    tot_agree = sum(r["alert_agreement_count"] for r in st["runs"].values())
    tot_vids = sum(len(r["per_video"]) for r in st["runs"].values())
    n_settings = len(st["runs"])
    video_ids = {v["id"] for run in st["runs"].values() for v in run["per_video"]}
    checks.equal("Table X complete video-by-setting replay", tot_vids, len(video_ids) * n_settings)
    checks.equal("Table X video-level alert agreement", tot_agree, tot_vids)
    _check_p1_nums(checks, select(t_rt, "Video-level alert agreement"), 1,
                   [f(100 * tot_agree / tot_vids, 0), str(len(video_ids)), str(n_settings)])

    if supp_path is None or not supp_path.is_file():
        return

    # Match the same recording and batches across the stand-alone and pooled runs.
    checks.section = "Raw-video timing across runs"
    old_times, new_times, motion_before, motion_after = [], [], [], []
    for run, suffix, original in (("internvl3__b2", "", raw_ivl3),
                                  ("internvl25__b4", "_internvl25", raw_ivl25)):
        trace = load(REFIT / f"raw_clip_trace{suffix}.json")
        repeat = st["runs"][run]
        for field in ("semantic_replicas", "checkpoint_sha256"):
            checks.equal(f"{run} {field}", original[field], repeat[field])
        for field in ("device", "torch_version"):
            checks.equal(f"{run} {field}", trace[field], st[field])
        video = next(v for v in repeat["per_video"] if v["id"] == original["video_id"])
        checks.equal(run + " clip count", video["n_clips"], len(trace["records"]))
        warm = trace["records"][1:]
        old_times.append(f"{median(r['pipeline_ms'] for r in warm):,.1f}")
        new_times.append(f"{video['warm_p50_ms']:,.1f}")
        motion_before.append(f(np.mean([r["motion_ms"] for r in warm])))
        motion_after.append(f(video["mean_motion_ms"]))
    main = main_path.read_text(encoding="utf-8")
    supplement = supp_path.read_text(encoding="utf-8")
    checks.equal("same recording medians", " and ".join(new_times) + r"\,ms/clip" in main, True)
    for label, before, after in (("warm medians", old_times, new_times),
                                 ("mean motion times", motion_before, motion_after)):
        checks.equal(
            label,
            all(f"from {old} to {new}" + r"\,ms" in supplement
                for old, new in zip(before, after)),
            True,
        )

    # --- Supp Table S-V: tab:supp_msad ---
    checks.section = "Supp S-V (14-arm MSAD & 240-vid / 12-phys.-scen. CIs)"
    t_smsad = rows(supp_path, "tab:supp_msad")
    arm_order = (
        ("B2_S2", "Logistic probe"),
        ("B4_MLP_4M", "4M MLP"),
        ("Single_MLLM_AsymLASP", "Single-MLLM"),
        ("Single_Motion_AsymMIL", "Motion-Only"),
        ("Dual_SymMIL", "Sym-MIL"),
        ("BagOnly_MIL", "Bag-only MIL"),
        ("SimpleAvg", "Equal weights"),
        ("ConvexOpt", "Nonnegative fusion"),
        ("CRG_NoRelMot", "Without relative motion"),
        ("CRG_InSample", "In-sample fusion"),
        ("Dual_MLP_AsymMIL", "Dual-MLP"),
        ("Dual_Conv1D_AsymMIL", "Dual-Conv1D"),
        ("M5_MS_AsymLASP_Causal", "MoSem-VAD (Causal)"),
        ("M4_MS_AsymLASP_Full", "MoSem-VAD (Offline)"),
    )
    for arm_key, prefix in arm_order:
        row = select(t_smsad, prefix)
        for b_i, bb in enumerate(BACKBONES):
            sc_m = msad["backbones"][bb]["scores"][arm_key]
            _check_p1_nums(checks, row, 1 + 2 * b_i, metric_values(sc_m))
            if arm_key == "B4_MLP_4M":
                checks.equal(f"S-V {bb} B4 op dash", row[1][2 + 2 * b_i].strip(), "--")
            else:
                e_dig = 1 if abs(sc_m["eRec_99"] - 100.0) < 1e-9 else 2
                _check_p1_nums(checks, row, 2 + 2 * b_i, [
                    f(sc_m["vFAR_99"]), f(sc_m["fRec_99"]), f(sc_m["eRec_99"], e_dig),
                ])
    comp_order = (
        ("M4_MS_AsymLASP_Full_minus_Single_MLLM_AsymLASP", "Offline $-$ Single-MLLM"),
        ("M4_MS_AsymLASP_Full_minus_Single_Motion_AsymMIL", "Offline $-$ Motion-Only"),
        ("M4_MS_AsymLASP_Full_minus_Dual_SymMIL", "Offline $-$ Sym-MIL"),
        ("M4_MS_AsymLASP_Full_minus_BagOnly_MIL", "Offline $-$ Bag-only"),
        ("M4_MS_AsymLASP_Full_minus_SimpleAvg", "Offline $-$ Equal weights"),
        ("M4_MS_AsymLASP_Full_minus_CRG_NoRelMot", "Offline $-$ Without relative motion"),
        ("M4_MS_AsymLASP_Full_minus_Dual_MLP_AsymMIL", "Offline $-$ Dual-MLP"),
        ("M4_MS_AsymLASP_Full_minus_Dual_Conv1D_AsymMIL", "Offline $-$ Dual-Conv1D"),
        ("M5_MS_AsymLASP_Causal_minus_M4_MS_AsymLASP_Full", "Causal $-$ Offline"),
    )
    for ckey, prefix in comp_order:
        row = select(t_smsad, prefix)
        for b_i, bb in enumerate(BACKBONES):
            pv = msad["backbones"][bb]["paired_video_cluster"][ckey]
            pp = msad["backbones"][bb]["paired_physical_scenario_within"][ckey]
            exp_v = interval(pv["auc"]) + interval(pv["ap"])
            # Preserve the sign of small bounds shown to three decimal places.
            _check_p1_nums(checks, row, 1 + 2 * b_i, exp_v, None)
            parts_v = row[1][1 + 2 * b_i].split(r"\\")
            checks.equal(f"S-V(b) {prefix} {bb} AUC star", "^*" in parts_v[0], pv["auc"]["ci95"][0] > 0)
            checks.equal(f"S-V(b) {prefix} {bb} AP star", "^*" in parts_v[1], pv["ap"]["ci95"][0] > 0)
            exp_w = [signed(pv["within"]["delta"]), signed(pv["within"]["ci95"][0]), signed(pv["within"]["ci95"][1]),
                     signed(pp["ci95"][0]), signed(pp["ci95"][1])]
            _check_p1_nums(checks, row, 2 + 2 * b_i, exp_w, None)
            parts_w = row[1][2 + 2 * b_i].split(r"\\")
            checks.equal(f"S-V(b) {prefix} {bb} Within240 star", "^*" in parts_w[0], pv["within"]["ci95"][0] > 0)
            checks.equal(f"S-V(b) {prefix} {bb} Within12 star", "^*" in parts_w[1], pp["ci95"][0] > 0)

    # --- Supp Table S-VI: tab:supp_dual_highcap ---
    checks.section = "Supp S-VI (Dual-stream high-capacity neural controls)"
    t_sdh = rows(supp_path, "tab:supp_dual_highcap")
    ds_prefix = {"ucf": "UCF", "xd": "XD-800", "sh_reencoded": "SH-196"}
    for ds, bb, tag, _ in group_rows():
        short = BACKBONES[bb][0]
        p_label = "AUC" if ds == "ucf" else "AP"
        pkey = "pooled_auc" if ds == "ucf" else "pooled_ap"
        bkey = "auc" if ds == "ucf" else "ap"
        row = select(t_sdh, f"{ds_prefix[ds]} {short} ({p_label})")
        cell = dh["cells"][tag]
        m4 = cell["metrics"]["M4_archived"]
        _check_p1_nums(checks, row, 1, [*metric_values(m4), f(m4["vFAR_99"]), f(m4["fRec_99"]), f(m4["vFAR_at_fRec80"])])
        for c_i, arm in ((2, "Dual_MLP_AsymMIL"), (3, "Dual_Conv1D_AsymMIL")):
            ma = cell["metrics"][arm]
            ss = cell["seed_stats"][arm]
            _check_p1_nums(checks, row, c_i, [
                *metric_values(ma), f(ss["mean"][pkey]), f(ss["std"][pkey]),
                f(ma["vFAR_99"]), f(ma["fRec_99"]), f(ma["vFAR_at_fRec80"]),
            ])
        for c_i, pcomp in ((4, "M4_minus_Dual_MLP_AsymMIL"), (5, "M4_minus_Dual_Conv1D_AsymMIL")):
            pr = cell["paired_vs_M4"][pcomp]
            exp_ci = [signed(pr[bkey]["delta"]), signed(pr[bkey]["ci95"][0]), signed(pr[bkey]["ci95"][1]),
                      signed(pr["within"]["delta"]), signed(pr["within"]["ci95"][0]), signed(pr["within"]["ci95"][1])]
            _check_p1_nums(checks, row, c_i, exp_ci, None)
            parts = row[1][c_i].split(r"\\")
            checks.equal(f"S-VI {tag} {pcomp} prim star", "^*" in parts[0], pr[bkey]["ci95"][0] > 0)
            checks.equal(f"S-VI {tag} {pcomp} within star", "^*" in parts[1], pr["within"]["ci95"][0] > 0)
    for bb, (short, _) in BACKBONES.items():
        row = select(t_sdh, f"XD-267 {short} (AP)")
        xd267 = dh["xd267_disjoint"][bb]
        m4 = xd267["metrics"]["M4_archived"]
        _check_p1_nums(checks, row, 1, [*metric_values(m4), f(m4["vFAR_99"]), f(m4["fRec_99"]), f(m4["vFAR_at_fRec80"])])
        for c_i, arm in ((2, "Dual_MLP_AsymMIL"), (3, "Dual_Conv1D_AsymMIL")):
            ma = xd267["metrics"][arm]
            _check_p1_nums(checks, row, c_i, [*metric_values(ma), f(ma["vFAR_99"]), f(ma["fRec_99"]), f(ma["vFAR_at_fRec80"])])
        for c_i, pcomp in ((4, "M4_minus_Dual_MLP_AsymMIL"), (5, "M4_minus_Dual_Conv1D_AsymMIL")):
            pr = xd267["paired_vs_M4"][pcomp]
            exp_ci = [signed(pr["ap"]["delta"]), signed(pr["ap"]["ci95"][0]), signed(pr["ap"]["ci95"][1]),
                      signed(pr["within"]["delta"]), signed(pr["within"]["ci95"][0]), signed(pr["within"]["ci95"][1])]
            _check_p1_nums(checks, row, c_i, exp_ci, None)
            parts = row[1][c_i].split(r"\\")
            checks.equal(f"S-VI XD-267 {bb} {pcomp} ap star", "^*" in parts[0], pr["ap"]["ci95"][0] > 0)
            checks.equal(f"S-VI XD-267 {bb} {pcomp} within star", "^*" in parts[1], pr["within"]["ci95"][0] > 0)

    # --- Supp Table S-VII: tab:supp_reppad ---
    checks.section = "Supp S-VII (Causal replicate-padding ablation)"
    t_rp = rows(supp_path, "tab:supp_reppad")
    rp_cases = [r for r in t_rp if not r[1][0].startswith(r"\textbf{")]
    checks.equal("S-VII row count", len(rp_cases), 9)
    for row, (ds, bb, tag, title) in zip(rp_cases, group_rows()):
        checks.equal(f"S-VII {tag} label", row[1][0], title.replace(" H.264", ""))
        rec = rp["cells"][tag]
        z, r = rec["zero_pad"], rec["replicate_pad"]
        _check_p1_nums(checks, row, 1, [f(rec["tau99_zero_ckpt"], 3), f(rec["tau99_rep"], 3)])
        for c_i, mk in ((2, "pooled_auc"), (3, "pooled_ap"), (4, "video_within"), (5, "vFAR_99"), (6, "eRec_99")):
            _check_p1_nums(checks, row, c_i, [f(z[mk]), f(r[mk])])
        _check_p1_nums(checks, row, 7, [f(z["t0_abn_recall_pct"], 1), f(r["t0_abn_recall_pct"], 1), str(z["t0_abn_clips"])])
        _check_p1_nums(checks, row, 8, [
            f(z["t03_abn_recall_pct"], 1), f(r["t03_abn_recall_pct"], 1),
            f(z["mean_delay_frames"], 1), f(r["mean_delay_frames"], 1),
        ])
    # Cross-check S-VII delays against Table X and replay each SH-196 event.
    s7_means = {"ucf": [], "xd": [], "sh_reencoded": []}
    with np.load(CURRENT / "sh196_h264_replay_bundle.npz", allow_pickle=False) as sh_bundle:
        sh_masks = np.split(sh_bundle["mask_concat"], np.cumsum(sh_bundle["mask_lens"])[:-1])
        sh_ids = sh_bundle["ids"].tolist()

    # Intervals are half-open. A final partial clip ends at its last valid frame.
    def runs(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, mask > 0, False]))
        return edges.reshape(-1, 2)

    frame_runs = [runs(mask) for mask in sh_masks]
    n_events = sum(map(len, frame_runs))
    n_clip_runs = sum(len(runs(np.maximum.reduceat(mask, np.arange(0, len(mask), 24))))
                      for mask in sh_masks)
    missed = sum(int(min((a // 24 + 1) * 24, len(mask)) - 1 >= b)
                 for mask, events in zip(sh_masks, frame_runs) for a, b in events)
    cap_plain = rf"{n_events - missed}/{n_events}\approx{f(100 * (n_events - missed) / n_events)}\%"
    cap_frac = rf"\frac{{{n_events - missed}}}{{{n_events}}}\approx{f(100 * (n_events - missed) / n_events)}\%"
    checks.equal("SH-196 clip runs, frame events, events without a clip end",
                 (n_clip_runs, n_events, missed), (46, 74, 14))
    docs = [main_path, supp_path]
    zh = main_path.with_name("MoSem-VAD_ZH.tex")
    if zh.is_file():
        docs.append(zh)
    texts = {path: path.read_text(encoding="utf-8") for path in docs}
    for path, source in texts.items():
        checks.equal(f"{path.name} SH-196 clip-end recall ceiling",
                     cap_plain in source or cap_frac in source, True)
    hits, timely_hits = [], []
    for row, (ds, bb, tag, _) in zip(rp_cases, group_rows()):
        cd_nums = [float(x) for x in NUMBER.findall(_norm_p1_cell(row[1][9]))]
        checks.equal(f"S-VII {tag} clip-end col pair", len(cd_nums), 2)
        s7_means[ds].append(cd_nums[0])
        if ds == "sh_reencoded":
            tau = rp["cells"][tag]["tau99_zero_ckpt"]
            with np.load(CURRENT / "replay" / f"{bb}__sh_reencoded_preds.npz", allow_pickle=False) as pr:
                p_splits = np.split(pr["M5_MS_AsymLASP_Causal"], np.cumsum(pr["clip_counts"])[:-1])
                p_map = dict(zip(pr["ids"].tolist(), p_splits))
            delays = []
            timely = 0
            for vid, m, events in zip(sh_ids, sh_masks, frame_runs):
                if m.sum() == 0:
                    continue
                scores = p_map[vid]
                n = len(m)
                checks.equal(f"{tag}/{vid} valid clip count", len(scores), (n + 23) // 24)
                for a, b in events:
                    # The first alerted clip that overlaps [a,b) also gives
                    # the earliest possible completion time for this alert.
                    for c in range(a // 24, (b + 23) // 24):
                        if scores[c] >= tau:
                            end = min(n, (c + 1) * 24) - 1
                            delays.append(end - a)
                            timely += int(end < b)
                            break
            hits.append(len(delays))
            timely_hits.append(timely)
            close(checks, f"S-VII {tag} clip-end mean", float(np.mean(delays)), cd_nums[0], 0.06)
            close(checks, f"S-VII {tag} clip-end median", float(np.median(delays)), cd_nums[1], 0.06)
    for label, counts in (("overlap", hits), ("completion", timely_hits)):
        span = f"{f(100 * min(counts) / n_events)}--{f(100 * max(counts) / n_events)}" + r"\%"
        for path in (main_path, zh):
            if path in texts:
                checks.equal(f"{path.name} SH-196 {label} recall", span in texts[path], True)
    claim = f"On SH-196, the counts are $({','.join(map(str, timely_hits))})$ of {n_events}"
    checks.equal("S-VII SH-196 completed detections", claim in texts[supp_path], True)
    _check_p1_nums(checks, select(t_rt, "Clip-end delay (frame events, UCF / XD)"), 1, [
        f(min(s7_means["ucf"]), 1), f(max(s7_means["ucf"]), 1),
        f(min(s7_means["xd"]), 1), f(max(s7_means["xd"]), 1),
    ])
    _check_p1_nums(checks, select(t_rt, "Clip-end delay (frame events, SH-196)"), 1, [
        f(min(s7_means["sh_reencoded"]), 1), f(max(s7_means["sh_reencoded"]), 1),
    ])

    # --- Supp Table S-VIII: tab:supp_streaming_8vid ---
    checks.section = "Supp S-VIII (8-video multi-backbone raw H.264 streaming)"
    t_st = rows(supp_path, "tab:supp_streaming_8vid")
    run_rows = (
        ("qwen__b1", "Qwen2.5-VL"),
        ("internvl3__b2", r"InternVL3 ($L_{24}, b{=}2$"),
        ("internvl3__b1", r"InternVL3 ($L_{24}, b{=}1$"),
        ("internvl25__b4", r"InternVL2.5 ($L_{20}, b{=}4$"),
        ("internvl25__b1", r"InternVL2.5 ($L_{20}, b{=}1$"),
    )
    for rkey, prefix in run_rows:
        row = select(t_st, prefix)
        run = st["runs"][rkey]
        _check_p1_nums(checks, row, 1, [f(run["model_load_seconds"])])
        _check_p1_nums(checks, row, 2, [f(run["pooled_warm_p50_ms"], 1), f(run["pooled_warm_p95_ms"], 1), f(run["pooled_warm_p99_ms"], 1)])
        _check_p1_nums(checks, row, 3, [
            f(run["pooled_mean_decode_ms"], 1), f(run["pooled_mean_semantic_ms"], 1),
            f(run["pooled_mean_motion_ms"], 1), f(run["pooled_mean_head_ms"], 1),
        ])
        _check_p1_nums(checks, row, 4, [f(run["peak_vram_mib"], 0)])
        checks.equal(f"S-VIII {rkey} budget", row[1][5].strip(), "Yes" if run["meets_25fps_budget_p50"] else "No")
        mant, exp = _fmt_sci_tex(run["overall_max_abs_diff_vs_cache"])
        _check_p1_nums(checks, row, 6, [mant, "10", exp])
        _check_p1_nums(checks, row, 7, [str(run["alert_agreement_count"]), str(len(run["per_video"]))])

    run_keys_order = ("qwen__b1", "internvl3__b2", "internvl3__b1", "internvl25__b4", "internvl25__b1")
    for v_idx in range(len(st["runs"]["qwen__b1"]["per_video"])):
        v0 = st["runs"]["qwen__b1"]["per_video"][v_idx]
        vid = v0["id"]
        cam_label = f"Cam {vid.split('_', 1)[0]} ({v0['n_frames']}/{v0['n_clips']},"
        row = select(t_st, cam_label)
        for c_i, rkey in enumerate(run_keys_order, 1):
            vr = st["runs"][rkey]["per_video"][v_idx]
            exp = [f(vr["warm_p50_ms"], 1)]
            if vr["raw_first_alert_clip"] is not None:
                exp.extend([str(vr["raw_first_alert_clip"]), str(vr["cached_first_alert_clip"]), f(vr["raw_first_alert_ms"], 0)])
            else:
                checks.equal(f"S-VIII {vid} {rkey} no-alert", ("--/--" in row[1][c_i]) or ("none/none" in row[1][c_i]), True)
            _check_p1_nums(checks, row, c_i, exp)
        for c_i, rkey in ((6, "internvl3__b2"), (7, "internvl25__b4")):
            vr = st["runs"][rkey]["per_video"][v_idx]
            mant, exp = _fmt_sci_tex(vr["max_abs_diff_vs_cache"])
            _check_p1_nums(checks, row, c_i, [mant, "10", exp])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path,
                        help="Directory containing main.tex. Defaults to the sibling manuscript if present.")
    parser.add_argument("--sh238-mask-dir", type=Path,
                        help="Optional original ShanghaiTech test_frame_mask directory for checking SH-238 frame labels.")
    args = parser.parse_args()
    paper = args.paper_dir
    if paper is None:
        paper = REPO.parent / "manuscript"
        if not (paper / "main.tex").is_file():
            paper = REPO.parent / "paper_2_ms_asymlasp"
    main_path = paper / "main.tex"
    supp_path = paper / "supplement.tex"
    d = load(CURRENT / "benchmark_results.json")
    sc = load(CURRENT / "single_mllm_controls.json")["panels"]
    ledger = Ledger()
    check_release(d, ledger)
    check_new_replay_bundles(d, ledger)
    streaming = check_streaming(ledger)
    check_loso(ledger, args.sh238_mask_dir)
    calibration, ablation = check_controls(ledger)
    check_readme(d, calibration, ledger)
    check_raw_media(main_path, ledger)
    p1_data = check_p1_receipts(d, ledger)
    if args.paper_dir or main_path.exists():
        if not main_path.is_file():
            raise FileNotFoundError(main_path)
        main_benchmarks(main_path, d, ledger, supp_path=supp_path)
        main_bootstraps(main_path, d, sc, calibration, ledger, supp_path=supp_path)
        check_development(main_path, ledger)
        check_attribution(main_path, sc, calibration, ablation, ledger, supp_path=supp_path)
        transfers_and_audio(main_path, d, ledger, supp_path=supp_path)
        runtimes(main_path, streaming, calibration, ledger)
        check_sensitivities(main_path, sc, ledger)
        check_inline_results(main_path, d, calibration, ablation, ledger)
        check_sh_camera_panel(main_path, ledger)
        check_extended_manuscript(main_path, supp_path, sc, ledger)
        if supp_path is not None and supp_path.is_file():
            check_supplementary_intervals(main_path, supp_path, ledger)
        check_p1_manuscript(main_path, supp_path, p1_data, ledger)
    else:
        print("MANUSCRIPT SKIPPED: main.tex is outside this clone. Supply --paper-dir to check it.")
    ok = ledger.report()
    print(f"DIFFERENCES: {len(ledger.errors)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

