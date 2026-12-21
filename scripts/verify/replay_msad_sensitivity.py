"""Replay the three post hoc MSAD checks in Supplementary Section S-V on CPU.

The evaluation-only split stores each original container type and positive-frame
counts per clip. The two shorter annotation/decoded lengths remove only negative
tail frames. All analyses reuse the sealed predictions without refitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from mosem_vad.artifacts import results_root
from mosem_vad.metrics import metric_values, ranked_counts


SPLIT_SHA256 = "382ef82a557f8c0deaa5a1425366c644c0bfd2b9254c1fb8c80f4243974d015c"
OFFLINE = "M4_MS_AsymLASP_Full"
BAG_ONLY = "BagOnly_MIL"
CONTROLS = {
    "Single-MLLM": "Single_MLLM_AsymLASP",
    "Dual-MLP": "Dual_MLP_AsymMIL",
    "Dual-Conv1D": "Dual_Conv1D_AsymMIL",
    "MoSem-VAD": OFFLINE,
}
METRICS = ("pooled_auc", "pooled_ap", "video_within")


def checked_bytes(path, sha256):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return data


def load_axis(receipt):
    split = json.loads(checked_bytes(REPO / "splits/msad_test_sensitivity.json", SPLIT_SHA256))
    if split["annotation_csv_sha256"] != receipt["annotation_csv_sha256"]:
        raise ValueError("MSAD annotation checksum differs from the scored release")
    rows = split["rows"]
    ids = [r["id"] for r in rows]
    manifest = json.loads((REPO / "splits/msad_test_manifest.json").read_bytes())
    if ids != [r["id"] for r in manifest["rows"]] or len(set(ids)) != 240:
        raise ValueError("MSAD sensitivity split differs from the official test manifest")
    iso = np.array([r["container"] == "ISO-BMFF" for r in rows])
    frames = np.array([r["frames"] for r in rows])
    trimmed = np.array([r["trimmed_frames"] for r in rows])
    size = split["clip_frames"]
    counts = (frames + size - 1) // size
    pos = np.concatenate([r["positive_frames_per_clip"] for r in rows])
    np.testing.assert_array_equal([len(r["positive_frames_per_clip"]) for r in rows], counts)
    end = np.cumsum(counts) - 1
    spans = np.full(len(pos), size)
    spans[end] = 1 + (frames - 1) % size
    neg = spans - pos
    short_neg = neg.copy()
    short_neg[end] -= frames - trimmed
    if np.any(pos < 0) or np.any(short_neg < 0) or np.any(trimmed > frames):
        raise ValueError("Invalid positive/negative frame counts after trimming")
    return ids, iso, frames, counts, pos, neg, short_neg


def pooled(scores, pos, neg):
    ranked = ranked_counts(scores, pos, neg, np.zeros(len(scores), dtype=int))
    return 100 * metric_values(ranked, np.ones(1))[:2]


def metrics(scores, pos, neg, counts):
    """Pooled frame AUC and step AP, plus equal-video AUC on mixed videos."""
    stops = np.cumsum(counts)
    within = [
        pooled(scores[a:b], pos[a:b], neg[a:b])[0]
        for a, b in zip(np.r_[0, stops[:-1]], stops)
        if pos[a:b].any() and neg[a:b].any()
    ]
    return np.array([*pooled(scores, pos, neg), np.mean(within)])


def pair_matrix(scores, pos, neg, video, n):
    """Entry (i, j) counts positive-i versus negative-j wins, with half credit for ties."""
    levels, rank = np.unique(scores, return_inverse=True)
    negatives = np.zeros((len(levels), n))
    np.add.at(negatives, (rank, video), neg)
    wins = negatives.cumsum(axis=0) - 0.5 * negatives
    pairs = np.zeros((n, n))
    np.add.at(pairs, video, pos[:, None] * wins[rank])
    return pairs


def paired_auc(scores, control, pos, neg, counts, seed):
    """Use the same video multiplicities for both models and both frame classes."""
    n = len(counts)
    video = np.repeat(np.arange(n), counts)
    delta = pair_matrix(scores, pos, neg, video, n) - pair_matrix(control, pos, neg, video, n)
    pv = np.bincount(video, weights=pos)
    nv = np.bincount(video, weights=neg)
    rng = np.random.default_rng(seed)
    draws = np.empty(100_000)
    for batch in draws.reshape(-1, 1000):
        indices = rng.integers(n, size=(len(batch), n)) + n * np.arange(len(batch))[:, None]
        w = np.bincount(indices.ravel(), minlength=indices.size).reshape(indices.shape).astype(float)
        denominator = (w @ pv) * (w @ nv)
        if not denominator.all():
            raise ValueError("A bootstrap sample lacks a frame class")
        batch[:] = 100 * ((w @ delta) * w).sum(axis=1) / denominator
    return {
        "delta_pp": float(100 * delta.sum() / (pv.sum() * nv.sum())),
        "ci95_1000_pp": np.percentile(draws[:1000], [2.5, 97.5]).tolist(),
        "ci95_100000_pp": np.percentile(draws, [2.5, 97.5]).tolist(),
    }


def replay():
    folder = results_root(REPO) / "p1_experiments_20261207/msad_eval"
    receipt = json.loads((folder / "msad_mosem_evaluation.json").read_bytes())
    lock = json.loads(checked_bytes(folder / "msad_mosem_prediction_lock.json",
                                    receipt["prediction_lock_sha256"]))
    ids, iso, frames, counts, pos, neg, short_neg = load_axis(receipt)
    keep = np.repeat(iso, counts)
    subset, shifts = {}, []
    for bb in ("qwen", "internvl3", "internvl25"):
        panel = lock["panels"][bb]
        path = folder / "predictions" / panel["prediction_file"]
        if panel["prediction_sha256"] != receipt["verified_prediction_npz_sha256"][bb]:
            raise ValueError(f"{bb}: inconsistent prediction and evaluation receipts")
        checked_bytes(path, panel["prediction_sha256"])
        reference = receipt["backbones"][bb]
        with np.load(path, allow_pickle=False) as bundle:
            for field, expected in (("ids", ids), ("frames", frames), ("clip_counts", counts)):
                np.testing.assert_array_equal(bundle[field], expected, err_msg=f"{bb}: {field}")
            for arm, record in reference["scores"].items():
                scores = bundle[arm]
                if scores.shape != pos.shape or not np.isfinite(scores).all():
                    raise ValueError(f"{bb}/{arm}: invalid clip scores")
                full = metrics(scores, pos, neg, counts)
                np.testing.assert_allclose(full, [record[k] for k in METRICS], rtol=0, atol=1e-9,
                                           err_msg=f"{bb}/{arm} on the original MSAD axis")
                shifts.append(metrics(scores, pos, short_neg, counts) - full)
            subset[bb] = {
                label: float(pooled(bundle[arm][keep], pos[keep], neg[keep])[0])
                for label, arm in CONTROLS.items()
            }
            if bb == "qwen":
                ci = paired_auc(bundle[OFFLINE], bundle[BAG_ONLY], pos, neg, counts,
                                receipt["bootstrap_seed"])
                original = reference["paired_video_cluster"][f"{OFFLINE}_minus_{BAG_ONLY}"]["auc"]
                np.testing.assert_allclose([ci["delta_pp"], *ci["ci95_1000_pp"]],
                                           [original["delta"], *original["ci95"]], rtol=0, atol=1e-9)
    ends = np.cumsum(counts) - 1
    removed = (neg - short_neg)[ends]
    positive_videos = np.add.reduceat(pos, np.r_[0, ends[:-1] + 1]) > 0
    return {
        "iso_bmff_videos": int(iso.sum()),
        "iso_bmff_abnormal_videos": int((iso & positive_videos).sum()),
        "iso_bmff_normal_videos": int((iso & ~positive_videos).sum()),
        "iso_bmff_auc_pct": subset,
        "original_frames": int(frames.sum()),
        "trimmed_frames": int((pos + short_neg).sum()),
        "negative_tail_frames_removed": {ids[i]: int(removed[i]) for i in np.flatnonzero(removed)},
        "backbone_variant_pairs": len(shifts),
        "max_abs_trim_shift_pp": dict(zip(METRICS, np.abs(shifts).max(axis=0).tolist())),
        "qwen_offline_minus_bag_only_auc": {"seed": receipt["bootstrap_seed"], **ci},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", type=Path, help="Also write the results to this file.")
    args = parser.parse_args()
    report = json.dumps(replay(), indent=2, allow_nan=False)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(report + "\n", encoding="utf-8")
    print(report)
