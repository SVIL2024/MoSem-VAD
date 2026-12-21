"""Replay UCF/XD false alarms and paired 95% intervals from frozen predictions.

Use the archived training thresholds and post hoc thresholds targeting 80%
frame recall. Only training-threshold video-level differences are bootstrapped.
All rates are percentages and differences are in percentage points.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# Load only the path helper to keep this replay independent of the model stack.
sys.path.insert(0, str(REPO / "src" / "mosem_vad"))
from artifacts import results_root

BACKBONES = ("qwen", "internvl3", "internvl25")
ARMS = ("MoSem-VAD", "Dual-MLP", "Dual-Conv1D")
METRICS = ("M4_archived", "Dual_MLP_AsymMIL", "Dual_Conv1D_AsymMIL")
SEED = 20261201
DRAWS = 10_000


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")


def alert_frames(bundle, score_key, axis, thresholds):
    """Count flagged frames at both thresholds, returned in sorted video order."""
    ids, counts = bundle["ids"], bundle["clip_counts"]
    if sorted(ids.tolist()) != sorted(axis):
        raise ValueError(f"{score_key}: mismatched or duplicate video IDs")
    frames = np.array([axis[v]["frames"] for v in ids])
    if np.any(frames <= 0) or not np.array_equal(counts, (frames + 23) // 24):
        raise ValueError(f"{score_key}: clip counts disagree with the frame axis")
    scores = bundle[score_key]
    if scores.shape != (counts.sum(),) or not np.isfinite(scores).all():
        raise ValueError(f"{score_key}: invalid clip scores")
    ends = counts.cumsum()
    spans = np.full(len(scores), 24)
    spans[ends - 1] = (frames - 1) % 24 + 1
    starts = np.r_[0, ends[:-1]]
    flagged = [np.add.reduceat(spans * (scores >= tau), starts) for tau in thresholds]
    return np.array(flagged)[:, np.argsort(ids)]


def paired_intervals(alerts, normal, groups):
    """Resample whole source groups, sharing each draw across all arms and backbones."""
    # Average paired indicators by video, then sum within each source group.
    differences = (alerts[:, :1].astype(float) - alerts[:, 1:]).mean(axis=0)
    unique, index = np.unique(groups, return_inverse=True)
    totals = np.zeros((len(unique), 3))
    np.add.at(totals, index[normal], np.column_stack((normal, differences.T))[normal])
    rng = np.random.default_rng(SEED)
    samples = np.empty((DRAWS, 2))
    for start in range(0, DRAWS, 100):
        block = samples[start:start + 100]
        draws = rng.integers(len(unique), size=(len(block), len(unique)))
        sums = totals[draws].sum(axis=1)
        if np.any(sums[:, 0] == 0):
            raise ValueError("A bootstrap sample contains no normal videos")
        block[:] = 100 * sums[:, 1:] / sums[:, :1]
    return np.percentile(samples, [2.5, 97.5], axis=0).T


def replay(dataset, root):
    base = root / "benchmark" / "replay"
    dual = root / "p1_experiments_20261207" / "dual_highcap"
    cells = json.loads((dual / "dual_highcap_results.json").read_bytes())["cells"]
    hashes = {name: digest for digest, name in (
        line.split("  ", 1) for line in (base / "SHA256SUMS.txt").read_text().splitlines()
    )}
    path = base / f"{dataset}_axis.json"
    verify(path, hashes[path.name])
    axis = json.loads(path.read_bytes())
    rows = [axis[v] for v in sorted(axis)]
    normal = np.array([not row["intervals"] for row in rows])
    groups = [row["group"] for row in rows]
    normal_frames = sum(row["frames"] for row in rows if not row["intervals"])
    counts = np.empty((len(BACKBONES), len(ARMS), 2, len(rows)), dtype=np.int64)
    for i, bb in enumerate(BACKBONES):
        key = f"{bb}__{dataset}"
        cell = cells[key]
        ours = base / f"{key}_preds.npz"
        neural = dual / "predictions" / cell["prediction_file"]
        verify(ours, hashes[ours.name])
        verify(neural, cell["prediction_sha256"])
        with np.load(ours, allow_pickle=False) as a, np.load(neural, allow_pickle=False) as b:
            for j, arm in enumerate(METRICS):
                ref = cell["metrics"][arm]
                bundle, name = (a, "M4_MS_AsymLASP_Full") if j == 0 else (b, arm + "_Ens")
                fp = alert_frames(bundle, name, axis, (ref["tau99"], ref["tau80"]))
                counts[i, j] = fp
                vfar = 100 * (fp[:, normal] > 0).mean(axis=1)
                ffar = 100 * fp[0, normal].sum() / normal_frames
                np.testing.assert_allclose(
                    [*vfar, ffar], [ref["vFAR_99"], ref["vFAR_at_fRec80"], ref["fFPR_99"]],
                    rtol=0, atol=1e-9, err_msg=f"{key}/{arm}",
                )

    alerts = counts[:, :, 0] > 0
    ci = paired_intervals(alerts, normal, groups)
    mean_vfar = 100 * alerts[:, :, normal].mean(axis=(0, 2))
    mean_ffar = 100 * counts[..., normal].sum(axis=-1).mean(axis=0) / normal_frames
    return {
        "videos": len(rows), "groups": len(set(groups)), "normal_videos": int(normal.sum()),
        "normal_frames": normal_frames,
        "mean_vFAR_tau99_pct": dict(zip(ARMS, mean_vfar.tolist())),
        "mean_fFAR_tau99_pct": dict(zip(ARMS, mean_ffar[:, 0].tolist())),
        "mean_fFAR_at_fRec80_pct": dict(zip(ARMS, mean_ffar[:, 1].tolist())),
        "MoSem-VAD_minus_baseline_vFAR_tau99_pp": {
            arm: {"difference": float(mean_vfar[0] - mean_vfar[j]), "ci95": ci[j - 1].tolist()}
            for j, arm in enumerate(ARMS[1:], 1)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", type=Path, help="Optional copy of the JSON report")
    args = parser.parse_args()
    root = results_root(REPO)
    report = {"seed": SEED, "draws": DRAWS, "backbones": BACKBONES}
    for dataset in ("ucf", "xd"):
        report[dataset] = replay(dataset, root)
    contents = json.dumps(report, indent=2, allow_nan=False)
    print(contents)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(contents + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
