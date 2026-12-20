"""Recompute the nine same-feature attribution panels from the refit's FP64 clip scores."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "experiments" / "benchmark"))

from replay_benchmark import CURRENT, order_and_ties, rank_counts, read_axis, verify_files
from control_metrics import compute_boundary_zone_auc, paired_within_bootstrap


def replay(panel, folder, bootstrap):
    receipt = json.loads((folder / (panel + ".json")).read_bytes())
    axis = read_axis(panel.split("__")[1])
    with np.load(folder / (panel + "_scores.npz"), allow_pickle=False) as bundle:
        ids = bundle["ids"].tolist()
        if len(ids) != len(set(ids)) or set(ids) != set(axis):
            raise ValueError(f"{panel}: prediction and label IDs disagree")
        masks = [axis[vid][0] for vid in ids]
        groups = [axis[vid][1] for vid in ids]
        spans = [np.minimum(24, len(y) - np.arange(0, len(y), 24)) for y in masks]
        counts = np.array([len(s) for s in spans])
        np.testing.assert_array_equal(bundle["clip_counts"], counts)
        cuts = np.cumsum(counts)[:-1]
        pos = np.concatenate([np.add.reduceat(y.astype(np.int64), np.arange(0, len(y), 24)) for y in masks])
        neg = np.concatenate(spans) - pos
        _, group_ids = np.unique(groups, return_inverse=True)
        clip_group = np.repeat(group_ids, counts)
        group_count = int(group_ids.max()) + 1
        rng = np.random.default_rng(20261201)
        draws = [np.bincount(row, minlength=group_count)
                 for row in rng.integers(group_count, size=(1000, group_count))] if bootstrap else []
        curves, run_scores = {}, {}
        checks = 0
        for arm, recorded in receipt["metrics"].items():
            scores = bundle[arm]
            if scores.dtype != np.float64 or not np.isfinite(scores).all() or len(scores) != len(pos):
                raise ValueError(f"{panel}/{arm}: invalid clip array")
            runs = np.split(scores, cuts)
            curves[arm] = runs
            order, ends = order_and_ties(scores)
            p, n, g = pos[order], neg[order], clip_group[order]
            auc, ap = rank_counts(p, n, ends)
            within = []
            for s, py, ny in zip(runs, np.split(pos, cuts), np.split(neg, cuts)):
                if py.sum() and ny.sum():
                    ix, ties = order_and_ties(s)
                    within.append(rank_counts(py[ix], ny[ix], ties)[0])
            metrics = {"pooled_auc": auc, "pooled_ap": ap, "video_within": np.mean(within)}
            if "boundary_auc_r3" in recorded:
                metrics["boundary_auc_r3"] = compute_boundary_zone_auc(runs, masks, spans, radius_clips=3)
            if "tau99" in recorded:
                normal = np.array([not y.any() for y in masks])
                metrics["vFAR_99"] = np.mean([x.max() >= recorded["tau99"] for x, keep in zip(runs, normal) if keep]) * 100.
                metrics["fRec_99"] = 100. * pos[scores >= recorded["tau99"]].sum() / pos.sum()
            for key, value in metrics.items():
                np.testing.assert_allclose(value, recorded[key], rtol=0, atol=1e-9, err_msg=f"{panel}/{arm}/{key}")
            checks += len(metrics)
            if draws and arm in ("CRG_Full", "SimpleAvg", "ConvexOpt", "Dual_SymMIL"):
                run_scores[arm] = np.array([rank_counts(p * w[g], n * w[g], ends) for w in draws])
    intervals = 0
    if bootstrap:
        for comparison, result in receipt["paired_bootstrap"].items():
            a, b_metric = comparison.split("_vs_")
            b, metric = b_metric.rsplit("_", 1)
            if b == "DualSymMIL":
                b = "Dual_SymMIL"
            if b == "SemOnly":
                b = "K_SemOnly"
            if metric == "within":
                ci = paired_within_bootstrap(curves[a], curves[b], masks, spans, groups)["ci95"]
            else:
                ap = metric == "ap" or (metric == "primary" and not panel.endswith("__ucf"))
                delta = run_scores[a][:, int(ap)] - run_scores[b][:, int(ap)]
                ci = np.nanpercentile(delta, [2.5, 97.5])
            np.testing.assert_allclose(ci, result["ci95"], rtol=0, atol=1e-9, err_msg=f"{panel}/{comparison}")
            intervals += 1
    return checks, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CURRENT.parent / "refit/attribution")
    parser.add_argument("--bootstrap", action="store_true", help="Also replay the 1,000-draw paired intervals")
    args = parser.parse_args()
    if args.directory == CURRENT.parent / "refit/attribution" or (args.directory / "SHA256SUMS.txt").is_file():
        verify_files(args.directory)
    totals = np.zeros(2, dtype=int)
    panels = [bb + "__" + ds for bb in ("qwen", "internvl3", "internvl25") for ds in ("ucf", "xd", "sh_reencoded")]
    for panel in panels:
        counts = replay(panel, args.directory, args.bootstrap)
        totals += counts
        print(f"{panel}: {counts[0]} metrics and {counts[1]} intervals matched", flush=True)
    print(f"Total: {totals[0]} metrics and {totals[1]} intervals matched.")


if __name__ == "__main__":
    main()
