"""Recompute released benchmark metrics and paired intervals from FP64 clip probabilities."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mosem_vad.artifacts import results_root

CURRENT = results_root(REPO) / "benchmark"
CALIBRATION = results_root(REPO) / "symmetric_tau99_calibration.json"
REFERENCE = {"B2_S2": "M4_vs_B2_S2", "B4_MLP_4M": "M4_vs_B4_MLP4M"}
FULL = "M4_MS_AsymLASP_Full"
OOF_CALIBRATION_MAP = {
    "Single_MLLM_AsymLASP": ("inner_head_oof", "S-MLLM"),
    "M4_MS_AsymLASP_Full": ("inner_head_oof", "M4"),
    "M5_MS_AsymLASP_Causal": ("causal_inner_head_oof", "M5"),
}


def verify_files(directory):
    for line in (directory / "SHA256SUMS.txt").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {name}")


def read_axis(dataset):
    if dataset.startswith("sh"):
        with np.load(CURRENT / "sh196_h264_replay_bundle.npz", allow_pickle=False) as bundle:
            masks = np.split(bundle["mask_concat"], np.cumsum(bundle["mask_lens"])[:-1])
            return {str(vid): (mask, str(vid)) for vid, mask in zip(bundle["ids"], masks)}
    rows = json.loads((CURRENT / "replay" / f"{dataset}_axis.json").read_bytes())
    axis = {}
    for vid, row in rows.items():
        mask = np.zeros(row["frames"], dtype=np.uint8)
        for start, stop in row["intervals"]:
            if not 0 <= start < stop <= len(mask):
                raise ValueError(f"Invalid interval for {vid}")
            mask[start:stop] = 1
        axis[vid] = mask, row["group"]
    return axis


def rank_counts(positive, negative, ends):
    # Scores are sorted descending. Aggregate each tie before integrating.
    tp = np.cumsum(positive, dtype=np.float64)[ends]
    fp = np.cumsum(negative, dtype=np.float64)[ends]
    if tp[-1] == 0 or fp[-1] == 0:
        return np.array([np.nan, np.nan])
    dp = np.diff(tp, prepend=0)
    dn = np.diff(fp, prepend=0)
    auc = dn @ (tp - .5 * dp) / (tp[-1] * fp[-1])
    ap = dp @ (tp / np.maximum(tp + fp, 1)) / tp[-1]
    return np.array([auc, ap]) * 100.


def order_and_ties(scores):
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    return order, ends


def replay(panel, data, n_boot, predictions=CURRENT / "replay", calibration=None):
    _, dataset = panel.split("__")
    axis = read_axis(dataset)
    sh = dataset.startswith("sh")
    reference = data["part1_content_disjoint" if sh else "part1_official"][panel]
    with np.load(predictions / f"{panel}_preds.npz", allow_pickle=False) as scores:
        ids, counts = scores["ids"].tolist(), scores["clip_counts"]
        if len(ids) != len(set(ids)) or not set(axis).issubset(ids):
            raise ValueError(f"Invalid prediction IDs for {panel}")
        keep = np.array([vid in axis for vid in ids])
        selected = [vid for vid in ids if vid in axis]
        mask_list = [axis[vid][0] for vid in selected]
        if not np.array_equal([(len(y) + 23) // 24 for y in mask_list], counts[keep]):
            raise ValueError(f"Clip/frame count mismatch for {panel}")
        offsets = np.r_[0, np.cumsum(counts[keep])]
        spans = np.concatenate([np.minimum(24, len(y) - np.arange(0, len(y), 24)) for y in mask_list])
        pos = np.concatenate([np.add.reduceat(y.astype(np.int64), np.arange(0, len(y), 24))
                              for y in mask_list])
        neg = spans - pos
        normal = np.array([not np.any(y) for y in mask_list])
        groups, vid_group = np.unique([axis[vid][1] for vid in selected], return_inverse=True)
        group = np.repeat(vid_group, counts[keep])
        take = np.repeat(keep, counts)
        rng = np.random.default_rng(20261201)
        multiplicities = [np.bincount(draw, minlength=len(groups))
                          for draw in rng.integers(len(groups), size=(n_boot, len(groups)))]
        runs, measured = {}, {}
        for arm, receipt in reference["metrics"].items():
            prediction = scores[arm][take]
            if prediction.dtype != np.float64 or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid probabilities in {panel}/{arm}")
            order, ends = order_and_ties(prediction)
            a, b, g = pos[order], neg[order], group[order]
            auc, ap = rank_counts(a, b, ends)
            within = []
            for lo, hi in zip(offsets, offsets[1:]):
                if pos[lo:hi].sum() and neg[lo:hi].sum():
                    ix, ties = order_and_ties(prediction[lo:hi])
                    within.append(rank_counts(pos[lo:hi][ix], neg[lo:hi][ix], ties)[0])
            threshold = receipt["tau99"]
            vfar = np.mean(np.maximum.reduceat(prediction, offsets[:-1])[normal] >= threshold) * 100.
            frec = pos[prediction >= threshold].sum() * 100. / pos.sum()
            fields = ("pooled_auc", "pooled_ap", "video_within", "vFAR_99", "fRec_99")
            measured[arm] = dict(zip(fields, (auc, ap, np.mean(within), vfar, frec)))
            for key, value in measured[arm].items():
                if not np.isclose(value, receipt[key], atol=1e-9, rtol=0):
                    raise ValueError(f"{panel}/{arm}/{key}: {value} vs {receipt[key]}")
            measured[arm]["tau99"] = float(threshold)
            measured[arm]["tau99_source"] = "benchmark_receipt"
            if calibration is not None and panel in calibration and arm in OOF_CALIBRATION_MAP:
                cal_bucket, cal_arm = OOF_CALIBRATION_MAP[arm]
                oof_ref = calibration[panel]["points"][cal_bucket][cal_arm]
                oof_tau = float(oof_ref["tau99"])
                vfar_oof = float(np.mean(np.maximum.reduceat(prediction, offsets[:-1])[normal] >= oof_tau) * 100.)
                frec_oof = float(pos[prediction >= oof_tau].sum() * 100. / pos.sum())
                if not np.isclose(vfar_oof, oof_ref["vFAR_99"], atol=1e-9, rtol=0):
                    raise ValueError(f"{panel}/{arm}/vFAR_99({cal_bucket}): {vfar_oof} vs {oof_ref['vFAR_99']}")
                if not np.isclose(frec_oof, oof_ref["fRec_99"], atol=1e-9, rtol=0):
                    raise ValueError(f"{panel}/{arm}/fRec_99({cal_bucket}): {frec_oof} vs {oof_ref['fRec_99']}")
                if arm == "Single_MLLM_AsymLASP":
                    measured[arm]["tau99_in_sample_legacy"] = float(threshold)
                    measured[arm]["vFAR_99_in_sample_legacy"] = float(vfar)
                    measured[arm]["fRec_99_in_sample_legacy"] = float(frec)
                measured[arm]["tau99"] = oof_tau
                measured[arm]["vFAR_99"] = vfar_oof
                measured[arm]["fRec_99"] = frec_oof
                measured[arm]["tau99_source"] = cal_bucket
            if n_boot and (arm == FULL or arm in REFERENCE):
                runs[arm] = np.array([rank_counts(a * w[g], b * w[g], ends) for w in multiplicities])
    intervals = {}
    if n_boot:
        for arm, legacy_key in REFERENCE.items():
            ci = np.nanpercentile(runs[FULL] - runs[arm], [2.5, 97.5], axis=0).T
            intervals[arm] = dict(zip(("auc", "ap"), ci.tolist()))
            if n_boot == 1000:
                published = reference["bootstrap"][arm if sh else legacy_key]
                for key, pair in intervals[arm].items():
                    np.testing.assert_allclose(pair, published[key]["ci95"], rtol=0, atol=1e-9)
    return {"videos": len(selected), "groups": len(groups), "metrics": measured, "ci95": intervals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", help="e.g. qwen__xd; default: all twelve")
    parser.add_argument("--n-boot", type=int, default=1000, help="0 for point estimates only")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--fit-dir", type=Path, help="Verify a fresh refit's metrics against its clip predictions")
    args = parser.parse_args()
    if args.n_boot < 0:
        parser.error("--n-boot must be nonnegative")
    base = args.fit_dir or CURRENT
    data = json.loads((base / "benchmark_results.json").read_bytes())
    predictions = base / ("predictions" if args.fit_dir else "replay")
    panels = data["selected_layers"]
    if args.panel and args.panel not in panels:
        parser.error(f"Unknown panel: {args.panel}")
    verify_files(CURRENT / "replay")
    if args.fit_dir and (predictions / "SHA256SUMS.txt").is_file():
        verify_files(predictions)
    calibration = None
    if not args.fit_dir and CALIBRATION.is_file():
        calibration = json.loads(CALIBRATION.read_bytes())["cells"]
    results = {}
    for panel in ([args.panel] if args.panel else panels):
        cell = replay(panel, data, args.n_boot, predictions, calibration=calibration)
        results[panel] = cell
        print(f"{panel}: {cell['videos']} videos, {cell['groups']} groups, "
              f"{len(cell['metrics'])} arms, "
              f"{sum(map(len, cell['ci95'].values()))} paired intervals", flush=True)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
