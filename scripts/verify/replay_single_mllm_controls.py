"""Recompute Single_MLLM vs M4 paired controls from released FP64 benchmark replay arrays."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "experiments" / "benchmark"))

from replay_benchmark import CALIBRATION, CURRENT, order_and_ties, rank_counts, read_axis, verify_files
from control_metrics import (
    compute_equal_operating_points,
    decompose_pooled_auc_pairs,
    paired_within_bootstrap,
)

SINGLE = "Single_MLLM_AsymLASP"
FULL = "M4_MS_AsymLASP_Full"
BACKBONES = ("qwen", "internvl3", "internvl25")
DATASETS = ("ucf", "xd", "sh_reencoded")


def _paired_pooled_bootstrap(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    pos: np.ndarray,
    neg: np.ndarray,
    clip_group: np.ndarray,
    n_groups: int,
    n_boot: int = 1000,
    seed: int = 20261201,
) -> dict:
    rng = np.random.default_rng(seed)
    mults = [
        np.bincount(draw, minlength=n_groups)
        for draw in rng.integers(n_groups, size=(n_boot, n_groups))
    ]
    runs = {}
    point = {}
    for name, pred in (("a", pred_a), ("b", pred_b)):
        order, ends = order_and_ties(pred)
        p, n, g = pos[order], neg[order], clip_group[order]
        point[name] = rank_counts(p, n, ends)
        runs[name] = np.array([rank_counts(p * w[g], n * w[g], ends) for w in mults])
    out = {}
    for idx, key in ((0, "auc"), (1, "ap")):
        diff = runs["a"][:, idx] - runs["b"][:, idx]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        out[key] = {
            "a": float(point["a"][idx]),
            "b": float(point["b"][idx]),
            "delta": float(point["a"][idx] - point["b"][idx]),
            "ci95": [float(lo), float(hi)],
            "valid_draws": int(np.isfinite(diff).sum()),
        }
    return out


def compute_all(n_boot: int = 1000) -> dict:
    verify_files(CURRENT / "replay")
    data = json.loads((CURRENT / "benchmark_results.json").read_bytes())
    cal_cells = json.loads(CALIBRATION.read_bytes())["cells"]
    panels = {}
    for ds in DATASETS:
        axis = read_axis(ds)
        sec = "part1_content_disjoint" if ds.startswith("sh") else "part1_official"
        for bb in BACKBONES:
            panel = f"{bb}__{ds}"
            ref = data[sec][panel]
            ref_pc = data["paired_controls"][panel]
            with np.load(CURRENT / "replay" / f"{panel}_preds.npz", allow_pickle=False) as sc:
                ids, counts = sc["ids"].tolist(), sc["clip_counts"]
                keep = np.array([vid in axis for vid in ids])
                selected = [vid for vid in ids if vid in axis]
                masks = [axis[vid][0] for vid in selected]
                groups = [axis[vid][1] for vid in selected]
                spans_list = [np.minimum(24, len(y) - np.arange(0, len(y), 24)) for y in masks]
                offsets = np.r_[0, np.cumsum(counts[keep])]
                spans = np.concatenate(spans_list)
                pos = np.concatenate(
                    [np.add.reduceat(y.astype(np.int64), np.arange(0, len(y), 24)) for y in masks]
                )
                neg = spans - pos
                take = np.repeat(keep, counts)
                ugroups, vid_group = np.unique(groups, return_inverse=True)
                clip_group = np.repeat(vid_group, counts[keep])

                pred_s = sc[SINGLE][take]
                pred_m = sc[FULL][take]
                pooled_boot = _paired_pooled_bootstrap(
                    pred_m, pred_s, pos, neg, clip_group, len(ugroups), n_boot=n_boot
                )
                if not ds.startswith("sh"):
                    for k in ("auc", "ap"):
                        np.testing.assert_allclose(
                            pooled_boot[k]["ci95"],
                            ref["bootstrap"]["M4_vs_Single_MLLM"][k]["ci95"],
                            rtol=0,
                            atol=1e-9,
                        )
                        np.testing.assert_allclose(
                            pooled_boot[k]["delta"],
                            ref["bootstrap"]["M4_vs_Single_MLLM"][k]["delta"],
                            rtol=0,
                            atol=1e-9,
                        )

                s_list = np.split(pred_s, offsets[1:-1])
                m_list = np.split(pred_m, offsets[1:-1])
                within_boot = paired_within_bootstrap(
                    m_list, s_list, masks, spans_list, groups, n_boot=n_boot
                )
                ref_wb = ref_pc["paired_within_bootstrap"][f"{FULL}_vs_{SINGLE}"]
                np.testing.assert_allclose(within_boot["ci95"], ref_wb["ci95"], rtol=0, atol=1e-9)
                np.testing.assert_allclose(within_boot["delta"], ref_wb["delta"], rtol=0, atol=1e-9)

                cal_pts = cal_cells[panel]["points"]
                oof_s = cal_pts["inner_head_oof"]["S-MLLM"]
                leg_s = cal_pts["in_sample_legacy"]["S-MLLM"]
                oof_m = cal_pts["inner_head_oof"]["M4"]

                op_s = compute_equal_operating_points(
                    s_list, masks, spans_list, tau99=oof_s["tau99"]
                )
                op_s_legacy = compute_equal_operating_points(
                    s_list, masks, spans_list, tau99=ref["metrics"][SINGLE]["tau99"]
                )["at_tau99"]
                for k_out, k_ref in (("vFAR", "vFAR_99"), ("fRec", "fRec_99"), ("event_recall", "event_recall")):
                    np.testing.assert_allclose(op_s["at_tau99"][k_out], oof_s[k_ref], rtol=0, atol=1e-9)
                    np.testing.assert_allclose(op_s_legacy[k_out], leg_s[k_ref], rtol=0, atol=1e-9)
                op_s["tau99_source"] = "inner_head_oof"
                op_s["at_tau99_inner_head_oof"] = op_s["at_tau99"]
                op_s["at_tau99_in_sample_legacy"] = op_s_legacy

                op_m = compute_equal_operating_points(
                    m_list, masks, spans_list, tau99=oof_m["tau99"]
                )
                for k_out, k_ref in (("vFAR", "vFAR_99"), ("fRec", "fRec_99"), ("event_recall", "event_recall")):
                    np.testing.assert_allclose(op_m["at_tau99"][k_out], oof_m[k_ref], rtol=0, atol=1e-9)
                op_m["tau99_source"] = "inner_head_oof"
                op_m["at_tau99_inner_head_oof"] = op_m["at_tau99"]
                np.testing.assert_allclose(
                    op_m["at_equal_fRec"]["fRec_80"]["vFAR"],
                    ref_pc["equal_operating_points"][FULL]["at_equal_fRec"]["fRec_80"]["vFAR"],
                    rtol=0,
                    atol=1e-9,
                )

                pd_s = decompose_pooled_auc_pairs(s_list, masks, spans_list)
                pd_m = decompose_pooled_auc_pairs(m_list, masks, spans_list)
                for k in ("within_pair_auc", "cross_norm_pair_auc", "cross_abnbg_pair_auc"):
                    np.testing.assert_allclose(
                        pd_m[k], ref_pc["pooled_auc_pair_decomposition"][FULL][k], rtol=0, atol=1e-9
                    )

                entry = {
                    "pooled_bootstrap_M4_vs_Single_MLLM": pooled_boot,
                    "paired_within_bootstrap_M4_vs_Single_MLLM": within_boot,
                    "equal_operating_points": {SINGLE: op_s, FULL: op_m},
                    "pooled_auc_pair_decomposition": {SINGLE: pd_s, FULL: pd_m},
                }

                if ds == "sh_reencoded":
                    scenes = [vid.split("_", 1)[0] for vid in selected]
                    uscenes, vid_sc = np.unique(scenes, return_inverse=True)
                    clip_sc = np.repeat(vid_sc, counts[keep])
                    sc_pool = _paired_pooled_bootstrap(
                        pred_m, pred_s, pos, neg, clip_sc, len(uscenes), n_boot=n_boot
                    )
                    sc_within = paired_within_bootstrap(
                        m_list, s_list, masks, spans_list, scenes, n_boot=n_boot
                    )
                    entry["scene_cluster_sensitivity_M4_vs_Single_MLLM"] = {
                        "ap": sc_pool["ap"],
                        "within": sc_within,
                    }
                panels[panel] = entry
                print(f"{panel}: verified parity and computed decoupled controls", flush=True)
    return {
        "source": "results/benchmark/replay/*_preds.npz",
        "seed": 20261201,
        "n_boot": n_boot,
        "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-json",
        type=Path,
        help="Optional output path for the recomputed controls.",
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    result = compute_all(n_boot=args.n_boot)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
