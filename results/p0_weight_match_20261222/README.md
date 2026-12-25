# Weight-matched normal supervision

This retrospective analysis compares three ways of using normal training videos. D adds a normal-clip loss to the bag loss. M omits that extra loss. R assigns the extra nominal weight to normal bags. The total weight is checked separately in each training fold. See the [protocol](protocol.json), [per-fold weights](P0_1_training_weights.csv) and [fit records and scores](scores/).

## Reproduce on CPU

Run from the repository root with NumPy and scikit-learn installed. The first command reads the released data. The second writes regenerated statistics to a new directory.

```sh
python -B experiments/benchmark/p0_weight_match/verify_weight_match.py
python -B experiments/benchmark/p0_weight_match/analyze_weight_match.py --out outputs/p0_recomputed
```

The verifier checks 99 weight records across nine panels, compares D and M scores with the original controls and recomputes per-video metrics. The [experiment scripts](../../experiments/benchmark/p0_weight_match/) also include training and clip-count utilities for users with the upstream feature caches.

## Read the outputs

| Comparison | Data |
| --- | --- |
| Pooled AUC on UCF and AP on XD and SH | [Scores](P0_1_pooled.csv) · [Intervals](P0_1_ci.csv) |
| Equal-video alternatives for D, M and R | [Aggregation](P0_1_secondary_aggregation.csv) · [Intervals](P0_1_secondary_within_ci.csv) · [Videos](P0_1_secondary_per_video.csv) |
| Effect of the normal-clip loss within videos | [Within-video AUC](P0_2_within_auc.csv) |
| Alternative readouts, before and after aggregation | [Scores](P0_3_scores.csv) · [Deltas](P0_3_aggregation.csv) · [Intervals](P0_3_within_ci.csv) · [Videos](P0_3_per_video.csv) |

Differences are in percentage points, left arm minus right arm. D minus R has a positive simultaneous interval for pooled AP on two XD-800 backbones. All three XD-267 intervals include zero. The equal-video comparisons provide no consistent gain from adding normal-clip supervision. This archive preserves the original sampling settings. The [paired system replay](../../reproduction/paired_systems/) uses a separate contrast family.
