# MoSem-VAD — XD-800 pair counts and fixed-reference replay

This script separates frame pairs from the same video and from different videos. It reuses the archived XD-Violence predictions and frame counts from the companion controls. It performs no training, model selection, or tuning.

## Run

Keep the adjacent directories `ranking_scope` and `p1_controls` together in `reproduction/`. From the repository root, run

```
python -B reproduction/ranking_scope/replay.py
```

Python 3.13.2 and NumPy 2.2.6 were used for verification. The standard library and NumPy suffice. Do not run Python with optimization enabled, as this disables assertions. Results go to `ranking_scope/recomputed`. Compare them with `ranking_scope/expected`. The script checks the two input hashes, both CSV files and the hashes of the formatted rows. To supply separate locations, pass the controls directory followed by an output directory as positional arguments.

## Inputs and checks

- `p1_controls/inputs/xd.npz` holds the aligned clip scores, clip and frame counts, and fitted quantities. Count positive and negative frames separately even in clips that straddle a boundary.
- `p1_controls/expected/points.csv` supplies the previously computed system scores. This archive contains just the two controls files required for the replay.
- `SHA256SUMS` lists the hash of each included file except the manifest itself.

## Reading the outputs

- `pairs.csv` compares Single-MLLM and Full after smoothing. Within gives each mixed video equal weight. Same weights each within-video AUC by the product of its positive and negative frame counts. Cross covers pairs from different videos. AUC is a weighted average of Same and Cross. Ties count as half correct. A second calculation uses binary searches to verify the pooled pair total.
- `reference.csv` compares Full with uniform weights in the shared motion reference, before and after smoothing. All fitted coefficients and normalization constants stay fixed. The script verifies the constant shift in each video and checks every local ordering and tie before smoothing.
- The script writes formatted rows locally and checks them against `expected/rendered.sha256`. Values are percentages. Differences are Full minus the comparator in percentage points, computed before rounding. AP is grouped step average precision. R1 is recall interpolated on the test ROC at a 1% frame false-positive rate.

Frame pairs reuse observations and may share a source. Their counts describe the weighting of ROC-AUC. The identity does not extend to AP or R1. These are retrospective point estimates on previously inspected predictions. The replay provides neither independent validation nor new uncertainty intervals.
