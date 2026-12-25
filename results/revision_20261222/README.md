# Matched controls and timing records

These retrospective experiments use the original detector checkpoints and benchmark selections. `design.json` specifies the fit protocol, split digests and reference digest. The source-disjoint XD subset and the alternative UCF grouping are sensitivity analyses.

## Check the archived results on CPU

From the repository root, with NumPy and scikit-learn installed, run

```sh
python -B scripts/verify/verify_revision.py
```

This verifies the fit and input digests, aligns the nine prediction archives to their references, recomputes 120 AUC/AP entries, and checks 48 contrasts against the [50,000-draw analysis](../../reproduction/paired_systems/inputs/exp4a_crossed_50k.csv). It also checks the subset diagnostics, MSAD provenance and alert counts. Keep assertions enabled.

To regenerate the original analysis files, run the following in a separate working copy. These scripts write under `results/revision_20261222/`.

```sh
python -B experiments/benchmark/analyze_revision.py
python -B experiments/benchmark/replay_revision_msad.py
python -B experiments/benchmark/replay_revision_alerts.py
```

## What the files contain

- The nine matching JSON and NPZ pairs are server receipts and clip scores. Each panel uses one dataset and one backbone. D repeats the original offline model. M removes the normal-clip term at both fitting stages, preserving 0.75 on bag loss and both penalties. Conventional bag-only training uses a bag weight of 1. A and B omit motion guidance in the semantic kernel. C and D enable it. A and C use a uniform motion center. B and D use semantic weights. A/B and C/D each share the fitted heads and differ in the fusion refit. The extra fixed-center swap keeps D's fitted coefficients. No arm was used for model selection.
- The six `*_analysis.json` files cover UCF by video and by source, XD-800 and XD-267 by source, and H.264 SH-196 by camera and by video. The 3,000 paired draws with seed 20261222 treat the learned scores as fixed. The simultaneous bounds cover the four contrasts across three backbones within each analysis. They do not account for training variation or selection across datasets.
- The MSAD analysis uses 3,000 paired video draws and seed 20261223, with unadjusted percentile intervals. The common-container subset retains 165 videos. The SH-196 simulation uses the recorded warm times and cached probabilities in five fixed-service scenarios. The timing results are conditional on the simulation assumptions.
- The GPU was an NVIDIA GeForce RTX 4080 SUPER with PyTorch 2.4.0+cu121. The inputs recorded in the receipts identify the files used in this rerun. The full model is compared directly to the archived AsymNormal probabilities.

## Optional GPU refit in the full project

The packaged CPU check needs no encoder or video files. A GPU refit additionally requires the full benchmark environment and original feature cache. Set ROUTE to the existing routeA_method_upgrade_20261201 data root containing the original splits, frozen features and stage4_corrected locks. Use a fresh output directory. The fit checks the source, protocol, split and reference digests before reading the training inputs.

```sh
export PYTHONPATH="$PWD/src:$PWD/experiments/benchmark"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u experiments/benchmark/run_revision_controls.py \
  --design results/revision_20261222/design.json \
  --route "$ROUTE" \
  --reference results/asym_normalization_ablation_scores.npz \
  --output outputs/revision_refits
```

To analyze a new fit, place its nine JSON and NPZ pairs in the revision directory of a separate working copy and regenerate the summaries. Keep the original receipts for comparison. Exact file hashes depend on byte-preserving transfers, including the trainer's final line ending.
