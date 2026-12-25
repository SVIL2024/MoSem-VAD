# MoSem-VAD | XD-800 system comparisons and error transitions

This directory contains fixed-score replay, follow-up summaries and a separate offline implementation of the three-feature model. The compact data contain counts, group indices, predictions and training scores. Raw footage, frozen visual feature caches and pretrained encoder weights are excluded.

## Recompute from scores

Run from `reproduction/paired_systems`. The statistical analysis uses Python 3.10+ and NumPy. We checked Python 3.13.2 and NumPy 2.2.6. Keep assertions enabled. A C++11 compiler named `g++` speeds up the sorted-score scan. Without a compiler the script uses NumPy. The optional `--numpy-only` mode is much slower. To reduce CPU contention, set OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1.

```sh
python verify.py
python msad_iso.py
python replay.py
python tables.py
python verify.py --recomputed recomputed
```

The replay uses 50,000 draws, writes to `recomputed/` and leaves `expected/` unchanged. The final check compares every CSV cell at an absolute tolerance of 1e-7 and the SHA-256 digests of all three locally generated sets of rounded rows. The input and script hashes are in `SHA256SUMS`. The original source archives are fingerprinted separately in `inputs/sources.json`.

| File in expected/ | Interpretation |
| --- | --- |
| point_scores.csv | AP, video-equal Within-AUC and recall at 1% test FPR for six systems per backbone |
| contrasts.csv | 54 paired differences and simultaneous 95% intervals |
| projection_sensitivity.csv | Alternative split-family analysis with 18 paired and 36 projected intervals |
| video_counts.csv, paired_flips.csv | Integer transitions by video, then equal-video summaries |
| threshold_rates.csv | Training thresholds and frame/video rates |

## Evidence and scope

* The compact input `xd.npz` stores the same 800 videos (97,895 clips) for each backbone. Sources are indexed by sorted, case-insensitive filename prefixes before `__#`. All 447 sources enter the joint resampling. Of these, 303 include at least one of the 500 mixed videos. The input builder compares IDs, clip counts, valid positive and negative frames, and the ordering of Full against Normal clips. Matched bags is R. Column D of the historical readout study is a separate model.
* Bootstrap draws use NumPy PCG64, seed 20261225, with 447 multinomial counts per draw. Frames sharing a clip are one tie block. Interpolation at 1% FPR uses the upper endpoint of vertical segments. Per-video AUC gives half credit for ties. No layer is selected, threshold tuned or head fitted by the statistical replay.
* The paired analysis uses the same source draws for five systems per backbone. Full and both Pruned variants are each compared with Single-MLLM and Joint on three metrics. The 95th percentile of the maximum standardized absolute deviation over all 54 contrasts is 3.11880. This retrospective analysis conditions on the fitted models and excludes training and model-selection variability.
* The sensitivity analysis retains the previous split into four families at 98.75% coverage. The 18 Full contrasts have critical value 3.45872. The three archived families have 30, 60 and 105 contrasts. Subtracting the Full-minus-Pruned bounds from the Full-minus-baseline bounds with endpoints reversed discards covariance. Five additional intervals exclude zero in the paired analysis. Both multiplicity and covariance treatment differ.
* `msad_iso.py` evaluates ordered video-pair counts for 165 MP4 videos using 50,000 draws with PCG64 seed 20261201, after the 240-video draws in the original sequence. It checks the three retrospective arms for each backbone against msad_step10_summary.json. The five locked comparisons use a separate 3,000-draw archive.
* The error transition percentages are first calculated within each video and then averaged. `corrected + introduced` measures movement and `corrected - introduced` recovers the net Within-AUC change. A video with both directions present can have zero net change.
* The operating-point replay applies each stored threshold to its own predictions. All 15 sets of rates are recomputed from fixed scores. Each threshold comes from a training pool, separate from the matched test ROC target.
* `inputs/xd_6class_summary.json` and `msad_step10_summary.json` are summary archives. The checker cross-validates 63 XD-800 aggregate values against the follow-up scores. The other CSVs preserve the original gate, pruning, refit and skewness analyses. A_mot is Motion readout, B is Two scores, G is Full and P is Pruned. A suffix identifies the gate status.

## Offline three-feature implementation

The separate `pruned.py` operates on aligned feature matrices. It removes motion from semantic and prior propagation, keeps the motion branch, and fits the three standardized features with motion-based reference weights. It retains the fixed MLLM task prompt. Inference uses a separate nine-tap zero-padded probability filter per video. Training labels enter only as binary video labels.

```sh
python test_pruned.py
python test_pruned.py --synthetic
python pruned.py selected_cache.npz prediction_export.npz --device cpu
```

The first command checks the three-feature readout on archived **motion-guided** Qwen XD-800 inputs and requires SciPy. The second adds a small synthetic feature test for the unguided semantic and gate paths and verifies that changing only test motion does not change semantic logits. It requires the accompanying base modules in `../../src`, PyTorch and scikit-learn. The checked versions were SciPy 1.18.1, PyTorch 2.7.1 and scikit-learn 1.7.2. `guided_checks.txt` records nine real control-D comparisons and the synthetic checks. The other eight source archives are not bundled.

The third command is for users with the original selected-layer feature caches. It writes both model variants and refuses to overwrite an existing file. The output includes smoothed probabilities P_g and P_u, separate training thresholds and parameters, head logits, fold indices and test clip counts. Exact recovery of the archived Pruned fits still requires the original upstream features, prompt directions, ordered training data and folds. This reference implementation has not been validated end to end on those missing inputs.

| Array in selected_cache.npz | Contract |
| --- | --- |
| train_sem, train_mot | Raw aligned selected-layer semantic and motion features in the same sampled training clip order, each shaped [sum(lengths), dimension] |
| test_sem, test_mot | Aligned dense test matrices, each with sum(clip_counts) rows |
| lengths, clip_counts | Positive integer clip counts for training and test videos, respectively |
| labels, groups | Training binary weak labels and source identifiers, one per video, stored without Python objects |
| folds | Original integer inner fold assignment 0 to 3 per training video. If omitted, the base deterministic grouping is used |
| bank | Six prompt directions with the same width as train_sem |

## Rebuilding the compact inputs in the project workspace

The archive is ready for replay. These optional commands require the larger source archives and should be run in a separate working copy. The first takes the base results directory and the Step 10 directory containing analysis_50k, ucf_xd_sh, inputs/p10_preds and msad. The second uses the original guided-head archives under a separate directory with alignment/ and branches/ (NPZ scores and matching JSON records) to check all nine cells and export the compact example. Neither performs encoder extraction.

```sh
python prepare.py ../../results PATH_TO_STEP10
python test_pruned.py --archives PATH_TO_ARCHIVES --save-example --synthetic
```

The base modules use the [repository license](../../LICENSE). Dataset and model terms continue to apply to the corresponding inputs.
