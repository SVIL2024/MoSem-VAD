# MoSem-VAD

MoSem-VAD detects anomalous intervals in video using video-level training labels. It combines semantic features from a frozen multimodal language model with motion features from VideoMAEv2. The repository includes an offline detector (M4), a causal detector (M5), and CPU scripts for checking the results from stored predictions.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Start with the scores

You can check the XD-Violence results without downloading videos, encoder weights or feature caches. From a terminal with Python 3.10 or newer, run

```bash
git clone https://github.com/SVIL2024/MoSem-VAD.git
cd MoSem-VAD
python -m pip install "numpy>=1.24"
python -B reproduction/paired_systems/verify.py
python -B reproduction/p1_controls/verify.py --files-only
python -B reproduction/ranking_scope/replay.py
```

The first two checks validate the bundled files. The third command recomputes frame rankings and the effect of changing the motion reference. It writes to `reproduction/ranking_scope/recomputed/` and compares both CSV files and the formatted values against the reference data. Keep Python assertions enabled.

| To reproduce | Start here | What runs locally |
| --- | --- | --- |
| XD-800 system comparisons | [Paired replay](reproduction/paired_systems/) · [Scores](reproduction/paired_systems/expected/point_scores.csv) · [Intervals](reproduction/paired_systems/expected/contrasts.csv) | 50,000 paired source draws, 54 contrasts, per-video changes and 15 training-threshold evaluations |
| Within-video and cross-video ranking | [Ranking replay](reproduction/ranking_scope/) · [Pair counts](reproduction/ranking_scope/expected/pairs.csv) | Pooled frame AUC decomposition and a fixed-parameter reference swap |
| Attention pooling, score offsets and transfer | [Downstream fits](reproduction/p1_controls/) · [Estimates](reproduction/p1_controls/expected/points.csv) | Nine downstream fits and 5,000 paired draws per resampling family |
| Normal supervision and aggregation | [Weight-matched controls](results/p0_weight_match_20261222/) | Per-fold weight checks and pooled versus equal-video metrics |
| Motion guidance, centering, MSAD and alert timing | [Experiment records](results/revision_20261222/) | Matched score checks, source overlap diagnostics and timing records |

For the full commands, dependencies and scope of each check, see the [reproduction guide](docs/reproduction.md#cpu-replay). For feature extraction, fitting and inference, see [Installation](#installation) and [Usage](#usage).

### Reading the XD-800 results

The same detector can improve pooled average precision (AP) and have a smaller effect on ranking frames within a video. The entries below are **offline Full minus Single-MLLM** in percentage points. Brackets give simultaneous 95% intervals across all 54 paired contrasts.

| Semantic backbone | Pooled AP | Within-video AUC | Recall at 1% frame FPR |
| --- | ---: | ---: | ---: |
| **Qwen2.5-VL-7B** | +9.95 [+5.60, +14.30] | +2.00 [+0.67, +3.33] | +19.87 [+12.42, +27.32] |
| **InternVL3-8B** | +0.24 [-0.99, +1.48] | +0.73 [-0.33, +1.79] | -0.21 [-6.46, +6.04] |
| **InternVL2.5-8B** | +2.05 [+0.59, +3.51] | +0.62 [-0.31, +1.56] | +7.22 [+1.20, +13.24] |

The analysis resamples 447 source groups from 800 videos. Within-video AUC gives equal weight to the 500 videos containing both frame classes. Recall at 1% FPR uses the test ROC. [Training-threshold rates](reproduction/paired_systems/expected/threshold_rates.csv) answer a separate operating-point question. For InternVL3, all three intervals above contain zero. These retrospective intervals condition on the fitted scores and exclude training and model-selection variation.

## Overview

The RGB heads use 4,359–4,871 trainable parameters per mode. They combine a bag loss on every video with an additional clip loss on normal videos, propagate features using temporal affinities and fuse the two streams with out-of-fold calibration. The causal head maintains a rolling state. The optional offline audio variant adds VGGish features.

The repository includes [15 detector checkpoints](checkpoints/), text priors, [split definitions](splits/), [experiment records](results/) and [configuration defaults](configs/default.yaml). Original video datasets, full visual feature caches and pretrained visual encoders must be obtained separately for raw-video workflows.

### Model names in the archives

Use these identifiers to find matching rows in benchmark, ablation and development records. Keys can differ between experiments.

| Model | Archived identifiers and aliases |
| :--- | :--- |
| 4M MLP | `B4_MLP_4M`, `B4 MLP` |
| Logistic probe | `B2_S2` |
| Single-MLLM | `Single_MLLM_AsymLASP`, `S-MLLM`, `B1_MLLM_AsymLASP` |
| Motion-guided MLLM | `M1_MSFTAP_MLLM`, `M1_MSFTAP_MLLM_Only`, `M1` |
| Motion-Only | `Single_Motion_AsymMIL`, `B2_Motion_AsymMIL` |
| Joint concatenation | `M2_Joint_MSFTAP_FP64`, `M2_Joint` |
| Dual-MLP | `Dual_MLP_AsymMIL`, `Dual_MLP_AsymMIL_Ens` |
| Dual-Conv1D | `Dual_Conv1D_AsymMIL`, `Dual_Conv1D_AsymMIL_Ens` |
| Sym-MIL | `Dual_SymMIL`, `Sym` |
| Bag-only MIL | `BagOnly_MIL`, `BagOnly` |
| Equal-weight fusion | `SimpleAvg` |
| Nonnegative fusion | `ConvexOpt` |
| Without relative motion | `CRG_NoRelMot` |
| In-sample fusion | `CRG_InSample` |
| MoSem-VAD (Offline) | `M4_MS_AsymLASP_Full`, `CRG_Full`, `M4_Full_MS_AsymLASP`, `M4` |
| MoSem-VAD (Causal) | `M5_MS_AsymLASP_Causal`, `M5_Full_Causal`, `M5` |

![MoSem-VAD Overview](assets/fig2_ms_arch.png)

## Requirements

- Python >= 3.10 (tested on Python 3.11.11 and 3.13)
- PyTorch >= 2.2.0 (benchmark receipts recorded on PyTorch 2.4.0+cu121, `transformers` 4.57.3, `numpy` 2.0.1, `scipy` 1.15.3, `scikit-learn` 1.6.1)
- CPU suffices for archived verification and replay, feature-level inference, and unit tests. Use CUDA >= 12.1 for the documented frozen feature extraction and raw-video workflows. The SH-238 LOSO MLP and streaming-head profiling scripts also require CUDA.
- `ffmpeg` and `ffprobe` on `PATH` (optional; required only for uniform H.264 ShanghaiTech re-encoding)

## Installation

```bash
git clone https://github.com/SVIL2024/MoSem-VAD.git
cd MoSem-VAD
pip install -r requirements.txt
pip install -e ".[dev]"

# Optional: Stage I frozen MLLM & VideoMAEv2 feature extraction and raw-video inference (CUDA GPU)
pip install -e ".[extraction]"
```

## Data Preparation

For a fresh refit, obtain [UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/) (1,316 train / 290 test), [XD-Violence](https://roc-ng.github.io/XD-Violence/) (3,953 train / 800 test), [ShanghaiTech Campus](https://svip-lab.github.io/dataset/campus_dataset.html) (238 train / 199 test), and external [MSAD](https://huggingface.co/datasets/Liyun1009/MSAD) (480 train / 240 test). See [the reproduction guide](docs/reproduction.md) for manifest fields, cache metadata, layer order, batch sizes and the [split files](splits/). MSAD calibration rebuilds four folds from training `group` values and ignores the legacy five-fold `fold` field.

Extract both streams for all 199 ShanghaiTech test videos in both original and H.264 formats. SH-196 scoring excludes `06_011`, `08_0058` and `08_0158` after extraction. To encode all 437 training and test videos, run

```bash
python scripts/data/reencode_shanghaitech.py \
  --sh-root /path/to/ShanghaiTech \
  --out-dir /path/to/ShanghaiTech_H264 \
  --workers 8
```

Unpack the released benchmark metadata via [`scripts/data/prepare_benchmark_inputs.py`](scripts/data/prepare_benchmark_inputs.py) and organize extracted clip-aligned frozen `.npy` features following `data/mosem_inputs/feature_layout.json`:

```text
data/
├── mosem_inputs/                    # Unpacked via scripts/data/prepare_benchmark_inputs.py
│   ├── feature_layout.json          # Ordered layer IDs and expected video IDs
│   ├── benchmark/
│   │   ├── splits/                  # Training admissions & 5-fold / 13-scene LOSO splits
│   │   └── results/                 # Generic pure-text prior tensors (Bank D & Bank G)
│   └── vggish-features.zip          # Required by --phase all and --phase auxiliary
└── features/frozen/
    ├── qwen/{ucf,xd,sh,sh_reencoded}/{train,test}/<id>.npy
    ├── internvl3/{ucf,xd,sh,sh_reencoded}/{train,test}/<id>.npy
    ├── internvl25/{ucf,xd,sh,sh_reencoded}/{train,test}/<id>.npy
    └── motion/{ucf,xd,sh,sh_reencoded}/{train,test}/<id>.npy
```

## Pre-trained Models

All 15 locked two-mode RGB detector checkpoints — 12 canonical checkpoints in [`checkpoints/ms_asymlasp/`](checkpoints/ms_asymlasp/) plus 3 fixed-hyperparameter external MSAD checkpoints in [`checkpoints/msad/`](checkpoints/msad/) (4,359 trainable RGB parameters for `Qwen2.5-VL-7B` / `InternVL3-8B`; 4,871 for `InternVL2.5-8B`) — and all 3 frozen generic pure-text prior bundles (`Bank D` + `Bank G` in [`checkpoints/priors/`](checkpoints/priors/)) are bundled directly in this repository. Each `.npz` checkpoint contains both offline (`M4`) and causal (`M5`) heads, `Bank G`, and inner-head OOF $\tau_{99}$ thresholds (`M4` primary metrics shown below):

| Model | Dataset | Metric | Checkpoint |
| :--- | :--- | :---: | :--- |
| Qwen2.5-VL-7B + VideoMAEv2 ($L_{24}$) | UCF-Crime (290) | 87.13% AUC | [`qwen__ucf_ms_asymlasp.npz`](checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz) |
| InternVL3-8B + VideoMAEv2 ($L_{24}$) | UCF-Crime (290) | 88.11% AUC | [`internvl3__ucf_ms_asymlasp.npz`](checkpoints/ms_asymlasp/internvl3__ucf_ms_asymlasp.npz) |
| InternVL2.5-8B + VideoMAEv2 ($L_{27}$) | UCF-Crime (290) | 87.47% AUC | [`internvl25__ucf_ms_asymlasp.npz`](checkpoints/ms_asymlasp/internvl25__ucf_ms_asymlasp.npz) |
| Qwen2.5-VL-7B + VideoMAEv2 ($L_{17}$) | XD-Violence (800) | 81.01% AP | [`qwen__xd_ms_asymlasp.npz`](checkpoints/ms_asymlasp/qwen__xd_ms_asymlasp.npz) |
| InternVL3-8B + VideoMAEv2 ($L_{24}$) | XD-Violence (800) | 87.52% AP | [`internvl3__xd_ms_asymlasp.npz`](checkpoints/ms_asymlasp/internvl3__xd_ms_asymlasp.npz) |
| InternVL2.5-8B + VideoMAEv2 ($L_{24}$) | XD-Violence (800) | 85.65% AP | [`internvl25__xd_ms_asymlasp.npz`](checkpoints/ms_asymlasp/internvl25__xd_ms_asymlasp.npz) |
| Qwen2.5-VL-7B + VideoMAEv2 ($L_{24}$) | H.264 SH-196 | 88.80% Within-AUC | [`qwen__sh_reencoded_ms_asymlasp.npz`](checkpoints/ms_asymlasp/qwen__sh_reencoded_ms_asymlasp.npz) |
| InternVL3-8B + VideoMAEv2 ($L_{24}$) | H.264 SH-196 | 90.59% Within-AUC | [`internvl3__sh_reencoded_ms_asymlasp.npz`](checkpoints/ms_asymlasp/internvl3__sh_reencoded_ms_asymlasp.npz) |
| InternVL2.5-8B + VideoMAEv2 ($L_{20}$) | H.264 SH-196 | 88.68% Within-AUC | [`internvl25__sh_reencoded_ms_asymlasp.npz`](checkpoints/ms_asymlasp/internvl25__sh_reencoded_ms_asymlasp.npz) |
| Qwen2.5-VL-7B + VideoMAEv2 ($L_{24}$) | Orig. SH-196 | 87.56% Within-AUC | [`qwen__sh_ms_asymlasp.npz`](checkpoints/ms_asymlasp/qwen__sh_ms_asymlasp.npz) |
| InternVL3-8B + VideoMAEv2 ($L_{24}$) | Orig. SH-196 | 89.81% Within-AUC | [`internvl3__sh_ms_asymlasp.npz`](checkpoints/ms_asymlasp/internvl3__sh_ms_asymlasp.npz) |
| InternVL2.5-8B + VideoMAEv2 ($L_{28}$) | Orig. SH-196 | 86.99% Within-AUC | [`internvl25__sh_ms_asymlasp.npz`](checkpoints/ms_asymlasp/internvl25__sh_ms_asymlasp.npz) |
| Qwen2.5-VL-7B + VideoMAEv2 ($L_{24}$) | External MSAD (240) | 92.85% AUC / 79.92% AP | [`qwen__msad_ms_asymlasp.npz`](checkpoints/msad/qwen__msad_ms_asymlasp.npz) |
| InternVL3-8B + VideoMAEv2 ($L_{24}$) | External MSAD (240) | 95.23% AUC / 84.22% AP | [`internvl3__msad_ms_asymlasp.npz`](checkpoints/msad/internvl3__msad_ms_asymlasp.npz) |
| InternVL2.5-8B + VideoMAEv2 ($L_{28}$) | External MSAD (240) | 94.24% AUC / 82.84% AP | [`internvl25__msad_ms_asymlasp.npz`](checkpoints/msad/internvl25__msad_ms_asymlasp.npz) |

Verify bundled detector and prior checksums via:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS.txt SHA256SUMS.msad.txt SHA256SUMS.priors.txt)
```

For motion feature extraction or end-to-end raw-video inference, download and verify the pinned Kinetics-710 giant-distilled `VideoMAEv2-Base` weight (`vit_b_k710_dl_from_giant.pth`, 165.5 MiB, SHA-256 `8141a6955e0700d11bf15928fe6d61e5cfe482606fed8cfdddb1b922c0fd88ec`) into `checkpoints/backbones/videomaev2/` via:

```bash
python scripts/data/download_videomaev2.py
(cd checkpoints && sha256sum -c SHA256SUMS.backbones.txt)
```

## Usage

### Training

The released priors are ready to use. Bank D is used for train-only layer selection and as a gating control. Bank G supplies the main detector's six-primitive prior. To check a fresh extraction, keep `--output-dir` separate from `checkpoints/priors/` and [compare the layer IDs and tensor hashes](docs/reproduction.md#checking-a-fresh-prior-extraction).

```bash
# 1. Optional independent re-extraction of the text priors
python scripts/extract_generic_priors.py qwen --model-path Qwen/Qwen2.5-VL-7B-Instruct --output-dir outputs/reextracted_priors
python scripts/extract_generic_priors.py internvl3 --model-path OpenGVLab/InternVL3-8B --output-dir outputs/reextracted_priors
python scripts/extract_generic_priors.py internvl25 --model-path OpenGVLab/InternVL2_5-8B --output-dir outputs/reextracted_priors

# 2. Extract frozen MLLM hidden states (Early-Stop) & clip-aligned VideoMAEv2 motion features
python scripts/extract_features.py \
  --backbone qwen2.5-vl-7b \
  --model-path Qwen/Qwen2.5-VL-7B-Instruct \
  --split train \
  --manifest data/ucf_train_manifest.json \
  --out-dir data/features/frozen/qwen/ucf/train \
  --flat-names

python scripts/extract_videomaev2.py \
  --manifest data/ucf_train_manifest.json \
  --model-path checkpoints/backbones/videomaev2/vit_b_k710_dl_from_giant.pth \
  --author-model-py third_party/videomaev2/modeling_finetune.py \
  --split train \
  --out-dir data/features/frozen/motion/ucf/train

# 3. Fit a single two-mode RGB detector checkpoint (M4 offline + M5 causal)
python -c "import numpy as np; a=np.load('checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz'); np.save('bank_g.npy', a['bG'])"
python scripts/run_ms_asymlasp.py train \
  --train-manifest data/ucf_train_manifest.json \
  --mllm-dir data/features/frozen/qwen/ucf/train \
  --motion-dir data/features/frozen/motion/ucf/train \
  --bank-g-npy bank_g.npy --layer-id 24 --layer-index 3 --inner-folds 4 \
  --out-ckpt outputs/qwen__ucf_custom.npz

# 4. After extracting every split and backbone, refit all 12 panels and the XD audio extension.
# The default phase (all) checks for the VGGish archive before fitting any RGB panel.
python scripts/data/prepare_benchmark_inputs.py \
  --workspace data/mosem_inputs \
  --features data/features/frozen
python experiments/benchmark/refit_benchmark.py \
  --route data/mosem_inputs/benchmark \
  --output outputs/refit \
  --audio-zip data/mosem_inputs/vggish-features.zip
```

For an [RGB-only refit without VGGish](docs/reproduction.md#rgb-only-refit), run the individual phases through calibration and omit `auxiliary`. The Qwen/UCF training example uses layer 24 at zero-based index 3 in `[3, 10, 17, 24]`. Keep the semantic `.json` and motion `.meta.json` next to their arrays for [layer and source verification](docs/reproduction.md#single-split-training-and-inference). For older motion caches from JPG directories, see [the CPU receipt upgrade](docs/reproduction.md#frame-directories-and-existing-receipts).

### Evaluation

These checks use the stored predictions and calibration records. `results/benchmark/replay/` contains the corrected benchmark scores. The historical refit archive differs slightly for `Canon4_AllLayers`. Use the corrected archive for score comparisons.

```bash
python -m pytest tests -q
python -B scripts/verify/verify_paper_consistency.py
python -B scripts/verify/verify_revision.py
python -B experiments/benchmark/p0_weight_match/verify_weight_match.py

# Replay benchmark metrics, single-MLLM controls, and component attributions (1,000 cluster-bootstrap draws)
python scripts/verify/replay_benchmark.py --n-boot 1000 --out-json outputs/benchmark_replay.json
python scripts/verify/replay_single_mllm_controls.py
python scripts/verify/replay_attribution.py --bootstrap

# Replay the post hoc MSAD sensitivity analyses
python scripts/verify/replay_msad_sensitivity.py

# Replay normal-video false alarms and paired intervals for mean vFAR differences
python scripts/verify/replay_alert_sensitivity.py

python scripts/run_ms_asymlasp.py replay-sh196 --n-boot 1000
python scripts/run_ms_asymlasp.py replay-sh196 --n-boot 1000 --cluster scene
python scripts/run_ms_asymlasp.py replay-sh199 --n-boot 1000
```

The [Results](#results) table uses the four-fold `inner_head_oof` thresholds for Single-MLLM and MoSem-VAD from [symmetric calibration](results/symmetric_tau99_calibration.json). The default benchmark replay retains historical `in_sample_legacy` values for comparison. With `--fit-dir`, it uses the supplied refit's thresholds. See [reproduction details](docs/reproduction.md) for refitting, leave-one-scene-out controls and profiling.

### Demo

The synthetic semantic input below is a two-dimensional single-layer array. For a multi-layer cache, `infer` uses the checkpoint layer and the semantic JSON layer list. If the list is missing, supply the verified zero-based `--layer-index` explicitly. See [the Qwen/UCF example](docs/reproduction.md#single-split-training-and-inference).

```bash
# Pre-extracted feature inference on CPU: offline (M4) and O(R) stateful causal (M5)
python -c "import numpy as np; r=np.random.default_rng(7); np.save('ex_sem.npy', r.normal(size=(30,3584)).astype(np.float32)); np.save('ex_mot.npy', r.normal(size=(30,768)).astype(np.float32))"
python scripts/run_ms_asymlasp.py infer \
  --ckpt checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz \
  --sem-npy ex_sem.npy --mot-npy ex_mot.npy --device cpu
python scripts/run_ms_asymlasp.py infer \
  --ckpt checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz \
  --sem-npy ex_sem.npy --mot-npy ex_mot.npy --device cpu --causal

# End-to-end raw H.264 video scoring with both frozen backbones (CUDA GPU)
python scripts/run_ms_asymlasp.py infer-video \
  --video /path/to/video.mp4 \
  --backbone internvl3-8b \
  --ckpt checkpoints/ms_asymlasp/internvl3__sh_reencoded_ms_asymlasp.npz \
  --mllm-model-path /path/to/InternVL3-8B \
  --videomae-model-path checkpoints/backbones/videomaev2/vit_b_k710_dl_from_giant.pth \
  --author-model-py third_party/videomaev2/modeling_finetune.py \
  --device cuda \
  --out-json outputs/video_scores.json
```

## Results

Quantitative results on retrospective locked-layer benchmarks (percentages; locked layer order UCF / XD / H.264 SH-196: Qwen `L24/L17/L24`, InternVL3 `L24/L24/L24`, InternVL2.5 `L27/L24/L20`). **Control & threshold provenance:** `B4 MLP` is a single-stream all-clip dense-BCE MLP without MIL pooling, motion features, or text priors (lists single-seed parameters `3.94M/4.18M`; three-seed ensemble = `11.81M/12.54M` total). In the `SH-196 vFAR / fRec at tau99` column, `Single-MLLM`, `M4`, and `M5` use 4-fold inner-head OOF $\tau_{99}$, whereas `B4 MLP` reports its in-sample training $\tau_{99}$ from the benchmark summary and is therefore not directly threshold-comparable to the OOF rows.

| Backbone | Arm | Trainable head | UCF-290 AUC / Within | XD-800 AP / AUC | H.264 SH-196 Within / AP | SH-196 vFAR / fRec at tau99 | Checkpoint |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Qwen2.5-VL-7B | B4 MLP | 3.94M | 85.23 / 68.79 | 70.95 / 93.03 | 79.16 / 72.32 | 36.36 / 99.05 | — |
| Qwen2.5-VL-7B | Single-MLLM | 3,585 | 86.35 / 75.55 | 71.06 / 93.33 | 88.40 / 76.87 | 0.65 / 59.07 | — |
| Qwen2.5-VL-7B | M5 | 4,359 | 87.20 / 71.11 | 78.95 / 94.08 | 83.74 / 69.03 | 1.95 / 60.75 | [UCF](checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz) / [XD](checkpoints/ms_asymlasp/qwen__xd_ms_asymlasp.npz) / [SH](checkpoints/ms_asymlasp/qwen__sh_reencoded_ms_asymlasp.npz) |
| Qwen2.5-VL-7B | M4 | 4,359 | 87.13 / 77.63 | 81.01 / 94.60 | 88.80 / 73.96 | 1.95 / 68.06 | [UCF](checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz) / [XD](checkpoints/ms_asymlasp/qwen__xd_ms_asymlasp.npz) / [SH](checkpoints/ms_asymlasp/qwen__sh_reencoded_ms_asymlasp.npz) |
| Qwen2.5-VL-7B | M4 + Audio | 4,490 | — | 82.11 / 94.92 | — | — | — |
| InternVL3-8B | B4 MLP | 3.94M | 84.77 / 69.07 | 69.23 / 92.75 | 85.34 / 67.47 | 43.51 / 100.00 | — |
| InternVL3-8B | Single-MLLM | 3,585 | 87.98 / 77.34 | 87.28 / 96.08 | 90.89 / 72.86 | 0.65 / 62.96 | — |
| InternVL3-8B | M5 | 4,359 | 88.05 / 72.76 | 85.19 / 95.55 | 85.11 / 63.39 | 4.55 / 65.36 | [UCF](checkpoints/ms_asymlasp/internvl3__ucf_ms_asymlasp.npz) / [XD](checkpoints/ms_asymlasp/internvl3__xd_ms_asymlasp.npz) / [SH](checkpoints/ms_asymlasp/internvl3__sh_reencoded_ms_asymlasp.npz) |
| InternVL3-8B | M4 | 4,359 | 88.11 / 79.16 | 87.52 / 96.09 | 90.59 / 73.84 | 3.25 / 74.27 | [UCF](checkpoints/ms_asymlasp/internvl3__ucf_ms_asymlasp.npz) / [XD](checkpoints/ms_asymlasp/internvl3__xd_ms_asymlasp.npz) / [SH](checkpoints/ms_asymlasp/internvl3__sh_reencoded_ms_asymlasp.npz) |
| InternVL3-8B | M4 + Audio | 4,490 | — | 87.88 / 96.30 | — | — | — |
| InternVL2.5-8B | B4 MLP | 4.18M | 83.84 / 64.63 | 71.39 / 93.07 | 75.10 / 54.21 | 37.66 / 97.52 | — |
| InternVL2.5-8B | Single-MLLM | 4,097 | 87.09 / 74.91 | 83.60 / 95.12 | 84.89 / 62.31 | 0.65 / 51.98 | — |
| InternVL2.5-8B | M5 | 4,871 | 87.32 / 70.91 | 83.32 / 95.01 | 81.88 / 62.42 | 1.95 / 66.50 | [UCF](checkpoints/ms_asymlasp/internvl25__ucf_ms_asymlasp.npz) / [XD](checkpoints/ms_asymlasp/internvl25__xd_ms_asymlasp.npz) / [SH](checkpoints/ms_asymlasp/internvl25__sh_reencoded_ms_asymlasp.npz) |
| InternVL2.5-8B | M4 | 4,871 | 87.47 / 76.75 | 85.65 / 95.56 | 88.68 / 71.58 | 1.95 / 70.01 | [UCF](checkpoints/ms_asymlasp/internvl25__ucf_ms_asymlasp.npz) / [XD](checkpoints/ms_asymlasp/internvl25__xd_ms_asymlasp.npz) / [SH](checkpoints/ms_asymlasp/internvl25__sh_reencoded_ms_asymlasp.npz) |
| InternVL2.5-8B | M4 + Audio | 5,002 | — | 86.30 / 95.81 | — | — | — |

Key verified bounds and nuances:
- **Fixed-hyperparameter external multi-scenario MSAD (`480` train / `240` test, 12 physical test scenarios in mixed videos, 97 mixed, 146,015 container-indexed frames)**: Refitting all heads on MSAD train with hyperparameters locked verbatim from UCF/XD/SH and train-only $S_{\mathrm{simple}}$ locked layers (`L24/L24/L28`), `M4` attains the **highest ROC-AUC (`92.85% / 95.23% / 94.24%`**, vs. NeurIPS 2024 I3D/VideoSwin context `84.96–86.82% / 72.36–85.67%`) and **AP (`79.92% / 84.22% / 82.84%`) point estimates among all 14 arms** across all three backbones (`vFAR@tau99 = 5.00% / 2.50% / 4.17%`; `BagOnly` trails M4 AP by `0.08–0.19` pp and `Dual_SymMIL` by `0.05–0.29` pp, all six AP CIs spanning zero), beating `Single-MLLM` with wholly positive 240-video 95% CIs on 3/3 backbones for AUC and 2/3 for AP, beating `NoRel` on 3/3 backbones (240-video AUC `+0.45` to `+0.94` pp), and reducing vFAR by a factor of `2.8–7.0` relative to `CRG_InSample` when both fusion fitting and threshold calibration switch to OOF predictions, with lower frame recall (`90.84–96.32% -> 70.17–86.36%`, missing `22/5/8` vs. `3/0/1` of 120 events; at post hoc thresholds targeting 80% frame recall, `M4` avoids `0/1/0` additional false-positive videos out of 120). Stage A locked hyperparameters, layer choices and SHA-256 hashes of continuous test predictions before the recorded scoring pass against the pre-existing `anomaly_annotation.csv`. The detector did not use test filenames or group identifiers as inputs. Training group identifiers determined the four inner folds. After initial scoring revealed single-seed inner-OOF thresholds on `Dual-MLP`/`Dual-Conv1D`, only those two neural thresholds were recalibrated strictly from MSAD training-fold 3-seed OOF predictions while keeping all continuous test predictions unchanged. Because official `MSAD_normal_testing_videos` omits physical-scenario labels, full-test CIs use 240-video clusters while clustering the 97 mixed-label videos by the 12 physical scenarios in `anomaly_annotation.csv` yields positive `M4 - S-MLLM` Within-AUC point estimates (`+2.56 / +1.27 / +0.72` pp) with intervals spanning zero (`M4` beats `Motion Only` and `Dual-MLP` with 3/3 wholly positive physical-scenario CIs; `SimpleAvg` slightly edges `M4` on MSAD Within-AUC by `+0.28` to `+1.31` pp).
- **Matched dual-stream high-capacity `Asym-MIL` neural controls (`12` cells)**: On identical frozen dual-backbone visual features, clipped per-coordinate standardization, `Asym-MIL` data-term form ($\tau=2.0, \eta=0.25$), and $k_9$ smoothing across 3 mini-batch FP32 AdamW seeds (`42, 234, 2026`, without explicit `Bank G` text gating) with matched 3-seed 4-fold inner-OOF $\tau_{99}$, compact full-batch FP64 `M4` (`4.4K–4.9K` params/mode) outperforms `Dual-MLP` (`2.30M–2.57M`/seed) in `11/12` primary metrics (`UCF/MSAD AUC`, `XD/SH-196 AP`; `8/12` wholly positive nominal CIs; `3/3` wholly positive on XD-267) and `12/12` Within-AUC cells, and outperforms residual dilated `Dual-Conv1D` (`0.71M–0.78M`/seed) in `11/12` primary metrics (`7/12` wholly positive; sole reversal on static-camera `Qwen/SH-196`: `78.90%` `Dual-Conv1D` and `74.16%` `Dual-MLP` vs. `73.96%` AP), while roughly halving UCF/XD vFAR@$\tau_{99}$ (with `0.45–3.90` pp lower frame recall vs. `Dual-Conv1D`) and achieving lower post hoc vFAR at a target of 80% frame recall in `12/12` cells vs. `Dual-MLP` (`1.33–8.67%` vs. `5.33–31.17%`) and `8/12` wins/ties (`7` wins, `1` tie) vs. `Dual-Conv1D` (`3/3` on UCF and `3/3` on MSAD).
- **XD-Violence fixed-feature attribution**: `Asym-MIL` raises AP by `+0.70` to `+3.36` pp and `OOF-CRG` beats `SimpleAvg` by `+0.44` to `+1.47` pp (all 3 nominal 95% cluster-bootstrap CIs > 0 on retrospective full XD-800; omitting two official shared-source test videos with 17 s and 11 s direct training overlap shifts M4 XD AP by `+0.016` to `+0.031` pp without retraining; on the 267 source-disjoint subset, 1/3 and 2/3 backbones remain wholly positive, M4 vFAR rises to `15.22–18.48%` vs. `8.67–11.00%`, and `Qwen/XD` pure `Motion Only` reaches `81.21%` vs. `M4` `81.01%`).
- **ShanghaiTech H.264 SH-196, bootstrap sensitivity & component reversals**: Excludes exact duplicate `06_011` and label-conflicting pair `08_0058`/`08_0158`. `SimpleAvg`, `NoRel`, `CRG_InSample` (`+1.23` to `+3.78` pp), and `Bag-Only MIL` ($\eta=0$, `+0.27` to `+0.81` pp) yield higher AP point estimates than full `OOF-CRG`/`Asym-MIL` across all three backbones. On the gate factorial, `Bank D` (1+1) outperforms 24-pair `Bank G` on 6/9 Within-AUC cells overall (`3/3` UCF, `2/3` XD, `1/3` SH-196, whereas `Bank G` leads on `2/3` SH-196 backbones), and under `Bank G`, `AsymGate` raises vFAR over `OldGate` in 6/9 cells and ties in 3/9 (under `Bank D`, it lowers vFAR on Qwen/UCF and Qwen/XD; gate-factorial thresholds use in-sample normal training scores). Under a 100,000-draw Monte Carlo sensitivity audit of borderline 1,000-draw Within-AUC intervals, `Sym->Asym` `UCF/IVL3` shifts from `[+0.001, +1.24]` to `[-0.06, +1.23]` pp (leaving 2/9 wholly positive), `M4 - S-MLLM` `UCF/IVL2.5` shifts from `[+0.01, +3.76]` to `[-0.02, +3.75]` pp, and `XD/IVL2.5` shifts from `[-0.02, +1.19]` to `[+0.02, +1.20]` pp.
- **Stateful streaming head, clip-end availability delays, controlled 8-video replay, and replicate padding**: On InternVL3/UCF, the maximum absolute probability difference between the $O(R)$ stateful head and causal batch scoring in FP64 was approximately `1.6653e-15` across all 290 test videos (`46,460` clips). The first five MSAD test videos per backbone yielded differences of at most `7.78e-16`. At `T=2,000` the stateful head used `1.69 MiB` of incremental peak GPU memory (`1/209` of banded batch and `1/273` of dense batch). The cloud device identified itself as an `RTX 4080 SUPER`. The archived inventory reported `32,760 MiB`, and PyTorch reported approximately `32,231 MiB` in the head benchmark. The separate raw-video benchmark recorded peak allocations, with Qwen reaching `16,416.4 MiB`. Compatibility with a retail 16-GB card remains unverified. Evaluating frame-level contiguous ground-truth events at **clip-end online availability** (firing only after observing the final frame of the first overlapping alerted clip, before compute latency) gives mean (median) pre-compute clip-end detection delays over detected events of `36.9–51.7 (15.5–16.0)` frames on UCF, `19.2–25.9 (16.0–17.5)` on XD, and `35.0–45.7 (19.0–32.0)` on SH-196 (adding `13.9–18.8` frames on average for clip completion atop backfilled clip-start offsets of `23.0–37.5`, `4.7–10.3`, and `19.3–26.9` frames; over SH-196's 74 frame-level events, recall is `79.73–85.14%` under clip overlap and `66.22–71.62%` requiring the alerted clip to finish during the event). Merging consecutive clips with anomalous frames yields 46 runs on SH-196. Of the 74 frame-level events, 14 contain no clip end under the non-overlapping 24-frame partition, even when the last valid frame of a partial clip counts as its end. Requiring completion during the event therefore caps recall at `60/74 ≈ 81.08%` before processing time. Across 8 deterministically selected H.264 SH-196 recordings spanning 8 cameras (`140` warm clips/config, stored-file processing without live queuing; continuity anchor `01_0015`, 5 abnormal videos triggering across all 3 backbones on cached features, and 2 normal videos with zero cached alerts across all 3 backbones; min threshold margin `0.091–0.251` vs. `0.004–0.030` across full SH-196), native `b=1` warm medians are `378.7 / 422.3 / 376.3 ms/clip` (Qwen / InternVL3 / InternVL2.5; `16.03 / 14.24 / 11.57 GiB` VRAM) with `24/24 (100%)` video-level binary cache alert agreement, and shape-matched `InternVL3 b=2` runs at `803.5 ms/clip` (all below the `960 ms` 25 fps clip duration), while shape-matched `InternVL2.5 b=4` runs at `1,324.8 ms/clip` (`<= 3.89e-16` parity across 8/8 videos; `b=2/4` replicates the current clip along the batch axis to match offline BF16 semantic kernel shapes rather than batching distinct future clips), with `40/40 (100%)` video-level binary cache alert agreement across all five tested configurations (including the Cam 01 IVL3 joint miss; `25/28` exact first-alert clip matches among jointly alerted pairs). Zero padding caps the first smoothed score at about `0.57035`. The three UCF thresholds and the Qwen threshold on SH-196 exceed this cap. Replacing zero-padded $k_5^{\mathrm{cau}}$ with left-replicate padding lifts clip-$t=0$ abnormal recall from `0.0% -> 100.0%` on UCF (`1/1` qualifying clip/backbone) and `64.9–83.8% -> 79.3–92.8%` on XD (`n=111`) without increasing overall vFAR across 9/9 cells (`1–3/150` UCF normal videos trigger on clip 0; `-0.01` to `-0.80` pp Within-AUC trade-off).
- **Extended P1 verification scripts**: Portable standalone P1 scripts (`scripts/p1/`, configured via `scripts/p1/_paths.py` and environment variables documented in [`docs/reproduction.md`](docs/reproduction.md)) reproduce MSAD VideoMAEv2 extraction, Stage A/B MSAD evaluation, matched `Dual-MLP`/`Dual-Conv1D` training, causal replicate-padding ablation, and 8-video raw H.264 streaming benchmarks (archived receipts, MSAD checkpoints, and `.npz` predictions bundled directly under `results/p1_experiments_20261207/`).

## Citing the software

For reproducible comparisons, record the Git commit returned by `git rev-parse HEAD` and the result file used.

```bibtex
@misc{yan2026mosemvad,
  title  = {{MoSem-VAD} Code and Experiment Data},
  author = {Yan, Lixian and Li, Shifeng and Wang, Hejin and Wang, Jiaxin},
  year   = {2026},
  url    = {https://github.com/SVIL2024/MoSem-VAD}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details. The vendored `VideoMAEv2` model definition in [`third_party/videomaev2/`](third_party/videomaev2/) retains its original MIT license.

## Acknowledgements

This code is built upon and inspired by [HiProbe-VAD](https://github.com/CebCai/HiProbeVAD), [VideoMAEv2](https://github.com/OpenGVLab/VideoMAEv2), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [InternVL](https://github.com/OpenGVLab/InternVL), [UR-DMU](https://github.com/henrryzh1/UR-DMU), [PEL4VAD](https://github.com/yujiangpu20/PEL4VAD), and [VadCLIP](https://github.com/nwpu-zxr/VadCLIP).

## Contact

For questions or issues, please open a GitHub issue or contact limax_2008@outlook.com.
