# Reproducing MoSem-VAD

Run commands from the repository root after installing the package in editable mode (`pip install -e ".[dev]"` — required so SHA-256-pinned provenance scripts resolve `mosem_vad` directly from `src/`). All 15 locked detector checkpoints (`checkpoints/ms_asymlasp/` + `checkpoints/msad/`), 3 pure-text prior bundles (`checkpoints/priors/`), dataset splits (`splits/`, including `msad_train_manifest.json` and `msad_test_manifest.json`), and all 158 archived evaluation receipts & `float64` replay bundles (`results/`, override with `MOSEM_ARTIFACTS`) are bundled directly inside this repository—no separate release download is required. `results/benchmark/replay/` is the canonical corrected replay root matching the sealed `stage4_corrected` runs; `results/refit/predictions/` matches 10/11 arms bitwise and differs only in `Canon4_AllLayers` by at most `4.64e-5` (identical two-decimal metrics and rankings).

## Data Preparation and Feature Extraction

Obtain the official weakly supervised VAD benchmarks — UCF-Crime (1,316 train / 290 test), XD-Violence (3,953 train / 800 test + optional `vggish-features.zip`), ShanghaiTech Campus (238 train / 196 content-disjoint H.264 test), and external MSAD (480 train / 240 test from [HuggingFace `Liyun1009/MSAD`](https://huggingface.co/datasets/Liyun1009/MSAD)) — from their official publishers. Exact cross-validation, 13-scene LOSO, and MSAD splits are provided in [`splits/`](../splits/).

Install `.[extraction]` for Stage I frozen MLLM and VideoMAEv2 feature extraction and raw-video inference (benchmark receipts were recorded on Python 3.11.11, PyTorch 2.4.0+cu121, `transformers` 4.57.3, `numpy` 2.0.1, `scipy` 1.15.3, `scikit-learn` 1.6.1):

Manifest JSON files passed to `scripts/extract_features.py`, `scripts/extract_videomaev2.py`, and `scripts/run_ms_asymlasp.py train` accept either a JSON list or `{"rows": [...]}` with entries of the form:

```json
[
  {"id": "Abuse002_x264", "video_path": "/path/to/UCF-Crime/Abuse002_x264.mp4", "label": 1, "group": "Abuse002_x264"}
]
```

To match `data/mosem_inputs/feature_layout.json` (canonical 12-panel refit) and `checkpoints/priors/generic_priors_*.pt` (external MSAD), pass the exact `--layers` and `--batch-size` overrides below whenever they differ from a backbone's default in `src/mosem_vad/config.py`:

| Backbone (`--backbone`) | Dataset | Required `--layers` | Cache-matched `--batch-size` |
| :--- | :--- | :--- | :---: |
| `qwen2.5-vl-7b` | `ucf`, `xd`, `msad` | `3 10 17 24` *(default)* | `1` |
| `qwen2.5-vl-7b` | `sh`, `sh_reencoded` | `3 10 14 17 21 24` | `1` |
| `internvl3-8b` | `ucf`, `sh`, `sh_reencoded` | `3 10 14 17 21 24` *(default)* | `2` (`sh_reencoded`) / `1` |
| `internvl3-8b` | `xd`, `msad` | `3 10 17 24` | `1` |
| `internvl2.5-8b` | `ucf`, `xd`, `sh`, `sh_reencoded`, `msad` | `3 11 16 18 20 24 27 28` *(default)* | `4` (`sh_reencoded`) / `1` |

```bash
# Uniform H.264 ShanghaiTech re-encoding (437 videos, exact frame match)
python scripts/data/reencode_shanghaitech.py \
  --sh-root /path/to/ShanghaiTech \
  --out-dir /path/to/ShanghaiTech_H264 \
  --workers 8

# Extract offline pure-text priors (Bank D + 6-primitive Bank G)
python scripts/extract_generic_priors.py qwen --model-path Qwen/Qwen2.5-VL-7B-Instruct
python scripts/extract_generic_priors.py internvl3 --model-path OpenGVLab/InternVL3-8B
python scripts/extract_generic_priors.py internvl25 --model-path OpenGVLab/InternVL2_5-8B

# Extract frozen MLLM semantic features (Early-Stop) & VideoMAEv2-Base motion features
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
```

## Single-Split Training and Inference

```bash
# Fit a two-mode RGB checkpoint (M4 offline + M5 O(R) causal)
python -c "import numpy as np; a=np.load('checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz'); np.save('bank_g.npy', a['bG'])"
python scripts/run_ms_asymlasp.py train \
  --train-manifest data/ucf_train_manifest.json \
  --mllm-dir data/features/frozen/qwen/ucf/train \
  --motion-dir data/features/frozen/motion/ucf/train \
  --bank-g-npy bank_g.npy --layer-id 24 --layer-index 3 --inner-folds 4 \
  --out-ckpt outputs/qwen__ucf_custom.npz

# Pre-extracted feature inference (offline M4 / stateful causal M5)
python scripts/run_ms_asymlasp.py infer \
  --ckpt checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz \
  --sem-npy path/to/sem.npy --mot-npy path/to/mot.npy --device cpu
python scripts/run_ms_asymlasp.py infer \
  --ckpt checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz \
  --sem-npy path/to/sem.npy --mot-npy path/to/mot.npy --device cpu --causal
```

## Full 12-Panel Benchmark Refit, Matched Controls, and LOSO

Prepare the benchmark workspace metadata and mount aligned feature caches, then run the locked refit suite in [`experiments/benchmark/`](../experiments/benchmark/) and [`experiments/loso/`](../experiments/loso/):

```bash
# Unpack benchmark metadata & mount flat-named frozen features
python scripts/data/prepare_benchmark_inputs.py \
  --workspace data/mosem_inputs \
  --features data/features/frozen

# Refit all 12 benchmark panels, component attributions, outer-CV calibrations, and XD audio extension
python experiments/benchmark/refit_benchmark.py \
  --route data/mosem_inputs/benchmark \
  --output outputs/refit \
  --audio-zip data/mosem_inputs/vggish-features.zip

# Matched symmetric tau99 calibration & Asym-MIL denominator ablations
python experiments/benchmark/run_matched_controls.py calibration \
  --route data/mosem_inputs/benchmark \
  --fit-reference results/refit \
  --output outputs/controls
python experiments/benchmark/run_matched_controls.py ablation \
  --route data/mosem_inputs/benchmark \
  --fit-reference results/refit \
  --output outputs/controls

# Independent SH-238 13-scene LOSO B4 MLP benchmark
# (uses unpacked test_frame_mask from refit_inputs.zip, or /path/to/ShanghaiTech/testing/test_frame_mask)
python experiments/loso/bench_sh238_loso_b4.py \
  --folds splits/sh_train238_loso.json \
  --rows data/mosem_inputs/benchmark/splits/admitted_train_sh.json \
  --mask-dir data/mosem_inputs/shanghaitech_data/shanghaitech/testing/test_frame_mask \
  --aligned-root data/features/frozen \
  --output outputs/sh238_loso_b4_mlp.json

# Streaming O(R) head FP64 parity, latency, and peak GPU memory scaling
python scripts/analysis/bench_streaming_head.py \
  --checkpoint checkpoints/ms_asymlasp/internvl3__ucf_ms_asymlasp.npz \
  --aligned-root data/features/frozen \
  --axis data/mosem_inputs/rank2_paper_benchmark_20261119/ucf_test_axis.json \
  --output outputs/streaming_head_benchmark.json
```

## Extended P1 Validation Suite (MSAD, Dual-Stream Neural Controls, Replicate Padding, 8-Video Streaming)

Portable standalone reproduction scripts for the extended external, neural-control, and deployment studies live in [`scripts/p1/`](../scripts/p1/), with all locked JSON receipts, MSAD checkpoints, and `float64` prediction `.npz` archives bundled directly inside `results/p1_experiments_20261207/`. By default, `scripts/p1/_paths.py` writes fresh reproduction outputs into `outputs/p1_experiments/` (preserving the bundled `results/p1_experiments_20261207/` archive untouched); override any input or output root via environment variables (`MS_ASYMLASP_ROUTE`, `MOSEM_MSAD_ROOT`, `MOSEM_SH_H264_VIDEOS`, `MOSEM_QWEN_PATH`, `MOSEM_INTERNVL3_PATH`, `MOSEM_INTERNVL25_PATH`, `MOSEM_VMAE_WEIGHT`, `MOSEM_P1_ROOT`).

### MSAD Directory Layout and Stage I MLLM Features

Download [MSAD (`Liyun1009/MSAD`)](https://huggingface.co/datasets/Liyun1009/MSAD) into `data/msad/` (or point `MOSEM_MSAD_ROOT` to your local copy):

```text
data/msad/
├── anomaly_annotation.csv                 # Official MSAD test frame intervals & physical scenarios (Stage B only)
├── media/                                 # Raw MSAD *.mp4 videos (MSAD_anomaly/, MSAD_normal_training/, MSAD_normal_testing_videos/)
└── features/
    ├── qwen/{train,test}/<id>.{npy,json}       # Extracted via scripts/extract_features.py (--layers 3 10 17 24 --batch-size 1 --flat-names)
    ├── internvl3/{train,test}/<id>.{npy,json}  # Extracted via scripts/extract_features.py (--layers 3 10 17 24 --batch-size 1 --flat-names)
    └── internvl25/{train,test}/<id>.{npy,json} # Extracted via scripts/extract_features.py (--layers 3 11 16 18 20 24 27 28 --batch-size 1 --flat-names)
```

Build MSAD manifests by attaching each video's local `video_path` under `data/msad/media/` to the rows in `splits/msad_train_manifest.json` (480 train) and `splits/msad_test_manifest.json` (240 test; note that official MSAD filenames occasionally spell `pedestrian` as `perdestrian`), extract the three MLLM feature sets with `scripts/extract_features.py --batch-size 1 --flat-names` using the layer list above, and then run:

```bash
# 0. Ensure VideoMAEv2-Base backbone weight is present & SHA-256 verified
python scripts/data/download_videomaev2.py

# 1. Extract clip-aligned VideoMAEv2-Base features for MSAD (720/720 videos, CUDA GPU)
python scripts/p1/p1_extract_msad_vmae.py

# 2. Fixed-hyperparameter external MSAD Stage A (locked SHA-256 predictions, zero label reads) + Stage B evaluation
python scripts/p1/p1_eval_msad_mosem.py

# 3. Matched dual-stream high-capacity Asym-MIL neural controls (Dual-MLP & Dual-Conv1D, 9 canonical cells + XD-267)
python scripts/p1/p1_dual_highcap_baselines.py

# 3b. Optional / legacy migration: verify 3-seed inner-OOF tau99 parity (or upgrade legacy seed-0 receipts),
#     and compute recall-matched post-hoc vFAR@80%fRec & 12-physical-scenario MSAD CIs on sealed predictions
#     (Steps 2–3 above already compute 3-seed inner-OOF tau99 directly; Step 3b detects and verifies both modes cleanly.)
python scripts/p1/p1_recalibrate_3seed_oof_and_msad.py --backbone qwen
python scripts/p1/p1_recalibrate_3seed_oof_and_msad.py --backbone internvl3
python scripts/p1/p1_recalibrate_3seed_oof_and_msad.py --backbone internvl25
python scripts/p1/p1_recalibrate_3seed_oof_and_msad.py --merge

# 4. Causal k5 replicate-padding ablation (9 cells) + 8-video 3-backbone raw H.264 streaming benchmark
#    (point MOSEM_SH_H264_VIDEOS to the `<out-dir>/videos` folder produced by reencode_shanghaitech.py)
MOSEM_SH_H264_VIDEOS=/path/to/ShanghaiTech_H264/videos python scripts/p1/p1_streaming_and_padding.py
```

## Verify Archived Paper Receipts

All archived receipts and replay bundles live directly inside `results/`, so the full CPU verification suite runs immediately after cloning:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS.txt SHA256SUMS.msad.txt SHA256SUMS.priors.txt)
pytest -v
python scripts/verify/verify_paper_consistency.py
python scripts/verify/replay_benchmark.py --n-boot 1000 --out-json outputs/benchmark_replay.json
python scripts/verify/replay_single_mllm_controls.py
python scripts/verify/replay_attribution.py --bootstrap
python scripts/run_ms_asymlasp.py replay-sh196 --n-boot 1000
python scripts/run_ms_asymlasp.py replay-sh196 --n-boot 1000 --cluster scene
```

*Threshold provenance note:* Default `replay_benchmark.py` and `replay_single_mllm_controls.py` runs evaluate operating points with the manuscript's archived four-fold `inner_head_oof` $\tau_{99}$ thresholds (`results/symmetric_tau99_calibration.json`) while retaining `in_sample_legacy` fields for historical receipt parity. When `--fit-dir` is passed to `replay_benchmark.py`, operating points are evaluated using the thresholds stored inside that refit directory's `benchmark_results.json`, which may differ from the manuscript calibration protocol.
