# Reproducing MoSem-VAD

Run commands from the repository root after installing the package in editable mode (`pip install -e ".[dev]"` — required so SHA-256-pinned provenance scripts resolve `mosem_vad` directly from `src/`). All 15 locked detector checkpoints (`checkpoints/ms_asymlasp/` + `checkpoints/msad/`), 3 pure-text prior bundles (`checkpoints/priors/`), dataset splits (`splits/`, including `msad_train_manifest.json` and `msad_test_manifest.json`), and archived evaluation receipts & `float64` replay bundles (`results/`, override with `MOSEM_ARTIFACTS`) are bundled directly inside this repository—no separate release download is required. `results/benchmark/replay/` is the canonical corrected replay root matching the sealed `stage4_corrected` runs; `results/refit/predictions/` matches 10/11 arms bitwise and differs only in `Canon4_AllLayers` by at most `4.64e-5` (identical two-decimal metrics and rankings).

## Data Preparation and Feature Extraction

Obtain UCF-Crime (1,316 train / 290 test), XD-Violence (3,953 train / 800 test), ShanghaiTech Campus (238 train / 199 test), and external MSAD (480 train / 240 test from [Hugging Face](https://huggingface.co/datasets/Liyun1009/MSAD)). See [`splits/`](../splits/) for the cross-validation, 13-scene LOSO and MSAD manifests. The full refit requires the XD `vggish-features.zip` archive. The [RGB-only phases](#rgb-only-refit) can run without it.

For ShanghaiTech, extract both semantic and motion features for all 238 training and 199 test videos in each format (`sh` and `sh_reencoded`). The input loader expects every test ID. SH-196 scoring excludes three videos after extraction. Video `06_011` duplicates training video `06_010`. Videos `08_0058` and `08_0158` have identical frames with conflicting masks.

Use a CUDA GPU and install `.[extraction]` for the feature extraction and raw-video commands below. The SH-238 LOSO MLP and streaming-head profiling scripts also require CUDA. Archived replay, unit tests and feature-level inference run on CPU. The benchmark environment used Python 3.11.11, PyTorch 2.4.0+cu121, `transformers` 4.57.3, `numpy` 2.0.1, `scipy` 1.15.3 and `scikit-learn` 1.6.1.

The two extractors and `scripts/run_ms_asymlasp.py train` accept a JSON list or `{"rows": [...]}`. The following example shows one row. Training requires both labels and enough distinct source groups for the requested folds.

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

### Extraction layers and selection candidates

The extraction table describes the saved feature layout. The selector uses zero-based blocks 3, 10, 17 and 24 for Qwen2.5-VL and InternVL3. Some caches also contain 14 and 21. Those two blocks do not compete in the locked selection. InternVL2.5 uses 3, 11, 16, 18, 20, 24, 27 and 28. The prior extraction script lists these same candidate sets.

Each training video contributes all clips up to 16. For longer recordings it contributes `np.linspace(0, T_v - 1, 16, dtype=int)` on the 24-frame grid. Test videos use all clips. The semantic frame size (width by height) is 392 by 224 for Qwen and 448 by 448 for both InternVL models. Semantic backbones load in BF16. Motion extraction uses CUDA FP16 autocasting. Cached features are stored in FP16. The 4,359 or 4,871 trainable RGB parameters count the two scoring heads and fusion in one mode. Feature moments, prompt directions, whitening transforms and empirical quantiles are separate fitted statistics or fixed inputs.

The generic Bank D pair is used for layer selection. The 48 Bank G phrases appear in extraction order in [extract_generic_priors.py](../scripts/extract_generic_priors.py). For the two-stage fit, only the stream-head predictions are out of fold. Fusion uses those pooled training predictions. The normal rows in this pool also set the alert threshold, so this is not independent threshold calibration.


The decoder uses zero-based block indices. A multi-layer cache records intermediate outputs in one pass through the deepest requested block. Single-layer inference stops at the selected block. For example, Qwen on XD caches through `L24` (25 of 28 blocks) and uses `L17` (18 of 28 blocks) for single-layer inference.

```bash
# Uniform H.264 ShanghaiTech re-encoding (437 videos, exact frame match)
python scripts/data/reencode_shanghaitech.py \
  --sh-root /path/to/ShanghaiTech \
  --out-dir /path/to/ShanghaiTech_H264 \
  --workers 8

# Optional independent re-extraction. Leave the released files in checkpoints/priors/ intact.
python scripts/extract_generic_priors.py qwen --model-path Qwen/Qwen2.5-VL-7B-Instruct --output-dir outputs/reextracted_priors
python scripts/extract_generic_priors.py internvl3 --model-path OpenGVLab/InternVL3-8B --output-dir outputs/reextracted_priors
python scripts/extract_generic_priors.py internvl25 --model-path OpenGVLab/InternVL2_5-8B --output-dir outputs/reextracted_priors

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

For full test coverage repeat both extraction commands with `--split test`, the test manifest and the corresponding `test` output directories. Keep each semantic `<id>.json` and motion `<id>.meta.json` beside its `.npy` array.

### Frame directories and existing receipts

For a directory-valued `video_path`, both extractors use the same sorted list of immediate `.jpg`, `.jpeg` and `.png` files, ignoring extension case. Zero-pad frame numbers so the file order matches playback. Both streams hash the ordered filenames and file contents. The digest for an ordinary video file is unchanged.

Some older VideoMAEv2 receipts used a different directory digest. To upgrade existing official motion receipts on CPU, prepare a manifest containing only the original JPG directories for one split. For example, run

```bash
python scripts/extract_videomaev2.py \
  --manifest data/sh_test_jpg_directories.json \
  --out-dir data/features/frozen/motion/sh/test \
  --split test --upgrade-jpg-receipts-only
```

Use `--split train` and the matching training paths for training data. This command verifies the original frames and cached motion features before updating the motion JSON in place. The `.npy` arrays stay unchanged. For directories containing `.jpeg` or `.png` files, re-extract the features so both streams see the same frames. If validation fails, check the source and regenerate the affected cache. Keep the provenance fields intact.

### Checking a fresh prior extraction

The released detector uses Bank D for train-only layer selection and Bank G for gating. The gating ablation also uses Bank D as a control. You can skip re-extraction when using the bundled priors.

The extraction script defaults to `checkpoints/priors/` and replaces files of the same name. The commands above keep new bundles and receipts in `outputs/reextracted_priors/`. Compare each receipt against its backbone entry in [the archived provenance record](../results/benchmark/provenance/priors_provenance.json). Matching tensor hashes check the raw values independently of the PyTorch serialization format.

```bash
python - <<'PY'
import json
from pathlib import Path

reference = json.loads(Path("results/benchmark/provenance/priors_provenance.json").read_text())["backbones"]
for backbone, expected in reference.items():
    path = Path("outputs/reextracted_priors") / f"generic_priors_{backbone}_receipt.json"
    actual = json.loads(path.read_text())
    for key in ("layers", "D_shape", "G_shape", "D_tensor_sha256", "G_tensor_sha256"):
        if actual[key] != expected[key]:
            raise SystemExit(f"{backbone}: {key} differs from the release")
    print(f"{backbone}: matching layers, shapes and tensor hashes")
PY
```

## Single-Split Training and Inference

For a semantic cache shaped `[clips, layers, dim]`, `train` takes the target decoder layer from `--layer-id` and `infer` reads it from the checkpoint. Both commands resolve its zero-based slot from the semantic JSON field `layers`, `contract.layers` or `identity.layers`. They reject a conflicting `--layer-index`. If the layer list is absent, verify the original extraction order and pass the index explicitly. A single-layer `[clips, dim]` array needs no index. When both stream receipts supply clip indices and source digests, these must agree.

In this Qwen/UCF example, layer 24 occupies slot 3 in `[3, 10, 17, 24]`. Both inference commands use the released checkpoint. To evaluate your refit, set `--ckpt outputs/qwen__ucf_custom.npz`. Inspect `layer`, `layer_index` and `layer_metadata_verified` in the inference JSON to see which slot was used and whether its layer ID was verified against the metadata.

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
  --sem-npy data/features/frozen/qwen/ucf/test/Abuse028_x264.npy \
  --mot-npy data/features/frozen/motion/ucf/test/Abuse028_x264.npy \
  --layer-index 3 --device cpu
python scripts/run_ms_asymlasp.py infer \
  --ckpt checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz \
  --sem-npy data/features/frozen/qwen/ucf/test/Abuse028_x264.npy \
  --mot-npy data/features/frozen/motion/ucf/test/Abuse028_x264.npy \
  --layer-index 3 --device cpu --causal
```

## Full 12-Panel Benchmark Refit, Matched Controls, and LOSO

Prepare the workspace once for either refit path. Omit `--features` on a first pass to inspect `data/mosem_inputs/feature_layout.json` before extraction. Preserve its exact layer order. The benchmark loader checks array shapes and clip counts and assumes this order when selecting a layer. After extraction, run the command with `--features` to mount all aligned arrays.

```bash
# Unpack benchmark metadata & mount flat-named frozen features
python scripts/data/prepare_benchmark_inputs.py \
  --workspace data/mosem_inputs \
  --features data/features/frozen
```

### Full refit with XD audio

The default `--phase all` checks for VGGish before the first RGB fit. Supply the archive for this path or use the RGB-only sequence below. Both paths start with an empty output directory.

```bash
python experiments/benchmark/refit_benchmark.py \
  --route data/mosem_inputs/benchmark \
  --output outputs/refit \
  --audio-zip data/mosem_inputs/vggish-features.zip
```

### RGB-only refit

The following Bash commands run each phase in a fresh process. They fit all 12 panels, combine them, then run attribution and calibration for the nine primary panels. Omitting `auxiliary` also skips the XD prevalence analysis, cross-dataset transfer and XD five-fold evaluation bundled with audio.

```bash
(
  set -e
  refit_phase() {
    python experiments/benchmark/refit_benchmark.py \
      --route data/mosem_inputs/benchmark --output outputs/refit_rgb "$@"
  }
  refit_phase --phase lock
  for backbone in qwen internvl3 internvl25; do
    for dataset in ucf xd sh sh_reencoded; do
      refit_phase --phase cell --panel "${backbone}__${dataset}"
    done
  done
  refit_phase --phase combine
  for backbone in qwen internvl3 internvl25; do
    for dataset in ucf xd sh_reencoded; do
      refit_phase --phase attribution --panel "${backbone}__${dataset}"
      refit_phase --phase calibrate --panel "${backbone}__${dataset}"
    done
  done
)
```

### Matched controls, LOSO and streaming

The matched controls below use the bundled `results/refit` reference. The final two commands require CUDA.

```bash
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

Build local extraction manifests by adding `video_path` under `data/msad/media/` to copies of the rows in `splits/msad_train_manifest.json` (480 train) and `splits/msad_test_manifest.json` (240 test). Some source filenames spell `pedestrian` as `perdestrian`. Extract the three MLLM caches using `scripts/extract_features.py --batch-size 1 --flat-names` with the layer lists above.

The training manifest retains an older five-fold `fold` field. Both MSAD fitting and recalibration ignore it and call `build_inner_group_folds` with training `group` values, binary labels and `n_splits=4`. The held-out folds contain 112, 111, 126 and 131 videos from 5, 6, 7 and 7 distinct source groups, respectively. Each of the 25 groups belongs to one held-out fold.

```bash
# 0. Ensure VideoMAEv2-Base backbone weight is present & SHA-256 verified
python scripts/data/download_videomaev2.py

# 1. Extract clip-aligned VideoMAEv2-Base features for MSAD (720/720 videos, CUDA GPU)
python scripts/p1/p1_extract_msad_vmae.py

# 2. Stage A fits on training labels and locks SHA-256 hashes of continuous test predictions.
# Stage B scores these predictions against the MSAD test-frame annotation CSV.
python scripts/p1/p1_eval_msad_mosem.py

# 3. Matched dual-stream high-capacity Asym-MIL neural controls (Dual-MLP & Dual-Conv1D, 9 canonical cells + XD-267)
python scripts/p1/p1_dual_highcap_baselines.py

# 3b. Optional / legacy migration: verify 3-seed inner-OOF tau99 parity (or upgrade legacy seed-0 receipts),
#     and compute post hoc vFAR targeting 80% frame recall and 12-scenario MSAD intervals
#     (Steps 2–3 above already compute 3-seed inner-OOF tau99 directly; Step 3b detects and verifies both modes cleanly.)
python scripts/p1/p1_recalibrate_3seed_oof_and_msad.py --backbone qwen
python scripts/p1/p1_recalibrate_3seed_oof_and_msad.py --backbone internvl3
python scripts/p1/p1_recalibrate_3seed_oof_and_msad.py --backbone internvl25
python scripts/p1/p1_recalibrate_3seed_oof_and_msad.py --merge

# 4. Causal k5 replicate-padding ablation (9 cells) + 8-video 3-backbone raw H.264 streaming benchmark
#    (point MOSEM_SH_H264_VIDEOS to the `<out-dir>/videos` folder produced by reencode_shanghaitech.py)
MOSEM_SH_H264_VIDEOS=/path/to/ShanghaiTech_H264/videos python scripts/p1/p1_streaming_and_padding.py
```

The post hoc 80% frame-recall diagnostic sets the threshold to the 20th percentile of positive test-frame scores and counts scores at or above it. Repeated clip scores can shift achieved recall slightly from the target. The training-only OOF thresholds remain unchanged.

The archived cloud inventory identified the device as an RTX 4080 SUPER with 32,760 MiB. PyTorch reported 32,230.8 MiB in the [scoring-head benchmark](../results/streaming_head_benchmark.json). The [eight-video playback log](../results/p1_experiments_20261207/streaming_p1/multi_video_raw_streaming.json) records peak allocations, including 16,416.4 MiB for Qwen, but omits total device capacity for that run. A standard 16-GB card may lack sufficient memory.

## CPU replay

Run these commands from the repository root. All three replay modules read compact score archives. They write to a local `recomputed/` folder under each module. The tracked `expected/` folders contain numeric reference files and SHA-256 digests for the rounded rows. The checks normalize line endings to LF for the rounded rows and verify input archives byte for byte. Use Python without `-O`.

For these three modules, install NumPy and SciPy. Full statistical replay was checked with Python 3.13.2, NumPy 2.2.6 and SciPy 1.18.1. A C++11 compiler named `g++` on PATH speeds up bootstrap scans. The fallback uses NumPy. Set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1 if multiple processes contend for CPU cores.

### 1. Ranking and fixed motion reference

```bash
python -B reproduction/ranking_scope/replay.py
```

[Ranking replay](../reproduction/ranking_scope/) reads the adjacent controls module's XD archive. It checks the AUC pair counts and the fixed-coefficient reference swap. The pooled AUC identity concerns positive-negative frame pairs. AP and recall have their own calculations.

### 2. Matched system comparisons

```bash
python -B reproduction/paired_systems/verify.py
python -B reproduction/paired_systems/msad_iso.py
python -B reproduction/paired_systems/test_pruned.py
python -B reproduction/paired_systems/replay.py
python -B reproduction/paired_systems/tables.py
python -B reproduction/paired_systems/verify.py --recomputed reproduction/paired_systems/recomputed
```

[Paired systems](../reproduction/paired_systems/) compares Full and two Pruned variants with Single-MLLM and Joint on XD-800. The replay uses the same 50,000 source draws across all 54 contrasts. Its final step checks each CSV cell and the digests of three formatted outputs. The separate MSAD calculation checks nine additional comparisons. The guided readout check uses the bundled Qwen example. Refitting the Pruned models from features requires the original caches.

### 3. Downstream controls

```bash
python -B reproduction/p1_controls/verify.py --files-only
python -B reproduction/p1_controls/fit.py
python -B reproduction/p1_controls/evaluate.py
python -B reproduction/p1_controls/tables.py
python -B reproduction/p1_controls/verify.py
```

[Downstream controls](../reproduction/p1_controls/) fits nine downstream panels, then runs 5,000 paired draws per family. The final check compares fit parameters, 27 prediction and offset arrays, seven CSV files and ten rounded output digests. The scripts maintain the archived source grouping. The SHA-256 source lists document how the compact inputs were created. The original intermediate archives are only needed to rebuild those inputs.

### 4. Benchmark and control records

Use the project installation from the [README](../README.md#installation) for these checks. The legacy consistency checker reports that the optional external document checks were skipped on a standalone checkout. Its benchmark, calibration and README checks still run. The [crossed controls](../results/revision_20261222/) and [weight-matched experiments](../results/p0_weight_match_20261222/) have separate numerical verifiers.

```bash
(cd checkpoints && sha256sum -c SHA256SUMS.txt SHA256SUMS.msad.txt SHA256SUMS.priors.txt)
python -m pytest tests -q
python -B scripts/verify/verify_paper_consistency.py
python -B scripts/verify/verify_revision.py
python -B experiments/benchmark/p0_weight_match/verify_weight_match.py
python scripts/verify/replay_benchmark.py --n-boot 1000 --out-json outputs/benchmark_replay.json
python scripts/verify/replay_single_mllm_controls.py
python scripts/verify/replay_attribution.py --bootstrap

# Replay the post hoc MSAD sensitivity analyses
python scripts/verify/replay_msad_sensitivity.py

# Replay normal-video false alarms and paired intervals for mean vFAR differences
python scripts/verify/replay_alert_sensitivity.py

python scripts/run_ms_asymlasp.py replay-sh196 --n-boot 1000
python scripts/run_ms_asymlasp.py replay-sh196 --n-boot 1000 --cluster scene
```

Both sensitivity scripts use archived predictions on the CPU without refitting any models. The [MSAD test manifest](../splits/msad_test_sensitivity.json) records video IDs, container formats, frame counts, per-clip positive-frame counts and the annotation CSV digest for post hoc evaluation only. Training and inference do not use this manifest. The MSAD replay checks ROC-AUC on the 165 ISO-BMFF recordings, changes in ROC-AUC, AP and Within-AUC after removing three excess tail frames across two recordings, and the Qwen offline versus Bag-Only ROC-AUC interval at 1,000 and 100,000 paired video resamples. The 165-video subset also changes the composition of normal videos and the prevalence of positive frames.

The alert replay checks frame-level false-alarm rates within normal videos. It also computes paired intervals for differences in video-level false-alarm rate (vFAR), giving the three backbones equal weight and resampling source clusters 10,000 times.

*Threshold provenance note:* Default `replay_benchmark.py` and `replay_single_mllm_controls.py` runs evaluate operating points with the archived four-fold `inner_head_oof` $\tau_{99}$ thresholds (`results/symmetric_tau99_calibration.json`) while retaining `in_sample_legacy` fields for historical receipt parity. When `--fit-dir` is passed to `replay_benchmark.py`, operating points are evaluated using the thresholds stored inside that refit directory's `benchmark_results.json`, which may differ from the four-fold calibration protocol.
