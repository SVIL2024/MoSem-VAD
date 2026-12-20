"""Refit the three-seed B4 control on the locked H.264 SH-238 scene folds."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mosem_vad import ms_asymlasp as ms
from mosem_vad.baselines import mlp_parameter_count, train_locked_layer_mlp


SEEDS = (42, 234, 2026)
STORED_LAYERS = (3, 10, 14, 17, 21, 24)
LAYER = 24
CLIP_FRAMES = 24


def load_axis(rows_path, folds_path, mask_dir):
    admitted = json.loads(rows_path.read_bytes())
    split = json.loads(folds_path.read_bytes())
    rows = {row["id"]: row for row in admitted["rows"]}
    folds = split["folds"]
    if admitted["stage0_scope"] != "train_only" or split["dataset"] != "sh":
        raise ValueError("Use the training-derived ShanghaiTech folds and manifest.")
    if (len(rows), len(folds)) != (238, 13):
        raise ValueError("Expected 238 admitted videos and 13 held-out scenes.")
    valid_ids = [video for fold in folds for video in fold["valid"]]
    if len(valid_ids) != len(rows) or set(valid_ids) != set(rows):
        raise ValueError("LOSO validation rows are not an exact partition.")
    for fold in folds:
        scene = fold["fold"]
        valid = {vid for vid, row in rows.items() if row["scene"] == scene}
        if set(fold["valid"]) != valid or set(fold["fit"]) != rows.keys() - valid:
            raise ValueError(f"Invalid scene split: {scene}")

    masks = {}
    digest = sha256()
    for vid, row in rows.items():
        if row["label"]:
            mask = np.load(mask_dir / f"{vid}.npy", allow_pickle=False).reshape(-1)
            if len(mask) != row["frames"] or not np.isin(mask, (0, 1)).all():
                raise ValueError(f"Invalid frame mask: {vid}")
        else:
            mask = np.zeros(row["frames"], dtype=np.uint8)
        clips = [mask[i * CLIP_FRAMES:(i + 1) * CLIP_FRAMES] for i in row["indices"]]
        if not clips or min(map(len, clips)) < 1:
            raise ValueError(f"Invalid sampled clip axis: {vid}")
        masks[vid] = clips
        digest.update(vid.encode())
        digest.update(mask.astype(np.uint8).tobytes())
    return rows, folds, masks, digest.hexdigest()


def frozen_features(feature_root, rows, device):
    features = {}
    digest = sha256()
    for vid, row in rows.items():
        path = feature_root / f"{vid}.npy"
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.shape != (len(row["indices"]), len(STORED_LAYERS), 3584):
            raise ValueError(f"Unexpected feature shape at {path}: {arr.shape}")
        layer = np.ascontiguousarray(arr[:, STORED_LAYERS.index(LAYER), :], dtype=np.float32)
        digest.update(vid.encode())
        digest.update(layer.tobytes())
        features[vid] = torch.as_tensor(layer, dtype=torch.float64, device=device)
    return features, digest.hexdigest()


def semantic_ftap(x, mean, sd):
    z = ((x - mean) / sd).clamp(-10, 10)
    affinity = ms.ms_bilateral_affinity(z, None, 3.0, 0.45, causal=False)
    return F.normalize(affinity @ z, dim=1, eps=1e-6) * math.sqrt(x.shape[1])


def fit_fold(fold, features, rows, device):
    fit = fold["fit"]
    train_raw = torch.cat([features[vid] for vid in fit])
    mean = train_raw.mean(dim=0)
    sd = train_raw.var(dim=0, unbiased=False).clamp_min(1e-8).sqrt()
    del train_raw
    train = torch.cat([semantic_ftap(features[vid], mean, sd) for vid in fit])
    labels = torch.as_tensor(
        np.repeat([rows[vid]["label"] for vid in fit], [len(features[vid]) for vid in fit]),
        dtype=torch.float32, device=device,
    )
    models = [train_locked_layer_mlp(train, labels, seed) for seed in SEEDS]
    predictions = {}
    with torch.no_grad():
        for vid in fold["valid"]:
            x = semantic_ftap(features[vid], mean, sd).float()
            predictions[vid] = [
                ms.causal_denoise_1d(model(x).squeeze(-1).sigmoid()).cpu().numpy()
                for model in models
            ]
    return predictions


def evaluate(predictions, masks):
    scores, targets, within, per_video = [], [], [], {}
    for vid, clips in masks.items():
        probs = np.stack(predictions[vid])
        frame_scores = np.repeat(probs.mean(axis=0), list(map(len, clips)))
        frame_labels = np.concatenate(clips)
        if len(frame_scores) != len(frame_labels) or not np.isfinite(frame_scores).all():
            raise ValueError(f"Invalid prediction trajectory: {vid}")
        scores.append(frame_scores)
        targets.append(frame_labels)
        if 0 < frame_labels.sum() < len(frame_labels):
            within.append(roc_auc_score(frame_labels, frame_scores))
        per_video[vid] = {
            "frames_by_clip": list(map(len, clips)),
            "positive_frames_by_clip": [int(c.sum()) for c in clips],
            "probabilities_by_seed": probs.tolist(),
        }
    return {
        "pooled_ap": 100 * float(average_precision_score(np.concatenate(targets), np.concatenate(scores))),
        "within_macro_auc": 100 * float(np.mean(within)),
        "scored_frames": sum(map(len, scores)),
        "mixed_videos": len(within),
        "per_video": per_video,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    rows, folds, masks, mask_sha = load_axis(args.rows, args.folds, args.mask_dir)
    metadata = {
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "folds_sha256": sha256(args.folds.read_bytes()).hexdigest(),
        "rows_sha256": sha256(args.rows.read_bytes()).hexdigest(),
        "mask_axis_sha256": mask_sha,
        "videos": len(rows), "folds": len(folds), "layer": LAYER, "seeds": list(SEEDS),
        "parameters_per_seed": mlp_parameter_count(3584),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
    }
    print("METADATA", json.dumps(metadata), flush=True)
    result = {"metadata": metadata, "backbones": {}}
    for backbone in ("qwen", "internvl3"):
        features, feature_sha = frozen_features(args.aligned_root / backbone / "sh_reencoded/train", rows, device)
        predictions = {}
        for fold in folds:
            predictions.update(fit_fold(fold, features, rows, device))
            print("FOLD", backbone, fold["fold"], len(fold["fit"]), len(fold["valid"]), flush=True)
        metrics = evaluate(predictions, masks)
        result["backbones"][backbone] = {**metrics, "feature_slices_sha256": feature_sha}
        print("METRICS", backbone, json.dumps({k: v for k, v in metrics.items() if k != "per_video"}), flush=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print("COMPLETE", args.output, sha256(args.output.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
