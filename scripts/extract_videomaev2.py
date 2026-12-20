#!/usr/bin/env python3
"""Clip-aligned VideoMAEv2-Base (Kinetics-710 Giant-Distilled, 768-dim, 16-frame) 3D Motion Extractor.

Official Verified Provenance (exact match to benchmark feature caches):
  - Weight file : distill/vit_b_k710_dl_from_giant.pth (173,574,417 bytes)
  - Weight URL  : https://huggingface.co/OpenGVLab/VideoMAE2/resolve/706cc172d65ebd4dedbee3f9c0183a93df9fa125/distill/vit_b_k710_dl_from_giant.pth
  - Weight SHA256: 8141a6955e0700d11bf15928fe6d61e5cfe482606fed8cfdddb1b922c0fd88ec
  - Author repo : https://github.com/OpenGVLab/VideoMAEv2 (commit 29eab1e8a588d1b3ec0cdec7b03a86cca491b74b)
  - Model spec  : vit_base_patch16_224(num_classes=710, all_frames=16, tubelet_size=2, use_mean_pooling=True)
  - Feature API : model.forward_features(x) -> [B, 768]
  - Transform   : exact author TAD contract — uint8 [C,T,H,W] / 255.0, bilinear direct resize to 224x224
                  (no ImageNet mean/std subtraction).
  - Cache safety: sidecar `.meta.json` binds input content hash, checkpoint SHA-256, and split config.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import MethodType
from typing import List

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

OFFICIAL_WEIGHT_SHA256 = "8141a6955e0700d11bf15928fe6d61e5cfe482606fed8cfdddb1b922c0fd88ec"
OFFICIAL_HF_REPO = "OpenGVLab/VideoMAE2"
OFFICIAL_HF_REVISION = "706cc172d65ebd4dedbee3f9c0183a93df9fa125"
OFFICIAL_WEIGHT_SUBPATH = "distill/vit_b_k710_dl_from_giant.pth"
OFFICIAL_AUTHOR_CODE_SHA256 = "d132c97369f25207e380e78c59294fd00b93d2f6aa0fb5c4ded19eff26a5a3cb"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hash(path: Path) -> str:
    if path.is_file():
        return sha256_file(path)
    jpgs = sorted(p for p in path.glob("*.jpg") if p.is_file())
    h = hashlib.sha256()
    for p in jpgs:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_file(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def selected_frames_16(seg_idx: int, total_frames: int, seg_len: int = 24, num_frames: int = 16) -> List[int]:
    """Exact author/Stage-4 16-frame sampling within 24-frame segment `seg_idx`."""
    start = seg_idx * seg_len
    stop = min(start + seg_len, total_frames)
    if not (0 <= start < stop <= total_frames):
        raise ValueError(f"Invalid segment {seg_idx} for total_frames={total_frames}")
    if stop - start < num_frames:
        return list(range(start, stop)) + [stop - 1] * (num_frames - (stop - start))
    return np.linspace(start, stop - 1, num_frames, dtype=int).tolist()


def decode_clip_batches(video_path: Path, max_windows: int | None = None, seg_len: int = 24, batch_size: int = 16):
    """Return clip indices and an iterator of decoded [B, 16, H, W, 3] batches."""
    if video_path.is_dir():
        jpgs = sorted(p for p in video_path.glob("*.jpg") if p.is_file())
        total = len(jpgs)
        def load_frames(frame_ids):
            frames = []
            for fi in frame_ids:
                with Image.open(jpgs[fi]) as image:
                    frames.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
            return np.stack(frames)
    else:
        from decord import VideoReader, cpu

        reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        total = len(reader)
        def load_frames(frame_ids):
            return reader.get_batch(frame_ids).asnumpy()

    if total <= 0 or batch_size <= 0:
        raise ValueError(f"{video_path}: positive frame count and batch size required")
    n_segs = (total + seg_len - 1) // seg_len
    indices = list(range(n_segs))
    if max_windows is not None and n_segs > max_windows:
        indices = np.linspace(0, n_segs - 1, max_windows, dtype=int).tolist()

    def batches():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            frame_ids = [fi for i in chunk for fi in selected_frames_16(i, total, seg_len)]
            frames = load_frames(frame_ids)
            yield frames.reshape(len(chunk), 16, *frames.shape[1:])

    return indices, batches()


def decode_clips_uint8(video_path: Path, max_windows: int | None = None, seg_len: int = 24) -> np.ndarray:
    """Materialize all selected clips for callers that need the full frame array."""
    _, batches = decode_clip_batches(video_path, max_windows, seg_len)
    return np.concatenate(list(batches))


def author_code_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stage4_attention(attention, tokens: torch.Tensor) -> torch.Tensor:
    """Use the scaled-dot-product attention backend used to produce the benchmark caches."""
    batch, length, _ = tokens.shape
    bias = None
    if attention.q_bias is not None:
        bias = torch.cat((attention.q_bias, torch.zeros_like(attention.v_bias), attention.v_bias))
    projected = F.linear(tokens, attention.qkv.weight, bias)
    q, k, v = projected.reshape(batch, length, 3, attention.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    values = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=attention.scale)
    values = values.transpose(1, 2).reshape(batch, length, -1)
    return attention.proj_drop(attention.proj(values))


def load_author_videomaev2(checkpoint_path: Path, author_model_py: Path, device: torch.device, verify_sha: bool = True) -> tuple[torch.nn.Module, str]:
    """Load exact Kinetics-710 giant-distilled ViT-Base model matching benchmark."""
    w_sha = sha256_file(checkpoint_path)
    if verify_sha and w_sha != OFFICIAL_WEIGHT_SHA256:
        raise ValueError(
            f"VideoMAEv2 checkpoint SHA-256 mismatch!\n"
            f"  Got     : {w_sha}\n"
            f"  Expected: {OFFICIAL_WEIGHT_SHA256} (distill/vit_b_k710_dl_from_giant.pth)"
        )
    if verify_sha and author_code_sha256(author_model_py) != OFFICIAL_AUTHOR_CODE_SHA256:
        raise ValueError("VideoMAEv2 author model code SHA-256 mismatch (expected the pinned commit 29eab1e8).")
    spec = importlib.util.spec_from_file_location("videomaev2_author_model", author_model_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load author_modeling_finetune.py from {author_model_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["videomaev2_author_model"] = mod
    spec.loader.exec_module(mod)

    model = mod.vit_base_patch16_224(
        pretrained=False,
        img_size=224,
        num_classes=710,
        all_frames=16,
        tubelet_size=2,
        drop_path_rate=0.3,
        use_mean_pooling=True,
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for key in ("model", "module"):
        if isinstance(ckpt, dict) and key in ckpt:
            ckpt = ckpt[key]
            break
    res = model.load_state_dict(ckpt, strict=True)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"Unexpected state dict mismatch: {res}")
    for block in model.blocks:
        block.attn.forward = MethodType(stage4_attention, block.attn)
    return model.requires_grad_(False).eval().to(device), w_sha


@torch.no_grad()
def extract_video_features(
    model: torch.nn.Module,
    clips_uint8: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    """Exact author TAD transform: uint8/255.0, GPU bilinear 224x224 resize, forward_features -> fp16."""
    feats = []
    for i in range(0, len(clips_uint8), batch_size):
        chunk = torch.from_numpy(clips_uint8[i : i + batch_size]).to(device=device, dtype=torch.float32).div_(255.0)
        b, t, h, w, c = chunk.shape
        x = chunk.permute(0, 1, 4, 2, 3).reshape(b * t, c, h, w)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = x.reshape(b, t, c, 224, 224).permute(0, 2, 1, 3, 4).contiguous()
        with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            if hasattr(model, "forward_features"):
                out = model.forward_features(x)
            elif hasattr(model, "extract_feature"):
                out = model.extract_feature(x)
            else:
                out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        feats.append(out.float().detach().cpu().numpy().astype(np.float16))
    return np.concatenate(feats, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract clip-aligned Kinetics-710 distilled VideoMAEv2-Base features.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON list of {'id': ..., 'video_path': ...}.")
    parser.add_argument(
        "--model-path", "--model-id", dest="model_path", type=str, required=True,
        help="Path to local vit_b_k710_dl_from_giant.pth checkpoint (or HF model directory if --allow-hf-fallback).",
    )
    parser.add_argument(
        "--author-model-py", type=Path, default=None,
        help="Path to OpenGVLab/VideoMAEv2 models/modeling_finetune.py (commit 29eab1e8) for exact benchmark weights.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-verify-sha", action="store_true", help="Skip strict SHA-256 verification against official k710 distilled checkpoint.")
    parser.add_argument("--allow-hf-fallback", action="store_true", help="Allow loading a HuggingFace AutoModel when --author-model-py is omitted.")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    ckpt_p = Path(args.model_path)
    if args.author_model_py is not None and ckpt_p.is_file():
        model, w_sha = load_author_videomaev2(ckpt_p, args.author_model_py, device, verify_sha=not args.no_verify_sha)
        code_sha = author_code_sha256(args.author_model_py)
    elif args.allow_hf_fallback:
        from transformers import AutoConfig, AutoModel

        cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
        model = AutoModel.from_pretrained(args.model_path, config=cfg, trust_remote_code=True).to(device).eval()
        w_sha = f"hf:{args.model_path}"
        code_sha = None
    else:
        raise ValueError(
            "Provide local vit_b_k710_dl_from_giant.pth as --model-path together with --author-model-py "
            "(OpenGVLab/VideoMAEv2 modeling_finetune.py commit 29eab1e8), or explicitly pass --allow-hf-fallback."
        )

    raw_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = raw_manifest["rows"] if isinstance(raw_manifest, dict) and "rows" in raw_manifest else raw_manifest
    args.out_dir.mkdir(parents=True, exist_ok=True)
    max_win = 16 if args.split == "train" else None

    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or any(not isinstance(v, str) or not v or Path(v).name != v or "\\" in v for v in ids):
        raise ValueError("Extraction manifest must use unique video IDs that are filename stems.")
    for idx, row in enumerate(rows, 1):
        out_p = args.out_dir / f"{row['id']}.npy"
        meta_p = args.out_dir / f"{row['id']}.meta.json"
        vpath = Path(row["video_path"])
        sh = source_hash(vpath)
        expected_meta = {
            "id": row["id"],
            "split": args.split,
            "max_windows": max_win,
            "source_sha256": sh,
            "weight_sha256": w_sha,
            "author_code_sha256": code_sha,
            "attention_backend": "stage4_sdpa" if code_sha else "hf_model_default",
            "transform": "uint8_div255_bilinear_224_no_imagenet_norm",
            "clip_size": 24,
            "sampled_frames": 16,
            "batch_size": args.batch_size,
            "precision": "cuda_autocast_fp16" if device.type == "cuda" else "float32",
            "torch_version": str(torch.__version__),
        }
        if code_sha and out_p.exists() and meta_p.exists():
            cached = json.loads(meta_p.read_text(encoding="utf-8"))
            if (all(cached.get(k) == v for k, v in expected_meta.items())
                    and cached.get("feature_sha256") == sha256_file(out_p)):
                continue

        indices, batches = decode_clip_batches(vpath, max_windows=max_win, batch_size=args.batch_size)
        feats = np.concatenate([extract_video_features(model, clips, device, args.batch_size) for clips in batches])
        if feats.shape != (len(indices), 768) or not np.isfinite(feats).all():
            raise ValueError(f"{row['id']}: unexpected VideoMAEv2 feature shape or nonfinite values: {feats.shape}")
        partial_feats = out_p.with_suffix(".partial.npy")
        partial_meta = meta_p.with_suffix(".partial.json")
        np.save(partial_feats, feats)
        expected_meta.update(clip_indices=indices, feature_sha256=sha256_file(partial_feats))
        partial_meta.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
        partial_feats.replace(out_p)
        partial_meta.replace(meta_p)
        if idx % 25 == 0 or idx == len(rows):
            print(f"Extracted {idx}/{len(rows)} ({row['id']}: {feats.shape})", flush=True)


if __name__ == "__main__":
    main()
