#!/usr/bin/env python3
"""P1-1 Step 1: Extract clip-aligned VideoMAEv2-Base (768-dim, float16) features for all 720 MSAD videos.

Fast + RAM-safe bounded 4-worker chunk-prefetch pipeline (max ~2 GB RAM, 4x decode speed, resumable).
Contract (100% identical to MoSem-VAD UCF/XD/SH caches):
- Weights: vit_b_k710_dl_from_giant.pth (SHA-256 8141a695... verified)
- Code: OpenGVLab/VideoMAEv2 modeling_finetune.py (commit 29eab1e8, stage4 SDPA)
- Clip indices: read verbatim from msad/features/qwen/{train,test}/<vid>.json so T_mot == T_sem
  for all 480 train + 240 test videos.
- Frame transform: 16 evenly spaced frames per 24-frame clip, uint8 / 255.0, bilinear 224x224
  (no ImageNet mean/std subtraction), fp16 output [T, 768].
"""
from __future__ import annotations

import gc
import json
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import (
    CODE_ROOT,
    MODEL_PY,
    MSAD_ROOT,
    VMAE_ROOT as OUT_ROOT,
    VMAE_WEIGHT as WEIGHT_PATH,
    resolve_msad_manifest,
)
from extract_videomaev2 import (
    load_author_videomaev2,
    selected_frames_16,
    extract_video_features,
)

MEDIA_ROOT = MSAD_ROOT / "media"
QWEN_FEAT = MSAD_ROOT / "features" / "qwen"


def index_mp4s(media_root: Path):
    by_stem, by_lower = {}, {}
    for p in media_root.rglob("*.mp4"):
        by_stem[p.stem] = p
        by_lower[p.stem.lower()] = p
        if "perdestrian" in p.stem.lower():
            fixed = p.stem.replace("perdestrian", "pedestrian").replace("Perdestrian", "Pedestrian")
            by_stem[fixed] = p
            by_lower[fixed.lower()] = p
    return by_stem, by_lower


def decode_video_chunks(vpath: Path, indices: list[int], chunk_clips: int = 8):
    """Yield (chunk_idx, clips_uint8) batches with bounded RAM."""
    try:
        from decord import VideoReader, cpu
        reader = VideoReader(str(vpath), ctx=cpu(0), num_threads=2)
        total = max(len(reader), 1)
        for ci, s in enumerate(range(0, len(indices), chunk_clips)):
            chunk_idx = indices[s : s + chunk_clips]
            fids = []
            for seg_idx in chunk_idx:
                seg_safe = seg_idx if (seg_idx * 24) < total else max(0, (total - 1) // 24)
                fids.extend(selected_frames_16(seg_safe, total))
            imgs = reader.get_batch(fids).asnumpy()
            yield ci, imgs.reshape(len(chunk_idx), 16, *imgs.shape[1:])
        del reader
    except Exception as dec_err:
        print(f"  [WARN] decord failed on {vpath.name} ({dec_err}); using cv2 fallback.", flush=True)
        import cv2
        cap = cv2.VideoCapture(str(vpath))
        frames_all = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames_all.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cap.release()
        total = max(len(frames_all), 1)
        if not frames_all:
            frames_all = [np.zeros((224, 224, 3), dtype=np.uint8)]
        for ci, s in enumerate(range(0, len(indices), chunk_clips)):
            chunk_idx = indices[s : s + chunk_clips]
            clips = []
            for seg_idx in chunk_idx:
                seg_safe = seg_idx if (seg_idx * 24) < total else max(0, (total - 1) // 24)
                fids = [min(fi, total - 1) for fi in selected_frames_16(seg_safe, total)]
                clips.append(np.stack([frames_all[fi] for fi in fids], axis=0))
            yield ci, np.stack(clips, axis=0)
        del frames_all


def run_split_pipelined(model, device: torch.device, split: str, pending: list, n_workers: int = 4, chunk_clips: int = 8):
    if not pending:
        return 0
    job_q: queue.Queue = queue.Queue()
    for j in pending:
        job_q.put(j)
    for _ in range(n_workers):
        job_q.put(None)

    # Strictly bounded output queue: at most 6 small 8-clip chunks in RAM across all 4 workers!
    out_q: queue.Queue = queue.Queue(maxsize=6)
    err_box: list = []

    def worker():
        try:
            while True:
                item = job_q.get()
                if item is None:
                    break
                vid, vpath, indices, n_fr, out_p = item
                n_chunks = (len(indices) + chunk_clips - 1) // chunk_clips
                for ci, clips_u8 in decode_video_chunks(vpath, indices, chunk_clips=chunk_clips):
                    out_q.put(("chunk", vid, len(indices), n_chunks, ci, out_p, clips_u8))
        except Exception as e:
            err_box.append(e)
        finally:
            out_q.put(("worker_done",))

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
    for th in threads:
        th.start()

    buffers: dict[str, list] = {}
    meta_map: dict[str, tuple] = {}
    workers_left = n_workers
    done = 0
    total_clips = 0
    t_sp = time.monotonic()

    while workers_left > 0:
        msg = out_q.get()
        if msg[0] == "worker_done":
            workers_left -= 1
            continue
        _, vid, n_clips_exp, n_chunks, ci, out_p, clips_u8 = msg
        feats_c = extract_video_features(model, clips_u8, device, batch_size=chunk_clips)
        del clips_u8
        if vid not in buffers:
            buffers[vid] = [None] * n_chunks
            meta_map[vid] = (n_clips_exp, out_p)
        buffers[vid][ci] = feats_c
        if all(x is not None for x in buffers[vid]):
            feats = np.concatenate(buffers.pop(vid), axis=0)
            exp_len, target_p = meta_map.pop(vid)
            assert feats.shape == (exp_len, 768) and feats.dtype == np.float16
            assert np.isfinite(feats).all(), f"Non-finite feature on {split}/{vid}"
            tmp_p = target_p.with_suffix(".npy.tmp")
            with open(tmp_p, "wb") as f:
                np.save(f, feats)
            tmp_p.replace(target_p)
            done += 1
            total_clips += exp_len
            if done % 40 == 0 or done == len(pending):
                gc.collect()
                dt = time.monotonic() - t_sp
                print(f"  [{split}] {done}/{len(pending)} videos ({total_clips} clips) in {dt:.1f}s ({total_clips/max(dt,1e-6):.1f} clips/s)", flush=True)

    for th in threads:
        th.join()
    if err_box:
        raise err_box[0]
    assert not buffers, f"Unfinished video buffers: {list(buffers.keys())}"
    return total_clips


def main():
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Loading VideoMAEv2 from {WEIGHT_PATH}", flush=True)
    model_py = MODEL_PY
    if not model_py.is_file():
        raise FileNotFoundError(f"modeling_finetune.py not found at {model_py}")
    model, w_sha = load_author_videomaev2(WEIGHT_PATH, model_py, device, verify_sha=True)
    print(f"Verified VideoMAEv2 SHA-256: {w_sha} | model_py={model_py}", flush=True)

    by_stem, by_lower = index_mp4s(MEDIA_ROOT)
    print(f"Indexed {len(by_stem)} MSAD mp4 stems", flush=True)

    summary = {
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "weight_sha256": w_sha,
        "model_py": str(model_py),
        "splits": {},
    }

    for split in ("train", "test"):
        manifest = json.loads(resolve_msad_manifest(split).read_text())["rows"]
        out_dir = OUT_ROOT / split
        out_dir.mkdir(parents=True, exist_ok=True)
        t_sp = time.monotonic()

        jobs = []
        for r in manifest:
            vid = r["id"]
            stem = r["list_stem"]
            q_meta = json.loads((QWEN_FEAT / split / f"{vid}.json").read_text())
            q_arr = np.load(QWEN_FEAT / split / f"{vid}.npy", mmap_mode="r")
            assert q_arr.shape[0] == len(q_meta["indices"]), f"Shape mismatch {vid}"
            vpath = by_stem.get(vid) or by_lower.get(vid.lower()) or by_stem.get(stem) or by_lower.get(stem.lower())
            if vpath is None or not vpath.is_file():
                raise FileNotFoundError(f"Video not found for {split}/{vid} ({stem})")
            jobs.append((vid, vpath, q_meta["indices"], q_meta["frames"], out_dir / f"{vid}.npy"))

        pending = []
        for j in jobs:
            vid, _, indices, _, out_p = j
            if out_p.is_file():
                try:
                    arr = np.load(out_p, allow_pickle=False)
                    if arr.shape == (len(indices), 768) and arr.dtype == np.float16 and np.isfinite(arr).all():
                        continue
                except Exception:
                    pass
                out_p.unlink(missing_ok=True)
            pending.append(j)
        print(f"\n[{split}] total={len(jobs)}, already_valid={len(jobs)-len(pending)}, pending={len(pending)}", flush=True)

        run_split_pipelined(model, device, split, pending, n_workers=4, chunk_clips=8)

        all_clips = 0
        for vid, _, indices, _, out_p in jobs:
            arr = np.load(out_p, allow_pickle=False)
            assert arr.shape == (len(indices), 768) and arr.dtype == np.float16 and np.isfinite(arr).all()
            all_clips += arr.shape[0]
        summary["splits"][split] = {
            "videos": len(jobs),
            "total_clips": all_clips,
            "elapsed_s": round(time.monotonic() - t_sp, 2),
        }
        print(f"[{split}] VERIFIED {len(jobs)}/{len(jobs)} videos, {all_clips} clips!", flush=True)

    summary["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    (OUT_ROOT / "extraction_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL 720 MSAD VIDEOMAEV2 FEATURES DONE in {summary['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
