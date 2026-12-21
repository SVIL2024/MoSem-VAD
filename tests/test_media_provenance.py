"""CPU coverage for shared frame ordering, source hashes and old motion receipts."""
import hashlib
import json
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from scripts import extract_features as semantic
from scripts import extract_videomaev2 as motion
from scripts.run_ms_asymlasp import load_aligned_features


def write_image(path, value):
    Image.new("RGB", (4, 3), (value,) * 3).save(path)


def test_frame_files_and_decoding_are_aligned(tmp_path):
    expected = hashlib.sha256()
    for i in range(27):
        path = tmp_path / (f"{i:03}" + (".jpg", ".JpEg", ".PNG")[i % 3])
        write_image(path, i)
        expected.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    (tmp_path / "notes.txt").write_text("ignored")
    (tmp_path / "folder.jpg").mkdir()
    assert semantic.media_sha256(tmp_path) == motion.source_hash(tmp_path) == expected.hexdigest()
    count, _, sem_idx, clips = semantic.decode_video_segments(tmp_path, frames_per_segment=16)
    mot_idx, batches = motion.decode_clip_batches(tmp_path, batch_size=1)
    assert count == 27 and sem_idx == mot_idx == [0, 1]
    np.testing.assert_array_equal(np.stack(clips), np.concatenate(list(batches)))
    write_image(tmp_path / "002.PNG", 99)
    assert motion.source_hash(tmp_path) != expected.hexdigest()
    assert motion.source_hash(tmp_path) == semantic.media_sha256(tmp_path)


def test_video_hash_is_unchanged_and_empty_directories_fail(tmp_path):
    video = tmp_path / "fixture.mp4"
    video.write_bytes(b"fixture")
    expected = hashlib.sha256(video.read_bytes()).hexdigest()
    assert semantic.media_sha256(video) == motion.source_hash(video) == expected
    with pytest.raises(ValueError, match="No image frames"):
        motion.source_hash(tmp_path)


@pytest.fixture
def old_cache(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    write_image(frames / "0.jpg", 5)
    frame_sha = hashlib.sha256((frames / "0.jpg").read_bytes()).hexdigest()
    old_sha = hashlib.sha256(b"0.jpg\0" + frame_sha.encode("ascii") + b"\n").hexdigest()
    row = {"id": "test", "video_path": str(frames)}
    (tmp_path / "manifest.json").write_text(json.dumps([row]))
    np.save(tmp_path / "test.npy", np.ones((1, 768), dtype=np.float16))
    receipt = {
        "id": "test", "split": "test", "max_windows": None, "clip_indices": [0],
        "weight_sha256": motion.OFFICIAL_WEIGHT_SHA256, "source_sha256": old_sha,
        "feature_sha256": hashlib.sha256((tmp_path / "test.npy").read_bytes()).hexdigest(),
        "author_code_sha256": motion.OFFICIAL_AUTHOR_CODE_SHA256,
        "attention_backend": "stage4_sdpa", "precision": "float32", "torch_version": str(torch.__version__),
        "transform": "uint8_div255_bilinear_224_no_imagenet_norm",
        "clip_size": 24, "sampled_frames": 16, "batch_size": 16,
    }
    meta = tmp_path / "test.meta.json"
    meta.write_text(json.dumps(receipt))
    return row, meta


def test_upgrade_is_idempotent_and_restores_strict_source_comparison(tmp_path, old_cache, monkeypatch):
    _, meta = old_cache
    sem, mot = tmp_path / "semantic.npy", tmp_path / "test.npy"
    np.save(sem, np.ones((1, 4)))
    original = mot.read_bytes()
    canonical = semantic.media_sha256(tmp_path / "frames")
    sem.with_suffix(".json").write_text(json.dumps({"indices": [0], "source_sha256": canonical}))
    with pytest.raises(ValueError, match="source content differs"):
        load_aligned_features(sem, mot)
    old_sha = json.loads(meta.read_text())["source_sha256"]
    monkeypatch.setattr(sys, "argv", ["extract_videomaev2.py", "--manifest", str(tmp_path / "manifest.json"),
                                      "--out-dir", str(tmp_path), "--upgrade-jpg-receipts-only"])
    motion.main()
    upgraded = json.loads(meta.read_text())
    assert upgraded["source_sha256"] == canonical
    assert upgraded["legacy_jpg_source_sha256"] == old_sha
    before = meta.stat().st_mtime_ns
    motion.main()
    assert meta.stat().st_mtime_ns == before and mot.read_bytes() == original
    load_aligned_features(sem, mot)
    write_image(tmp_path / "frames/0.jpg", 128)
    changed = semantic.media_sha256(tmp_path / "frames")
    sem.with_suffix(".json").write_text(json.dumps({"indices": [0], "source_sha256": changed}))
    with pytest.raises(ValueError, match="source content differs"):
        load_aligned_features(sem, mot)


@pytest.mark.parametrize("change", ["frame", "mixed", "feature", "contract", "indices"])
def test_unverifiable_legacy_receipts_cannot_be_upgraded(tmp_path, old_cache, change):
    row, meta = old_cache
    if change == "frame":
        write_image(tmp_path / "frames/0.jpg", 33)
    elif change == "mixed":
        write_image(tmp_path / "frames/1.png", 18)
    elif change == "feature":
        np.save(tmp_path / "test.npy", np.zeros((1, 768), dtype=np.float16))
    else:
        receipt = json.loads(meta.read_text())
        receipt.update({"weight_sha256": "other"} if change == "contract" else {"clip_indices": [1]})
        meta.write_text(json.dumps(receipt))
    before = meta.read_bytes()
    with pytest.raises(ValueError):
        motion.upgrade_jpg_receipt(row, tmp_path, "test")
    assert meta.read_bytes() == before


def test_regular_extraction_reuses_verified_legacy_cache_and_reextracts_mixed_frames(tmp_path, old_cache, monkeypatch):
    _, meta = old_cache
    weights = tmp_path / "weights.pth"
    weights.touch()
    monkeypatch.setattr(sys, "argv", ["extract_videomaev2.py", "--manifest", str(tmp_path / "manifest.json"),
                                      "--out-dir", str(tmp_path), "--device", "cpu", "--model-path", str(weights),
                                      "--author-model-py", "dummy.py"])
    monkeypatch.setattr(motion, "load_author_videomaev2", lambda *a, **kw: (None, motion.OFFICIAL_WEIGHT_SHA256))
    monkeypatch.setattr(motion, "author_code_sha256", lambda *a: motion.OFFICIAL_AUTHOR_CODE_SHA256)
    calls = []

    def extract(_model, clips, *_args):
        calls.append(clips)
        return np.ones((len(clips), 768), dtype=np.float16)

    monkeypatch.setattr(motion, "extract_video_features", extract)
    old = meta.read_bytes()
    motion.main()
    assert not calls and json.loads(meta.read_text())["source_sha256"] == semantic.media_sha256(tmp_path / "frames")
    meta.write_bytes(old)
    write_image(tmp_path / "frames/1.png", 46)
    motion.main()
    assert len(calls) == 1 and calls[0][0, 1, 0, 0, 0] == 46
    assert json.loads(meta.read_text())["source_sha256"] == semantic.media_sha256(tmp_path / "frames")
