"""Source identity and frame ordering shared by both frozen encoders."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def image_frames(directory: Path) -> list[Path]:
    frames = sorted(p for p in directory.iterdir()
                    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not frames:
        raise ValueError(f"No image frames found in directory: {directory}")
    return frames


def media_hashes(path: Path) -> tuple[str, str | None]:
    """Return the semantic digest and, only for complete JPG sequences, the old motion digest.

    The old motion reader skipped JPEG/PNG frames. Never treat its subset as the
    full sequence, even if both sequences happen to contain the same clip count.
    """
    if path.is_file():
        return sha256_file(path), None
    frames = image_frames(path)
    canonical = hashlib.sha256()
    legacy = hashlib.sha256() if all(p.suffix.lower() == ".jpg" for p in frames) else None
    for frame in frames:
        prefix = frame.name.encode("utf-8") + b"\0"
        digest = sha256_file(frame)
        canonical.update(prefix + bytes.fromhex(digest))
        if legacy is not None:
            legacy.update(prefix + digest.encode("ascii") + b"\n")
    return canonical.hexdigest(), legacy.hexdigest() if legacy is not None else None


def media_sha256(path: Path) -> str:
    return media_hashes(path)[0]
