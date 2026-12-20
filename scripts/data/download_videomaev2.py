#!/usr/bin/env python3
"""Download and SHA-256 verify the pinned VideoMAEv2-Base backbone weight."""
from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "checkpoints" / "backbones" / "videomaev2" / "vit_b_k710_dl_from_giant.pth"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
PINNED_URL = (
    f"{HF_ENDPOINT}/OpenGVLab/VideoMAE2/resolve/"
    "706cc172d65ebd4dedbee3f9c0183a93df9fa125/distill/vit_b_k710_dl_from_giant.pth"
)
PINNED_SHA256 = "8141a6955e0700d11bf15928fe6d61e5cfe482606fed8cfdddb1b922c0fd88ec"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--url", default=PINNED_URL)
    args = parser.parse_args()

    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        digest = sha256_file(out)
        if digest == PINNED_SHA256:
            print(f"Already present and verified: {out} ({digest})")
            return
        print(f"Existing file checksum mismatch ({digest}); re-downloading...")

    tmp = out.with_suffix(".pth.part")
    print(f"Downloading VideoMAEv2-Base from {args.url} -> {out}")
    urllib.request.urlretrieve(args.url, tmp)
    digest = sha256_file(tmp)
    if digest != PINNED_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch: expected {PINNED_SHA256}, got {digest}")
    tmp.replace(out)
    print(f"Verified VideoMAEv2-Base weight: {out} (SHA-256 {digest})")


if __name__ == "__main__":
    main()
