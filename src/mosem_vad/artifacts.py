"""Locate locally stored checkpoints and archived evaluation artifacts."""

from __future__ import annotations

import os
from pathlib import Path


def artifact_root(source_root: Path) -> Path:
    configured = os.environ.get("MOSEM_ARTIFACTS")
    if configured:
        return Path(configured).expanduser().resolve()
    return source_root.resolve().parent / "artifacts"


def results_root(source_root: Path) -> Path:
    """Locate archived results inside the repository first, falling back to sibling artifacts."""
    configured = os.environ.get("MOSEM_ARTIFACTS")
    if configured:
        base = Path(configured).expanduser().resolve()
        return base / "results" if (base / "results").is_dir() else base
    local = source_root.resolve() / "results"
    if local.is_dir():
        return local
    return artifact_root(source_root) / "results"


def checkpoints_root(source_root: Path) -> Path:
    """Locate checkpoints inside the code tree first, falling back to sibling artifacts."""
    configured = os.environ.get("MOSEM_CHECKPOINTS")
    if configured:
        return Path(configured).expanduser().resolve()
    local = source_root.resolve() / "checkpoints"
    if local.is_dir():
        return local
    return artifact_root(source_root) / "checkpoints"
