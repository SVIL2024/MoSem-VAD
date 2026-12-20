"""Portable repository-relative path resolvers for the extended P1 scripts.

All paths default to the self-contained repository layout (`results/`, `checkpoints/`,
`splits/`, `data/`, `third_party/`) and can be overridden via environment variables for
custom feature-cache or raw-video mount points.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
P1_SCRIPT_DIR = Path(__file__).resolve().parent

for _p in (
    CODE_ROOT / "src",
    CODE_ROOT / "scripts",
    CODE_ROOT / "experiments" / "benchmark",
    P1_SCRIPT_DIR,
):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from mosem_vad.artifacts import checkpoints_root, results_root  # noqa: E402

RESULTS_ROOT = results_root(CODE_ROOT)
CKPT_ROOT = checkpoints_root(CODE_ROOT)

ROUTE = Path(
    os.environ.get("MS_ASYMLASP_ROUTE")
    or os.environ.get("MOSEM_ROUTE")
    or str(CODE_ROOT / "data" / "mosem_inputs" / "benchmark")
)
STAGE4 = Path(
    os.environ.get("MS_ASYMLASP_OUTPUT")
    or str(RESULTS_ROOT / "benchmark")
)
P1_ROOT = Path(
    os.environ.get("MOSEM_P1_ROOT")
    or str(CODE_ROOT / "outputs" / "p1_experiments")
)
MSAD_ROOT = Path(
    os.environ.get("MOSEM_MSAD_ROOT")
    or str(CODE_ROOT / "data" / "msad")
)
VMAE_ROOT = Path(
    os.environ.get("MOSEM_MSAD_VMAE_ROOT")
    or str(P1_ROOT / "msad_vmae_features")
)
VMAE_WEIGHT = Path(
    os.environ.get("MOSEM_VMAE_WEIGHT")
    or str(CKPT_ROOT / "backbones" / "videomaev2" / "vit_b_k710_dl_from_giant.pth")
)
MODEL_PY = CODE_ROOT / "third_party" / "videomaev2" / "modeling_finetune.py"
SH_BLIND_VIDS = Path(
    os.environ.get("MOSEM_SH_H264_VIDEOS")
    or str(ROUTE / "reencoded_sh" / "videos" / "blind_cache")
)

MODEL_PATHS = {
    "qwen": (
        "qwen2.5-vl-7b",
        os.environ.get("MOSEM_QWEN_PATH", "Qwen/Qwen2.5-VL-7B-Instruct"),
        [1],
    ),
    "internvl3": (
        "internvl3-8b",
        os.environ.get("MOSEM_INTERNVL3_PATH", "OpenGVLab/InternVL3-8B"),
        [2, 1],
    ),
    "internvl25": (
        "internvl2.5-8b",
        os.environ.get("MOSEM_INTERNVL25_PATH", "OpenGVLab/InternVL2_5-8B"),
        [4, 1],
    ),
}

BACKBONE_LAYERS = {
    "qwen": [3, 10, 17, 24],
    "internvl3": [3, 10, 17, 24],
    "internvl25": [3, 11, 16, 18, 20, 24, 27, 28],
}


def resolve_stage4_json(name: str) -> Path:
    for cand in (STAGE4 / name, RESULTS_ROOT / "benchmark" / name):
        if cand.is_file():
            return cand
    return STAGE4 / name


def resolve_stage4_pred(cell_key: str) -> Path:
    fname = f"{cell_key}_preds.npz"
    for cand in (
        STAGE4 / "predictions" / fname,
        STAGE4 / "replay" / fname,
        RESULTS_ROOT / "benchmark" / "replay" / fname,
    ):
        if cand.is_file():
            return cand
    return STAGE4 / "predictions" / fname


def resolve_stage4_ckpt(cell_key: str) -> Path:
    fname = f"{cell_key}_ms_asymlasp.npz"
    for cand in (
        STAGE4 / "checkpoints" / fname,
        CKPT_ROOT / "ms_asymlasp" / fname,
    ):
        if cand.is_file():
            return cand
    return CKPT_ROOT / "ms_asymlasp" / fname


def resolve_priors_pt(backbone: str) -> Path:
    fname = f"generic_priors_{backbone}.pt"
    for cand in (
        CKPT_ROOT / "priors" / fname,
        ROUTE / "results" / fname,
    ):
        if cand.is_file():
            return cand
    return CKPT_ROOT / "priors" / fname


def resolve_msad_manifest(split: str) -> Path:
    fname = f"msad_{split}_manifest.json"
    for cand in (MSAD_ROOT / fname, CODE_ROOT / "splits" / fname):
        if cand.is_file():
            return cand
    return CODE_ROOT / "splits" / fname
