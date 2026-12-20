#!/usr/bin/env python3
"""Independently extract MoSem-VAD Bank D and 6-primitive Bank G pure-text priors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from mosem_vad.backbones import FrozenMLLMExtractor

# Minimal 1+1 generic contrast used exclusively by training-only layer selection (Eq. 4).
BANK_D_ABNORMAL = "An abnormal event happens suddenly."
BANK_D_NORMAL = "An ordinary event proceeds normally."

# Taxonomy-independent 6-primitive action-state bank (24 abnormal / 24 normal phrases, Eq. 13).
BANK_G_ABNORMAL = (
    ("people in physical confrontation", "striking motions", "people struggling", "an aggressive brawl"),
    ("a weapon threat", "a shooting event", "a stabbing event", "a dangerous physical attack"),
    ("visible flames", "dense smoke", "a sudden explosion", "burning debris"),
    ("a vehicle collision", "a crash impact", "an overturned vehicle", "a vehicle suddenly skidding"),
    ("a crowd in panic", "people suddenly running away", "a chaotic stampede", "a crowd abruptly scattering"),
    ("a forced entry", "deliberate property damage", "unauthorized tampering", "unusual removal of an object"),
)
BANK_G_NORMAL = (
    ("people conversing calmly", "relaxed gestures", "people passing without confrontation", "a calm gathering"),
    ("people standing at ease", "people moving without threat", "ordinary interaction", "a peaceful activity"),
    ("a clear ordinary scene", "calm surroundings", "unchanged background", "ordinary objects at rest"),
    ("vehicles moving steadily", "traffic flowing normally", "a parked vehicle", "safe slow driving"),
    ("people strolling", "a calm crowd", "ordinary pedestrian movement", "people waiting in place"),
    ("an open entry used normally", "objects handled routinely", "a quiet doorway", "an undisturbed object"),
)

BACKBONE_MAP = {
    "qwen": ("qwen2.5-vl-7b", (3, 10, 17, 24)),
    "internvl3": ("internvl3-8b", (3, 10, 17, 24)),
    "internvl25": ("internvl2.5-8b", (3, 11, 16, 18, 20, 24, 27, 28)),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_priors(
    backbone_short: str,
    model_path: str | None,
    output_dir: Path,
    device: str = "cuda",
) -> dict:
    registry_key, layers = BACKBONE_MAP[backbone_short]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)

    encoder = FrozenMLLMExtractor(
        registry_key,
        model_path=model_path,
        layers=list(layers),
        device=device,
        early_stop=True,
    )
    text = encoder.extract_text_priors(
        [BANK_D_ABNORMAL, *sum(BANK_G_ABNORMAL, ())],
        [BANK_D_NORMAL, *sum(BANK_G_NORMAL, ())],
    )
    if text["layers"] != list(layers):
        raise RuntimeError(f"Expected layers {list(layers)}, got {text['layers']}")

    a = torch.nn.functional.layer_norm(text["P_anom_raw"], (text["hidden_dim"],))
    n = torch.nn.functional.layer_norm(text["P_norm_raw"], (text["hidden_dim"],))
    bank_d = torch.nn.functional.normalize(a[0] - n[0], dim=-1)
    bank_g = (
        a[1:].reshape(6, 4, len(layers), -1).mean(1)
        - n[1:].reshape(6, 4, len(layers), -1).mean(1)
    ).transpose(0, 1).contiguous()
    bank_g = torch.nn.functional.normalize(bank_g, dim=-1)
    if not (torch.isfinite(bank_d).all() and torch.isfinite(bank_g).all()):
        raise RuntimeError("Non-finite prior tensor encountered.")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_pt = output_dir / f"generic_priors_{backbone_short}.pt"
    tmp_pt = out_pt.with_suffix(".pt.partial")
    torch.save({"layers": list(layers), "D": bank_d.cpu(), "G": bank_g.cpu()}, tmp_pt)
    tmp_pt.replace(out_pt)

    cfg_sha = None
    if model_path:
        cfg = Path(model_path) / "config.json"
        if cfg.is_file():
            cfg_sha = sha256_file(cfg)

    receipt = {
        "backbone": registry_key,
        "backbone_short": backbone_short,
        "layers": list(layers),
        "source_model_config_sha256": cfg_sha,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "sentences": {
            "D": [BANK_D_ABNORMAL, BANK_D_NORMAL],
            "G_abnormal": [list(group) for group in BANK_G_ABNORMAL],
            "G_normal": [list(group) for group in BANK_G_NORMAL],
        },
        "D_shape": list(bank_d.shape),
        "G_shape": list(bank_g.shape),
        "D_tensor_sha256": hashlib.sha256(bank_d.cpu().contiguous().numpy().tobytes()).hexdigest(),
        "G_tensor_sha256": hashlib.sha256(bank_g.cpu().contiguous().numpy().tobytes()).hexdigest(),
        "pt_sha256": sha256_file(out_pt),
    }
    (output_dir / f"generic_priors_{backbone_short}_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=tuple(BACKBONE_MAP))
    parser.add_argument("--model-path", default=None, help="Local model directory (or HF repo ID).")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "checkpoints" / "priors")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    receipt = extract_priors(args.backbone, args.model_path, args.output_dir, device=args.device)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
