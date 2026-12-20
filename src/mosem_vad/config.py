"""Locked unified hyperparameters and frozen MLLM backbone specifications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


DEFAULT_NEUTRAL_PROMPT = "Describe the video and answer: is there any anomaly?"


@dataclass(frozen=True)
class BackboneSpec:
    """Architecture metadata, Early-Stop tap, and canonical probing layer sets."""

    name: str
    hf_repo: str
    llm_family: str
    num_llm_layers: int
    hidden_dim: int
    extract_layers: Tuple[int, ...]
    early_stop_layer: int
    peak_semantic_layer: int
    peak_semantic_index: int
    image_size: Tuple[int, int]
    layer_specs: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    legacy_extract_layers: Tuple[int, ...] = ()
    zero_train_layers: Tuple[int, ...] = ()


BACKBONE_REGISTRY: Dict[str, BackboneSpec] = {
    "qwen2.5-vl-7b": BackboneSpec(
        name="Qwen2.5-VL-7B",
        hf_repo="Qwen/Qwen2.5-VL-7B-Instruct",
        llm_family="Qwen2.5-7B",
        num_llm_layers=28,
        hidden_dim=3584,
        extract_layers=(3, 10, 17, 24),
        early_stop_layer=24,
        peak_semantic_layer=24,
        peak_semantic_index=3,
        image_size=(392, 224),
        layer_specs={
            "L24": (3,),
            "R5_17_24": (2, 3),
            "Canon4_3_10_17_24": (0, 1, 2, 3),
        },
        legacy_extract_layers=(3, 10, 14, 17, 21, 24),
        zero_train_layers=(17, 24),
    ),
    "internvl3-8b": BackboneSpec(
        name="InternVL3-8B",
        hf_repo="OpenGVLab/InternVL3-8B",
        llm_family="Qwen2.5-7B",
        num_llm_layers=28,
        hidden_dim=3584,
        extract_layers=(3, 10, 14, 17, 21, 24),
        early_stop_layer=24,
        peak_semantic_layer=24,
        peak_semantic_index=5,
        image_size=(448, 448),
        layer_specs={
            "L24": (5,),
            "R5_17_24": (3, 5),
            "Canon4_3_10_17_24": (0, 1, 3, 5),
        },
        legacy_extract_layers=(3, 10, 17, 24),
        zero_train_layers=(17, 24),
    ),
    "internvl2.5-8b": BackboneSpec(
        name="InternVL2.5-8B",
        hf_repo="OpenGVLab/InternVL2_5-8B",
        llm_family="InternLM2.5-7B",
        num_llm_layers=32,
        hidden_dim=4096,
        extract_layers=(3, 11, 16, 18, 20, 24, 27, 28),
        early_stop_layer=28,
        peak_semantic_layer=16,
        peak_semantic_index=2,
        image_size=(448, 448),
        layer_specs={
            "Sem4_16_18_20_24": (2, 3, 4, 5),
            "L16": (2,),
            "Canon4_3_11_20_28": (0, 1, 4, 7),
        },
        zero_train_layers=(16,),
    ),
}
