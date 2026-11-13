"""Self-contained Cyto-DINO ViT-L/16 construction and checkpoint loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from dinov3.models.vision_transformer import vit_large


def build_backbone(*, image_size: int = 224) -> nn.Module:
    """Build the exact ViT-L/16 architecture used by CELIA."""
    return vit_large(
        patch_size=16,
        img_size=image_size,
        layerscale_init=1.0e-5,
        norm_layer="layernorm",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        qkv_bias=True,
        n_storage_tokens=0,
        pos_embed_rope_base=100.0,
        pos_embed_rope_normalize_coords="separate",
    )


def extract_backbone_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must be a state dictionary or contain a backbone state dictionary")
    state = checkpoint.get("teacher", checkpoint.get("model", checkpoint.get("backbone", checkpoint)))
    if not isinstance(state, dict):
        raise TypeError("checkpoint does not contain a usable state dictionary")
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        key = key.removeprefix("module.").removeprefix("backbone.")
        if not any(part in key for part in ("dino_head", "ibot_head", "dino_loss", "ibot_patch_loss")):
            cleaned[key] = value
    return cleaned


def load_backbone(checkpoint_path: str | Path, *, image_size: int = 224) -> nn.Module:
    """Load the released visual backbone without importing the upstream repository."""
    model = build_backbone(image_size=image_size)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(extract_backbone_state(checkpoint), strict=False)
    if incompatible.unexpected_keys or incompatible.missing_keys:
        raise RuntimeError(
            "visual checkpoint mismatch: "
            f"missing={incompatible.missing_keys[:20]}, unexpected={incompatible.unexpected_keys[:20]}"
        )
    model.eval().requires_grad_(False)
    return model
