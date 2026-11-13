"""LLaVA-style frozen ViT + projector + Qwen model with mergeable LoRA."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from cyto_runtime.backbone import load_backbone


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base = self.base(inputs)
        adapter_dtype = self.lora_a.weight.dtype
        adapter = self.lora_b(self.lora_a(self.dropout(inputs).to(adapter_dtype))) * self.scale
        return base + adapter.to(base.dtype)


def inject_lora(model: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, rank, alpha, dropout))
                replaced.append(f"{name}.{child_name}".lstrip("."))
    if not replaced:
        raise RuntimeError("No Qwen linear layers were replaced by LoRA")
    return replaced


class VisionTokens(nn.Module):
    def __init__(self, backbone: nn.Module, kind: str) -> None:
        super().__init__()
        self.backbone = backbone
        self.kind = kind

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features(images)
        if isinstance(features, dict):
            if "x_norm_patchtokens" in features:
                return features["x_norm_patchtokens"]
            if "x_prenorm" in features:
                return features["x_prenorm"][:, 1:]
        if torch.is_tensor(features) and features.ndim == 3:
            return features[:, 1:]
        raise RuntimeError(f"Unsupported {self.kind} forward_features output")


def _load_state(path: str) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = (
        checkpoint.get("teacher", checkpoint.get("model", checkpoint.get("backbone", checkpoint)))
        if isinstance(checkpoint, dict)
        else checkpoint
    )
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint {path} is not a state dict")
    return {key.removeprefix("module.").removeprefix("backbone."): value for key, value in state.items() if torch.is_tensor(value)}


def build_vision(kind: str, checkpoint: str, architecture_config: str | None = None) -> tuple[VisionTokens, int]:
    if kind == "celia":
        backbone = load_backbone(checkpoint)
    else:
        raise ValueError(f"This release contains only the CELIA visual encoder, got vision_kind={kind!r}")
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    return VisionTokens(backbone, kind), int(backbone.embed_dim)


class CytoVQA(nn.Module):
    def __init__(self, vision: VisionTokens, vision_dim: int, language_model: nn.Module, projector_hidden: int) -> None:
        super().__init__()
        self.vision = vision
        self.language_model = language_model
        language_dim = int(language_model.config.hidden_size)
        self.projector = nn.Sequential(
            nn.Linear(vision_dim, projector_hidden),
            nn.GELU(),
            nn.Linear(projector_hidden, language_dim),
        )

    def forward(
        self,
        images: torch.Tensor,
        prefix_ids: torch.Tensor,
        suffix_ids: torch.Tensor,
        suffix_labels: torch.Tensor,
        prefix_mask: torch.Tensor,
        suffix_mask: torch.Tensor,
    ) -> Any:
        with torch.no_grad():
            visual_tokens = self.vision(images)
        visual_tokens = visual_tokens.to(device=self.projector[0].weight.device, dtype=self.projector[0].weight.dtype)
        visual_tokens = self.projector(visual_tokens)
        return self.forward_with_visual(
            visual_tokens, prefix_ids, suffix_ids, suffix_labels, prefix_mask, suffix_mask
        )

    def forward_with_visual(
        self,
        visual_tokens: torch.Tensor,
        prefix_ids: torch.Tensor,
        suffix_ids: torch.Tensor,
        suffix_labels: torch.Tensor,
        prefix_mask: torch.Tensor,
        suffix_mask: torch.Tensor,
        compute_loss: bool = True,
    ) -> Any:
        embedding = self.language_model.get_input_embeddings()
        prefix = embedding(prefix_ids)
        suffix = embedding(suffix_ids)
        visual_tokens = visual_tokens.to(device=prefix.device, dtype=prefix.dtype)
        inputs = torch.cat((prefix, visual_tokens, suffix), dim=1)
        visual_mask = torch.ones(visual_tokens.shape[:2], dtype=prefix_mask.dtype, device=prefix_mask.device)
        attention_mask = torch.cat((prefix_mask, visual_mask, suffix_mask), dim=1)
        ignored_prefix = torch.full(prefix_ids.shape, -100, dtype=suffix_labels.dtype, device=suffix_labels.device)
        ignored_visual = torch.full(visual_tokens.shape[:2], -100, dtype=suffix_labels.dtype, device=suffix_labels.device)
        labels = torch.cat((ignored_prefix, ignored_visual, suffix_labels), dim=1) if compute_loss else None
        return self.language_model(inputs_embeds=inputs, attention_mask=attention_mask, labels=labels, use_cache=False)
