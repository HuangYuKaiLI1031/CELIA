"""Stable public loading functions for both released multimodal models."""
from __future__ import annotations

from pathlib import Path

import torch


def _validate_adapter_state(model, state, required_prefixes: tuple[str, ...], name: str, required_substrings: tuple[str, ...] = ()) -> None:
    model_state = model.state_dict()
    required = {key for key in model_state if key.startswith(required_prefixes) or any(part in key for part in required_substrings)}
    missing = sorted(required - set(state))
    if missing:
        raise RuntimeError(f"missing required {name} keys: {missing[:20]}")
    for key in sorted(required):
        value = state[key]
        if value.shape != model_state[key].shape:
            raise RuntimeError(f"shape mismatch for {key}: {tuple(value.shape)} != {tuple(model_state[key].shape)}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise RuntimeError(f"non-finite values in {key}")


def _root(value: str | Path | None) -> Path:
    root = Path(value) if value is not None else Path(__file__).resolve().parents[2]
    return root.resolve()


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto" or requested.startswith("npu"):
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            if requested.startswith("npu"):
                raise
    if requested == "auto":
        if hasattr(torch, "npu") and torch.npu.is_available():
            requested = "npu:0"
        elif torch.cuda.is_available():
            requested = "cuda:0"
        else:
            requested = "cpu"
    elif requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {requested!r}, but CUDA is unavailable")
    elif requested.startswith("npu") and not (hasattr(torch, "npu") and torch.npu.is_available()):
        raise RuntimeError(f"requested device {requested!r}, but NPU is unavailable")
    elif not (requested == "cpu" or requested.startswith(("cuda", "npu"))):
        raise ValueError(f"unsupported device: {requested!r}")
    return torch.device(requested)


def load_alignment_model(release_root: str | Path | None = None, device: str = "auto"):
    """Return ``(model, tokenizer)`` for released CELIA alignment inference."""
    from multimodal.model import build_model_and_tokenizer

    root = _root(release_root)
    target = resolve_device(device)
    config = {
        "data": {},
        "model": {
            "vision_checkpoint": str(root / "weights/CELIA_visual.pth"),
            "freeze_vision_backbone": True,
            "embed_dim": 512,
            "text_model_path": str(root / "base_models/pubmedbert"),
            "text_pooling": "masked_mean",
            # The archived CELIA oracle50 zero-shot/retrieval results were
            # generated with a 96-token text limit.
            "text_max_length": 96,
            "freeze_text_model": False,
            "freeze_text_layers": 12,
        },
        "loss": {},
    }
    model, tokenizer = build_model_and_tokenizer(config, target)
    state = torch.load(root / "weights/CELIA_alignment.pth", map_location="cpu", weights_only=True)
    _validate_adapter_state(model, state, ("visual_model.head.", "text_model.norm.", "text_model.projection.", "logit_scale"), "alignment adapter")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"unexpected CELIA alignment keys: {incompatible.unexpected_keys[:20]}")
    return model.to(target).eval(), tokenizer


def load_vqa_model(
    release_root: str | Path | None = None, device: str = "auto", *,
    language_model_path: str | Path | None = None,
):
    """Return ``(model, tokenizer)`` for released CELIA VQA inference."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from multimodal.vqa.model import CytoVQA, LoRALinear, build_vision, inject_lora

    root = _root(release_root)
    target = resolve_device(device)
    language_path = Path(language_model_path) if language_model_path is not None else root / "base_models/qwen2.5-3b"
    tokenizer = AutoTokenizer.from_pretrained(language_path, local_files_only=True)
    dtype = torch.bfloat16 if target.type in {"cuda", "npu"} else torch.float32
    language = AutoModelForCausalLM.from_pretrained(
        language_path, local_files_only=True, torch_dtype=dtype, trust_remote_code=False
    )
    language.requires_grad_(False)
    inject_lora(language, rank=16, alpha=32, dropout=0.05)
    for module in language.modules():
        if isinstance(module, LoRALinear):
            module.lora_a.to(dtype=dtype); module.lora_b.to(dtype=dtype)
    vision, vision_dim = build_vision("celia", str(root / "weights/CELIA_visual.pth"))
    model = CytoVQA(vision, vision_dim, language, projector_hidden=2048)
    model.projector.to(dtype=dtype)
    state = torch.load(root / "weights/CELIA_vqa.pth", map_location="cpu", weights_only=True)
    _validate_adapter_state(model, state, ("projector.",), "VQA adapter", (".lora_a.", ".lora_b."))
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"unexpected VQA checkpoint keys: {incompatible.unexpected_keys[:20]}")
    model = model.to(target).eval()
    model.runtime_dtypes = {
        "language_embedding": str(model.language_model.get_input_embeddings().weight.dtype),
        "projector": str(model.projector[0].weight.dtype),
        "lora": str(next(module.lora_a.weight for module in model.language_model.modules() if isinstance(module, LoRALinear)).dtype),
    }
    return model, tokenizer
