from __future__ import annotations

import copy
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from cyto_runtime.backbone import load_backbone


class VisionTower(nn.Module):
    """Inference-only CLS-token projection used by the released alignment model."""

    def __init__(self, backbone: nn.Module, embed_dim: int = 512) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Module()
        self.head.linear_projection = nn.Linear(int(backbone.embed_dim), embed_dim, bias=False)
        self.use_class_token = True
        self.use_patch_tokens = False
        self.patch_token_layer = 1
        self.patch_tokens_pooler_type = "mean"
        self.num_register_tokens = 0

    def get_backbone_features(self, images: torch.Tensor):
        tokens = self.backbone.get_intermediate_layers(
            images, n=self.patch_token_layer, return_class_token=True, return_extra_tokens=True
        )
        patch_tokens, class_token, register_tokens = tokens[-1]
        return class_token, patch_tokens, register_tokens

    def forward(self, images: torch.Tensor):
        class_token, patch_tokens, _ = self.get_backbone_features(images)
        return self.head.linear_projection(class_token), patch_tokens, patch_tokens

# Path used by coop_token ontology loading


class PubMedBERTTokenizer:
    def __init__(self, model_path: str, max_length: int = 128):
        from transformers import AutoTokenizer

        self.backend = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.max_length = max_length

    def tokenize(self, texts):
        return self.backend(list(texts), padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")


class PubMedBERTTextTower(nn.Module):
    def __init__(
        self,
        model_path: str,
        embed_dim: int = 512,
        pooling: str = "masked_mean",
        freeze_layers: int = 0,
        dual_head: bool = False,
        morphology_head: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(model_path, local_files_only=True, add_pooling_layer=False)
        self.pooling = pooling
        hidden = self.backbone.config.hidden_size
        self.norm = nn.LayerNorm(hidden)
        self.projection = nn.Linear(hidden, embed_dim, bias=False)
        self.dual_head = dual_head
        self.has_morphology_head = morphology_head
        if dual_head:
            self.canonical_norm = copy.deepcopy(self.norm)
            self.canonical_projection = copy.deepcopy(self.projection)
            for parameter in self.canonical_norm.parameters():
                parameter.requires_grad = False
            for parameter in self.canonical_projection.parameters():
                parameter.requires_grad = False
        if morphology_head:
            self.morphology_norm = copy.deepcopy(self.norm)
            self.morphology_projection = copy.deepcopy(self.projection)
        if freeze_layers:
            for p in self.backbone.embeddings.parameters():
                p.requires_grad = False
            for layer in self.backbone.encoder.layer[:freeze_layers]:
                for p in layer.parameters():
                    p.requires_grad = False

    def _pooled(self, tokens: dict[str, torch.Tensor]):
        output = self.backbone(**tokens).last_hidden_state
        if self.pooling == "masked_mean":
            mask = tokens["attention_mask"].unsqueeze(-1).to(output.dtype)
            pooled = (output * mask).sum(1) / mask.sum(1).clamp_min(1)
        elif self.pooling == "cls":
            pooled = output[:, 0]
        else:
            raise ValueError(f"Unsupported text pooling: {self.pooling}")
        return pooled

    @torch.no_grad()
    def encode_texts(self, tokenizer, texts, device, *, head: str = "robust"):
        tokens = tokenizer.tokenize(texts)
        tokens = {k: v.to(device) for k, v in tokens.items()}
        features = self.forward(tokens, head=head)
        return features

    def forward(self, tokens: dict[str, torch.Tensor], head: str = "robust"):
        pooled = self._pooled(tokens)
        if head == "robust":
            return self.projection(self.norm(pooled))
        if head == "canonical" and self.dual_head:
            return self.canonical_projection(self.canonical_norm(pooled))
        if head == "morphology" and self.has_morphology_head:
            return self.morphology_projection(self.morphology_norm(pooled))
        raise ValueError(f"Unsupported text head: {head}")

    def sync_canonical_from_robust(self):
        if not self.dual_head:
            return
        self.canonical_norm.load_state_dict(self.norm.state_dict())
        self.canonical_projection.load_state_dict(self.projection.state_dict())

    def sync_morphology_from_robust(self):
        if not self.has_morphology_head:
            return
        self.morphology_norm.load_state_dict(self.norm.state_dict())
        self.morphology_projection.load_state_dict(self.projection.state_dict())


class SemanticPrototypeBank(nn.Module):
    def __init__(
        self,
        base_prototypes: torch.Tensor,
        *,
        class_aware: bool = False,
        sample_conditioned: bool = False,
        sample_hidden_dim: int = 1024,
    ):
        super().__init__()
        if base_prototypes.ndim != 2:
            raise ValueError("base_prototypes must be 2-D")
        self.register_buffer("base_prototypes", F.normalize(base_prototypes.float(), dim=-1))
        self.embed_dim = int(base_prototypes.shape[-1])
        self.num_concepts = int(base_prototypes.shape[0])
        self.shared_residual = nn.Parameter(torch.zeros(self.embed_dim))
        self.class_aware = class_aware
        self.sample_conditioned = sample_conditioned
        if class_aware:
            self.class_residual = nn.Parameter(torch.zeros(self.num_concepts, self.embed_dim))
        else:
            self.register_parameter("class_residual", None)
        if sample_conditioned:
            self.sample_adapter = nn.Sequential(
                nn.Linear(self.embed_dim, sample_hidden_dim),
                nn.GELU(),
                nn.Linear(sample_hidden_dim, self.embed_dim),
            )
        else:
            self.sample_adapter = None

    def prototype_matrix(self):
        proto = self.base_prototypes + self.shared_residual.unsqueeze(0)
        if self.class_residual is not None:
            proto = proto + self.class_residual
        return F.normalize(proto, dim=-1)

    def sample_prototypes(self, concept_indices: torch.Tensor, image_features: torch.Tensor | None = None):
        proto = self.prototype_matrix()[concept_indices]
        if self.sample_adapter is not None and image_features is not None:
            proto = proto + self.sample_adapter(image_features)
        return F.normalize(proto, dim=-1)

    def sample_conditioned_all_classes(self, image_features: torch.Tensor) -> torch.Tensor:
        """CoCoOp-style inference: condition every class prototype on each image.

        Returns:
            Tensor of shape [N, C, D].
        """
        if self.sample_adapter is None:
            raise RuntimeError("sample_conditioned_all_classes requires sample_adapter")
        if image_features.ndim != 2:
            raise ValueError(f"image_features must be [N, D], got {tuple(image_features.shape)}")
        proto = self.prototype_matrix()  # [C, D]
        delta = self.sample_adapter(image_features.float())  # [N, D]
        conditioned = proto.unsqueeze(0) + delta.unsqueeze(1)
        return F.normalize(conditioned, dim=-1)

    def anchor_penalty(self) -> torch.Tensor:
        penalty = self.shared_residual.square().mean()
        if self.class_residual is not None:
            penalty = penalty + self.class_residual.square().mean()
        if self.sample_adapter is not None:
            penalty = penalty + sum(p.square().mean() for p in self.sample_adapter.parameters())
        return penalty


class CytFMImageTextModel(nn.Module):
    def __init__(
        self,
        visual_model: nn.Module,
        text_model: nn.Module,
        init_logit_scale: float = math.log(1 / 0.07),
        ssl_projector: nn.Module | None = None,
        semantic_bank: SemanticPrototypeBank | None = None,
        coop_prompt: nn.Module | None = None,
        vision_teacher_backbone: nn.Module | None = None,
    ):
        super().__init__()
        self.visual_model = visual_model
        self.text_model = text_model
        self.logit_scale = nn.Parameter(torch.tensor([init_logit_scale], dtype=torch.float32))
        self.ssl_projector = ssl_projector
        self.semantic_bank = semantic_bank
        self.coop_prompt = coop_prompt
        # Frozen SSL teacher for L_vis_keep. Not registered as a child module so it is
        # excluded from optimizers / trainable checkpoints (same pattern as CoOp text_model).
        if vision_teacher_backbone is not None:
            object.__setattr__(self, "vision_teacher_backbone", vision_teacher_backbone)
        else:
            object.__setattr__(self, "vision_teacher_backbone", None)

    def class_prototypes(self) -> torch.Tensor | None:
        """Return [C, D] class prototypes for prototype CE / zero-shot."""
        if self.coop_prompt is not None:
            return self.coop_prompt.encode_prototypes()
        if self.semantic_bank is not None:
            return self.semantic_bank.prototype_matrix()
        return None

    def backbone_cls_features(self, images: torch.Tensor, *, teacher: bool = False) -> torch.Tensor:
        """Return pre-head CLS tokens from student or frozen teacher backbone."""
        if teacher:
            backbone = self.vision_teacher_backbone
            if backbone is None:
                raise RuntimeError("vision_teacher_backbone is not configured")
            patch_token_layer = getattr(self.visual_model, "patch_token_layer", 1)
            tokens = backbone.get_intermediate_layers(
                images,
                n=patch_token_layer,
                return_class_token=True,
                return_extra_tokens=True,
            )
            return tokens[-1][1]
        class_token, _, _ = self.visual_model.get_backbone_features(images)
        return class_token

    def encode_image_with_backbone_cls(self, images: torch.Tensor):
        """Run the visual tower once and also expose its pre-head CLS token."""
        visual = self.visual_model
        class_token, patch_tokens, register_tokens = visual.get_backbone_features(images)
        image_tokens = visual.head(
            torch.cat([class_token.unsqueeze(1), register_tokens, patch_tokens], dim=1)
        )
        features = []
        if visual.use_class_token:
            features.append(image_tokens[:, 0])
        if visual.use_patch_tokens:
            projected_patches = image_tokens[:, visual.num_register_tokens + 1 :]
            if visual.patch_tokens_pooler_type == "mean":
                features.append(projected_patches.mean(dim=1))
            elif visual.patch_tokens_pooler_type == "max":
                features.append(projected_patches.max(dim=1).values)
            else:
                raise ValueError(f"Unknown patch token pooler: {visual.patch_tokens_pooler_type}")
        projected_patches = image_tokens[:, visual.num_register_tokens + 1 :]
        return torch.cat(features, dim=-1), class_token, projected_patches, patch_tokens

    def forward(self, images, text_tokens):
        image_features, backbone_cls, patch_tokens, backbone_patch_tokens = self.encode_image_with_backbone_cls(images)
        # Consumed immediately by the loss; avoids a duplicate backbone forward for
        # the first VICReg view while preserving the public forward return format.
        self._last_backbone_cls = backbone_cls
        text_features = self.text_model(text_tokens)
        # Mark prompt parameters as used in the autograd graph so DDP (find_unused=False,
        # V1-compatible) does not hang. Real prototype loss still runs in loss_fn.
        if self.training:
            if self.coop_prompt is not None and hasattr(self.coop_prompt, "ctx"):
                image_features = image_features + (self.coop_prompt.ctx.reshape(-1)[0] * 0.0)
            if self.semantic_bank is not None:
                touch = self.semantic_bank.shared_residual.reshape(-1)[0] * 0.0
                if self.semantic_bank.class_residual is not None:
                    touch = touch + self.semantic_bank.class_residual.reshape(-1)[0] * 0.0
                if self.semantic_bank.sample_adapter is not None:
                    for parameter in self.semantic_bank.sample_adapter.parameters():
                        touch = touch + parameter.reshape(-1)[0] * 0.0
                        break
                image_features = image_features + touch
        return F.normalize(image_features, dim=-1), F.normalize(text_features, dim=-1), self.logit_scale.exp(), patch_tokens, backbone_patch_tokens


def _torch_load(path, map_location="cpu", *, allow_unsafe_legacy: bool = False):
    """Load with weights_only=True by default (M008).

    Never auto-downgrades from exception-message matching. Callers must pass
    ``allow_unsafe_legacy=True`` for trusted local SSL teacher / alignment
    checkpoints that may embed non-tensor metadata.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        if not allow_unsafe_legacy:
            raise
        import warnings

        warnings.warn(
            f"SECURITY WARNING: allow_unsafe_legacy=True — loading {path} with "
            f"weights_only=False (full unpickler). Only for trusted local artifacts.",
            stacklevel=2,
        )
        return torch.load(path, map_location=map_location, weights_only=False)


def _extract_backbone_state(checkpoint: object) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("Vision checkpoint must contain a state dictionary")
    state = checkpoint.get("teacher", checkpoint.get("model", checkpoint.get("backbone", checkpoint)))
    if not isinstance(state, dict):
        raise TypeError("Vision checkpoint payload must contain a state dictionary")
    cleaned = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        key = key.removeprefix("module.").removeprefix("backbone.")
        if any(x in key for x in ["dino_head", "ibot_head", "dino_loss", "ibot_patch_loss"]):
            continue
        cleaned[key] = value
    return cleaned


def _load_concept_prompts(manifest_path: str | Path, *, text_field: str = "caption_ontology") -> tuple[list[str], dict[str, str]]:
    with Path(manifest_path).open("r", encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    prompts: dict[str, str] = {}
    for row in rows:
        concept = row.get("concept_id", "").strip()
        prompt = row.get(text_field, "").strip()
        if concept and prompt and concept not in prompts:
            prompts[concept] = prompt
    if not prompts:
        raise ValueError(f"No concept prompts found in {manifest_path}")
    concept_ids = sorted(prompts)
    return concept_ids, prompts


def build_model_and_tokenizer(config: dict, device: torch.device):
    m = config["model"]
    embed_dim = m.get("embed_dim", 512)
    backbone = load_backbone(m["vision_checkpoint"], image_size=int(m.get("image_size", 224)))
    visual = VisionTower(backbone, embed_dim)
    if m.get("freeze_vision_backbone", True):
        visual.backbone.eval()
        for parameter in visual.backbone.parameters():
            parameter.requires_grad = False
    unfreeze_blocks = int(m.get("unfreeze_vision_last_blocks", 0))
    if unfreeze_blocks:
        blocks = getattr(visual.backbone, "blocks", None)
        if blocks is None or unfreeze_blocks > len(blocks):
            raise ValueError(f"Cannot unfreeze last {unfreeze_blocks} visual blocks")
        for block in blocks[-unfreeze_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

    text = PubMedBERTTextTower(
        m["text_model_path"],
        embed_dim,
        m.get("text_pooling", "masked_mean"),
        m.get("freeze_text_layers", 0),
        m.get("dual_text_head", False),
        m.get("morphology_text_head", False),
    )
    if m.get("freeze_text_model", True):
        for parameter in text.parameters():
            parameter.requires_grad = False
        text.eval()
    text = text.to(device)

    ssl_projector = None
    if m.get("visual_ssl_projector", False):
        hidden = int(getattr(backbone, "embed_dim"))
        ssl_dim = int(m.get("visual_ssl_projector_dim", 512))
        ssl_hidden = int(m.get("visual_ssl_projector_hidden_dim", 2048))
        ssl_projector = nn.Sequential(nn.Linear(hidden, ssl_hidden), nn.LayerNorm(ssl_hidden), nn.GELU(), nn.Linear(ssl_hidden, ssl_dim))

    semantic_bank = None
    coop_prompt = None
    prompt_mode = m.get("semantic_prompt_mode", "none")
    tokenizer_probe = PubMedBERTTokenizer(m["text_model_path"], m.get("text_max_length", 128))
    if prompt_mode == "coop_token":
        from .coop import CoOpPromptLearner

        concept_ids, concept_prompts = _load_concept_prompts(
            config["data"]["train_manifest"], text_field=config["data"].get("prototype_text_field", "caption_ontology")
        )
        # Prefer short preferred names for CoOp class tokens when available.
        class_names = []
        ontology_path = config.get("data", {}).get("ontology_path")
        name_map = {}
        if ontology_path and Path(ontology_path).is_file():
            import json

            for entry in json.loads(Path(ontology_path).read_text(encoding="utf8")):
                name_map[entry["concept_id"]] = entry.get("preferred_name_en") or entry.get("preferred_name")
        for concept in concept_ids:
            class_names.append(name_map.get(concept) or concept_prompts[concept][:80])
        coop_prompt = CoOpPromptLearner(
            text,
            tokenizer_probe,
            class_names,
            n_ctx=int(m.get("coop_n_ctx", 16)),
            ctx_init=m.get("coop_ctx_init", "a photo of a"),
        )
        coop_prompt.concept_ids = list(concept_ids)
    elif prompt_mode != "none":
        concept_ids, concept_prompts = _load_concept_prompts(
            config["data"]["train_manifest"], text_field=config["data"].get("prototype_text_field", "caption_ontology")
        )
        prompt_texts = [concept_prompts[c] for c in concept_ids]
        with torch.no_grad():
            base_prototypes = text.encode_texts(
                tokenizer_probe, prompt_texts, device, head=m.get("prototype_text_head", "robust")
            )
        semantic_bank = SemanticPrototypeBank(
            base_prototypes,
            class_aware=m.get("class_aware_prompt", False),
            sample_conditioned=m.get("sample_conditioned_prompt", False),
            sample_hidden_dim=m.get("sample_conditioned_hidden_dim", 1024),
        )
        # Persist train concept order for residual alignment at export/eval time.
        semantic_bank.concept_ids = list(concept_ids)
        if not m.get("train_shared_prompt", True):
            semantic_bank.shared_residual.requires_grad = False
        if semantic_bank.class_residual is not None and not m.get("train_class_prompt", True):
            semantic_bank.class_residual.requires_grad = False
        if semantic_bank.sample_adapter is not None and not m.get("train_sample_prompt", True):
            for parameter in semantic_bank.sample_adapter.parameters():
                parameter.requires_grad = False

    vision_teacher_backbone = None
    need_vis_keep = float(config.get("loss", {}).get("vis_keep_weight", 0.0)) > 0
    if need_vis_keep or m.get("use_vision_teacher", False):
        import copy

        vision_teacher_backbone = copy.deepcopy(visual.backbone)
        vision_teacher_backbone.eval()
        for parameter in vision_teacher_backbone.parameters():
            parameter.requires_grad = False

    model = CytFMImageTextModel(
        visual,
        text,
        ssl_projector=ssl_projector,
        semantic_bank=semantic_bank,
        coop_prompt=coop_prompt,
        vision_teacher_backbone=vision_teacher_backbone,
    )
    if not m.get("train_logit_scale", True):
        model.logit_scale.requires_grad = False
    if m.get("alignment_checkpoint"):
        # Trusted local alignment seed from config.
        alignment = _torch_load(m["alignment_checkpoint"], map_location="cpu", allow_unsafe_legacy=True)
        state = alignment.get("trainable_model", alignment)
        unexpected = model.load_state_dict(state, strict=False).unexpected_keys
        if unexpected:
            raise RuntimeError(f"Unexpected alignment checkpoint keys: {unexpected[:20]}")
        text.sync_canonical_from_robust()
    if m.get("freeze_visual_head", False):
        for parameter in visual.head.parameters():
            parameter.requires_grad = False
    model = model.to(device)
    if model.vision_teacher_backbone is not None:
        model.vision_teacher_backbone.to(device)
        model.vision_teacher_backbone.eval()
    tokenizer = PubMedBERTTokenizer(m["text_model_path"], m.get("text_max_length", 128))
    return model, tokenizer


