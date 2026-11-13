"""Public model-loading API for the standalone Cyto-DINO release."""

from .backbone import build_backbone, extract_backbone_state, load_backbone


def build_preprocess(*args, **kwargs):
    """Lazily import torchvision so model-only loading remains lightweight."""
    from .preprocessing import build_preprocess as build

    return build(*args, **kwargs)


def build_classification_preprocess():
    from .preprocessing import build_classification_preprocess as build
    return build()


def build_multimodal_preprocess():
    from .preprocessing import build_multimodal_preprocess as build
    return build()


def build_alignment_zero_shot_preprocess():
    from .preprocessing import build_alignment_zero_shot_preprocess as build
    return build()


def load_alignment_model(*args, **kwargs):
    from .loaders import load_alignment_model as load

    return load(*args, **kwargs)


def load_vqa_model(*args, **kwargs):
    from .loaders import load_vqa_model as load

    return load(*args, **kwargs)


__all__ = [
    "build_backbone",
    "build_preprocess",
    "build_classification_preprocess",
    "build_alignment_zero_shot_preprocess",
    "build_multimodal_preprocess",
    "extract_backbone_state",
    "load_alignment_model",
    "load_backbone",
    "load_vqa_model",
]
