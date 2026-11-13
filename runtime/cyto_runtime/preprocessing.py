"""Canonical CELIA image preprocessing used by all released model paths."""
from __future__ import annotations

from torchvision import transforms

IMAGE_SIZE = 224
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def build_preprocess(*, interpolation: str = "bicubic"):
    """Build an explicitly named CELIA preprocessing protocol.

    ``bilinear`` is the frozen visual-classification protocol. ``bicubic`` is
    retained for multimodal inference and backwards compatibility.
    """
    modes = {
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "bicubic": transforms.InterpolationMode.BICUBIC,
    }
    if interpolation not in modes:
        raise ValueError(f"unsupported interpolation: {interpolation}")
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=modes[interpolation], antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(RGB_MEAN, RGB_STD),
        ]
    )


def build_classification_preprocess():
    return build_preprocess(interpolation="bilinear")


def build_multimodal_preprocess():
    return build_preprocess(interpolation="bicubic")


def build_alignment_zero_shot_preprocess():
    """Preprocessing used for the released 64-concept zero-shot benchmark.

    This matches ``make_classification_eval_transform(crop_size=224)`` used to
    generate the archived benchmark predictions: resize the shorter side to
    256 pixels with bicubic interpolation, then take a 224-pixel center crop.
    """
    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(RGB_MEAN, RGB_STD),
        ]
    )
