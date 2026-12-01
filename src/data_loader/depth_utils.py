"""Pretrained Depth Anything V2 inference and per-image relative depth."""

from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError

import cv2
import numpy as np

ENCODERS = {
    "vits": (64, [48, 96, 192, 384]),
    "vitb": (128, [96, 192, 384, 768]),
    "vitl": (256, [256, 512, 1024, 1024]),
}


@lru_cache(maxsize=1)
def load_depth_model(weights, encoder, device="auto"):
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Missing Depth Anything V2 {encoder} weights: {weights}. "
                                "See README, Pretrained depth weights, or pass --weights.")
    if encoder not in ENCODERS:
        raise ValueError(f"Unknown depth encoder {encoder!r}. Choose from {tuple(ENCODERS)}.")
    try:
        import torch
        from src.depth_anything_v2.dpt import DepthAnythingV2
    except ImportError as exc:
        raise ImportError("Raw preprocessing requires PyTorch and torchvision. Install torch_requirements.txt.") from exc
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Depth device {device!r} is unavailable. Use --device cpu or install a CUDA wheel.")
    features, channels = ENCODERS[encoder]
    model = DepthAnythingV2(encoder=encoder, features=features, out_channels=channels)
    try:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    except (ValueError, RuntimeError, EOFError, OSError, UnpicklingError) as exc:
        raise ValueError(f"Cannot load {weights} as a {encoder} state dict. Check the encoder and checkpoint.") from exc
    return model.eval().to(device)


def normalize_depth(depth):
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2 or not np.isfinite(depth).all():
        raise ValueError("Depth model must return a finite, two-dimensional map.")
    low, high = float(depth.min()), float(depth.max())
    if high == low:
        return np.zeros(depth.shape, dtype=np.uint8)
    return np.rint((depth - low) * (255.0 / (high - low))).clip(0, 255).astype(np.uint8)


def get_depth(bgr_image, model):
    # The vendored infer_image handles BGR -> RGB exactly once and disables autograd.
    raw = model.infer_image(bgr_image)
    if raw.shape != bgr_image.shape[:2]:
        raise ValueError(f"Depth map {raw.shape} does not align with image {bgr_image.shape}.")
    depth = normalize_depth(raw)
    smoothed = cv2.bilateralFilter(depth, d=9, sigmaColor=25, sigmaSpace=9)
    return cv2.addWeighted(depth, 0.3, smoothed, 0.7, 0)
