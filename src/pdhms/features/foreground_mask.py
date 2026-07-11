"""Foreground masks and canonical crops for minimap images."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from skimage.morphology import disk, binary_dilation


@dataclass(frozen=True)
class ForegroundMaskConfig:
    """Configuration for white-background foreground detection."""

    threshold: int = 250
    dilation_radius: int = 1
    minimum_pixels: int = 8


@dataclass(frozen=True)
class CanonicalCropConfig:
    """Configuration for aspect-ratio preserving canonical crop."""

    output_size: int = 256
    margin_ratio: float = 0.05
    threshold: int = 250


def foreground_mask(rgb: np.ndarray, config: ForegroundMaskConfig) -> tuple[np.ndarray, bool]:
    """Return a foreground mask for handwriting pixels on a white background."""

    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("Expected RGB image shape (height, width, 3).")

    mask = np.any(rgb[:, :, :3] < config.threshold, axis=2)
    if config.dilation_radius > 0 and np.any(mask):
        mask = binary_dilation(mask, footprint=disk(config.dilation_radius))

    enough_foreground = int(np.sum(mask)) >= config.minimum_pixels
    if not enough_foreground:
        mask = np.ones(rgb.shape[:2], dtype=bool)
    return mask.astype(bool), enough_foreground


def canonical_crop_rgb(
    rgb: np.ndarray,
    config: CanonicalCropConfig,
) -> tuple[np.ndarray, bool]:
    """Crop, center, and pad handwriting content without rotation."""

    mask, found = foreground_mask(
        rgb,
        ForegroundMaskConfig(
            threshold=config.threshold,
            dilation_radius=0,
            minimum_pixels=8,
        ),
    )
    if not found:
        return _resize_rgb(rgb, config.output_size), False

    ys, xs = np.where(mask)
    top = int(ys.min())
    bottom = int(ys.max()) + 1
    left = int(xs.min())
    right = int(xs.max()) + 1

    height, width = rgb.shape[:2]
    box_h = bottom - top
    box_w = right - left
    margin = int(round(max(box_h, box_w) * config.margin_ratio))
    top = max(0, top - margin)
    bottom = min(height, bottom + margin)
    left = max(0, left - margin)
    right = min(width, right + margin)

    cropped = rgb[top:bottom, left:right]
    crop_h, crop_w = cropped.shape[:2]
    side = max(crop_h, crop_w)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    y0 = (side - crop_h) // 2
    x0 = (side - crop_w) // 2
    canvas[y0 : y0 + crop_h, x0 : x0 + crop_w] = cropped
    return _resize_rgb(canvas, config.output_size), True


def _resize_rgb(rgb: np.ndarray, output_size: int) -> np.ndarray:
    image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    image = image.resize((output_size, output_size), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)
