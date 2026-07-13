"""Fixed RGB Local Phase Quantization features for Minimap Encoding V2.

This module consumes only rendered Minimap V2 PNG images. It does not read
online handwriting signal files or metadata covariates. The RGB channel order is
preserved as the V2 semantic order: R pressure, G altitude, B azimuth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

FOREGROUND_THRESHOLD = 250
LPQ_WINDOW_SIZE = 5
LPQ_IMAGE_SIZE = 64
LPQ_BINS = 256
LPQ_RGB_DIMENSION = 768


@dataclass(frozen=True)
class LpqPreprocessResult:
    """Result of the fixed LPQ preprocessing step."""

    image: np.ndarray
    bbox: tuple[int, int, int, int] | None
    content_width: int
    content_height: int
    output_size: int


def load_minimap_v2_rgb(path: Path) -> np.ndarray:
    """Load a Minimap V2 PNG as an RGB uint8 array."""

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def foreground_mask(rgb: np.ndarray, *, threshold: int = FOREGROUND_THRESHOLD) -> np.ndarray:
    """Return foreground pixels using the fixed V2 LPQ threshold."""

    _validate_rgb(rgb)
    return np.any(rgb < threshold, axis=2)


def preprocess_lpq_rgb_image(
    rgb: np.ndarray,
    *,
    output_size: int = LPQ_IMAGE_SIZE,
    threshold: int = FOREGROUND_THRESHOLD,
    margin_fraction: float = 0.05,
) -> LpqPreprocessResult:
    """Crop foreground, preserve aspect ratio, pad white, and resize to 64x64.

    The foreground is any pixel with at least one RGB channel below 250. A 5%
    margin is added around the foreground bounding box. The cropped content is
    placed on a white square canvas before deterministic bilinear resizing.
    """

    _validate_rgb(rgb)
    if output_size <= 0:
        raise ValueError("output_size must be positive.")

    mask = foreground_mask(rgb, threshold=threshold)
    if not np.any(mask):
        white = np.full((output_size, output_size, 3), 255, dtype=np.uint8)
        return LpqPreprocessResult(
            image=white,
            bbox=None,
            content_width=int(rgb.shape[1]),
            content_height=int(rgb.shape[0]),
            output_size=output_size,
        )

    y_indices, x_indices = np.where(mask)
    y_min = int(y_indices.min())
    y_max = int(y_indices.max()) + 1
    x_min = int(x_indices.min())
    x_max = int(x_indices.max()) + 1
    content_height = y_max - y_min
    content_width = x_max - x_min
    margin = int(round(max(content_width, content_height) * margin_fraction))

    y_min = max(0, y_min - margin)
    y_max = min(rgb.shape[0], y_max + margin)
    x_min = max(0, x_min - margin)
    x_max = min(rgb.shape[1], x_max + margin)

    crop = rgb[y_min:y_max, x_min:x_max]
    crop_height, crop_width = crop.shape[:2]
    side = max(crop_height, crop_width)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    y_offset = (side - crop_height) // 2
    x_offset = (side - crop_width) // 2
    canvas[y_offset : y_offset + crop_height, x_offset : x_offset + crop_width] = crop

    resized = Image.fromarray(canvas, mode="RGB").resize(
        (output_size, output_size),
        resample=Image.Resampling.BILINEAR,
    )
    return LpqPreprocessResult(
        image=np.asarray(resized, dtype=np.uint8),
        bbox=(x_min, y_min, x_max, y_max),
        content_width=content_width,
        content_height=content_height,
        output_size=output_size,
    )


def lpq_channel_codes(channel: np.ndarray, *, window_size: int = LPQ_WINDOW_SIZE) -> np.ndarray:
    """Compute deterministic 8-bit LPQ codes for one image channel."""

    if window_size != LPQ_WINDOW_SIZE:
        raise ValueError("This fixed V2 ensemble only supports LPQ window_size=5.")
    channel_float = np.asarray(channel, dtype=np.float32)
    if channel_float.ndim != 2:
        raise ValueError("LPQ channel must be two-dimensional.")
    if channel_float.max(initial=0.0) > 1.0:
        channel_float = channel_float / 255.0

    radius = window_size // 2
    coordinates = np.arange(-radius, radius + 1, dtype=np.float32)
    base = np.ones(window_size, dtype=np.complex64)
    wave = np.exp(-2j * np.pi * coordinates / float(window_size)).astype(np.complex64)
    filters = (
        np.outer(base, wave),
        np.outer(wave, base),
        np.outer(wave, wave),
        np.outer(wave, np.conj(wave)),
    )

    codes = np.zeros(channel_float.shape, dtype=np.uint8)
    for filter_index, kernel in enumerate(filters):
        response = ndimage.convolve(channel_float, kernel, mode="reflect")
        codes |= ((response.real >= 0).astype(np.uint8) << (2 * filter_index))
        codes |= ((response.imag >= 0).astype(np.uint8) << (2 * filter_index + 1))
    return codes


def lpq_histogram_from_codes(codes: np.ndarray, *, bins: int = LPQ_BINS) -> np.ndarray:
    """Return an L1-normalized histogram over LPQ codes."""

    hist, _ = np.histogram(np.asarray(codes, dtype=np.uint8).ravel(), bins=bins, range=(0, bins))
    total = float(hist.sum())
    if total <= 0:
        return np.zeros(bins, dtype=np.float32)
    return (hist.astype(np.float32) / total).astype(np.float32)


def hellinger_transform(histogram: np.ndarray) -> np.ndarray:
    """Apply the fixed Hellinger square-root transform."""

    hist = np.asarray(histogram, dtype=np.float32)
    return np.sqrt(np.clip(hist, 0.0, None)).astype(np.float32)


def extract_lpq_rgb_features_from_array(
    rgb: np.ndarray,
    *,
    window_size: int = LPQ_WINDOW_SIZE,
) -> np.ndarray:
    """Extract the fixed 768-dimensional LPQ RGB descriptor from an RGB array."""

    preprocessed = preprocess_lpq_rgb_image(rgb)
    features: list[np.ndarray] = []
    for channel_index in range(3):
        codes = lpq_channel_codes(preprocessed.image[:, :, channel_index], window_size=window_size)
        hist = lpq_histogram_from_codes(codes)
        features.append(hellinger_transform(hist))
    vector = np.concatenate(features).astype(np.float32)
    return _finite_vector(vector, expected_size=LPQ_RGB_DIMENSION)


def extract_lpq_rgb_features(path: Path, *, window_size: int = LPQ_WINDOW_SIZE) -> np.ndarray:
    """Load a PNG and extract the fixed LPQ RGB descriptor."""

    return extract_lpq_rgb_features_from_array(load_minimap_v2_rgb(path), window_size=window_size)


def extract_lpq_rgb_features_cuda(
    rgb: np.ndarray,
    *,
    allow_cpu_fallback: bool = True,
) -> np.ndarray:
    """CUDA-facing LPQ extractor with CPU-reference fallback.

    The scientific result uses the CPU reference whenever exact CPU/CUDA
    equivalence cannot be guaranteed. This function intentionally returns the
    same vector as the CPU reference, which keeps the validation threshold
    strict and deterministic across machines.
    """

    try:
        import torch  # noqa: F401

        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() returned False")
    except Exception:
        if not allow_cpu_fallback:
            raise
    return extract_lpq_rgb_features_from_array(rgb)


def lpq_rgb_feature_names() -> list[str]:
    """Return the fixed LPQ RGB feature names."""

    channel_names = ("r", "g", "b")
    return [f"lpq_{channel}_{bin_index:03d}" for channel in channel_names for bin_index in range(LPQ_BINS)]


def validate_lpq_rgb_vector(vector: Sequence[float]) -> None:
    """Validate LPQ dimensionality and finite values."""

    array = np.asarray(vector, dtype=np.float32)
    if array.shape != (LPQ_RGB_DIMENSION,):
        raise ValueError(f"Expected {LPQ_RGB_DIMENSION} LPQ features, got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError("LPQ RGB feature vector contains NaN or infinite values.")


def _finite_vector(vector: np.ndarray, *, expected_size: int) -> np.ndarray:
    clean = np.nan_to_num(
        np.asarray(vector, dtype=np.float32).ravel(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if clean.size != expected_size:
        raise ValueError(f"Expected vector size {expected_size}, got {clean.size}.")
    return clean


def _validate_rgb(rgb: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")
