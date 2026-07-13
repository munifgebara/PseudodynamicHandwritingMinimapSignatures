"""Texture descriptors for Minimap Encoding V2 images.

All descriptors in this module consume only rendered Minimap V2 PNG images.
They do not read PaHaW ``.svc`` files and do not use demographic or clinical
covariates. The V2 semantic channels are:

* R: pressure
* G: altitude
* B: azimuth
* stroke width: inverse writing speed, encoded visually in the raster image
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage, stats
from skimage import color, exposure, feature, morphology, util
import pywt

from pdhms.features.lbp_features import (
    LBPParameters,
    extract_grayscale_lbp,
    extract_opponent_semantic_lbp,
    extract_rgb_channel_lbp,
    extract_rgb_multiscale_lbp,
)

ENCODING_VERSION = "2.0"
FOREGROUND_THRESHOLD = 245


@dataclass(frozen=True)
class DescriptorBlock:
    """One reusable texture descriptor block."""

    name: str
    family: str
    description: str


@dataclass(frozen=True)
class DescriptorSet:
    """A controlled descriptor set used by the V2 baseline."""

    name: str
    blocks: tuple[str, ...]
    description: str


DESCRIPTOR_BLOCKS: tuple[DescriptorBlock, ...] = (
    DescriptorBlock("D1_grayscale_lbp", "lbp", "Grayscale multiscale LBP with L1 and Hellinger histograms."),
    DescriptorBlock("D2_rgb_semantic_lbp", "lbp", "Channel-wise LBP on pressure, altitude, and azimuth channels."),
    DescriptorBlock("D3_opponent_semantic_lbp", "lbp", "Compact opponent-channel LBP on semantic V2 channels."),
    DescriptorBlock("D4_lpq", "lpq", "Compact Local Phase Quantization-style histograms."),
    DescriptorBlock("D5_glcm_haralick", "glcm", "Haralick GLCM properties on grayscale and RGB channels."),
    DescriptorBlock("D6_gabor", "gabor", "Gabor filter-bank response summaries on grayscale and RGB channels."),
    DescriptorBlock("D7_hog", "hog", "Histogram of oriented gradients on grayscale minimaps."),
    DescriptorBlock("D8_wavelet_texture", "wavelet", "Wavelet sub-band statistics on grayscale and RGB channels."),
    DescriptorBlock("D9_semantic_channel_statistics", "statistics", "Distribution summaries of V2 semantic RGB channels."),
    DescriptorBlock("D10_stroke_width_texture", "stroke_width", "Raster-derived stroke-width texture from foreground geometry."),
)

DESCRIPTOR_SETS: tuple[DescriptorSet, ...] = (
    *(DescriptorSet(block.name, (block.name,), block.description) for block in DESCRIPTOR_BLOCKS),
    DescriptorSet("C1_rgb_lbp_glcm", ("D2_rgb_semantic_lbp", "D5_glcm_haralick"), "RGB LBP plus GLCM RGB."),
    DescriptorSet("C2_rgb_lbp_gabor", ("D2_rgb_semantic_lbp", "D6_gabor"), "RGB LBP plus Gabor RGB."),
    DescriptorSet("C3_rgb_lbp_lpq", ("D2_rgb_semantic_lbp", "D4_lpq"), "RGB LBP plus LPQ."),
    DescriptorSet("C4_rgb_lbp_wavelet", ("D2_rgb_semantic_lbp", "D8_wavelet_texture"), "RGB LBP plus wavelet texture."),
    DescriptorSet("C5_rgb_lbp_stroke_width", ("D2_rgb_semantic_lbp", "D10_stroke_width_texture"), "RGB LBP plus stroke-width texture."),
    DescriptorSet("C6_lpq_glcm", ("D4_lpq", "D5_glcm_haralick"), "LPQ plus GLCM RGB."),
    DescriptorSet("C7_lpq_stroke_width", ("D4_lpq", "D10_stroke_width_texture"), "LPQ plus stroke-width texture."),
    DescriptorSet(
        "C8_rgb_lbp_lpq_stroke_width",
        ("D2_rgb_semantic_lbp", "D4_lpq", "D10_stroke_width_texture"),
        "RGB LBP plus LPQ and stroke-width texture.",
    ),
    DescriptorSet(
        "C9_best_local_best_global_candidate",
        ("D4_lpq", "D5_glcm_haralick"),
        "Controlled local/global candidate; final local/global selection is made inside model selection.",
    ),
    DescriptorSet(
        "C10_compact_complete",
        ("D2_rgb_semantic_lbp", "D4_lpq", "D5_glcm_haralick", "D6_gabor", "D10_stroke_width_texture"),
        "Compact complete descriptor set for the official V2 texture baseline.",
    ),
)


def descriptor_set_names(mode: str) -> list[str]:
    """Return descriptor sets for a CLI mode."""

    if mode == "quick":
        return [
            "D1_grayscale_lbp",
            "D2_rgb_semantic_lbp",
            "D5_glcm_haralick",
            "D9_semantic_channel_statistics",
            "D10_stroke_width_texture",
            "C5_rgb_lbp_stroke_width",
        ]
    return [item.name for item in DESCRIPTOR_SETS]


def load_rgb_image(path: Path) -> np.ndarray:
    """Load a Minimap V2 PNG as an RGB uint8 array."""

    image = Image.open(path).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def image_checksum(path: Path) -> str:
    """Return a SHA-256 checksum for an image file."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_checksum() -> str:
    """Return a checksum of this descriptor implementation."""

    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def extract_descriptor_set(rgb: np.ndarray, descriptor_set_name: str) -> np.ndarray:
    """Extract a controlled descriptor set from one Minimap V2 image."""

    descriptor_set = descriptor_set_by_name(descriptor_set_name)
    features = [extract_descriptor_block(rgb, block_name) for block_name in descriptor_set.blocks]
    return _finite_vector(np.concatenate(features).astype(np.float32))


def extract_descriptor_block(rgb: np.ndarray, block_name: str) -> np.ndarray:
    """Extract one descriptor block from one Minimap V2 image."""

    extractors: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "D1_grayscale_lbp": grayscale_lbp_features,
        "D2_rgb_semantic_lbp": rgb_semantic_lbp_features,
        "D3_opponent_semantic_lbp": opponent_semantic_lbp_features,
        "D4_lpq": lpq_features,
        "D5_glcm_haralick": glcm_haralick_features,
        "D6_gabor": gabor_features,
        "D7_hog": hog_features,
        "D8_wavelet_texture": wavelet_texture_features,
        "D9_semantic_channel_statistics": semantic_channel_statistics,
        "D10_stroke_width_texture": stroke_width_texture_features,
    }
    try:
        return _finite_vector(extractors[block_name](rgb))
    except KeyError as error:
        raise ValueError(f"Unknown descriptor block: {block_name}") from error


def descriptor_set_by_name(name: str) -> DescriptorSet:
    """Return a descriptor set by name."""

    for descriptor_set in DESCRIPTOR_SETS:
        if descriptor_set.name == name:
            return descriptor_set
    raise ValueError(f"Unknown descriptor set: {name}")


def descriptor_inventory() -> list[dict[str, object]]:
    """Return a serializable inventory of supported descriptors."""

    block_rows = [
        {"name": item.name, "kind": "block", "family": item.family, "description": item.description}
        for item in DESCRIPTOR_BLOCKS
    ]
    set_rows = [
        {"name": item.name, "kind": "set", "blocks": list(item.blocks), "description": item.description}
        for item in DESCRIPTOR_SETS
    ]
    return block_rows + set_rows


def grayscale_lbp_features(rgb: np.ndarray) -> np.ndarray:
    """Extract grayscale LBP at three scales with L1 and Hellinger variants."""

    histograms: list[np.ndarray] = []
    for points, radius in ((8, 1), (16, 2), (24, 3)):
        hist = extract_grayscale_lbp(rgb, parameters=LBPParameters(points=points, radius=radius))
        histograms.extend((hist, hellinger_normalize(hist)))
    return np.concatenate(histograms).astype(np.float32)


def rgb_semantic_lbp_features(rgb: np.ndarray) -> np.ndarray:
    """Extract semantic-channel LBP at three scales with L1 and Hellinger variants."""

    histograms: list[np.ndarray] = []
    for points, radius in ((8, 1), (16, 2), (24, 3)):
        hist = extract_rgb_channel_lbp(rgb, parameters=LBPParameters(points=points, radius=radius))
        histograms.extend((hist, hellinger_normalize(hist)))
    multiscale = extract_rgb_multiscale_lbp(
        rgb,
        scales=(
            LBPParameters(points=8, radius=1),
            LBPParameters(points=16, radius=2),
            LBPParameters(points=24, radius=3),
        ),
    )
    histograms.extend((multiscale, hellinger_normalize(multiscale)))
    return np.concatenate(histograms).astype(np.float32)


def opponent_semantic_lbp_features(rgb: np.ndarray) -> np.ndarray:
    """Extract compact opponent-channel LBP for the V2 semantic channels."""

    histograms: list[np.ndarray] = []
    for points, radius in ((8, 1), (12, 2)):
        hist = extract_opponent_semantic_lbp(
            rgb,
            parameters=LBPParameters(points=points, radius=radius),
        )
        histograms.extend((hist, hellinger_normalize(hist)))
    return np.concatenate(histograms).astype(np.float32)


def lpq_features(rgb: np.ndarray) -> np.ndarray:
    """Extract compact LPQ-style histograms.

    This implementation uses local smoothed binary phase comparisons around
    each pixel and summarizes the resulting 8-bit codes. It is deterministic
    and finite, and it uses only the rasterized minimap.
    """

    channels = [rgb_to_gray_float(rgb), *(rgb[:, :, i].astype(np.float32) / 255.0 for i in range(3))]
    histograms: list[np.ndarray] = []
    for window in (3, 5, 7):
        for channel in channels:
            smoothed = ndimage.uniform_filter(channel, size=window, mode="nearest")
            codes = np.zeros(smoothed.shape, dtype=np.uint8)
            offsets = ((0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1))
            for bit, (dy, dx) in enumerate(offsets):
                shifted = np.roll(smoothed, shift=(dy, dx), axis=(0, 1))
                codes |= ((shifted >= smoothed).astype(np.uint8) << bit)
            histograms.append(_histogram(codes.ravel(), bins=256, value_range=(0, 256)))
    return np.concatenate(histograms).astype(np.float32)


def glcm_haralick_features(rgb: np.ndarray) -> np.ndarray:
    """Extract GLCM/Haralick properties from grayscale and RGB channels."""

    properties = ("contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation")
    distances = (1, 2, 4)
    angles = (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0)
    channels = [rgb_to_gray_uint8(rgb), rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]]
    values: list[float] = []
    for levels in (8, 16, 32):
        for channel in channels:
            quantized = quantize_channel(channel, levels=levels)
            matrix = feature.graycomatrix(
                quantized,
                distances=distances,
                angles=angles,
                levels=levels,
                symmetric=True,
                normed=True,
            )
            for prop in properties:
                prop_values = feature.graycoprops(matrix, prop).ravel()
                values.append(float(np.mean(prop_values)))
                values.append(float(np.std(prop_values)))
    return np.asarray(values, dtype=np.float32)


def gabor_features(rgb: np.ndarray) -> np.ndarray:
    """Extract Gabor filter-bank summaries from grayscale and RGB channels."""

    channels = [
        _descriptor_grid(rgb_to_gray_float(rgb)),
        *(_descriptor_grid(rgb[:, :, i].astype(np.float32) / 255.0) for i in range(3)),
    ]
    values: list[float] = []
    for channel in channels:
        for frequency in (0.05, 0.10, 0.20, 0.30):
            for theta in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
                real_kernel, imag_kernel = _gabor_kernels(frequency=frequency, theta=theta)
                real = ndimage.convolve(channel, real_kernel, mode="nearest")
                imag = ndimage.convolve(channel, imag_kernel, mode="nearest")
                magnitude = np.sqrt(real * real + imag * imag)
                values.extend(_array_summary(magnitude))
                values.append(float(np.mean(magnitude * magnitude)))
                values.append(float(_hist_entropy(magnitude, bins=32)))
    return np.asarray(values, dtype=np.float32)


def hog_features(rgb: np.ndarray) -> np.ndarray:
    """Extract compact HOG summaries on grayscale minimaps."""

    gray = rgb_to_gray_float(rgb)
    values: list[np.ndarray] = []
    for orientations in (8, 9):
        for pixels_per_cell in ((8, 8), (16, 16)):
            vector = feature.hog(
                gray,
                orientations=orientations,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                feature_vector=True,
            )
            values.append(np.asarray(_array_summary(vector), dtype=np.float32))
            values.append(
                np.asarray(
                    [
                        np.percentile(vector, 10),
                        np.percentile(vector, 25),
                        np.percentile(vector, 75),
                        np.percentile(vector, 90),
                        _hist_entropy(vector, bins=32),
                    ],
                    dtype=np.float32,
                )
            )
            values.append(_histogram(vector, bins=32, value_range=(0.0, 1.0)))
    return np.concatenate(values).astype(np.float32)


def wavelet_texture_features(rgb: np.ndarray) -> np.ndarray:
    """Extract wavelet sub-band texture statistics."""

    channels = [rgb_to_gray_float(rgb), *(rgb[:, :, i].astype(np.float32) / 255.0 for i in range(3))]
    values: list[float] = []
    for wavelet_name in ("haar", "db2", "sym2"):
        for level in (1, 2, 3):
            for channel in channels:
                coeffs = pywt.wavedec2(channel, wavelet=wavelet_name, level=level, mode="periodization")
                subbands: list[np.ndarray] = [np.asarray(coeffs[0], dtype=np.float32)]
                for detail in coeffs[1:]:
                    subbands.extend(np.asarray(band, dtype=np.float32) for band in detail)
                for band in subbands:
                    absolute = np.abs(band)
                    values.append(float(np.mean(absolute * absolute)))
                    values.append(float(np.mean(absolute)))
                    values.append(float(np.std(absolute)))
                    values.append(float(_hist_entropy(absolute, bins=32)))
    return np.asarray(values, dtype=np.float32)


def semantic_channel_statistics(rgb: np.ndarray) -> np.ndarray:
    """Extract semantic channel distribution summaries from V2 RGB channels."""

    mask = foreground_mask(rgb)
    values: list[float] = []
    for channel_index in range(3):
        channel = rgb[:, :, channel_index].astype(np.float32)
        foreground = channel[mask] if np.any(mask) else channel.ravel()
        values.extend(_array_summary(foreground))
        values.extend(
            [
                float(np.percentile(foreground, 10)),
                float(np.percentile(foreground, 25)),
                float(np.percentile(foreground, 75)),
                float(np.percentile(foreground, 90)),
                float(_hist_entropy(foreground, bins=64)),
                float(stats.skew(foreground, bias=False, nan_policy="omit")) if foreground.size > 2 else 0.0,
                float(stats.kurtosis(foreground, bias=False, nan_policy="omit")) if foreground.size > 3 else 0.0,
                float(foreground.size / channel.size),
                float(np.unique(foreground.astype(np.uint8)).size),
            ]
        )
    return np.asarray(values, dtype=np.float32)


def semantic_channel_statistics_cuda(rgb: np.ndarray) -> np.ndarray:
    """CUDA implementation of semantic channel statistics when torch is available."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on optional torch
        raise RuntimeError("torch is required for CUDA semantic statistics") from error
    if not torch.cuda.is_available():  # pragma: no cover - environment dependent
        raise RuntimeError("CUDA is not available")

    tensor = torch.as_tensor(np.array(rgb, copy=True), device="cuda", dtype=torch.float32)
    mask = torch.any(tensor < FOREGROUND_THRESHOLD, dim=2)
    values: list[float] = []
    for channel_index in range(3):
        channel = tensor[:, :, channel_index]
        foreground = channel[mask]
        if foreground.numel() == 0:
            foreground = channel.flatten()
        mean = torch.mean(foreground)
        std = torch.std(foreground, unbiased=False)
        median = torch.median(foreground)
        minimum = torch.min(foreground)
        maximum = torch.max(foreground)
        quantiles = torch.quantile(foreground, torch.tensor([0.10, 0.25, 0.75, 0.90], device="cuda"))
        hist = torch.histc(foreground, bins=64, min=0, max=255)
        probs = hist / torch.clamp(torch.sum(hist), min=1.0)
        entropy = -torch.sum(torch.where(probs > 0, probs * torch.log2(probs), torch.zeros_like(probs)))
        centered = foreground - mean
        std_safe = torch.clamp(std, min=1e-8)
        skew = torch.mean((centered / std_safe) ** 3)
        kurt = torch.mean((centered / std_safe) ** 4) - 3.0
        unique_count = torch.unique(foreground.to(torch.uint8)).numel()
        values.extend(
            [
                float(mean.cpu()),
                float(median.cpu()),
                float(std.cpu()),
                float(minimum.cpu()),
                float(maximum.cpu()),
                *(float(value.cpu()) for value in quantiles),
                float(entropy.cpu()),
                float(skew.cpu()),
                float(kurt.cpu()),
                float(foreground.numel() / channel.numel()),
                float(unique_count),
            ]
        )
    return _finite_vector(np.asarray(values, dtype=np.float32))


def stroke_width_texture_features(rgb: np.ndarray) -> np.ndarray:
    """Estimate raster stroke-width texture from the Minimap V2 foreground."""

    mask = foreground_mask(rgb)
    if not np.any(mask):
        return np.zeros(20, dtype=np.float32)

    clean_mask = _remove_tiny_components(mask.astype(bool), min_size=4)
    if not np.any(clean_mask):
        clean_mask = mask.astype(bool)
    distance = ndimage.distance_transform_edt(clean_mask)
    skeleton = morphology.skeletonize(clean_mask)
    local_width = 2.0 * distance[skeleton]
    if local_width.size == 0:
        local_width = 2.0 * distance[clean_mask]

    clipped_width = np.clip(local_width, 0.0, 12.0)
    hist = _histogram(clipped_width, bins=8, value_range=(0.0, 12.0))
    values = [
        *_array_summary(clipped_width),
        float(np.percentile(clipped_width, 10)),
        float(np.percentile(clipped_width, 25)),
        float(np.percentile(clipped_width, 75)),
        float(np.percentile(clipped_width, 90)),
        float(_hist_entropy(clipped_width, bins=16)),
        float(np.mean(clipped_width <= 2.0)),
        float(np.mean(clipped_width >= 6.0)),
        float(np.mean(clean_mask)),
    ]
    return np.concatenate([np.asarray(values, dtype=np.float32), hist.astype(np.float32)])


def foreground_mask(rgb: np.ndarray, threshold: int = FOREGROUND_THRESHOLD) -> np.ndarray:
    """Return the foreground mask used by raster-derived descriptors."""

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image with shape (height, width, 3).")
    return np.any(rgb < threshold, axis=2)


def rgb_to_gray_float(rgb: np.ndarray) -> np.ndarray:
    """Convert semantic RGB to grayscale in [0, 1]."""

    return color.rgb2gray(rgb).astype(np.float32)


def rgb_to_gray_uint8(rgb: np.ndarray) -> np.ndarray:
    """Convert semantic RGB to grayscale uint8."""

    gray = exposure.rescale_intensity(rgb_to_gray_float(rgb), out_range=(0, 255))
    return gray.astype(np.uint8)


def quantize_channel(channel: np.ndarray, *, levels: int) -> np.ndarray:
    """Quantize a uint8 channel into a controlled number of GLCM levels."""

    if levels <= 1:
        raise ValueError("levels must be greater than 1.")
    channel_uint8 = util.img_as_ubyte(channel) if channel.dtype != np.uint8 else channel
    quantized = np.floor(channel_uint8.astype(np.float32) / 256.0 * levels).astype(np.uint8)
    return np.clip(quantized, 0, levels - 1)


def _descriptor_grid(channel: np.ndarray, *, max_side: int = 128) -> np.ndarray:
    """Return a deterministic compact grid for expensive filter-bank summaries."""

    if max(channel.shape[:2]) <= max_side:
        return channel.astype(np.float32)
    stride = int(math.ceil(max(channel.shape[:2]) / max_side))
    return channel[::stride, ::stride].astype(np.float32)


def _gabor_kernels(
    *,
    frequency: float,
    theta: float,
    sigma: float = 3.0,
    radius: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Build compact real/imaginary Gabor kernels."""

    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    x_theta = xx * np.cos(theta) + yy * np.sin(theta)
    y_theta = -xx * np.sin(theta) + yy * np.cos(theta)
    gaussian = np.exp(-(x_theta**2 + y_theta**2) / (2.0 * sigma**2))
    phase = 2.0 * np.pi * frequency * x_theta
    real = gaussian * np.cos(phase)
    imag = gaussian * np.sin(phase)
    real -= np.mean(real)
    imag -= np.mean(imag)
    real_norm = np.sum(np.abs(real))
    imag_norm = np.sum(np.abs(imag))
    if real_norm > 0:
        real = real / real_norm
    if imag_norm > 0:
        imag = imag / imag_norm
    return real.astype(np.float32), imag.astype(np.float32)


def hellinger_normalize(vector: np.ndarray) -> np.ndarray:
    """Apply Hellinger/root normalization to a histogram vector."""

    vector = np.asarray(vector, dtype=np.float32)
    total = float(np.sum(vector))
    if total <= 0:
        return np.zeros_like(vector, dtype=np.float32)
    rooted = np.sqrt(np.clip(vector / total, 0.0, None))
    norm = float(np.linalg.norm(rooted))
    if norm <= 0:
        return np.zeros_like(vector, dtype=np.float32)
    return (rooted / norm).astype(np.float32)


def cache_key(
    *,
    descriptor_set_name: str,
    image_paths: Sequence[Path],
    image_checksums: Sequence[str],
    device: str,
) -> str:
    """Build a stable cache key for one descriptor matrix."""

    payload = {
        "descriptor_set": descriptor_set_name,
        "encoding_version": ENCODING_VERSION,
        "images": [str(path.as_posix()) for path in image_paths],
        "checksums": list(image_checksums),
        "code_checksum": code_checksum(),
        "device": device,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _array_summary(values: np.ndarray) -> list[float]:
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    return [
        float(np.mean(array)),
        float(np.median(array)),
        float(np.std(array)),
        float(np.min(array)),
        float(np.max(array)),
    ]


def _hist_entropy(values: np.ndarray, *, bins: int) -> float:
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        return 0.0
    hist, _ = np.histogram(array, bins=bins)
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    probs = hist.astype(np.float64) / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def _histogram(
    values: np.ndarray,
    *,
    bins: int,
    value_range: tuple[float, float],
) -> np.ndarray:
    hist, _ = np.histogram(values, bins=bins, range=value_range)
    total = float(hist.sum())
    if total <= 0:
        return np.zeros(bins, dtype=np.float32)
    return (hist.astype(np.float32) / total).astype(np.float32)


def _finite_vector(vector: np.ndarray) -> np.ndarray:
    return np.nan_to_num(
        np.asarray(vector, dtype=np.float32).ravel(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def validate_feature_matrix(matrix: np.ndarray) -> None:
    """Raise if a descriptor matrix contains invalid numeric values."""

    if matrix.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Feature matrix contains NaN or infinite values.")


def _remove_tiny_components(mask: np.ndarray, *, min_size: int) -> np.ndarray:
    labeled, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labeled]


def concatenate_blocks(block_matrices: Iterable[np.ndarray]) -> np.ndarray:
    """Concatenate descriptor block matrices with finite validation."""

    matrices = [np.asarray(matrix, dtype=np.float32) for matrix in block_matrices]
    if not matrices:
        raise ValueError("At least one descriptor block matrix is required.")
    combined = np.concatenate(matrices, axis=1).astype(np.float32)
    validate_feature_matrix(combined)
    return combined
