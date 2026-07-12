"""Texture descriptors extracted exclusively from minimap PNG images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import gabor, gabor_kernel

try:
    import pywt
except ImportError:  # pragma: no cover - dependency declared, fallback documented
    pywt = None  # type: ignore[assignment]

RGB_CHANNELS = ("R_velocity", "G_altitude", "B_azimuth")


@dataclass(frozen=True)
class TextureImageConfig:
    """Preprocessing applied before texture feature extraction."""

    image_size: int = 128
    crop_mode: str = "full"
    crop_margin_fraction: float = 0.05
    white_threshold: int = 250


@dataclass(frozen=True)
class DescriptorBlockResult:
    """One extracted descriptor block."""

    name: str
    values: NDArray[np.float64]
    feature_names: tuple[str, ...]
    status: str = "completed"
    note: str = ""


@dataclass(frozen=True)
class DescriptorDefinition:
    """Named descriptor block definition."""

    name: str
    description: str
    extractor: Callable[[NDArray[np.uint8]], DescriptorBlockResult]


def load_minimap_texture_image(path: Path, config: TextureImageConfig) -> NDArray[np.uint8]:
    """Load and preprocess one minimap image for texture descriptors."""

    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    if config.crop_mode == "canonical":
        rgb = canonical_crop_rgb(
            rgb,
            margin_fraction=config.crop_margin_fraction,
            white_threshold=config.white_threshold,
        )
    elif config.crop_mode != "full":
        raise ValueError(f"Unsupported crop_mode: {config.crop_mode}")
    if rgb.shape[:2] != (config.image_size, config.image_size):
        resampling = Image.Resampling.LANCZOS if rgb.shape[0] > config.image_size else Image.Resampling.BILINEAR
        image = Image.fromarray(rgb, mode="RGB").resize(
            (config.image_size, config.image_size),
            resampling,
        )
        rgb = np.asarray(image, dtype=np.uint8)
    return rgb


def canonical_crop_rgb(
    rgb: NDArray[np.uint8],
    *,
    margin_fraction: float = 0.05,
    white_threshold: int = 250,
) -> NDArray[np.uint8]:
    """Crop non-white content and pad back to a square canvas."""

    mask = np.any(rgb[:, :, :3] < white_threshold, axis=2)
    if not np.any(mask):
        return rgb
    ys, xs = np.where(mask)
    height, width = rgb.shape[:2]
    margin = int(round(max(height, width) * margin_fraction))
    top = max(0, int(ys.min()) - margin)
    bottom = min(height, int(ys.max()) + margin + 1)
    left = max(0, int(xs.min()) - margin)
    right = min(width, int(xs.max()) + margin + 1)
    crop = rgb[top:bottom, left:right]
    side = max(crop.shape[0], crop.shape[1], 1)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    y0 = (side - crop.shape[0]) // 2
    x0 = (side - crop.shape[1]) // 2
    canvas[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] = crop
    return canvas


def descriptor_definitions() -> tuple[DescriptorDefinition, ...]:
    """Return all available descriptor block definitions."""

    return (
        DescriptorDefinition("grayscale_lbp", "Grayscale multiscale LBP.", extract_grayscale_lbp_block),
        DescriptorDefinition("rgb_lbp", "Semantic RGB channel LBP at P=8/R=1.", extract_rgb_lbp_block),
        DescriptorDefinition("rgb_multiscale_lbp", "Semantic RGB multiscale LBP.", extract_rgb_multiscale_lbp_block),
        DescriptorDefinition("opponent_lbp", "Compact semantic opponent-channel LBP.", extract_opponent_lbp_block),
        DescriptorDefinition("glcm_grayscale", "Grayscale GLCM/Haralick statistics.", extract_glcm_grayscale_block),
        DescriptorDefinition("glcm_rgb", "RGB semantic-channel GLCM/Haralick statistics.", extract_glcm_rgb_block),
        DescriptorDefinition("gabor_grayscale", "Grayscale Gabor filter-bank statistics.", extract_gabor_grayscale_block),
        DescriptorDefinition("gabor_rgb", "RGB semantic-channel Gabor filter-bank statistics.", extract_gabor_rgb_block),
        DescriptorDefinition("hog", "Grayscale HOG structural descriptor.", extract_hog_block),
        DescriptorDefinition("lpq", "Local Phase Quantization histogram.", extract_lpq_block),
        DescriptorDefinition("wavelet_grayscale", "Grayscale wavelet texture statistics.", extract_wavelet_grayscale_block),
        DescriptorDefinition("wavelet_rgb", "RGB semantic-channel wavelet texture statistics.", extract_wavelet_rgb_block),
        DescriptorDefinition(
            "semantic_color_statistics",
            "Semantic RGB channel color-distribution statistics.",
            extract_semantic_color_statistics_block,
        ),
    )


def descriptor_inventory() -> list[dict[str, str]]:
    """Return a serializable descriptor inventory."""

    return [
        {"descriptor": definition.name, "description": definition.description}
        for definition in descriptor_definitions()
    ]


def extract_descriptor_block(
    rgb: NDArray[np.uint8],
    descriptor: str,
    *,
    device: str = "cpu",
) -> DescriptorBlockResult:
    """Extract a named descriptor block from an RGB minimap."""

    if descriptor == "gabor_grayscale":
        return _finite_result(extract_gabor_grayscale_block(rgb, device=device))
    if descriptor == "gabor_rgb":
        return _finite_result(extract_gabor_rgb_block(rgb, device=device))
    by_name = {definition.name: definition for definition in descriptor_definitions()}
    if descriptor not in by_name:
        raise KeyError(f"Unknown descriptor block: {descriptor}")
    result = by_name[descriptor].extractor(rgb)
    return _finite_result(result)


def extract_grayscale_lbp_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract grayscale LBP histograms with several scales and methods."""

    gray = rgb_to_gray(rgb)
    parts: list[NDArray[np.float64]] = []
    names: list[str] = []
    for method in ("uniform", "ror"):
        for points, radius in ((8, 1), (16, 2), (24, 3)):
            hist = _lbp_histogram(gray, points=points, radius=radius, method=method)
            parts.append(hist)
            names.extend(_feature_names("grayscale_lbp", hist.size, suffix=f"{method}_p{points}_r{radius}"))
    return _block("grayscale_lbp", parts, names)


def extract_rgb_lbp_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract semantic RGB channel LBP for one scale."""

    return _rgb_lbp_scales(rgb, scales=((8, 1),), name="rgb_lbp")


def extract_rgb_multiscale_lbp_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract semantic RGB channel LBP for P/R scales 8/1, 16/2, and 24/3."""

    return _rgb_lbp_scales(rgb, scales=((8, 1), (16, 2), (24, 3)), name="rgb_multiscale_lbp")


def extract_opponent_lbp_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract compact opponent-channel LBP histograms."""

    pairs = (
        (0, 0, "R_R"),
        (1, 1, "G_G"),
        (2, 2, "B_B"),
        (0, 1, "R_G"),
        (1, 0, "G_R"),
        (0, 2, "R_B"),
        (2, 0, "B_R"),
        (1, 2, "G_B"),
        (2, 1, "B_G"),
    )
    parts = []
    names = []
    for neighbor, center, pair_name in pairs:
        if neighbor == center:
            hist = _lbp_histogram(rgb[:, :, neighbor], points=8, radius=1, method="uniform")
        else:
            hist = _opponent_lbp_histogram(rgb[:, :, neighbor], rgb[:, :, center], points=8, radius=1)
        parts.append(hist)
        names.extend(_feature_names("opponent_lbp", hist.size, suffix=pair_name))
    return _block("opponent_lbp", parts, names)


def extract_glcm_grayscale_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract compact grayscale GLCM properties."""

    return _glcm_block([("gray", rgb_to_gray(rgb))], name="glcm_grayscale")


def extract_glcm_rgb_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract compact GLCM properties for semantic RGB channels."""

    channels = [(RGB_CHANNELS[index], rgb[:, :, index]) for index in range(3)]
    return _glcm_block(channels, name="glcm_rgb")


def extract_gabor_grayscale_block(
    rgb: NDArray[np.uint8],
    *,
    device: str = "cpu",
) -> DescriptorBlockResult:
    """Extract grayscale Gabor filter-bank statistics."""

    return _gabor_block([("gray", rgb_to_gray(rgb))], name="gabor_grayscale", device=device)


def extract_gabor_rgb_block(
    rgb: NDArray[np.uint8],
    *,
    device: str = "cpu",
) -> DescriptorBlockResult:
    """Extract Gabor filter-bank statistics for semantic RGB channels."""

    channels = [(RGB_CHANNELS[index], rgb[:, :, index]) for index in range(3)]
    return _gabor_block(channels, name="gabor_rgb", device=device)


def extract_hog_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract grayscale HOG features."""

    gray = rgb_to_gray(rgb)
    values = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float64)
    return _block("hog", [values], _feature_names("hog", values.size, suffix="o9_ppc16"))


def extract_lpq_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract Local Phase Quantization histograms from grayscale minimaps."""

    gray = rgb_to_gray(rgb).astype(np.float64) / 255.0
    parts = []
    names = []
    for window_size in (3, 5, 7):
        hist = _lpq_histogram(gray, window_size=window_size)
        parts.append(hist)
        names.extend(_feature_names("lpq", hist.size, suffix=f"w{window_size}"))
    return _block("lpq", parts, names)


def extract_wavelet_grayscale_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract grayscale wavelet texture statistics."""

    return _wavelet_block([("gray", rgb_to_gray(rgb))], name="wavelet_grayscale")


def extract_wavelet_rgb_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract wavelet texture statistics for semantic RGB channels."""

    channels = [(RGB_CHANNELS[index], rgb[:, :, index]) for index in range(3)]
    return _wavelet_block(channels, name="wavelet_rgb")


def extract_semantic_color_statistics_block(rgb: NDArray[np.uint8]) -> DescriptorBlockResult:
    """Extract distribution statistics from semantic RGB channels."""

    parts: list[float] = []
    names: list[str] = []
    non_white = np.any(rgb[:, :, :3] < 250, axis=2)
    for index, channel_name in enumerate(RGB_CHANNELS):
        values = rgb[:, :, index].astype(np.float64)
        foreground_values = values[non_white] if np.any(non_white) else values.ravel()
        stats = _distribution_stats(foreground_values)
        stats["non_white_fraction"] = float(np.mean(non_white))
        stats["unique_levels"] = float(np.unique(foreground_values.astype(np.uint8)).size)
        for key, value in stats.items():
            names.append(f"semantic_color_statistics_{channel_name}_{key}")
            parts.append(value)
    return _block("semantic_color_statistics", [np.asarray(parts, dtype=np.float64)], names)


def rgb_to_gray(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Convert RGB minimap pixels to grayscale."""

    gray = (
        0.299 * rgb[:, :, 0].astype(np.float64)
        + 0.587 * rgb[:, :, 1].astype(np.float64)
        + 0.114 * rgb[:, :, 2].astype(np.float64)
    )
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def normalize_histogram(values: NDArray[np.float64], *, bins: int, value_range: tuple[float, float]) -> NDArray[np.float64]:
    """Return a finite L1-normalized histogram."""

    histogram, _ = np.histogram(values, bins=bins, range=value_range)
    histogram = histogram.astype(np.float64)
    total = float(histogram.sum())
    if total <= 0:
        return np.zeros(bins, dtype=np.float64)
    return np.nan_to_num(histogram / total, nan=0.0, posinf=0.0, neginf=0.0)


def _rgb_lbp_scales(
    rgb: NDArray[np.uint8],
    *,
    scales: Sequence[tuple[int, int]],
    name: str,
) -> DescriptorBlockResult:
    parts = []
    names = []
    for channel_index, channel_name in enumerate(RGB_CHANNELS):
        for points, radius in scales:
            hist = _lbp_histogram(rgb[:, :, channel_index], points=points, radius=radius, method="uniform")
            parts.append(hist)
            names.extend(_feature_names(name, hist.size, suffix=f"{channel_name}_p{points}_r{radius}"))
    return _block(name, parts, names)


def _lbp_histogram(
    image: NDArray[np.uint8],
    *,
    points: int,
    radius: int,
    method: str,
) -> NDArray[np.float64]:
    codes = local_binary_pattern(image.astype(np.uint8), points, radius, method=method)
    bins = points + 2 if method == "uniform" else min(256, 2**min(points, 8))
    if method == "ror":
        codes = np.mod(codes, bins)
    return normalize_histogram(codes.ravel().astype(np.float64), bins=bins, value_range=(0, bins))


def _opponent_lbp_histogram(
    neighbor_channel: NDArray[np.uint8],
    center_channel: NDArray[np.uint8],
    *,
    points: int,
    radius: int,
) -> NDArray[np.float64]:
    height, width = center_channel.shape
    pad = int(np.ceil(radius))
    codes = np.zeros((height, width), dtype=np.int64)
    valid = np.zeros((height, width), dtype=bool)
    if height <= 2 * pad or width <= 2 * pad:
        return np.zeros(points + 2, dtype=np.float64)
    center = center_channel.astype(np.float64)
    neighbor = neighbor_channel.astype(np.float64)
    valid[pad : height - pad, pad : width - pad] = True
    for bit_index in range(points):
        angle = 2.0 * np.pi * bit_index / points
        dy = int(round(-np.sin(angle) * radius))
        dx = int(round(np.cos(angle) * radius))
        shifted = np.zeros_like(center)
        shifted[pad : height - pad, pad : width - pad] = neighbor[
            pad + dy : height - pad + dy,
            pad + dx : width - pad + dx,
        ]
        codes |= ((shifted >= center).astype(np.int64) << bit_index)
    lookup = _uniform_lookup(points)
    uniform_codes = lookup[codes]
    return normalize_histogram(uniform_codes[valid].astype(np.float64), bins=points + 2, value_range=(0, points + 2))


def _glcm_block(channels: Sequence[tuple[str, NDArray[np.uint8]]], *, name: str) -> DescriptorBlockResult:
    distances = (1, 2, 4)
    angles = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
    properties = ("contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation")
    levels = 16
    parts: list[float] = []
    names: list[str] = []
    for channel_name, channel in channels:
        quantized = np.floor(channel.astype(np.float64) / (256.0 / levels)).astype(np.uint8)
        quantized = np.clip(quantized, 0, levels - 1)
        matrix = graycomatrix(
            quantized,
            distances=distances,
            angles=angles,
            levels=levels,
            symmetric=True,
            normed=True,
        )
        for prop in properties:
            values = graycoprops(matrix, prop).astype(np.float64).ravel()
            parts.extend([float(np.mean(values)), float(np.std(values))])
            names.extend([f"{name}_{channel_name}_{prop}_mean", f"{name}_{channel_name}_{prop}_std"])
    return _block(name, [np.asarray(parts, dtype=np.float64)], names)


def _gabor_block(
    channels: Sequence[tuple[str, NDArray[np.uint8]]],
    *,
    name: str,
    device: str = "cpu",
) -> DescriptorBlockResult:
    frequencies = (0.05, 0.1, 0.2, 0.3)
    orientations = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
    parts: list[float] = []
    names: list[str] = []
    backends: set[str] = set()
    notes: set[str] = set()
    for channel_name, channel in channels:
        image = channel.astype(np.float64) / 255.0
        for frequency in frequencies:
            for theta in orientations:
                magnitude, backend, note = _gabor_magnitude(image, frequency=frequency, theta=theta, device=device)
                backends.add(backend)
                if note:
                    notes.add(note)
                entropy = _histogram_entropy(magnitude)
                stats = {
                    "mean": float(np.mean(magnitude)),
                    "std": float(np.std(magnitude)),
                    "energy": float(np.mean(magnitude * magnitude)),
                    "entropy": entropy,
                }
                suffix = f"{channel_name}_f{frequency:g}_t{int(round(theta * 100))}"
                for key, value in stats.items():
                    names.append(f"{name}_{suffix}_{key}")
                    parts.append(value)
    result = _block(name, [np.asarray(parts, dtype=np.float64)], names)
    note_parts = [f"backend={'+'.join(sorted(backends))}"] if backends else []
    note_parts.extend(sorted(notes))
    return DescriptorBlockResult(
        name=result.name,
        values=result.values,
        feature_names=result.feature_names,
        status=result.status,
        note="; ".join(note_parts),
    )


def _gabor_magnitude(
    image: NDArray[np.float64],
    *,
    frequency: float,
    theta: float,
    device: str,
) -> tuple[NDArray[np.float64], str, str]:
    if device == "cuda":
        try:
            return _torch_gabor_magnitude(image, frequency=frequency, theta=theta), "torch_cuda", ""
        except Exception as exc:  # pragma: no cover - depends on optional CUDA backend
            real, imag = gabor(image, frequency=frequency, theta=theta)
            return (
                np.sqrt((real * real) + (imag * imag)),
                "numpy_cpu",
                f"cuda_fallback={type(exc).__name__}",
            )
    real, imag = gabor(image, frequency=frequency, theta=theta)
    return np.sqrt((real * real) + (imag * imag)), "numpy_cpu", ""


def _torch_gabor_magnitude(
    image: NDArray[np.float64],
    *,
    frequency: float,
    theta: float,
) -> NDArray[np.float64]:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as functional  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError("torch CUDA is not available")
    kernel = np.asarray(gabor_kernel(frequency, theta=theta), dtype=np.complex128)
    real_kernel = np.flip(np.real(kernel), axis=(0, 1)).copy()
    imag_kernel = np.flip(np.imag(kernel), axis=(0, 1)).copy()
    pad_y = kernel.shape[0] // 2
    pad_x = kernel.shape[1] // 2
    tensor = torch.as_tensor(image, dtype=torch.float32, device="cuda").unsqueeze(0).unsqueeze(0)
    real_weight = torch.as_tensor(real_kernel, dtype=torch.float32, device="cuda").unsqueeze(0).unsqueeze(0)
    imag_weight = torch.as_tensor(imag_kernel, dtype=torch.float32, device="cuda").unsqueeze(0).unsqueeze(0)
    padded = functional.pad(tensor, (pad_x, pad_x, pad_y, pad_y), mode="reflect")
    real = functional.conv2d(padded, real_weight)
    imag = functional.conv2d(padded, imag_weight)
    magnitude = torch.sqrt((real * real) + (imag * imag)).squeeze()
    return magnitude.detach().cpu().numpy().astype(np.float64, copy=False)


def _lpq_histogram(image: NDArray[np.float64], *, window_size: int) -> NDArray[np.float64]:
    radius = (window_size - 1) / 2.0
    x = np.arange(-radius, radius + 1)
    alpha = 1.0 / max(window_size, 1)
    filters = [
        np.outer(np.ones(window_size), np.exp(-2j * np.pi * alpha * x)),
        np.outer(np.exp(-2j * np.pi * alpha * x), np.ones(window_size)),
        np.outer(np.exp(-2j * np.pi * alpha * x), np.exp(-2j * np.pi * alpha * x)),
        np.outer(np.exp(-2j * np.pi * alpha * x), np.exp(2j * np.pi * alpha * x)),
    ]
    responses = []
    for filt in filters:
        real = ndimage.convolve(image, np.real(filt), mode="reflect")
        imag = ndimage.convolve(image, np.imag(filt), mode="reflect")
        responses.extend([real, imag])
    codes = np.zeros(image.shape, dtype=np.uint16)
    for bit_index, response in enumerate(responses):
        codes |= ((response >= 0).astype(np.uint16) << bit_index)
    return normalize_histogram(codes.ravel().astype(np.float64), bins=256, value_range=(0, 256))


def _wavelet_block(channels: Sequence[tuple[str, NDArray[np.uint8]]], *, name: str) -> DescriptorBlockResult:
    if pywt is None:
        return DescriptorBlockResult(
            name=name,
            values=np.empty(0, dtype=np.float64),
            feature_names=(),
            status="unavailable",
            note="PyWavelets is not installed.",
        )
    parts: list[float] = []
    names: list[str] = []
    for channel_name, channel in channels:
        image = channel.astype(np.float64) / 255.0
        for wavelet in ("haar", "db2", "sym2"):
            max_level = min(2, pywt.dwt_max_level(min(image.shape), pywt.Wavelet(wavelet).dec_len))
            coeffs = pywt.wavedec2(image, wavelet=wavelet, level=max(max_level, 1), mode="periodization")
            detail_bands = []
            for level_index, details in enumerate(coeffs[1:], start=1):
                for band_name, band in zip(("horizontal", "vertical", "diagonal"), details):
                    detail_bands.append((f"l{level_index}_{band_name}", np.asarray(band, dtype=np.float64)))
            for band_name, band in detail_bands:
                values = np.abs(band).ravel()
                stats = {
                    "energy": float(np.mean(values * values)),
                    "mean_abs": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "entropy": _histogram_entropy(values),
                }
                for key, value in stats.items():
                    names.append(f"{name}_{channel_name}_{wavelet}_{band_name}_{key}")
                    parts.append(value)
    return _block(name, [np.asarray(parts, dtype=np.float64)], names)


def _distribution_stats(values: NDArray[np.float64]) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        values = np.zeros(1, dtype=np.float64)
    mean = float(np.mean(values))
    std = float(np.std(values))
    centered = values - mean
    scale = std if std > 1e-12 else 1.0
    skewness = float(np.mean((centered / scale) ** 3))
    kurtosis = float(np.mean((centered / scale) ** 4) - 3.0)
    return {
        "mean": mean,
        "median": float(np.median(values)),
        "std": std,
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "entropy": _histogram_entropy(values),
        "skewness": skewness,
        "kurtosis": kurtosis,
    }


def _histogram_entropy(values: NDArray[np.float64], *, bins: int = 32) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    if float(np.max(finite)) == float(np.min(finite)):
        return 0.0
    counts, _ = np.histogram(finite, bins=bins)
    counts = counts.astype(np.float64)
    probabilities = counts[counts > 0] / max(float(np.sum(counts)), 1.0)
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _uniform_lookup(points: int) -> NDArray[np.int64]:
    lookup = np.empty(2**points, dtype=np.int64)
    for code in range(2**points):
        bits = np.asarray([(code >> bit_index) & 1 for bit_index in range(points)])
        transitions = int(np.sum(bits != np.roll(bits, 1)))
        lookup[code] = int(np.sum(bits)) if transitions <= 2 else points + 1
    return lookup


def _block(name: str, parts: Sequence[NDArray[np.float64]], names: Sequence[str]) -> DescriptorBlockResult:
    values = np.concatenate([np.asarray(part, dtype=np.float64).ravel() for part in parts]) if parts else np.empty(0)
    return DescriptorBlockResult(
        name=name,
        values=np.nan_to_num(values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        feature_names=tuple(names),
    )


def _finite_result(result: DescriptorBlockResult) -> DescriptorBlockResult:
    if result.status != "completed":
        return result
    values = np.nan_to_num(result.values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if len(result.feature_names) != values.size:
        names = tuple(_feature_names(result.name, values.size))
    else:
        names = result.feature_names
    return DescriptorBlockResult(
        name=result.name,
        values=values,
        feature_names=names,
        status=result.status,
        note=result.note,
    )


def _feature_names(prefix: str, size: int, *, suffix: str = "") -> list[str]:
    suffix_text = f"_{suffix}" if suffix else ""
    return [f"{prefix}{suffix_text}_{index:04d}" for index in range(size)]
