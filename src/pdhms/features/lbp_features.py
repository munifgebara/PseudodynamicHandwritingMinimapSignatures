"""LBP feature extraction for semantic RGB handwriting minimaps.

The Minimap Encoding V2 RGB channels are semantic rather than photographic:
red encodes pressure, green encodes altitude, and blue encodes azimuth.
Stroke width encodes inverse writing speed and is not read from a color
channel. These helpers keep feature extraction independent from model training
so the same descriptors can be reused by scripts, notebooks, and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern

LOGGER = logging.getLogger(__name__)

RGB_CHANNEL_NAMES = ("R", "G", "B")


@dataclass(frozen=True)
class FeatureExtractionConfig:
    """Configuration shared by minimap image feature extractors."""

    image_size: int = 256
    crop_content: bool = False
    content_threshold: int = 245
    crop_margin: int = 8
    mask_background: bool = False


@dataclass(frozen=True)
class LBPParameters:
    """Parameters for a single LBP extraction scale."""

    points: int = 8
    radius: float = 1.0
    method: str = "uniform"


def load_minimap_rgb(path: Path, config: FeatureExtractionConfig) -> np.ndarray:
    """Load a minimap PNG as an RGB image array.

    Alpha channels are composited through Pillow's RGB conversion. When
    ``crop_content`` is enabled, the image is cropped around non-white pixels
    before resizing to the configured square size.
    """

    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)

    if config.crop_content:
        rgb, cropped = crop_rgb_content(
            rgb,
            threshold=config.content_threshold,
            margin=config.crop_margin,
        )
        if not cropped:
            LOGGER.warning("No minimap content detected for crop: %s", path)

    if config.image_size > 0 and rgb.shape[:2] != (config.image_size, config.image_size):
        image = Image.fromarray(rgb, mode="RGB")
        image = image.resize((config.image_size, config.image_size), Image.Resampling.BILINEAR)
        rgb = np.asarray(image, dtype=np.uint8)

    return rgb


def crop_rgb_content(
    rgb: np.ndarray,
    *,
    threshold: int = 245,
    margin: int = 8,
) -> tuple[np.ndarray, bool]:
    """Crop an RGB image around non-white minimap content.

    The white background dominates many minimaps. This crop keeps a small
    margin around pixels that are darker than ``threshold`` in at least one
    channel. If no content is detected, the original image is returned.
    """

    mask = content_mask_rgb(rgb, threshold=threshold)
    if not np.any(mask):
        return rgb, False

    ys, xs = np.where(mask)
    top = max(int(ys.min()) - margin, 0)
    bottom = min(int(ys.max()) + margin + 1, rgb.shape[0])
    left = max(int(xs.min()) - margin, 0)
    right = min(int(xs.max()) + margin + 1, rgb.shape[1])
    return rgb[top:bottom, left:right], True


def content_mask_rgb(rgb: np.ndarray, *, threshold: int = 245) -> np.ndarray:
    """Return a mask for pixels that are likely handwriting content."""

    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")
    return np.any(rgb[:, :, :3] < threshold, axis=2)


def rgb_to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert semantic RGB minimap channels to luminance grayscale."""

    rgb_float = rgb[:, :, :3].astype(np.float32)
    return (
        0.299 * rgb_float[:, :, 0]
        + 0.587 * rgb_float[:, :, 1]
        + 0.114 * rgb_float[:, :, 2]
    ).astype(np.uint8)


def extract_grayscale_lbp(
    rgb: np.ndarray,
    *,
    parameters: LBPParameters | None = None,
    use_content_mask: bool = False,
) -> np.ndarray:
    """Extract a normalized grayscale LBP histogram."""

    parameters = parameters or LBPParameters()
    mask = content_mask_rgb(rgb) if use_content_mask else None
    return lbp_histogram(
        rgb_to_grayscale(rgb),
        points=parameters.points,
        radius=parameters.radius,
        method=parameters.method,
        mask=mask,
    )


def extract_rgb_channel_lbp(
    rgb: np.ndarray,
    *,
    parameters: LBPParameters | None = None,
    use_content_mask: bool = False,
) -> np.ndarray:
    """Extract concatenated LBP histograms from R, G, and B channels."""

    parameters = parameters or LBPParameters()
    mask = content_mask_rgb(rgb) if use_content_mask else None
    histograms = [
        lbp_histogram(
            rgb[:, :, channel_index],
            points=parameters.points,
            radius=parameters.radius,
            method=parameters.method,
            mask=mask,
        )
        for channel_index in range(3)
    ]
    return np.concatenate(histograms)


def extract_rgb_spatial_grid_lbp(
    rgb: np.ndarray,
    *,
    grid_size: int = 4,
    parameters: LBPParameters | None = None,
    use_content_mask: bool = False,
) -> np.ndarray:
    """Extract channel-wise LBP histograms from a spatial grid."""

    if grid_size <= 0:
        raise ValueError("grid_size must be positive.")

    parameters = parameters or LBPParameters()
    full_mask = content_mask_rgb(rgb) if use_content_mask else None
    row_slices = _grid_slices(rgb.shape[0], grid_size)
    col_slices = _grid_slices(rgb.shape[1], grid_size)
    histograms: list[np.ndarray] = []

    for row_slice in row_slices:
        for col_slice in col_slices:
            cell_mask = (
                full_mask[row_slice, col_slice] if full_mask is not None else None
            )
            for channel_index in range(3):
                histograms.append(
                    lbp_histogram(
                        rgb[row_slice, col_slice, channel_index],
                        points=parameters.points,
                        radius=parameters.radius,
                        method=parameters.method,
                        mask=cell_mask,
                    )
                )

    return np.concatenate(histograms)


def extract_rgb_multiscale_lbp(
    rgb: np.ndarray,
    *,
    scales: Sequence[LBPParameters] | None = None,
    use_content_mask: bool = False,
) -> np.ndarray:
    """Extract RGB channel LBP histograms across multiple LBP scales."""

    scales = scales or (
        LBPParameters(points=8, radius=1),
        LBPParameters(points=16, radius=2),
    )
    histograms = [
        extract_rgb_channel_lbp(
            rgb,
            parameters=scale,
            use_content_mask=use_content_mask,
        )
        for scale in scales
    ]
    return np.concatenate(histograms)


def extract_opponent_semantic_lbp(
    rgb: np.ndarray,
    *,
    parameters: LBPParameters | None = None,
    use_content_mask: bool = False,
) -> np.ndarray:
    """Extract semantic opponent-channel LBP histograms.

    The pair name ``A-B`` means that the neighborhood is sampled from channel
    A and compared against the center pixel in channel B. Same-channel pairs
    use standard uniform LBP.
    """

    parameters = parameters or LBPParameters()
    pairs = (
        (0, 0),
        (1, 1),
        (2, 2),
        (0, 1),
        (1, 0),
        (0, 2),
        (2, 0),
        (1, 2),
        (2, 1),
    )
    mask = content_mask_rgb(rgb) if use_content_mask else None
    histograms: list[np.ndarray] = []

    for neighbor_index, center_index in pairs:
        if neighbor_index == center_index:
            histograms.append(
                lbp_histogram(
                    rgb[:, :, neighbor_index],
                    points=parameters.points,
                    radius=parameters.radius,
                    method=parameters.method,
                    mask=mask,
                )
            )
            continue

        histograms.append(
            opponent_lbp_histogram(
                neighbor_channel=rgb[:, :, neighbor_index],
                center_channel=rgb[:, :, center_index],
                points=parameters.points,
                radius=parameters.radius,
                method=parameters.method,
                mask=mask,
            )
        )

    return np.concatenate(histograms)


def extract_joint_rgb_lbp(
    rgb: np.ndarray,
    *,
    parameters: LBPParameters | None = None,
    levels: int = 4,
    use_content_mask: bool = False,
) -> np.ndarray:
    """Extract a controlled joint RGB LBP histogram.

    Full joint RGB LBP can become high dimensional. This representation
    quantizes each channel's uniform LBP codes to ``levels`` bins and combines
    the three quantized codes into a single joint index.
    """

    if levels <= 1:
        raise ValueError("levels must be greater than 1.")

    parameters = parameters or LBPParameters()
    n_bins = lbp_bin_count(parameters.points, parameters.method)
    codes = []
    for channel_index in range(3):
        lbp_codes = local_binary_pattern(
            rgb[:, :, channel_index].astype(np.uint8),
            parameters.points,
            parameters.radius,
            parameters.method,
        )
        quantized = np.floor(lbp_codes / max(n_bins, 1) * levels).astype(np.int64)
        codes.append(np.clip(quantized, 0, levels - 1))

    joint_codes = codes[0] * (levels * levels) + codes[1] * levels + codes[2]
    values = joint_codes.ravel()
    if use_content_mask:
        mask = content_mask_rgb(rgb).ravel()
        values = values[mask]

    return normalized_histogram(values, bins=levels**3, value_range=(0, levels**3))


def lbp_histogram(
    channel: np.ndarray,
    *,
    points: int = 8,
    radius: float = 1.0,
    method: str = "uniform",
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a normalized LBP histogram for one image channel."""

    codes = local_binary_pattern(
        channel.astype(np.uint8),
        points,
        radius,
        method,
    )
    values = codes.ravel()
    if mask is not None:
        if mask.shape != channel.shape:
            raise ValueError("mask shape must match channel shape.")
        values = values[mask.ravel()]

    n_bins = lbp_bin_count(points, method)
    return normalized_histogram(values, bins=n_bins, value_range=(0, n_bins))


def opponent_lbp_histogram(
    *,
    neighbor_channel: np.ndarray,
    center_channel: np.ndarray,
    points: int = 8,
    radius: float = 1.0,
    method: str = "uniform",
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a normalized opponent-channel LBP histogram."""

    if method != "uniform":
        raise ValueError("Opponent LBP currently supports method='uniform' only.")
    if points > 12:
        raise ValueError("Opponent LBP supports up to 12 points to keep code maps small.")
    if neighbor_channel.shape != center_channel.shape:
        raise ValueError("Opponent LBP channels must have the same shape.")

    codes, valid_mask = opponent_lbp_codes(
        neighbor_channel=neighbor_channel,
        center_channel=center_channel,
        points=points,
        radius=radius,
    )
    if mask is not None:
        valid_mask = np.logical_and(valid_mask, mask)

    values = codes[valid_mask]
    n_bins = lbp_bin_count(points, method)
    return normalized_histogram(values, bins=n_bins, value_range=(0, n_bins))


def opponent_lbp_codes(
    *,
    neighbor_channel: np.ndarray,
    center_channel: np.ndarray,
    points: int = 8,
    radius: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return uniform opponent LBP codes and a validity mask."""

    height, width = center_channel.shape
    pad = int(np.ceil(radius))
    if height <= 2 * pad or width <= 2 * pad:
        return (
            np.zeros_like(center_channel, dtype=np.int64),
            np.zeros_like(center_channel, dtype=bool),
        )

    center = center_channel.astype(np.float32)
    neighbor = neighbor_channel.astype(np.float32)
    raw_codes = np.zeros_like(center, dtype=np.int64)
    valid_mask = np.zeros_like(center, dtype=bool)
    valid_mask[pad : height - pad, pad : width - pad] = True

    offsets = _circular_offsets(points, radius)
    for bit_index, (dy, dx) in enumerate(offsets):
        shifted = np.zeros_like(center, dtype=np.float32)
        shifted[pad : height - pad, pad : width - pad] = neighbor[
            pad + dy : height - pad + dy,
            pad + dx : width - pad + dx,
        ]
        raw_codes |= ((shifted >= center).astype(np.int64) << bit_index)

    lookup = _uniform_lookup(points)
    uniform_codes = lookup[raw_codes]
    return uniform_codes, valid_mask


def lbp_bin_count(points: int, method: str = "uniform") -> int:
    """Return the expected histogram bin count for an LBP method."""

    if method == "uniform":
        return points + 2
    return 2**points


def normalized_histogram(
    values: np.ndarray,
    *,
    bins: int,
    value_range: tuple[float, float],
) -> np.ndarray:
    """Return a finite histogram normalized to sum to one when possible."""

    if values.size == 0:
        return np.zeros(bins, dtype=np.float32)

    histogram, _ = np.histogram(values, bins=bins, range=value_range)
    histogram = histogram.astype(np.float32)
    total = float(histogram.sum())
    if total <= 0:
        return np.zeros(bins, dtype=np.float32)
    return np.nan_to_num(histogram / total, nan=0.0, posinf=0.0, neginf=0.0)


def _grid_slices(length: int, grid_size: int) -> list[slice]:
    edges = np.linspace(0, length, grid_size + 1, dtype=int)
    return [slice(int(edges[index]), int(edges[index + 1])) for index in range(grid_size)]


def _circular_offsets(points: int, radius: float) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    for index in range(points):
        angle = 2.0 * np.pi * index / points
        dy = int(round(-np.sin(angle) * radius))
        dx = int(round(np.cos(angle) * radius))
        offsets.append((dy, dx))
    return offsets


def _uniform_lookup(points: int) -> np.ndarray:
    size = 2**points
    lookup = np.empty(size, dtype=np.int64)
    for code in range(size):
        bits = np.array([(code >> bit_index) & 1 for bit_index in range(points)])
        transitions = int(np.sum(bits != np.roll(bits, 1)))
        lookup[code] = int(bits.sum()) if transitions <= 2 else points + 1
    return lookup
