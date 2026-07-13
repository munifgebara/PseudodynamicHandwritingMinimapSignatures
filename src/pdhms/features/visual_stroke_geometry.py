"""Visual geometry and stroke-width features from Minimap V2 PNG images.

The features in this module are derived only from rendered PNG pixels. They do
not use original coordinates, timing, pressure, speed, or signal files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import morphology

FOREGROUND_THRESHOLD = 250
LIGHT_GRAY_MIN_INTENSITY = 200
LIGHT_GRAY_MAX_INTENSITY = 249
LIGHT_GRAY_CHANNEL_TOLERANCE = 8
WIDTH_HISTOGRAM_BINS = 8

GEOMETRY_FEATURE_NAMES = (
    "foreground_area",
    "foreground_area_ratio",
    "colored_foreground_area_ratio",
    "bounding_box_width",
    "bounding_box_height",
    "bounding_box_area",
    "bounding_box_aspect_ratio",
    "foreground_density_inside_bbox",
    "centroid_x_normalized",
    "centroid_y_normalized",
    "horizontal_spread",
    "vertical_spread",
    "number_of_connected_components",
    "largest_component_ratio",
    "skeleton_length",
    "skeleton_length_normalized",
    "number_of_endpoints",
    "number_of_branch_points",
    "orientation_entropy",
    "horizontal_orientation_ratio",
    "vertical_orientation_ratio",
    "diagonal_orientation_ratio",
)

WIDTH_FEATURE_NAMES = (
    "width_mean",
    "width_median",
    "width_std",
    "width_min",
    "width_max",
    "width_p10",
    "width_p25",
    "width_p75",
    "width_p90",
    "width_cv",
    "width_entropy",
    "width_thin_ratio",
    "width_medium_ratio",
    "width_thick_ratio",
    "width_hist_1",
    "width_hist_2",
    "width_hist_3",
    "width_hist_4",
    "width_hist_5",
    "width_hist_6",
    "width_hist_7",
    "width_hist_8",
)

VISUAL_GEOMETRY_WIDTH_FEATURE_NAMES = GEOMETRY_FEATURE_NAMES + WIDTH_FEATURE_NAMES


@dataclass(frozen=True)
class VisualFeatureResult:
    """Feature extraction result with status and warnings."""

    values: np.ndarray
    names: tuple[str, ...]
    status: str
    warnings: tuple[str, ...]


def load_rgb_image(path: Path) -> np.ndarray:
    """Load a PNG as an RGB uint8 array."""

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def foreground_mask(rgb: np.ndarray, *, threshold: int = FOREGROUND_THRESHOLD) -> np.ndarray:
    """Return all non-white foreground pixels."""

    _validate_rgb(rgb)
    return np.any(rgb < threshold, axis=2)


def light_gray_pen_up_mask(rgb: np.ndarray) -> np.ndarray:
    """Identify V2 pen-up gray pixels using only PNG color values.

    Pen-up pixels are high-intensity, non-white foreground pixels whose RGB
    channels differ only slightly from each other. This captures the V2 light
    gray dashed pen-up rendering without consulting signal data.
    """

    _validate_rgb(rgb)
    rgb_int = rgb.astype(np.int16)
    channel_range = rgb_int.max(axis=2) - rgb_int.min(axis=2)
    high_intensity = (rgb_int.min(axis=2) >= LIGHT_GRAY_MIN_INTENSITY) & (
        rgb_int.max(axis=2) <= LIGHT_GRAY_MAX_INTENSITY
    )
    return foreground_mask(rgb) & high_intensity & (channel_range <= LIGHT_GRAY_CHANNEL_TOLERANCE)


def colored_foreground_mask(rgb: np.ndarray) -> np.ndarray:
    """Return foreground excluding light-gray pen-up strokes."""

    return foreground_mask(rgb) & ~light_gray_pen_up_mask(rgb)


def extract_visual_geometry_width_features(rgb: np.ndarray) -> VisualFeatureResult:
    """Extract fixed visual geometry and stroke-width features from a PNG array."""

    _validate_rgb(rgb)
    foreground = foreground_mask(rgb)
    colored = colored_foreground_mask(rgb)
    warnings: list[str] = []

    geometry = _geometry_features(foreground, colored, image_shape=rgb.shape[:2])
    width_values, width_warnings = _width_features(colored)
    warnings.extend(width_warnings)

    values = np.asarray([*geometry, *width_values], dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    status = "completed" if not warnings else "completed_with_warnings"
    return VisualFeatureResult(
        values=values,
        names=VISUAL_GEOMETRY_WIDTH_FEATURE_NAMES,
        status=status,
        warnings=tuple(warnings),
    )


def extract_visual_geometry_width_features_from_path(path: Path) -> VisualFeatureResult:
    """Load a PNG and extract visual geometry and width features."""

    return extract_visual_geometry_width_features(load_rgb_image(path))


def visual_geometry_width_feature_names() -> list[str]:
    """Return feature names for the fixed geometry and width block."""

    return list(VISUAL_GEOMETRY_WIDTH_FEATURE_NAMES)


def _geometry_features(
    foreground: np.ndarray,
    colored: np.ndarray,
    *,
    image_shape: tuple[int, int],
) -> list[float]:
    height, width = image_shape
    total_pixels = float(height * width)
    foreground_area = int(np.sum(foreground))
    colored_area = int(np.sum(colored))

    if foreground_area == 0:
        bbox_width = 0
        bbox_height = 0
        bbox_area = 0
        bbox_aspect = 0.0
        density = 0.0
        centroid_x = 0.0
        centroid_y = 0.0
        horizontal_spread = 0.0
        vertical_spread = 0.0
    else:
        y_indices, x_indices = np.where(foreground)
        y_min = int(y_indices.min())
        y_max = int(y_indices.max()) + 1
        x_min = int(x_indices.min())
        x_max = int(x_indices.max()) + 1
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min
        bbox_area = bbox_width * bbox_height
        bbox_aspect = float(bbox_width / bbox_height) if bbox_height else 0.0
        density = float(foreground_area / bbox_area) if bbox_area else 0.0
        centroid_x = float(np.mean(x_indices) / max(width - 1, 1))
        centroid_y = float(np.mean(y_indices) / max(height - 1, 1))
        horizontal_spread = float(np.std(x_indices) / max(width, 1))
        vertical_spread = float(np.std(y_indices) / max(height, 1))

    labeled, component_count = ndimage.label(foreground)
    if component_count > 0:
        sizes = np.bincount(labeled.ravel())[1:]
        largest_component_ratio = float(sizes.max() / foreground_area) if foreground_area else 0.0
    else:
        largest_component_ratio = 0.0

    skeleton_mask = colored if np.any(colored) else foreground
    skeleton = morphology.skeletonize(skeleton_mask.astype(bool)) if np.any(skeleton_mask) else skeleton_mask
    skeleton_length = int(np.sum(skeleton))
    skeleton_length_normalized = float(skeleton_length / max(np.hypot(height, width), 1.0))
    endpoints, branch_points = _skeleton_node_counts(skeleton)
    orientation = _orientation_features(skeleton)

    return [
        float(foreground_area),
        float(foreground_area / total_pixels),
        float(colored_area / total_pixels),
        float(bbox_width),
        float(bbox_height),
        float(bbox_area),
        bbox_aspect,
        density,
        centroid_x,
        centroid_y,
        horizontal_spread,
        vertical_spread,
        float(component_count),
        largest_component_ratio,
        float(skeleton_length),
        skeleton_length_normalized,
        float(endpoints),
        float(branch_points),
        *orientation,
    ]


def _width_features(colored: np.ndarray) -> tuple[list[float], list[str]]:
    warnings: list[str] = []
    if not np.any(colored):
        warnings.append("colored_foreground_empty")
        return _empty_width_features(), warnings

    clean = _remove_tiny_components(colored.astype(bool), min_size=2)
    if not np.any(clean):
        clean = colored.astype(bool)
    skeleton = morphology.skeletonize(clean)
    distance = ndimage.distance_transform_edt(clean)
    local_width = 2.0 * distance[skeleton]
    if local_width.size == 0:
        warnings.append("skeleton_empty_width_features_zeroed")
        return _empty_width_features(), warnings

    local_width = np.asarray(local_width, dtype=np.float64)
    mean = float(np.mean(local_width))
    std = float(np.std(local_width))
    hist = _width_histogram(local_width)
    features = [
        mean,
        float(np.median(local_width)),
        std,
        float(np.min(local_width)),
        float(np.max(local_width)),
        float(np.percentile(local_width, 10)),
        float(np.percentile(local_width, 25)),
        float(np.percentile(local_width, 75)),
        float(np.percentile(local_width, 90)),
        float(std / mean) if mean > 0 else 0.0,
        _entropy_from_probabilities(hist),
        float(np.mean(local_width < 3.0)),
        float(np.mean((local_width >= 3.0) & (local_width < 6.0))),
        float(np.mean(local_width >= 6.0)),
        *hist.tolist(),
    ]
    return features, warnings


def _empty_width_features() -> list[float]:
    return [0.0] * len(WIDTH_FEATURE_NAMES)


def _width_histogram(widths: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(widths, dtype=np.float64), 0.5, 8.5)
    hist, _ = np.histogram(clipped, bins=WIDTH_HISTOGRAM_BINS, range=(0.5, 8.5))
    total = float(hist.sum())
    if total <= 0:
        return np.zeros(WIDTH_HISTOGRAM_BINS, dtype=np.float32)
    return (hist.astype(np.float32) / total).astype(np.float32)


def _entropy_from_probabilities(probabilities: Sequence[float]) -> float:
    probs = np.asarray(probabilities, dtype=np.float64)
    probs = probs[probs > 0]
    if probs.size == 0:
        return 0.0
    return float(-np.sum(probs * np.log2(probs)))


def _skeleton_node_counts(skeleton: np.ndarray) -> tuple[int, int]:
    if not np.any(skeleton):
        return 0, 0
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_count = ndimage.convolve(skeleton.astype(np.uint8), kernel, mode="constant", cval=0)
    neighbor_count = neighbor_count - skeleton.astype(np.uint8)
    endpoints = int(np.sum(skeleton & (neighbor_count == 1)))
    branch_points = int(np.sum(skeleton & (neighbor_count >= 3)))
    return endpoints, branch_points


def _orientation_features(skeleton: np.ndarray) -> list[float]:
    if not np.any(skeleton):
        return [0.0, 0.0, 0.0, 0.0]
    counts = np.zeros(4, dtype=np.float64)
    counts[0] = np.sum(skeleton[:, :-1] & skeleton[:, 1:])
    counts[1] = np.sum(skeleton[:-1, :] & skeleton[1:, :])
    counts[2] = np.sum(skeleton[:-1, :-1] & skeleton[1:, 1:])
    counts[3] = np.sum(skeleton[1:, :-1] & skeleton[:-1, 1:])
    total = float(counts.sum())
    if total <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    probabilities = counts / total
    entropy = _entropy_from_probabilities(probabilities) / np.log2(4.0)
    horizontal = float(probabilities[0])
    vertical = float(probabilities[1])
    diagonal = float(probabilities[2] + probabilities[3])
    return [float(entropy), horizontal, vertical, diagonal]


def _validate_rgb(rgb: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")


def _remove_tiny_components(mask: np.ndarray, *, min_size: int) -> np.ndarray:
    labeled, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labeled]
