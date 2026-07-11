"""Histogram normalization transforms for texture descriptors."""

from __future__ import annotations

from typing import Literal

import numpy as np

HistogramNormalization = Literal["l1", "l2", "hellinger"]
VALID_HISTOGRAM_NORMALIZATIONS: tuple[HistogramNormalization, ...] = (
    "l1",
    "l2",
    "hellinger",
)


def normalize_histogram_features(
    features: np.ndarray,
    method: HistogramNormalization = "l1",
) -> np.ndarray:
    """Normalize a one-dimensional histogram feature vector."""

    array = np.asarray(features, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError("Histogram normalization expects a one-dimensional vector.")

    if method == "l1":
        normalized = _l1(array)
    elif method == "l2":
        normalized = _l2(array)
    elif method == "hellinger":
        normalized = _l2(np.sqrt(np.maximum(_l1(array), 0.0)))
    else:
        raise ValueError(f"Unsupported histogram normalization: {method}")
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _l1(array: np.ndarray) -> np.ndarray:
    total = float(np.sum(np.abs(array)))
    if total <= 0:
        return np.zeros_like(array, dtype=np.float32)
    return array / total


def _l2(array: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(array))
    if norm <= 0:
        return np.zeros_like(array, dtype=np.float32)
    return array / norm
