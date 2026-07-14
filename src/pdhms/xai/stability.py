"""Stability metrics for repeated OOF XAI maps."""

from __future__ import annotations

from itertools import combinations

import numpy as np


def pearson_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation between two maps."""

    first = np.asarray(a, dtype=np.float64).ravel()
    second = np.asarray(b, dtype=np.float64).ravel()
    if np.std(first) == 0 or np.std(second) == 0:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def spearman_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Spearman correlation between two maps."""

    first = np.asarray(a, dtype=np.float64).ravel()
    second = np.asarray(b, dtype=np.float64).ravel()
    first_ranks = np.argsort(np.argsort(first))
    second_ranks = np.argsort(np.argsort(second))
    return pearson_correlation(first_ranks, second_ranks)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two maps."""

    first = np.asarray(a, dtype=np.float64).ravel()
    second = np.asarray(b, dtype=np.float64).ravel()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator == 0:
        return 0.0
    return float(np.dot(first, second) / denominator)


def topk_overlap(a: np.ndarray, b: np.ndarray, fraction: float) -> float:
    """Compute overlap of top attribution pixels."""

    first = np.asarray(a, dtype=np.float64).ravel()
    second = np.asarray(b, dtype=np.float64).ravel()
    k = max(1, int(round(fraction * first.size)))
    first_top = set(np.argpartition(first, -k)[-k:])
    second_top = set(np.argpartition(second, -k)[-k:])
    return float(len(first_top & second_top) / k)


def structural_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute structural similarity when scikit-image is available."""

    try:
        from skimage.metrics import structural_similarity as ssim
    except ImportError:
        return 0.0
    first = np.asarray(a, dtype=np.float32)
    second = np.asarray(b, dtype=np.float32)
    data_range = float(max(first.max(), second.max()) - min(first.min(), second.min()))
    if data_range <= 0:
        return 0.0
    return float(ssim(first, second, data_range=data_range))


def pairwise_stability(maps: list[np.ndarray]) -> dict[str, float]:
    """Average pairwise stability metrics across repeated maps."""

    if len(maps) < 2:
        return {
            "pearson": 1.0,
            "spearman": 1.0,
            "cosine_similarity": 1.0,
            "top10_overlap": 1.0,
            "top20_overlap": 1.0,
            "structural_similarity": 1.0,
            "n_pairs": 0.0,
        }
    values = {
        "pearson": [],
        "spearman": [],
        "cosine_similarity": [],
        "top10_overlap": [],
        "top20_overlap": [],
        "structural_similarity": [],
    }
    for first, second in combinations(maps, 2):
        values["pearson"].append(pearson_correlation(first, second))
        values["spearman"].append(spearman_correlation(first, second))
        values["cosine_similarity"].append(cosine_similarity(first, second))
        values["top10_overlap"].append(topk_overlap(first, second, 0.10))
        values["top20_overlap"].append(topk_overlap(first, second, 0.20))
        values["structural_similarity"].append(structural_similarity(first, second))
    summary = {key: float(np.mean(metric_values)) for key, metric_values in values.items()}
    summary["n_pairs"] = float(len(next(iter(values.values()))))
    return summary


def aggregate_maps(maps: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and standard-deviation heatmaps."""

    stacked = np.stack(maps, axis=0).astype(np.float32)
    return stacked.mean(axis=0), stacked.std(axis=0)

