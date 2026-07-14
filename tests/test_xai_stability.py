"""Explanation stability tests."""

import numpy as np

from pdhms.xai.stability import pairwise_stability, topk_overlap


def test_identical_maps_are_stable() -> None:
    first = np.eye(8, dtype=np.float32)
    second = first.copy()

    metrics = pairwise_stability([first, second])

    assert metrics["pearson"] > 0.99
    assert metrics["spearman"] > 0.99
    assert metrics["cosine_similarity"] > 0.99
    assert metrics["top10_overlap"] == 1.0


def test_topk_overlap_uses_same_subject_task_maps() -> None:
    values = np.arange(16, dtype=np.float32).reshape(4, 4)

    assert topk_overlap(values, values, 0.25) == 1.0

