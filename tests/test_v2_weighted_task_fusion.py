from __future__ import annotations

from pdhms.ml.minimap_v2_task_fusion import (
    FUSION_STRATEGIES,
    aggregate_subject_repetitions,
    fuse_oof_rows,
    reliability_weights,
)


def test_reliability_weights_use_inner_scores_only() -> None:
    weights = reliability_weights({2: 0.60, 3: 0.80, 4: 0.55}, selected_tasks=(2, 3))

    assert set(weights) == {2, 3}
    assert weights[3] > weights[2]
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_weighted_fusion_renormalizes_missing_tasks() -> None:
    rows = [
        {"repeat": 1, "outer_fold": 1, "subject_id": "00001", "task_id": 2, "y_true": "PD", "y_pred": "PD", "probability_pd": 0.8},
        {"repeat": 1, "outer_fold": 1, "subject_id": "00002", "task_id": 3, "y_true": "H", "y_pred": "H", "probability_pd": 0.2},
    ]
    strategy = next(item for item in FUSION_STRATEGIES if item.name == "E6_top3_reliability_weighted")

    fused = fuse_oof_rows(
        rows,
        strategy=strategy,
        task_scores_by_split={(1, 1): {2: 0.8, 3: 0.7, 4: 0.6}},
        threshold_by_split={(1, 1): 0.5},
    )

    assert len(fused) == 2
    assert all(0.0 <= row["probability_pd"] <= 1.0 for row in fused)


def test_subject_aggregation_produces_one_row_per_subject_and_method() -> None:
    rows = [
        {"fusion": "E1", "subject_id": "00001", "y_true": "PD", "probability_pd": 0.8, "selected_threshold": 0.5, "selected_tasks": "2 3"},
        {"fusion": "E1", "subject_id": "00001", "y_true": "PD", "probability_pd": 0.6, "selected_threshold": 0.5, "selected_tasks": "2 4"},
        {"fusion": "E1", "subject_id": "00002", "y_true": "H", "probability_pd": 0.2, "selected_threshold": 0.5, "selected_tasks": "3"},
    ]

    aggregated = aggregate_subject_repetitions(rows)

    assert len(aggregated) == 2
    assert {row["subject_id"] for row in aggregated} == {"00001", "00002"}
