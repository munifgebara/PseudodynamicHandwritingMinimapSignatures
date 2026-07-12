from pdhms.ml.minimap_subject_fusion import fuse_task_predictions, reliability_weights


def test_subject_fusion_handles_top_k_and_weighted_probabilities() -> None:
    rows = [
        {"repeat": 1, "outer_fold": 1, "subject_id": "00001", "task_id": 2, "scenario": "texture_only", "descriptor_set": "D3", "classifier": "nested_grid", "modeling": "task_specific", "y_true": "PD", "y_pred": "PD", "probability_pd": 0.8},
        {"repeat": 1, "outer_fold": 1, "subject_id": "00001", "task_id": 3, "scenario": "texture_only", "descriptor_set": "D3", "classifier": "nested_grid", "modeling": "task_specific", "y_true": "PD", "y_pred": "H", "probability_pd": 0.4},
        {"repeat": 1, "outer_fold": 1, "subject_id": "00001", "task_id": 4, "scenario": "texture_only", "descriptor_set": "D3", "classifier": "nested_grid", "modeling": "task_specific", "y_true": "PD", "y_pred": "PD", "probability_pd": 0.7},
    ]
    weights = reliability_weights({2: 0.8, 3: 0.5, 4: 0.7})

    fused = fuse_task_predictions(rows, task_weights=weights, strategies=("top2_reliability_weighted_probability_average",), thresholds=(0.5,))

    assert len(fused) == 1
    assert fused[0]["selected_tasks"] == "2 4"
    assert fused[0]["y_pred"] == "PD"
