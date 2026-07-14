from __future__ import annotations

from pathlib import Path

import pandas as pd

from pdhms.ml.minimap_v2_resnet18 import ResNet18Config, compare_with_no_augmentation_baseline


def aggregate_rows(task_id: int | None = None) -> list[dict[str, object]]:
    rows = [
        ("00001", "H", 0.20, "H"),
        ("00002", "PD", 0.80, "PD"),
        ("00003", "H", 0.70, "PD"),
        ("00004", "PD", 0.40, "H"),
    ]
    output = []
    for subject_id, label, probability, prediction in rows:
        row: dict[str, object] = {
            "subject_id": subject_id,
            "true_label": label,
            "mean_probability": probability,
            "final_prediction": prediction,
        }
        if task_id is not None:
            row["task_id"] = task_id
        output.append(row)
    return output


def test_safe_aug_comparison_is_paired_by_subject(tmp_path: Path) -> None:
    baseline_root = tmp_path / "metrics" / "minimap_v2_resnet18"
    baseline_root.mkdir(parents=True)
    pd.DataFrame(aggregate_rows()).to_csv(baseline_root / "subject_aggregated_predictions.csv", index=False)
    task_rows = []
    for task_id in (1, 3, 7):
        task_rows.extend(aggregate_rows(task_id))
    pd.DataFrame(task_rows).to_csv(baseline_root / "task_aggregated_predictions.csv", index=False)

    augmented_ensemble = [
        {"subject_id": "00001", "true_label": "H", "mean_probability": 0.10, "final_prediction": "H"},
        {"subject_id": "00002", "true_label": "PD", "mean_probability": 0.90, "final_prediction": "PD"},
        {"subject_id": "00003", "true_label": "H", "mean_probability": 0.30, "final_prediction": "H"},
        {"subject_id": "00004", "true_label": "PD", "mean_probability": 0.70, "final_prediction": "PD"},
    ]
    augmented_tasks = []
    for task_id in (1, 3, 7):
        for row in augmented_ensemble:
            augmented_tasks.append({**row, "task_id": task_id})
    config = ResNet18Config(
        minimaps_root=tmp_path,
        metadata=tmp_path / "metadata.xlsx",
        splits=tmp_path / "splits.json",
        output_root=tmp_path,
        mode="smoke",
    )

    payload = compare_with_no_augmentation_baseline(
        task_aggregated=augmented_tasks,
        subject_aggregated=augmented_ensemble,
        config=config,
    )

    assert payload["status"] == "completed"
    assert len(payload["comparisons"]) == 4
    assert all(row["n_subjects"] == 4 for row in payload["comparisons"])
