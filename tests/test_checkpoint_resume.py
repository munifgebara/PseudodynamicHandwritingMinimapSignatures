from pathlib import Path

import csv

from pdhms.ml.dynamic_minimap_fusion_runner import (
    FusionStudyConfig,
    _load_checkpoint,
    _load_existing_oof,
    _selected_feature_rows_from_oof,
    _save_checkpoint,
)


def test_checkpoint_roundtrip_supports_resume(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    config = FusionStudyConfig(
        issue_id="GH-test",
        issue_url="https://example.test",
        dataset_root=tmp_path,
        minimaps_root=tmp_path,
        metadata_path=tmp_path / "metadata.xlsx",
        output_root=tmp_path,
        tasks=(2, 3),
    )

    _save_checkpoint(
        checkpoint,
        completed_keys={"repeat_01_fold_01"},
        config=config,
        started_at="2026-01-01T00:00:00",
        command="python -u script.py",
    )
    loaded = _load_checkpoint(checkpoint)

    assert loaded["completed_fold_keys"] == ["repeat_01_fold_01"]
    assert "--resume" in loaded["resume_command_hint"]


def test_resume_loads_only_task_level_oof_rows(tmp_path: Path) -> None:
    path = tmp_path / "all_oof_predictions.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "repeat",
                "outer_fold",
                "subject_id",
                "task_id",
                "level",
                "probability_pd",
                "inner_macro_f1",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "repeat": "1",
                "outer_fold": "1",
                "subject_id": "00001",
                "task_id": "2",
                "level": "task",
                "probability_pd": "0.7",
                "inner_macro_f1": "0.6",
            }
        )
        writer.writerow(
            {
                "repeat": "1",
                "outer_fold": "1",
                "subject_id": "00001",
                "task_id": "",
                "level": "subject",
                "probability_pd": "0.7",
                "inner_macro_f1": "",
            }
        )

    rows = _load_existing_oof(path)

    assert len(rows) == 1
    assert rows[0]["task_id"] == 2


def test_resume_can_reconstruct_selected_feature_metadata() -> None:
    rows = [
        {
            "repeat": 1,
            "outer_fold": 1,
            "task_id": 2,
            "representation": "dynamic_only",
            "classifier": "linear_svm",
            "level": "task",
            "status": "completed",
            "feature_selection": "k20",
            "n_features": 20,
            "inner_macro_f1": 0.6,
        },
        {
            "repeat": 1,
            "outer_fold": 1,
            "task_id": "",
            "representation": "dynamic_only",
            "classifier": "linear_svm",
            "level": "subject",
            "status": "completed",
        },
    ]

    selected = _selected_feature_rows_from_oof(rows)

    assert len(selected) == 1
    assert selected[0]["selected_features"] == "unavailable_after_resume"
    assert selected[0]["n_features"] == 20
