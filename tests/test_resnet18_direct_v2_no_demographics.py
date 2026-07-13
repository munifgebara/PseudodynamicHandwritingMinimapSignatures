from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook

from pdhms.ml.minimap_v2_resnet18 import load_subject_labels, samples_to_frame


def test_metadata_loader_ignores_age_and_sex_columns(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["ID", "Age", "Sex", "Diagnosis"])
    sheet.append([1, 72, "F", "PD"])
    sheet.append([2, 65, "M", "H"])
    path = tmp_path / "metadata.xlsx"
    workbook.save(path)

    assert load_subject_labels(path) == {"00001": "PD", "00002": "H"}


def test_input_frame_has_no_demographic_columns() -> None:
    assert "age" not in samples_to_frame([]).columns
    assert "sex" not in samples_to_frame([]).columns
