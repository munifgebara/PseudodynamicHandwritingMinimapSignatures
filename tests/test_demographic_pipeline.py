from pathlib import Path

from openpyxl import Workbook

from pdhms.ml.minimap_texture_search import load_allowed_metadata, normalize_sex


def test_only_allowed_metadata_columns_are_used(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["ID", "Disease", "Age", "Sex", "UPDRS V", "LED"])
    sheet.append(["00001", "PD", 68, "F", 2, 1115])
    sheet.append(["00002", "H", 55, "M", None, None])
    path = tmp_path / "corpus.xlsx"
    workbook.save(path)

    metadata, audit = load_allowed_metadata(path)

    assert set(metadata["00001"]) == {"subject_id", "label", "age", "sex"}
    assert "UPDRS V" in audit["excluded_columns"]
    assert "LED" in audit["excluded_columns"]


def test_numeric_sex_codes_are_not_mapped_to_male_or_female() -> None:
    assert normalize_sex(0) == "code_0"
    assert normalize_sex(1) == "code_1"
    assert normalize_sex("Female") == "F"
