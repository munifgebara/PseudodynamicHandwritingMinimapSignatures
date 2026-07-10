from pathlib import Path

from openpyxl import Workbook

from pdhms.pahaw.metadata_loader import load_subject_metadata


def test_load_subject_metadata_normalizes_expected_columns(tmp_path: Path) -> None:
    dataset_root = tmp_path / "PaHaW"
    metadata_dir = dataset_root / "PaHaW_files"
    metadata_dir.mkdir(parents=True)
    workbook_path = metadata_dir / "corpus_PaHaW.xlsx"

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(
        [
            "ID",
            "Sex",
            "Disease",
            "PD status",
            "Age",
            "Dominant hand",
            "LED",
            "UPDRS V",
            "Length of PD",
        ]
    )
    worksheet.append(["53", "M", "PD", "ON", 70, "R", 100.0, 2, 5])
    workbook.save(workbook_path)

    metadata = load_subject_metadata(dataset_root)

    subject = metadata["00053"]
    assert subject.subject_id == "00053"
    assert subject.disease == "PD"
    assert subject.sex == "M"
    assert subject.age == 70
    assert subject.led == 100
    assert subject.updrs_v == 2
    assert subject.length_of_pd == 5
