from pathlib import Path
import json

from openpyxl import Workbook

from pdhms.visualization.viewer_exporter import export_viewer_data


def test_export_viewer_data_creates_index_and_subject_json(tmp_path: Path) -> None:
    dataset_root = tmp_path / "PaHaW"
    public_dir = dataset_root / "PaHaW_public" / "00053"
    metadata_dir = dataset_root / "PaHaW_files"
    public_dir.mkdir(parents=True)
    metadata_dir.mkdir(parents=True)

    _write_metadata(metadata_dir / "corpus_PaHaW.xlsx")
    _write_svc(public_dir / "00053__1_1.svc")

    output_dir = tmp_path / "viewer_data"
    result = export_viewer_data(
        dataset_root,
        output_dir,
        limit_subjects=1,
        overwrite=True,
    )

    assert result.subjects_count == 1
    index_payload = json.loads((output_dir / "index.json").read_text(encoding="utf-8"))
    subject_payload = json.loads(
        (output_dir / "subjects" / "subject_00053.json").read_text(encoding="utf-8")
    )

    assert index_payload["dataset"] == "PaHaW"
    assert index_payload["version"] == "viewer-data-v1"
    assert index_payload["subjects"][0]["json_path"] == "subjects/subject_00053.json"
    assert subject_payload["subject"]["subject_id"] == "00053"
    task = subject_payload["tasks"]["1"]
    assert task["available"] is True
    assert task["columns"][0:4] == ["x", "y", "timestamp", "relative_time_ms"]
    assert task["points"][0][0:4] == [20, 10, 100, 0]
    assert task["points"][1][8] > 0


def _write_metadata(path: Path) -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["ID", "Sex", "Disease", "Age"])
    worksheet.append(["00053", "F", "PD", 68])
    workbook.save(path)


def _write_svc(path: Path) -> None:
    path.write_text(
        "3\n"
        "10 20 100 1 300 400 100\n"
        "13 24 110 1 310 410 200\n"
        "16 28 120 0 320 420 300\n",
        encoding="utf-8",
    )
