from pathlib import Path

from pdhms.pahaw.svc_integrity import audit_svc_file, audit_svc_tree, invalid_svc_subject_tasks


def test_svc_audit_detects_declared_count_mismatch(tmp_path: Path) -> None:
    svc = tmp_path / "00001__2_1.svc"
    svc.write_text("3\n1 2 3 1 4 5 6\n2 3 4 1 5 6 7\n", encoding="utf-8")

    record = audit_svc_file(svc)

    assert record.subject_id == "00001"
    assert record.task_id == 2
    assert record.status == "declared_count_mismatch"
    assert record.mismatch_absolute == 1


def test_svc_audit_records_malformed_rows(tmp_path: Path) -> None:
    svc = tmp_path / "00002__3_1.svc"
    svc.write_text("2\n1 2 3\n2 3 4 1 5 6 7\n", encoding="utf-8")

    record = audit_svc_file(svc)

    assert record.status == "malformed_rows"
    assert record.invalid_rows == 1
    assert record.malformed_line_numbers == (2,)


def test_invalid_svc_subject_tasks_are_reported(tmp_path: Path) -> None:
    root = tmp_path / "PaHaW_public"
    root.mkdir()
    (root / "00003__4_1.svc").write_text("2\n1 2 3 1 4 5 6\n", encoding="utf-8")

    records = audit_svc_tree(tmp_path)

    assert ("00003", 4) in invalid_svc_subject_tasks(records)
