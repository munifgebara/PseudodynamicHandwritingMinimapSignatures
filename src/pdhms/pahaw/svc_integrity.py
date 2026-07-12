"""Integrity audit for PaHaW `.svc` files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from pdhms.pahaw.dataset_index import normalize_subject_id, parse_svc_file_info


VALID_SVC_STATUSES = (
    "valid",
    "declared_count_mismatch",
    "malformed_rows",
    "empty",
    "unreadable",
)


@dataclass(frozen=True)
class SVCIntegrityRecord:
    """Integrity audit record for one `.svc` file."""

    subject_id: str
    task_id: int | None
    path: str
    declared_point_count: int | None
    raw_nonempty_data_rows: int
    valid_parsed_rows: int
    invalid_rows: int
    mismatch_absolute: int | None
    mismatch_percentage: float | None
    malformed_line_numbers: tuple[int, ...]
    status: str

    def to_dict(self) -> dict[str, object]:
        """Return a serializable record."""

        return {
            "subject_id": self.subject_id,
            "task_id": self.task_id,
            "path": self.path,
            "declared_point_count": self.declared_point_count,
            "raw_nonempty_data_rows": self.raw_nonempty_data_rows,
            "valid_parsed_rows": self.valid_parsed_rows,
            "invalid_rows": self.invalid_rows,
            "mismatch_absolute": self.mismatch_absolute,
            "mismatch_percentage": self.mismatch_percentage,
            "malformed_line_numbers": " ".join(str(item) for item in self.malformed_line_numbers),
            "status": self.status,
        }


def audit_svc_file(path: Path) -> SVCIntegrityRecord:
    """Audit one PaHaW `.svc` file without modifying it."""

    path = Path(path)
    info = parse_svc_file_info(path)
    subject_id = info.subject_id if info else normalize_subject_id(path.stem.split("__")[0])
    task_id = info.task_id if info else None

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return SVCIntegrityRecord(
            subject_id=subject_id,
            task_id=task_id,
            path=str(path),
            declared_point_count=None,
            raw_nonempty_data_rows=0,
            valid_parsed_rows=0,
            invalid_rows=0,
            mismatch_absolute=None,
            mismatch_percentage=None,
            malformed_line_numbers=(),
            status="unreadable",
        )

    if not lines:
        return SVCIntegrityRecord(
            subject_id=subject_id,
            task_id=task_id,
            path=str(path),
            declared_point_count=None,
            raw_nonempty_data_rows=0,
            valid_parsed_rows=0,
            invalid_rows=0,
            mismatch_absolute=None,
            mismatch_percentage=None,
            malformed_line_numbers=(),
            status="empty",
        )

    try:
        declared = int(lines[0].strip())
    except ValueError:
        declared = None

    raw_nonempty = 0
    valid_rows = 0
    malformed: list[int] = []
    for line_number, line in enumerate(lines[1:], start=2):
        stripped = line.strip()
        if not stripped:
            continue
        raw_nonempty += 1
        parts = stripped.split()
        if len(parts) != 7:
            malformed.append(line_number)
            continue
        try:
            [float(part) for part in parts]
        except ValueError:
            malformed.append(line_number)
            continue
        valid_rows += 1

    mismatch_absolute = None if declared is None else abs(declared - valid_rows)
    mismatch_percentage = (
        None
        if declared in {None, 0}
        else float(mismatch_absolute or 0) / float(declared)
    )
    if raw_nonempty == 0 and declared in {None, 0}:
        status = "empty"
    elif malformed:
        status = "malformed_rows"
    elif declared is not None and declared != valid_rows:
        status = "declared_count_mismatch"
    else:
        status = "valid"

    return SVCIntegrityRecord(
        subject_id=subject_id,
        task_id=task_id,
        path=str(path),
        declared_point_count=declared,
        raw_nonempty_data_rows=raw_nonempty,
        valid_parsed_rows=valid_rows,
        invalid_rows=len(malformed),
        mismatch_absolute=mismatch_absolute,
        mismatch_percentage=mismatch_percentage,
        malformed_line_numbers=tuple(malformed),
        status=status,
    )


def audit_svc_tree(dataset_root: Path) -> list[SVCIntegrityRecord]:
    """Audit all `.svc` files below a PaHaW dataset root."""

    dataset_root = Path(dataset_root)
    search_root = dataset_root / "PaHaW_public"
    if not search_root.exists():
        search_root = dataset_root
    return [audit_svc_file(path) for path in sorted(search_root.rglob("*.svc"))]


def invalid_svc_subject_tasks(records: Sequence[SVCIntegrityRecord]) -> set[tuple[str, int]]:
    """Return subject/task pairs linked to invalid `.svc` files."""

    return {
        (record.subject_id, int(record.task_id))
        for record in records
        if record.task_id is not None and record.status != "valid"
    }


def summarize_svc_integrity(records: Sequence[SVCIntegrityRecord]) -> dict[str, object]:
    """Summarize SVC integrity audit records."""

    affected = [record for record in records if record.status != "valid"]
    mismatch_records = [record for record in records if record.mismatch_absolute is not None]
    max_abs = max((record.mismatch_absolute or 0 for record in mismatch_records), default=0)
    max_pct = max((record.mismatch_percentage or 0.0 for record in mismatch_records), default=0.0)
    return {
        "total_files": len(records),
        "valid_files": sum(record.status == "valid" for record in records),
        "inconsistent_files": len(affected),
        "declared_count_mismatch_files": sum(
            record.status == "declared_count_mismatch" for record in records
        ),
        "malformed_row_files": sum(record.status == "malformed_rows" for record in records),
        "empty_files": sum(record.status == "empty" for record in records),
        "unreadable_files": sum(record.status == "unreadable" for record in records),
        "max_mismatch_absolute": max_abs,
        "max_mismatch_percentage": max_pct,
        "affected_files": [record.to_dict() for record in affected],
    }
