"""Indexing helpers for PaHaW `.svc` files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from numbers import Real

_SVC_FILENAME_RE = re.compile(
    r"^(?P<subject>\d+)__(?P<task>\d+)_(?P<repetition>\d+)\.svc$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SVCFileInfo:
    """Metadata parsed from a PaHaW `.svc` file path."""

    path: Path
    subject_id: str
    task_id: int
    repetition_id: int

    @property
    def task_dir_name(self) -> str:
        """Return the output directory name for this task."""

        return f"task_{self.task_id:02d}"

    @property
    def minimap_filename(self) -> str:
        """Return the V1 minimap filename for this file."""

        base = f"subject_{self.subject_id}_task_{self.task_id:02d}"
        if self.repetition_id != 1:
            base = f"{base}_rep_{self.repetition_id:02d}"
        return f"{base}_v1.png"

    def sort_key(self) -> tuple[int, int, int, str]:
        """Return a deterministic sorting key."""

        subject_number = int(self.subject_id) if self.subject_id.isdigit() else 0
        return (subject_number, self.task_id, self.repetition_id, str(self.path))


def normalize_subject_id(subject: str | int | float) -> str:
    """Normalize subject identifiers to the PaHaW five-digit format."""

    if isinstance(subject, Real) and not isinstance(subject, bool):
        subject_number = float(subject)
        if subject_number.is_integer():
            return f"{int(subject_number):05d}"

    subject_text = str(subject).strip()
    if subject_text.isdigit():
        return f"{int(subject_text):05d}"
    if subject_text.endswith(".0") and subject_text[:-2].isdigit():
        return f"{int(subject_text[:-2]):05d}"
    return subject_text


def parse_svc_file_info(path: Path) -> SVCFileInfo | None:
    """Parse PaHaW metadata from a `.svc` filename."""

    match = _SVC_FILENAME_RE.match(path.name)
    if not match:
        return None

    return SVCFileInfo(
        path=path,
        subject_id=normalize_subject_id(match.group("subject")),
        task_id=int(match.group("task")),
        repetition_id=int(match.group("repetition")),
    )


def list_svc_files(dataset_root: Path) -> list[SVCFileInfo]:
    """List PaHaW `.svc` files below a dataset root."""

    dataset_root = Path(dataset_root)
    search_root = dataset_root / "PaHaW_public"
    if not search_root.exists():
        search_root = dataset_root

    files: list[SVCFileInfo] = []
    for path in search_root.rglob("*.svc"):
        info = parse_svc_file_info(path)
        if info is not None:
            files.append(info)

    return sorted(files, key=lambda item: item.sort_key())


def select_svc_files(
    dataset_root: Path,
    *,
    subjects: Sequence[str] | None = None,
    tasks: Sequence[int] | None = None,
    limit: int | None = None,
) -> list[SVCFileInfo]:
    """Select `.svc` files by subject, task, and optional limit."""

    selected_subjects = _normalize_subject_filter(subjects)
    selected_tasks = set(tasks) if tasks is not None else None

    files = []
    for info in list_svc_files(dataset_root):
        if selected_subjects is not None and info.subject_id not in selected_subjects:
            continue
        if selected_tasks is not None and info.task_id not in selected_tasks:
            continue
        files.append(info)

    if limit is not None:
        files = files[:limit]

    return files


def group_svc_files_by_subject(
    files: Sequence[SVCFileInfo],
) -> dict[str, dict[int, SVCFileInfo]]:
    """Group selected `.svc` files by subject and task.

    If multiple repetitions exist for the same subject/task, the first item by
    deterministic sort order is used.
    """

    grouped: dict[str, dict[int, SVCFileInfo]] = defaultdict(dict)
    for info in sorted(files, key=lambda item: item.sort_key()):
        grouped[info.subject_id].setdefault(info.task_id, info)
    return dict(grouped)


def list_task_ids(files: Sequence[SVCFileInfo]) -> list[int]:
    """Return sorted task IDs present in a sequence of indexed files."""

    return sorted({info.task_id for info in files})


def _normalize_subject_filter(subjects: Iterable[str] | None) -> set[str] | None:
    if subjects is None:
        return None
    normalized = {normalize_subject_id(subject) for subject in subjects}
    return normalized or None
