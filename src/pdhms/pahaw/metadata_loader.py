"""Metadata loading for the PaHaW corpus workbook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from openpyxl import load_workbook

from pdhms.pahaw.dataset_index import normalize_subject_id

_HEADER_ALIASES = {
    "subject_id": {"id", "subjectid", "subject", "subjectnumber", "participantid"},
    "nationality": {"nationality", "country"},
    "sex": {"sex", "gender"},
    "disease": {"disease", "group", "class", "diagnosis"},
    "pd_status": {"pdstatus", "status", "parkinsonstatus"},
    "age": {"age"},
    "dominant_hand": {"dominanthand", "hand", "handedness"},
    "led": {"led", "levodopaequivalentdose"},
    "updrs_v": {"updrsv", "updrs5", "updrs"},
    "length_of_pd": {"lengthofpd", "pdduration", "diseaseduration"},
}


@dataclass(frozen=True)
class SubjectMetadata:
    """Normalized subject metadata from the PaHaW corpus workbook."""

    subject_id: str
    disease: str | None = None
    sex: str | None = None
    age: int | float | None = None
    dominant_hand: str | None = None
    pd_status: str | None = None
    updrs_v: int | float | None = None
    led: int | float | None = None
    length_of_pd: int | float | None = None
    nationality: str | None = None

    def to_viewer_dict(self) -> dict[str, Any]:
        """Return the metadata fields exposed in viewer JSON."""

        return {
            "subject_id": self.subject_id,
            "disease": self.disease,
            "sex": self.sex,
            "age": self.age,
            "dominant_hand": self.dominant_hand,
            "pd_status": self.pd_status,
            "updrs_v": self.updrs_v,
            "led": self.led,
            "length_of_pd": self.length_of_pd,
        }


def metadata_path(dataset_root: Path) -> Path:
    """Return the default PaHaW metadata spreadsheet path."""

    return Path(dataset_root) / "PaHaW_files" / "corpus_PaHaW.xlsx"


def load_subject_metadata(dataset_root: Path) -> dict[str, SubjectMetadata]:
    """Load normalized PaHaW metadata keyed by subject ID."""

    path = metadata_path(dataset_root)
    if not path.exists():
        return {}

    workbook = load_workbook(path, read_only=True, data_only=True)
    worksheet = workbook.active
    rows = worksheet.iter_rows(values_only=True)
    header = next(rows, None)
    if header is None:
        return {}

    column_map = _build_column_map(header)
    if "subject_id" not in column_map:
        raise ValueError(f"Could not find a subject ID column in {path}.")

    metadata: dict[str, SubjectMetadata] = {}
    for row in rows:
        values = _row_to_values(row, column_map)
        subject_value = values.get("subject_id")
        if subject_value is None:
            continue

        subject_id = normalize_subject_id(str(subject_value))
        metadata[subject_id] = SubjectMetadata(
            subject_id=subject_id,
            disease=_as_text(values.get("disease")),
            sex=_as_text(values.get("sex")),
            age=_as_number(values.get("age")),
            dominant_hand=_as_text(values.get("dominant_hand")),
            pd_status=_as_text(values.get("pd_status")),
            updrs_v=_as_number(values.get("updrs_v")),
            led=_as_number(values.get("led")),
            length_of_pd=_as_number(values.get("length_of_pd")),
            nationality=_as_text(values.get("nationality")),
        )

    return metadata


def _build_column_map(header: tuple[Any, ...]) -> dict[str, int]:
    column_map: dict[str, int] = {}
    for index, raw_name in enumerate(header):
        normalized_name = _normalize_header(raw_name)
        for target_name, aliases in _HEADER_ALIASES.items():
            if normalized_name in aliases:
                column_map[target_name] = index
                break
    return column_map


def _row_to_values(row: tuple[Any, ...], column_map: dict[str, int]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for field_name, index in column_map.items():
        values[field_name] = _json_safe_value(row[index] if index < len(row) else None)
    return values


def _normalize_header(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").strip().lower())


def _json_safe_value(value: Any) -> Any:
    if value == "":
        return None
    return value


def _as_text(value: Any) -> str | None:
    value = _json_safe_value(value)
    if value is None:
        return None
    return str(value).strip()


def _as_number(value: Any) -> int | float | None:
    value = _json_safe_value(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    try:
        parsed = float(str(value).strip())
    except ValueError:
        return None
    return int(parsed) if parsed.is_integer() else parsed
