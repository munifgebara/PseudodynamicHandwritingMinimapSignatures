"""Common project paths."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset"
PAHAW_ROOT = DATASET_ROOT / "PaHaW"
MINIMAPS_ROOT = DATASET_ROOT / "minimaps"
PROCESSED_ROOT = DATASET_ROOT / "processed"
VIEWER_DATA_ROOT = DATASET_ROOT / "viewer_data"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
