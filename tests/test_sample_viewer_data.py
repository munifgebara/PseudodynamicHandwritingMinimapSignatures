from __future__ import annotations

from collections import Counter
import json
from pathlib import Path


def test_published_viewer_sample_has_balanced_classes() -> None:
    sample_root = Path("web/sample_viewer_data")
    index = json.loads((sample_root / "index.json").read_text(encoding="utf-8-sig"))

    subjects = index["subjects"]
    disease_counts = Counter(subject["disease"] for subject in subjects)

    assert index["sample"] is True
    assert index["subjects_count"] == 10
    assert dict(disease_counts) == {"PD": 5, "H": 5}
    assert index["tasks"] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert all((sample_root / subject["json_path"]).exists() for subject in subjects)
