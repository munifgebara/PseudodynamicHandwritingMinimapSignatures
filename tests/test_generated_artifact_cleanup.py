from __future__ import annotations

import json
from pathlib import Path


def test_deletion_manifest_uses_explicit_paths() -> None:
    manifest = json.loads(Path("migration/minimap_v2/deletion_manifest.json").read_text(encoding="utf-8"))
    assert manifest["entries"]
    assert all("*" not in entry["path"] for entry in manifest["entries"])
    assert "dataset/PaHaW" in manifest["protected_paths"]
