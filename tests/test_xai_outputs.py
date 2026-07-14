"""XAI output namespace tests."""

from pathlib import Path

import pytest

from scripts.run_minimap_v2_resnet18_xai import make_dirs, prepare_outputs, save_json


def test_xai_output_namespaces_are_exclusive(tmp_path: Path) -> None:
    dirs = make_dirs(tmp_path)

    assert dirs.xai == tmp_path / "xai" / "minimap_v2_resnet18"
    assert dirs.metrics == tmp_path / "metrics" / "minimap_v2_resnet18_xai"
    assert dirs.pages == tmp_path / "pages" / "minimap_v2_resnet18_xai"


def test_existing_outputs_require_overwrite_or_resume(tmp_path: Path) -> None:
    dirs = make_dirs(tmp_path)
    save_json(dirs.metrics / "xai_index.csv", {"placeholder": True})

    with pytest.raises(FileExistsError):
        prepare_outputs(dirs, overwrite=False, resume=False)

