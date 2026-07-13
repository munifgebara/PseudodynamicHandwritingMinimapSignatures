from __future__ import annotations

from pathlib import Path

import pytest

from pdhms.ml.minimap_v2_resnet18 import ResNet18Config, guard_outputs, make_output_dirs


def base_config(tmp_path: Path, *, resume: bool = False, overwrite: bool = False) -> ResNet18Config:
    return ResNet18Config(
        minimaps_root=Path("dataset/minimaps_v2"),
        metadata=Path("dataset/PaHaW/PaHaW_files/corpus_PaHaW.xlsx"),
        splits=Path("outputs/metrics/minimap_v2_best_ensemble/cv_splits.json"),
        output_root=tmp_path,
        resume=resume,
        overwrite=overwrite,
    )


def test_resume_flag_allows_existing_namespace_without_duplicate_overwrite(tmp_path: Path) -> None:
    dirs = make_output_dirs(tmp_path)
    (dirs.metrics / "run_manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError):
        guard_outputs(base_config(tmp_path), dirs)

    guard_outputs(base_config(tmp_path, resume=True), dirs)
