from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from PIL import Image

from pdhms.ml.minimap_v2_best_ensemble import (
    FIXED_TASKS,
    BestEnsembleConfig,
    load_allowed_minimap_v2_samples,
    make_output_dirs,
)


def write_metadata(path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["id", "group", "age", "sex"])
    sheet.append(["00001", "H", 60, "F"])
    sheet.append(["00002", "PD", 62, "M"])
    workbook.save(path)


def write_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (16, 16), "white")
    image.putpixel((4, 4), (120, 80, 160))
    image.save(path)


def test_only_minimap_v2_and_allowed_tasks_are_loaded(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.xlsx"
    write_metadata(metadata)
    root = tmp_path / "minimaps_v2"
    write_png(root / "task_01" / "subject_00001_task_01_v2.png")
    write_png(root / "task_02" / "subject_00001_task_02_v2.png")
    write_png(root / "task_03" / "subject_00002_task_03_v2.png")
    write_png(root / "task_07" / "subject_00002_task_07_v2.png")
    write_png(root / "task_07" / "subject_00002_task_07_v1.png")
    dirs = make_output_dirs(tmp_path / "outputs")

    samples, _ = load_allowed_minimap_v2_samples(
        BestEnsembleConfig(minimaps_root=root, output_root=tmp_path / "outputs", metadata=metadata),
        dirs,
        logger=__import__("logging").getLogger("test"),
    )

    assert {sample.task_id for sample in samples} <= set(FIXED_TASKS)
    assert {sample.encoding_version for sample in samples} == {"2.0"}
    assert all(sample.image_path.name.endswith("_v2.png") for sample in samples)


def test_input_table_excludes_demographic_columns(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.xlsx"
    write_metadata(metadata)
    root = tmp_path / "minimaps_v2"
    write_png(root / "task_01" / "subject_00001_task_01_v2.png")
    dirs = make_output_dirs(tmp_path / "outputs")

    load_allowed_minimap_v2_samples(
        BestEnsembleConfig(minimaps_root=root, output_root=tmp_path / "outputs", metadata=metadata),
        dirs,
        logger=__import__("logging").getLogger("test"),
    )

    header = (dirs.metrics / "input_table.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == "image_path,subject_id,task_id,label,encoding_version"
