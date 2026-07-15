from __future__ import annotations

from minimap_ablation_helpers import synthetic_modeling_samples, tiny_ablation_config, write_split_file
from pdhms.ml.minimap_v2_color_width_ablation import SPLIT_CHECKSUM, load_frozen_splits, make_output_dirs


def test_frozen_splits_checksum_and_no_leakage(tmp_path) -> None:
    samples, _, _ = synthetic_modeling_samples()
    split_path = tmp_path / "cv_splits.json"
    write_split_file(split_path, ["00001", "00002", "00003", "00004"])
    config = tiny_ablation_config(tmp_path)
    config = config.__class__(**{**config.__dict__, "splits": split_path})
    dirs = make_output_dirs(tmp_path / "outputs")

    splits = load_frozen_splits(config, samples, dirs)

    assert splits[0]["train_subject_ids"] == ["00001", "00002"]
    assert splits[0]["test_subject_ids"] == ["00003", "00004"]
    assert SPLIT_CHECKSUM in (dirs.metrics / "cv_splits_used.json").read_text(encoding="utf-8")
