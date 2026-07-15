from __future__ import annotations

import pytest

import pdhms.ml.minimap_v2_color_width_ablation as ablation
from minimap_ablation_helpers import synthetic_modeling_samples, tiny_ablation_config


def test_modeling_stage_does_not_open_svc_files(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    def forbidden(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("classification attempted to open an .svc file")

    monkeypatch.setattr(ablation.signal_loader, "load_svc_file", forbidden)
    samples, matrix, splits = synthetic_modeling_samples()
    config = tiny_ablation_config(tmp_path)
    dirs = ablation.make_output_dirs(tmp_path / "outputs")
    logger = ablation.configure_logging(dirs.logs / "test.log", stream=False)

    result = ablation.run_modeling_from_features(
        samples=samples,
        feature_matrix=matrix,
        splits=splits,
        config=config,
        dirs=dirs,
        logger=logger,
    )

    assert set(result) == set(ablation.VARIANT_ORDER)
