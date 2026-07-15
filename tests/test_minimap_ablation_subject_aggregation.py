from __future__ import annotations

from minimap_ablation_helpers import synthetic_modeling_samples, tiny_ablation_config
import pdhms.ml.minimap_v2_color_width_ablation as ablation


def test_subject_aggregation_produces_one_row_per_subject_and_variant(tmp_path) -> None:
    samples, matrix, splits = synthetic_modeling_samples()
    config = tiny_ablation_config(tmp_path)
    dirs = ablation.make_output_dirs(tmp_path / "outputs")
    logger = ablation.configure_logging(dirs.logs / "test.log", stream=False)
    runs = ablation.run_modeling_from_features(
        samples=samples,
        feature_matrix=matrix,
        splits=splits,
        config=config,
        dirs=dirs,
        logger=logger,
    )

    payload = ablation.build_ablation_outputs(runs, config, dirs)
    rows = payload["subject_aggregated_predictions"]

    for variant in ablation.VARIANT_ORDER:
        variant_rows = [row for row in rows if row["variant"] == variant]
        assert len(variant_rows) == 2
        assert len({row["subject_id"] for row in variant_rows}) == 2
