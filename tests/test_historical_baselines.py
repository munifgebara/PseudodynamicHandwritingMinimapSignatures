from pathlib import Path

from pdhms.ml.correction_runner import _historical_baselines


def test_gh8_grayscale_baseline_does_not_use_rgb_channel_value(tmp_path: Path) -> None:
    baselines = _historical_baselines(tmp_path)

    grayscale = baselines["gh8_e1_grayscale_linear_task"]["metrics"]
    rgb_channel = baselines["gh8_e2_rgb_channel_linear_task"]["metrics"]

    assert grayscale["macro_f1"] == 0.48327547518507885
    assert rgb_channel["macro_f1"] == 0.5158477993296552
    assert grayscale["macro_f1"] != rgb_channel["macro_f1"]


def test_gh8_summary_csv_can_be_used_as_source(tmp_path: Path) -> None:
    metrics_dir = tmp_path / "lbp_svm"
    metrics_dir.mkdir()
    (metrics_dir / "experiment_summary.csv").write_text(
        "\n".join(
            [
                "experiment_id,level,ensemble_strategy,svm_kernel,accuracy_mean,macro_f1_mean,weighted_f1_mean",
                "e2_rgb_channel_lbp_svm,task,none,linear,0.51,0.52,0.53",
            ]
        ),
        encoding="utf-8",
    )

    baselines = _historical_baselines(metrics_dir)

    rgb_channel = baselines["gh8_e2_rgb_channel_linear_task"]
    assert rgb_channel["read_status"] == "read_from_experiment_summary"
    assert rgb_channel["metrics"]["macro_f1"] == 0.52
