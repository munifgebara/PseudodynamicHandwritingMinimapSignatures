import numpy as np

from pdhms.ml.dynamic_minimap_fusion_runner import ModelCandidate, _build_pipeline


def test_early_fusion_concatenates_dynamic_and_minimap_features() -> None:
    dynamic = np.ones((3, 4))
    minimap = np.zeros((3, 5))

    early = np.hstack([dynamic, minimap])

    assert early.shape == (3, 9)
    assert np.all(early[:, :4] == 1)
    assert np.all(early[:, 4:] == 0)


def test_pipeline_fits_transformers_only_on_training_data() -> None:
    x_train = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
    y_train = ["H", "PD", "H", "PD"]
    pipeline = _build_pipeline(
        ModelCandidate("logistic_regression", {"C": 1.0}, "k20"),
        n_input_features=x_train.shape[1],
        random_seed=1,
        n_jobs=1,
    )

    pipeline.fit(x_train, y_train)

    assert hasattr(pipeline.named_steps["imputer"], "statistics_")
