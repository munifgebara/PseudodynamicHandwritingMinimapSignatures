import numpy as np

from pdhms.ml.task_specific_models import (
    ClassifierConfig,
    DescriptorConfig,
    CandidateConfig,
    threshold_predictions,
    tune_task_model,
)
from pdhms.features.feature_selection import FeatureReductionConfig


def test_task_model_tuning_uses_grouped_inner_data() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 5)).astype(np.float32)
    y = np.array(["H", "PD"] * 6)
    groups = np.array([f"{index:05d}" for index in range(12)])
    descriptor = DescriptorConfig("rgb_channel")
    candidate = CandidateConfig(
        descriptor=descriptor,
        classifier=ClassifierConfig("logistic_regression", c_value=1.0),
        feature_reduction=FeatureReductionConfig("none"),
    )

    result = tune_task_model(
        {descriptor.label: x},
        y,
        groups,
        [candidate],
        inner_folds=3,
        random_seed=42,
    )

    assert result.candidate == candidate
    assert 0.0 <= result.selected_threshold <= 1.0


def test_threshold_predictions_are_labels() -> None:
    labels = threshold_predictions(np.array([0.1, 0.7]), 0.5)

    assert labels.tolist() == ["H", "PD"]
