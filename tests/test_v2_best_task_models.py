from __future__ import annotations

from pathlib import Path

from sklearn.linear_model import LogisticRegression

from pdhms.ml.minimap_v2_best_ensemble import THRESHOLD, create_fixed_logistic_regression_pipeline


def test_all_models_are_fixed_logistic_regression() -> None:
    pipeline = create_fixed_logistic_regression_pipeline()
    classifier = pipeline.named_steps["classifier"]

    assert isinstance(classifier, LogisticRegression)
    assert classifier.C == 0.1
    assert classifier.penalty == "l2"
    assert classifier.class_weight == "balanced"
    assert classifier.max_iter == 5000
    assert classifier.solver == "liblinear"
    assert classifier.random_state == 42


def test_no_grid_search_is_used_in_best_ensemble_source() -> None:
    text = Path("src/pdhms/ml/minimap_v2_best_ensemble.py").read_text(encoding="utf-8")

    assert "GridSearchCV" not in text
    assert THRESHOLD == 0.50
