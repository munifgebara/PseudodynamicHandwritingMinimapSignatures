"""Corrected baseline reruns on shared subject-grouped splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pdhms.features.histogram_transforms import normalize_histogram_features
from pdhms.features.lbp_features import (
    LBPParameters,
    extract_grayscale_lbp,
    extract_rgb_channel_lbp,
    extract_rgb_multiscale_lbp,
)
from pdhms.ml.task_specific_models import predict_probability_pd, threshold_predictions


@dataclass(frozen=True)
class BaselineMethod:
    """A corrected rerun baseline or candidate method."""

    method_id: str
    level: str
    modeling: str
    descriptor: str
    classifier: str
    normalization: str = "l1"
    foreground_mask: bool = False


def feature_for_method(rgb: np.ndarray, method: BaselineMethod) -> np.ndarray:
    """Extract a feature vector for a corrected baseline method."""

    if method.descriptor == "grayscale":
        features = extract_grayscale_lbp(rgb)
    elif method.descriptor == "rgb_channel":
        features = extract_rgb_channel_lbp(rgb)
    elif method.descriptor == "rgb_multiscale":
        features = extract_rgb_multiscale_lbp(
            rgb,
            scales=(
                LBPParameters(points=8, radius=1),
                LBPParameters(points=16, radius=2),
            ),
            use_content_mask=method.foreground_mask,
        )
    else:
        raise ValueError(f"Unsupported corrected descriptor: {method.descriptor}")
    return normalize_histogram_features(features, method.normalization)


def build_corrected_classifier(method: BaselineMethod, *, random_seed: int = 42) -> Pipeline:
    """Build the shallow classifier for a corrected rerun."""

    if method.classifier == "linear_svm":
        estimator = SVC(kernel="linear", C=1.0, class_weight="balanced", random_state=random_seed)
    elif method.classifier == "rbf_svm":
        estimator = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=random_seed)
    elif method.classifier == "logistic_regression":
        estimator = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=random_seed,
        )
    else:
        raise ValueError(f"Unsupported corrected classifier: {method.classifier}")
    return Pipeline([("scaler", StandardScaler()), ("classifier", estimator)])


def fit_predict_rows(
    *,
    method: BaselineMethod,
    x_train: np.ndarray,
    y_train: Sequence[str],
    x_test: np.ndarray,
    test_rows: Sequence[dict[str, Any]],
    repeat: int,
    outer_fold: int,
    random_seed: int,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Fit one method and return prediction rows."""

    model = build_corrected_classifier(method, random_seed=random_seed)
    model.fit(x_train, y_train)
    probability_pd = predict_probability_pd(model, x_test)
    y_pred = threshold_predictions(probability_pd, threshold)
    rows = []
    for index, base_row in enumerate(test_rows):
        rows.append(
            {
                "repeat": repeat,
                "outer_fold": outer_fold,
                "subject_id": base_row["subject_id"],
                "task_id": base_row.get("task_id", ""),
                "method_id": method.method_id,
                "level": method.level,
                "modeling": method.modeling,
                "descriptor": method.descriptor,
                "classifier": method.classifier,
                "normalization": method.normalization,
                "foreground_mask": method.foreground_mask,
                "y_true": base_row["y_true"],
                "y_pred": str(y_pred[index]),
                "probability_pd": float(probability_pd[index]),
                "ensemble_strategy": "task_model" if method.level == "task" else "",
                "selected_tasks": str(base_row.get("task_id", "")),
                "selected_threshold": threshold,
                "status": "completed",
            }
        )
    return rows


def aggregate_subject_rows(
    task_rows: Sequence[dict[str, Any]],
    *,
    method_id: str,
    ensemble: str,
    selected_tasks: Sequence[int] | None = None,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Aggregate task prediction rows to subject-level prediction rows."""

    grouped: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    for row in task_rows:
        if selected_tasks and int(row["task_id"]) not in set(selected_tasks):
            continue
        key = (int(row["repeat"]), int(row["outer_fold"]), str(row["subject_id"]))
        grouped.setdefault(key, []).append(row)
    rows = []
    for (repeat, outer_fold, subject_id), group in sorted(grouped.items()):
        probabilities = [float(row["probability_pd"]) for row in group]
        probability_pd = float(np.mean(probabilities)) if probabilities else 0.5
        if ensemble == "majority":
            votes = [str(row["y_pred"]) for row in group]
            pd_votes = votes.count("PD")
            h_votes = votes.count("H")
            if pd_votes == h_votes:
                y_pred = "PD" if probability_pd >= threshold else "H"
            else:
                y_pred = "PD" if pd_votes > h_votes else "H"
        else:
            y_pred = "PD" if probability_pd >= threshold else "H"
        rows.append(
            {
                "repeat": repeat,
                "outer_fold": outer_fold,
                "subject_id": subject_id,
                "task_id": "",
                "method_id": method_id,
                "level": "subject",
                "modeling": group[0]["modeling"],
                "descriptor": group[0]["descriptor"],
                "classifier": group[0]["classifier"],
                "normalization": group[0]["normalization"],
                "foreground_mask": group[0]["foreground_mask"],
                "y_true": group[0]["y_true"],
                "y_pred": y_pred,
                "probability_pd": probability_pd,
                "ensemble_strategy": ensemble,
                "selected_tasks": " ".join(str(row["task_id"]) for row in group),
                "selected_threshold": threshold,
                "status": "completed",
            }
        )
    return rows
