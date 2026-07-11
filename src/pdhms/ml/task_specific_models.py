"""Task-specific shallow models for the V2 LBP study."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pdhms.features.feature_selection import (
    FeatureReductionConfig,
    build_feature_reduction_step,
)
from pdhms.features.foreground_mask import ForegroundMaskConfig, foreground_mask
from pdhms.features.histogram_transforms import HistogramNormalization, normalize_histogram_features
from pdhms.features.lbp_features import (
    LBPParameters,
    extract_opponent_semantic_lbp,
    extract_rgb_channel_lbp,
    extract_rgb_multiscale_lbp,
    extract_rgb_spatial_grid_lbp,
    lbp_histogram,
)
from pdhms.ml.nested_group_cv import inner_group_splits

ClassifierName = Literal[
    "linear_svm",
    "rbf_svm",
    "logistic_regression",
    "random_forest",
    "extra_trees",
]


@dataclass(frozen=True)
class DescriptorConfig:
    """Descriptor variant evaluated by inner CV."""

    name: str
    multiscale_levels: int = 2
    grid_size: int = 1
    foreground_threshold: int = 250
    foreground_dilation: int = 1
    hist_normalization: HistogramNormalization = "l1"

    @property
    def label(self) -> str:
        """Return a stable descriptor label including selected parameters."""

        if self.name == "rgb_multiscale":
            descriptor = f"{self.name}_levels_{self.multiscale_levels}"
        elif self.name == "spatial_rgb":
            descriptor = f"{self.name}_{self.grid_size}x{self.grid_size}"
        elif self.name == "foreground_rgb":
            descriptor = (
                f"{self.name}_thr_{self.foreground_threshold}_dil_{self.foreground_dilation}"
            )
        else:
            descriptor = self.name
        return f"{descriptor}_{self.hist_normalization}"


@dataclass(frozen=True)
class ClassifierConfig:
    """Classifier hyperparameters selected by inner CV."""

    name: ClassifierName
    c_value: float = 1.0
    gamma: str | float = "scale"
    n_estimators: int = 200
    max_depth: int | None = None
    min_samples_leaf: int = 1
    random_seed: int = 42

    @property
    def label(self) -> str:
        """Return a compact classifier label."""

        if self.name in {"linear_svm", "logistic_regression"}:
            return f"{self.name}_C_{self.c_value}"
        if self.name == "rbf_svm":
            return f"{self.name}_C_{self.c_value}_gamma_{self.gamma}"
        return (
            f"{self.name}_n_{self.n_estimators}_depth_{self.max_depth}"
            f"_leaf_{self.min_samples_leaf}"
        )


@dataclass(frozen=True)
class CandidateConfig:
    """Complete inner-CV candidate configuration."""

    descriptor: DescriptorConfig
    classifier: ClassifierConfig
    feature_reduction: FeatureReductionConfig
    calibration_method: str = "sigmoid"

    @property
    def label(self) -> str:
        """Return a stable candidate label."""

        return (
            f"{self.descriptor.label}__{self.classifier.label}"
            f"__{self.feature_reduction.label}__cal_{self.calibration_method}"
        )


@dataclass(frozen=True)
class TuningResult:
    """Result of inner-CV model selection for one task."""

    candidate: CandidateConfig
    inner_macro_f1: float
    selected_threshold: float
    inner_fold_scores: tuple[float, ...]
    n_features_in: int
    notes: tuple[str, ...] = ()


@dataclass
class TaskModelPrediction:
    """Out-of-fold prediction for a task-specific base model."""

    repeat: int
    outer_fold: int
    subject_id: str
    task_id: int
    descriptor: str
    classifier: str
    y_true: str
    y_pred: str
    probability_pd: float
    selected_threshold: float
    selected_config: dict[str, Any]
    inner_macro_f1: float
    n_features: int


def extract_descriptor_features(rgb: np.ndarray, config: DescriptorConfig) -> np.ndarray:
    """Extract and normalize one descriptor feature vector."""

    if config.name == "rgb_channel":
        features = extract_rgb_channel_lbp(rgb)
    elif config.name == "rgb_multiscale":
        scale_options = (
            LBPParameters(points=8, radius=1),
            LBPParameters(points=16, radius=2),
            LBPParameters(points=24, radius=3),
        )
        features = extract_rgb_multiscale_lbp(
            rgb,
            scales=scale_options[: config.multiscale_levels],
        )
    elif config.name == "opponent_semantic":
        features = extract_opponent_semantic_lbp(rgb)
    elif config.name == "spatial_rgb":
        features = extract_rgb_spatial_grid_lbp(rgb, grid_size=config.grid_size)
    elif config.name == "foreground_rgb":
        mask, _ = foreground_mask(
            rgb,
            ForegroundMaskConfig(
                threshold=config.foreground_threshold,
                dilation_radius=config.foreground_dilation,
            ),
        )
        features = np.concatenate(
            [
                lbp_histogram(rgb[:, :, channel], mask=mask)
                for channel in range(3)
            ]
        )
    else:
        raise ValueError(f"Unsupported descriptor: {config.name}")
    return normalize_histogram_features(features, config.hist_normalization)


def build_classifier_pipeline(
    candidate: CandidateConfig,
    *,
    n_features: int,
) -> Pipeline:
    """Build an unfitted sklearn pipeline for a candidate configuration."""

    classifier = _classifier(candidate.classifier)
    steps: list[tuple[str, Any]] = []
    if candidate.classifier.name in {"linear_svm", "rbf_svm", "logistic_regression"}:
        steps.append(("scaler", StandardScaler()))

    reduction = _safe_reduction(candidate.feature_reduction, n_features)
    if reduction is not None:
        steps.append(("feature_reduction", reduction))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def tune_task_model(
    feature_matrices: dict[str, np.ndarray],
    y: Sequence[str],
    groups: Sequence[str],
    candidates: Sequence[CandidateConfig],
    *,
    inner_folds: int,
    random_seed: int,
) -> TuningResult:
    """Select the best task model configuration using grouped inner CV."""

    y_array = np.asarray(y)
    group_array = np.asarray(groups)
    if not candidates:
        raise ValueError("At least one candidate is required.")

    best_result: TuningResult | None = None
    for candidate in candidates:
        x_matrix = feature_matrices[candidate.descriptor.label]
        splits = inner_group_splits(
            y_array,
            group_array,
            n_splits=inner_folds,
            random_seed=random_seed,
        )
        if not splits:
            result = TuningResult(
                candidate=candidate,
                inner_macro_f1=0.0,
                selected_threshold=0.5,
                inner_fold_scores=(),
                n_features_in=int(x_matrix.shape[1]),
                notes=("Insufficient grouped inner splits; default score 0.0.",),
            )
        else:
            y_validation_all: list[str] = []
            prob_validation_all: list[float] = []
            fold_scores: list[float] = []
            for train_indices, validation_indices in splits:
                model = build_classifier_pipeline(candidate, n_features=x_matrix.shape[1])
                model.fit(x_matrix[train_indices], y_array[train_indices])
                probability_pd = predict_probability_pd(model, x_matrix[validation_indices])
                y_pred = threshold_predictions(probability_pd, 0.5)
                score = f1_score(
                    y_array[validation_indices],
                    y_pred,
                    labels=["H", "PD"],
                    average="macro",
                    zero_division=0,
                )
                fold_scores.append(float(score))
                y_validation_all.extend(str(value) for value in y_array[validation_indices])
                prob_validation_all.extend(float(value) for value in probability_pd)

            threshold = select_threshold(y_validation_all, prob_validation_all)
            tuned_pred = threshold_predictions(np.asarray(prob_validation_all), threshold)
            result = TuningResult(
                candidate=candidate,
                inner_macro_f1=float(
                    f1_score(
                        y_validation_all,
                        tuned_pred,
                        labels=["H", "PD"],
                        average="macro",
                        zero_division=0,
                    )
                ),
                selected_threshold=threshold,
                inner_fold_scores=tuple(fold_scores),
                n_features_in=int(x_matrix.shape[1]),
            )

        if best_result is None or result.inner_macro_f1 > best_result.inner_macro_f1:
            best_result = result

    assert best_result is not None
    return best_result


def fit_calibrated_task_model(
    x_matrix: np.ndarray,
    y: Sequence[str],
    groups: Sequence[str],
    candidate: CandidateConfig,
    *,
    inner_folds: int,
    random_seed: int,
) -> tuple[Any, tuple[str, ...]]:
    """Fit a selected candidate with grouped probability calibration when possible."""

    base_model = build_classifier_pipeline(candidate, n_features=x_matrix.shape[1])
    splits = inner_group_splits(
        y,
        groups,
        n_splits=inner_folds,
        random_seed=random_seed,
    )
    if splits:
        try:
            calibrated = CalibratedClassifierCV(
                estimator=base_model,
                method=candidate.calibration_method,
                cv=splits,
            )
            calibrated.fit(x_matrix, y)
            return calibrated, (f"CalibratedClassifierCV({candidate.calibration_method})",)
        except ValueError as exc:
            notes = (f"Grouped calibration fallback: {exc}",)
    else:
        notes = ("Grouped calibration fallback: insufficient inner splits.",)

    fallback = clone(base_model)
    fallback.fit(x_matrix, y)
    return fallback, notes


def predict_probability_pd(model: Any, x_matrix: np.ndarray) -> np.ndarray:
    """Return finite PD probabilities from calibrated models or scores."""

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_matrix)
        classes = list(getattr(model, "classes_", ["H", "PD"]))
        pd_index = classes.index("PD") if "PD" in classes else -1
        return np.clip(probabilities[:, pd_index], 0.0, 1.0)
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(x_matrix), dtype=float)
        return np.clip(1.0 / (1.0 + np.exp(-scores)), 0.0, 1.0)
    y_pred = np.asarray(model.predict(x_matrix))
    return (y_pred == "PD").astype(float)


def threshold_predictions(probability_pd: Sequence[float], threshold: float) -> np.ndarray:
    """Convert PD probabilities to class labels."""

    probabilities = np.asarray(probability_pd, dtype=float)
    return np.where(probabilities >= threshold, "PD", "H")


def select_threshold(
    y_true: Sequence[str],
    probability_pd: Sequence[float],
    *,
    metric: str = "macro_f1",
) -> float:
    """Select a probability threshold using inner-CV predictions only."""

    y_true_array = np.asarray(y_true)
    probabilities = np.asarray(probability_pd, dtype=float)
    if probabilities.size == 0:
        return 0.5
    thresholds = np.unique(np.clip(probabilities, 0.05, 0.95))
    thresholds = np.unique(np.concatenate([thresholds, np.linspace(0.2, 0.8, 13)]))
    best_threshold = 0.5
    best_score = -np.inf
    for threshold in thresholds:
        y_pred = threshold_predictions(probabilities, float(threshold))
        if metric == "youden":
            pd_recall = _recall_for_label(y_true_array, y_pred, "PD")
            h_recall = _recall_for_label(y_true_array, y_pred, "H")
            score = pd_recall + h_recall - 1.0
        else:
            score = f1_score(
                y_true_array,
                y_pred,
                labels=["H", "PD"],
                average="macro",
                zero_division=0,
            )
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold


def candidate_grid(
    *,
    descriptor_names: Sequence[str],
    classifier_names: Sequence[str],
    hist_normalizations: Sequence[str],
    feature_reductions: Sequence[str],
    grid_sizes: Sequence[int],
    mode: str,
    random_seed: int,
) -> list[CandidateConfig]:
    """Build candidate configurations for inner model selection."""

    descriptor_configs = _descriptor_configs(
        descriptor_names,
        hist_normalizations=hist_normalizations,
        grid_sizes=grid_sizes,
        mode=mode,
    )
    classifier_configs = _classifier_configs(
        classifier_names,
        mode=mode,
        random_seed=random_seed,
    )
    reduction_configs = _feature_reduction_configs(feature_reductions, mode=mode)
    calibration_methods = ("sigmoid",) if mode == "quick" else ("sigmoid", "isotonic")
    return [
        CandidateConfig(
            descriptor=descriptor,
            classifier=classifier,
            feature_reduction=reduction,
            calibration_method=calibration,
        )
        for descriptor, classifier, reduction, calibration in product(
            descriptor_configs,
            classifier_configs,
            reduction_configs,
            calibration_methods,
        )
    ]


def _descriptor_configs(
    descriptor_names: Sequence[str],
    *,
    hist_normalizations: Sequence[str],
    grid_sizes: Sequence[int],
    mode: str,
) -> list[DescriptorConfig]:
    configs: list[DescriptorConfig] = []
    for descriptor in descriptor_names:
        for normalization in hist_normalizations:
            if descriptor == "rgb_channel":
                configs.append(DescriptorConfig("rgb_channel", hist_normalization=normalization))
            elif descriptor == "rgb_multiscale":
                levels = (1, 2) if mode == "quick" else (1, 2, 3)
                configs.extend(
                    DescriptorConfig(
                        "rgb_multiscale",
                        multiscale_levels=level,
                        hist_normalization=normalization,
                    )
                    for level in levels
                )
            elif descriptor == "opponent_semantic":
                configs.append(
                    DescriptorConfig("opponent_semantic", hist_normalization=normalization)
                )
            elif descriptor == "spatial_rgb":
                configs.extend(
                    DescriptorConfig(
                        "spatial_rgb",
                        grid_size=grid_size,
                        hist_normalization=normalization,
                    )
                    for grid_size in grid_sizes
                )
            elif descriptor == "foreground_rgb":
                thresholds = (250,) if mode == "quick" else (245, 250, 253)
                dilations = (1,) if mode == "quick" else (0, 1, 2)
                configs.extend(
                    DescriptorConfig(
                        "foreground_rgb",
                        foreground_threshold=threshold,
                        foreground_dilation=dilation,
                        hist_normalization=normalization,
                    )
                    for threshold, dilation in product(thresholds, dilations)
                )
            else:
                raise ValueError(f"Unsupported descriptor: {descriptor}")
    return configs


def _classifier_configs(
    classifier_names: Sequence[str],
    *,
    mode: str,
    random_seed: int,
) -> list[ClassifierConfig]:
    configs: list[ClassifierConfig] = []
    c_values = (0.1, 1.0, 10.0) if mode == "quick" else (0.01, 0.1, 1.0, 10.0, 100.0)
    gamma_values: tuple[str | float, ...] = ("scale", 0.01) if mode == "quick" else (
        "scale",
        0.001,
        0.01,
        0.1,
        1.0,
    )
    tree_estimators = (200,) if mode == "quick" else (200, 500)
    tree_depths = (None, 10) if mode == "quick" else (None, 5, 10)
    tree_leafs = (1, 2) if mode == "quick" else (1, 2, 4)

    for classifier in classifier_names:
        if classifier == "linear_svm":
            configs.extend(
                ClassifierConfig("linear_svm", c_value=c_value, random_seed=random_seed)
                for c_value in c_values
            )
        elif classifier == "rbf_svm":
            configs.extend(
                ClassifierConfig(
                    "rbf_svm",
                    c_value=c_value,
                    gamma=gamma,
                    random_seed=random_seed,
                )
                for c_value, gamma in product(c_values, gamma_values)
            )
        elif classifier == "logistic_regression":
            configs.extend(
                ClassifierConfig(
                    "logistic_regression",
                    c_value=c_value,
                    random_seed=random_seed,
                )
                for c_value in c_values
            )
        elif classifier in {"random_forest", "extra_trees"}:
            configs.extend(
                ClassifierConfig(
                    classifier,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_seed=random_seed,
                )
                for n_estimators, max_depth, min_samples_leaf in product(
                    tree_estimators,
                    tree_depths,
                    tree_leafs,
                )
            )
        else:
            raise ValueError(f"Unsupported classifier: {classifier}")
    return configs


def _feature_reduction_configs(
    feature_reductions: Sequence[str],
    *,
    mode: str,
) -> list[FeatureReductionConfig]:
    configs: list[FeatureReductionConfig] = []
    for reduction in feature_reductions:
        if reduction == "none":
            configs.append(FeatureReductionConfig("none"))
        elif reduction == "variance":
            configs.append(FeatureReductionConfig("variance"))
        elif reduction == "select_k_best":
            values: tuple[int | str, ...] = (20, "all") if mode == "quick" else (
                10,
                20,
                30,
                50,
                100,
                "all",
            )
            configs.extend(FeatureReductionConfig("select_k_best", k=value) for value in values)
        elif reduction == "pca":
            values = (0.95,) if mode == "quick" else (0.90, 0.95, 0.99)
            configs.extend(
                FeatureReductionConfig("pca", pca_variance=value) for value in values
            )
        else:
            raise ValueError(f"Unsupported feature reduction: {reduction}")
    return configs


def _classifier(config: ClassifierConfig):
    if config.name == "linear_svm":
        return SVC(
            kernel="linear",
            C=config.c_value,
            class_weight="balanced",
            random_state=config.random_seed,
        )
    if config.name == "rbf_svm":
        return SVC(
            kernel="rbf",
            C=config.c_value,
            gamma=config.gamma,
            class_weight="balanced",
            random_state=config.random_seed,
        )
    if config.name == "logistic_regression":
        return LogisticRegression(
            C=config.c_value,
            class_weight="balanced",
            max_iter=2000,
            random_state=config.random_seed,
        )
    if config.name == "random_forest":
        return RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            class_weight="balanced",
            random_state=config.random_seed,
            n_jobs=1,
        )
    if config.name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            class_weight="balanced",
            random_state=config.random_seed,
            n_jobs=1,
        )
    raise ValueError(f"Unsupported classifier: {config.name}")


def _safe_reduction(config: FeatureReductionConfig, n_features: int):
    if config.kind == "select_k_best" and isinstance(config.k, int) and config.k >= n_features:
        return build_feature_reduction_step(FeatureReductionConfig("select_k_best", k="all"))
    return build_feature_reduction_step(config)


def _recall_for_label(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> float:
    mask = y_true == label
    if not np.any(mask):
        return 0.0
    return float(np.mean(y_pred[mask] == label))


def candidate_to_dict(candidate: CandidateConfig) -> dict[str, Any]:
    """Return a serializable candidate dictionary."""

    return {
        "descriptor": asdict(candidate.descriptor),
        "classifier": asdict(candidate.classifier),
        "feature_reduction": asdict(candidate.feature_reduction),
        "calibration_method": candidate.calibration_method,
        "label": candidate.label,
    }
