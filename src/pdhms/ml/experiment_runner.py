"""Experiment runner for LBP + SVM minimap classification pipelines."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
import re
from typing import Any, Callable, Sequence

import numpy as np
from openpyxl import load_workbook
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

try:  # scikit-learn >= 1.1
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover - exercised only on older sklearn
    StratifiedGroupKFold = None  # type: ignore[assignment]

from pdhms.features.lbp_features import (
    FeatureExtractionConfig,
    LBPParameters,
    extract_grayscale_lbp,
    extract_joint_rgb_lbp,
    extract_opponent_semantic_lbp,
    extract_rgb_channel_lbp,
    extract_rgb_multiscale_lbp,
    extract_rgb_spatial_grid_lbp,
    load_minimap_rgb,
)
from pdhms.ml.evaluation import (
    aggregate_confusion_matrices,
    compute_classification_metrics,
    summarize_fold_metrics,
    summary_row_from_metrics,
)
from pdhms.ml.subject_ensemble import (
    ImagePrediction,
    average_tasks_per_subject,
    majority_vote,
    probability_average,
    weighted_vote,
)
from pdhms.ml.svm_model import SVMKernel, create_default_svm_pipeline
from pdhms.pahaw.dataset_index import normalize_subject_id
from pdhms.utils.experiment_io import (
    save_bar_figure,
    save_confusion_matrix_figure,
    save_csv,
    save_grouped_bar_figure,
    save_joblib,
    save_json,
    save_markdown,
)
from pdhms.utils.io import ensure_directory

LOGGER = logging.getLogger(__name__)

LABELS = ("H", "PD")
MINIMAP_FILENAME_RE = re.compile(
    r"subject_(?P<subject>\d+)_task_(?P<task>\d+)",
    re.IGNORECASE,
)

SUMMARY_CSV_FIELDS = (
    "experiment_id",
    "experiment_name",
    "level",
    "ensemble_strategy",
    "svm_kernel",
    "tasks",
    "n_features",
    "n_images",
    "n_subjects",
    "accuracy_mean",
    "accuracy_std",
    "macro_precision_mean",
    "macro_precision_std",
    "macro_recall_mean",
    "macro_recall_std",
    "macro_f1_mean",
    "macro_f1_std",
    "weighted_f1_mean",
    "weighted_f1_std",
)


@dataclass(frozen=True)
class MinimapSample:
    """A labeled minimap image used in an experiment."""

    path: Path
    subject_id: str
    task_id: int
    label: str


@dataclass(frozen=True)
class ExperimentSpec:
    """Definition of one LBP feature experiment."""

    experiment_id: str
    alias: str
    name: str
    description: str
    extractor: Callable[[np.ndarray, int, bool], np.ndarray]
    notes: str


@dataclass(frozen=True)
class ExperimentRunConfig:
    """Configuration for an LBP + SVM experiment run."""

    issue_id: str
    issue_url: str
    minimaps_root: Path
    metadata_path: Path
    tasks: tuple[int, ...]
    output_root: Path
    experiments: tuple[str, ...]
    svm_kernels: tuple[SVMKernel, ...]
    folds: int = 5
    random_seed: int = 42
    image_size: int = 256
    grid_size: int = 4
    crop_content: bool = False
    quick: bool = False
    overwrite: bool = False


@dataclass(frozen=True)
class ExperimentRunResult:
    """Summary returned by the experiment runner."""

    issue_id: str
    issue_url: str
    ranking: list[dict[str, Any]]
    best_result: dict[str, Any] | None
    generated_outputs: dict[str, Path]
    changed_output_roots: tuple[Path, ...]


def run_lbp_svm_experiments(config: ExperimentRunConfig) -> ExperimentRunResult:
    """Run configured LBP + SVM experiments and save all artifacts."""

    output_dirs = _prepare_output_dirs(config)
    labels_by_subject = load_subject_labels(config.metadata_path)
    samples, warnings = load_labeled_minimaps(
        config.minimaps_root,
        labels_by_subject=labels_by_subject,
        tasks=config.tasks,
    )
    if not samples:
        raise ValueError("No labeled minimap PNG files matched the provided configuration.")

    selected_specs = _select_experiments(config.experiments, quick=config.quick)
    kernels = ("linear",) if config.quick else config.svm_kernels
    feature_config = FeatureExtractionConfig(
        image_size=config.image_size,
        crop_content=config.crop_content,
        mask_background=config.crop_content,
    )

    all_summary_rows: list[dict[str, Any]] = []
    task_level_details: list[dict[str, Any]] = []
    subject_level_details: list[dict[str, Any]] = []
    generated_outputs: dict[str, Path] = {}

    LOGGER.info("Loaded %s labeled minimap image(s).", len(samples))
    LOGGER.info("Running %s experiment(s) with kernel(s): %s.", len(selected_specs), kernels)

    for spec in selected_specs:
        LOGGER.info("Extracting features for %s.", spec.experiment_id)
        x_matrix = _extract_feature_matrix(samples, spec, feature_config, config.grid_size)
        n_features = int(x_matrix.shape[1])

        for kernel in kernels:
            LOGGER.info("Running %s with SVM kernel=%s.", spec.experiment_id, kernel)
            run_detail = _run_single_experiment(
                samples=samples,
                x_matrix=x_matrix,
                spec=spec,
                kernel=kernel,
                config=config,
                n_features=n_features,
                output_dirs=output_dirs,
            )
            task_level_details.append(run_detail["task_level_detail"])
            subject_level_details.extend(run_detail["subject_level_details"])
            all_summary_rows.append(run_detail["task_summary_row"])
            all_summary_rows.extend(run_detail["subject_summary_rows"])
            generated_outputs.update(run_detail["generated_outputs"])

    ranking = _rank_summary_rows(all_summary_rows)
    experiment_summary = _build_experiment_summary(
        config=config,
        samples=samples,
        selected_specs=selected_specs,
        kernels=kernels,
        warnings=warnings,
        task_level_details=task_level_details,
        subject_level_details=subject_level_details,
        ranking=ranking,
    )

    generated_outputs["experiment_summary_json"] = save_json(
        experiment_summary,
        output_dirs["metrics"] / "experiment_summary.json",
    )
    generated_outputs["experiment_summary_csv"] = save_csv(
        all_summary_rows,
        output_dirs["metrics"] / "experiment_summary.csv",
        fieldnames=SUMMARY_CSV_FIELDS,
    )

    subject_summary = {
        "issue_id": config.issue_id,
        "strategies": subject_level_details,
        "notes": [
            "Subject-level ensemble is applied after individual task-level classification.",
            "Weighted strategies use task weights estimated from outer-fold training data only.",
        ],
    }
    generated_outputs["subject_level_ensemble_summary_json"] = save_json(
        subject_summary,
        output_dirs["metrics"] / "subject_level_ensemble_summary.json",
    )
    generated_outputs["subject_level_ensemble_summary_csv"] = save_csv(
        [row for row in all_summary_rows if row["level"] == "subject"],
        output_dirs["metrics"] / "subject_level_ensemble_summary.csv",
        fieldnames=SUMMARY_CSV_FIELDS,
    )

    generated_outputs.update(
        _write_reports(
            config=config,
            output_dirs=output_dirs,
            selected_specs=selected_specs,
            samples=samples,
            summary_rows=all_summary_rows,
            task_level_details=task_level_details,
            subject_level_details=subject_level_details,
            ranking=ranking,
        )
    )
    generated_outputs.update(
        _write_comparison_figures(
            output_dirs=output_dirs,
            summary_rows=all_summary_rows,
            task_level_details=task_level_details,
            subject_level_details=subject_level_details,
        )
    )

    best_result = ranking[0] if ranking else None
    return ExperimentRunResult(
        issue_id=config.issue_id,
        issue_url=config.issue_url,
        ranking=ranking,
        best_result=best_result,
        generated_outputs=generated_outputs,
        changed_output_roots=(
            output_dirs["metrics"],
            output_dirs["reports"],
            output_dirs["figures"],
            output_dirs["models"],
        ),
    )


def load_subject_labels(metadata_path: Path) -> dict[str, str]:
    """Load subject labels from a PaHaW corpus workbook."""

    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata workbook not found: {metadata_path}")

    workbook = load_workbook(metadata_path, read_only=True, data_only=True)
    worksheet = workbook.active
    rows = worksheet.iter_rows(values_only=True)
    header = next(rows, None)
    if header is None:
        raise ValueError(f"Metadata workbook has no header row: {metadata_path}")

    subject_column, label_column = _metadata_columns(header)
    labels: dict[str, str] = {}
    for row in rows:
        if subject_column >= len(row) or label_column >= len(row):
            continue
        subject_value = row[subject_column]
        label_value = row[label_column]
        if subject_value is None:
            continue
        normalized_label = normalize_class_label(label_value)
        if normalized_label is None:
            continue
        labels[normalize_subject_id(str(subject_value))] = normalized_label
    return labels


def load_labeled_minimaps(
    minimaps_root: Path,
    *,
    labels_by_subject: dict[str, str],
    tasks: Sequence[int],
) -> tuple[list[MinimapSample], list[str]]:
    """Load minimap file metadata and attach subject labels."""

    minimaps_root = Path(minimaps_root)
    if not minimaps_root.exists():
        raise FileNotFoundError(f"Minimap root not found: {minimaps_root}")

    task_filter = set(tasks)
    samples: list[MinimapSample] = []
    warnings: list[str] = []

    for path in sorted(minimaps_root.rglob("*.png")):
        parsed = parse_minimap_filename(path)
        if parsed is None:
            warnings.append(f"Skipped unrecognized minimap filename: {path}")
            continue
        subject_id, task_id = parsed
        if task_filter and task_id not in task_filter:
            continue
        label = labels_by_subject.get(subject_id)
        if label is None:
            warnings.append(f"Skipped minimap without metadata label: {path}")
            continue
        samples.append(
            MinimapSample(
                path=path,
                subject_id=subject_id,
                task_id=task_id,
                label=label,
            )
        )

    samples.sort(key=lambda item: (int(item.subject_id), item.task_id, str(item.path)))
    return samples, warnings


def parse_minimap_filename(path: Path) -> tuple[str, int] | None:
    """Extract subject ID and task ID from a minimap filename."""

    match = MINIMAP_FILENAME_RE.search(Path(path).name)
    if match is None:
        return None
    return normalize_subject_id(match.group("subject")), int(match.group("task"))


def normalize_class_label(value: Any) -> str | None:
    """Normalize PaHaW metadata class values to ``H`` or ``PD``."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    normalized = re.sub(r"[^a-z0-9]+", "", text.lower())
    if normalized in {"h", "healthy", "health", "control", "controls", "hc", "normal", "0"}:
        return "H"
    if normalized in {
        "pd",
        "parkinson",
        "parkinsons",
        "parkinsonsdisease",
        "patient",
        "patients",
        "1",
    }:
        return "PD"
    if "parkinson" in normalized:
        return "PD"
    if "healthy" in normalized or "control" in normalized:
        return "H"
    return None


def available_experiment_specs() -> tuple[ExperimentSpec, ...]:
    """Return all supported LBP + SVM experiment definitions."""

    return (
        ExperimentSpec(
            experiment_id="e1_grayscale_lbp_svm",
            alias="grayscale",
            name="E1 - Grayscale LBP + SVM",
            description="RGB minimaps are converted to grayscale before uniform LBP extraction.",
            extractor=lambda rgb, grid_size, mask: extract_grayscale_lbp(
                rgb, use_content_mask=mask
            ),
            notes="Baseline descriptor; semantic RGB channels are collapsed before LBP.",
        ),
        ExperimentSpec(
            experiment_id="e2_rgb_channel_lbp_svm",
            alias="rgb",
            name="E2 - RGB Channel LBP + SVM",
            description="Uniform LBP histograms are extracted independently from R, G, and B.",
            extractor=lambda rgb, grid_size, mask: extract_rgb_channel_lbp(
                rgb, use_content_mask=mask
            ),
            notes="Channels are semantic in Minimap V2: R=pressure, G=altitude, B=azimuth.",
        ),
        ExperimentSpec(
            experiment_id="e3_rgb_spatial_lbp_svm",
            alias="spatial",
            name="E3 - RGB Channel LBP + Spatial Grid + SVM",
            description="The main baseline: channel LBP histograms extracted from a spatial grid.",
            extractor=lambda rgb, grid_size, mask: extract_rgb_spatial_grid_lbp(
                rgb,
                grid_size=grid_size,
                use_content_mask=mask,
            ),
            notes="Default grid is 4x4, preserving coarse writing-layout information.",
        ),
        ExperimentSpec(
            experiment_id="e4_rgb_multiscale_lbp_svm",
            alias="multiscale",
            name="E4 - RGB Channel Multiscale LBP + SVM",
            description="RGB channel LBP at P=8/R=1 and P=16/R=2, concatenated.",
            extractor=lambda rgb, grid_size, mask: extract_rgb_multiscale_lbp(
                rgb,
                scales=(
                    LBPParameters(points=8, radius=1),
                    LBPParameters(points=16, radius=2),
                ),
                use_content_mask=mask,
            ),
            notes="Combines local texture descriptors at two radii.",
        ),
        ExperimentSpec(
            experiment_id="e5_opponent_semantic_lbp_svm",
            alias="opponent",
            name="E5 - Opponent Semantic-Channel LBP + SVM",
            description="Opponent LBP histograms for R-R, G-G, B-B, and ordered cross-channel pairs.",
            extractor=lambda rgb, grid_size, mask: extract_opponent_semantic_lbp(
                rgb, use_content_mask=mask
            ),
            notes="Pair A-B compares the neighborhood of semantic channel A to the center of B.",
        ),
        ExperimentSpec(
            experiment_id="e6_joint_rgb_lbp_svm",
            alias="joint",
            name="E6 - Joint RGB LBP + SVM",
            description="Uniform LBP codes from R, G, and B are quantized and joined into one histogram.",
            extractor=lambda rgb, grid_size, mask: extract_joint_rgb_lbp(
                rgb,
                levels=4,
                use_content_mask=mask,
            ),
            notes="Uses 4 quantization levels per channel to avoid dimensional explosion.",
        ),
    )


def _run_single_experiment(
    *,
    samples: Sequence[MinimapSample],
    x_matrix: np.ndarray,
    spec: ExperimentSpec,
    kernel: SVMKernel,
    config: ExperimentRunConfig,
    n_features: int,
    output_dirs: dict[str, Path],
) -> dict[str, Any]:
    y = np.asarray([sample.label for sample in samples])
    groups = np.asarray([sample.subject_id for sample in samples])
    task_ids = np.asarray([sample.task_id for sample in samples])

    splits, splitter_name, effective_folds = _subject_group_splits(
        y,
        groups,
        requested_folds=config.folds,
        random_seed=config.random_seed,
    )

    fold_metrics: list[dict[str, Any]] = []
    subject_fold_metrics: dict[str, list[dict[str, Any]]] = defaultdict(list)
    subject_predictions_by_strategy: dict[str, list[Any]] = defaultdict(list)
    task_weight_notes: list[str] = []

    for fold_index, (train_indices, test_indices) in enumerate(splits, start=1):
        model = create_default_svm_pipeline(
            kernel=kernel,
            probability=True,
            random_seed=config.random_seed,
        )
        model.fit(x_matrix[train_indices], y[train_indices])

        y_pred = model.predict(x_matrix[test_indices])
        y_probability = _predict_probabilities(model, x_matrix[test_indices])
        probability_labels = list(model.named_steps["svc"].classes_)
        metrics = compute_classification_metrics(
            y[test_indices],
            y_pred,
            labels=LABELS,
            y_probability=y_probability,
            probability_labels=probability_labels,
        )
        metrics.update(
            {
                "fold": fold_index,
                "splitter": splitter_name,
                "n_train_images": int(len(train_indices)),
                "n_test_images": int(len(test_indices)),
                "n_train_subjects": int(len(set(groups[train_indices]))),
                "n_test_subjects": int(len(set(groups[test_indices]))),
            }
        )
        fold_metrics.append(metrics)

        image_predictions = _image_predictions_for_fold(
            fold_index=fold_index,
            samples=[samples[index] for index in test_indices],
            y_pred=y_pred,
            y_probability=y_probability,
            probability_labels=probability_labels,
        )

        task_weights, weight_notes = _estimate_task_weights(
            x_matrix=x_matrix[train_indices],
            y=y[train_indices],
            groups=groups[train_indices],
            task_ids=task_ids[train_indices],
            kernel=kernel,
            labels=LABELS,
            requested_folds=min(3, config.folds),
            random_seed=config.random_seed + fold_index,
        )
        task_weight_notes.extend(weight_notes)

        strategies = {
            "majority": majority_vote(image_predictions, labels=LABELS),
            "weighted": weighted_vote(
                image_predictions,
                labels=LABELS,
                task_weights=task_weights,
            ),
            "probability_average": probability_average(
                image_predictions,
                labels=LABELS,
            ),
            "weighted_probability_average": probability_average(
                image_predictions,
                labels=LABELS,
                task_weights=task_weights,
                strategy_name="weighted_probability_average",
            ),
        }
        for strategy, subject_predictions in strategies.items():
            if not subject_predictions:
                continue
            subject_predictions_by_strategy[strategy].extend(subject_predictions)
            subject_metrics = compute_classification_metrics(
                [prediction.y_true for prediction in subject_predictions],
                [prediction.y_pred for prediction in subject_predictions],
                labels=LABELS,
                y_probability=_subject_probability_matrix(subject_predictions),
                probability_labels=LABELS,
            )
            subject_metrics.update(
                {
                    "fold": fold_index,
                    "splitter": splitter_name,
                    "n_subjects": int(len(subject_predictions)),
                    "n_images": int(len(image_predictions)),
                    "average_tasks_per_subject": average_tasks_per_subject(image_predictions),
                }
            )
            subject_fold_metrics[strategy].append(subject_metrics)

    task_summary = summarize_fold_metrics(fold_metrics)
    task_confusion = aggregate_confusion_matrices(fold_metrics)
    task_detail = {
        "issue_id": config.issue_id,
        "experiment_id": spec.experiment_id,
        "experiment_name": spec.name,
        "description": spec.description,
        "svm_kernel": kernel,
        "n_features": n_features,
        "n_images": len(samples),
        "n_subjects": len(set(groups)),
        "folds": effective_folds,
        "splitter": splitter_name,
        "fold_metrics": fold_metrics,
        "summary": task_summary,
        "aggregate_confusion_matrix": task_confusion,
        "labels": list(LABELS),
        "observations": [
            spec.notes,
            "Final saved model is trained on all labeled images after cross-validation.",
        ],
    }

    generated_outputs: dict[str, Path] = {}
    task_metrics_path = (
        output_dirs["metrics"] / f"{spec.experiment_id}_{kernel}_task_level_metrics.json"
    )
    generated_outputs[f"{spec.experiment_id}_{kernel}_task_metrics"] = save_json(
        task_detail,
        task_metrics_path,
    )
    generated_outputs[f"{spec.experiment_id}_{kernel}_task_confusion"] = (
        save_confusion_matrix_figure(
            task_confusion,
            labels=LABELS,
            title=f"{spec.name} ({kernel}) - task level",
            path=output_dirs["figures"]
            / f"confusion_{spec.experiment_id}_{kernel}_task_level.png",
        )
    )

    final_model = create_default_svm_pipeline(
        kernel=kernel,
        probability=True,
        random_seed=config.random_seed,
    )
    final_model.fit(x_matrix, y)
    generated_outputs[f"{spec.experiment_id}_{kernel}_model"] = save_joblib(
        {
            "issue_id": config.issue_id,
            "model": final_model,
            "experiment_id": spec.experiment_id,
            "experiment_name": spec.name,
            "svm_kernel": kernel,
            "labels": list(LABELS),
            "n_features": n_features,
            "trained_on_all_data_after_cross_validation": True,
            "feature_config": {
                "image_size": config.image_size,
                "grid_size": config.grid_size,
                "crop_content": config.crop_content,
            },
        },
        output_dirs["models"] / f"{spec.experiment_id}_{kernel}.joblib",
    )

    subject_details: list[dict[str, Any]] = []
    subject_summary_rows: list[dict[str, Any]] = []
    for strategy, metrics_list in sorted(subject_fold_metrics.items()):
        summary = summarize_fold_metrics(metrics_list)
        confusion = aggregate_confusion_matrices(metrics_list)
        predictions = subject_predictions_by_strategy[strategy]
        detail = {
            "issue_id": config.issue_id,
            "experiment_id": spec.experiment_id,
            "experiment_name": spec.name,
            "svm_kernel": kernel,
            "ensemble_strategy": strategy,
            "tasks": sorted({sample.task_id for sample in samples}),
            "n_subjects": len({sample.subject_id for sample in samples}),
            "average_tasks_per_subject": float(
                np.mean([len(prediction.tasks) for prediction in predictions])
            )
            if predictions
            else 0.0,
            "fold_metrics": metrics_list,
            "summary": summary,
            "aggregate_confusion_matrix": confusion,
            "labels": list(LABELS),
            "observations": [
                "Subject-level ensemble is applied after task-level predictions.",
                "Task weights are estimated without using outer-fold test subjects.",
                *sorted(set(task_weight_notes)),
            ],
        }
        subject_details.append(detail)
        subject_summary_rows.append(
            summary_row_from_metrics(
                experiment_id=spec.experiment_id,
                experiment_name=spec.name,
                level="subject",
                ensemble_strategy=strategy,
                svm_kernel=kernel,
                tasks=sorted({sample.task_id for sample in samples}),
                n_features=n_features,
                n_images=len(samples),
                n_subjects=len({sample.subject_id for sample in samples}),
                summary=summary,
            )
        )
        generated_outputs[
            f"{spec.experiment_id}_{kernel}_{strategy}_subject_confusion"
        ] = save_confusion_matrix_figure(
            confusion,
            labels=LABELS,
            title=f"{spec.name} ({kernel}) - {strategy}",
            path=output_dirs["figures"]
            / f"confusion_{spec.experiment_id}_{kernel}_{strategy}_subject_level.png",
        )

    task_summary_row = summary_row_from_metrics(
        experiment_id=spec.experiment_id,
        experiment_name=spec.name,
        level="task",
        ensemble_strategy="none",
        svm_kernel=kernel,
        tasks=sorted({sample.task_id for sample in samples}),
        n_features=n_features,
        n_images=len(samples),
        n_subjects=len({sample.subject_id for sample in samples}),
        summary=task_summary,
    )

    return {
        "task_level_detail": task_detail,
        "subject_level_details": subject_details,
        "task_summary_row": task_summary_row,
        "subject_summary_rows": subject_summary_rows,
        "generated_outputs": generated_outputs,
    }


def _extract_feature_matrix(
    samples: Sequence[MinimapSample],
    spec: ExperimentSpec,
    feature_config: FeatureExtractionConfig,
    grid_size: int,
) -> np.ndarray:
    features = []
    for sample in samples:
        rgb = load_minimap_rgb(sample.path, feature_config)
        features.append(
            spec.extractor(rgb, grid_size, feature_config.mask_background).astype(np.float32)
        )
    return np.vstack(features)


def _subject_group_splits(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    requested_folds: int,
    random_seed: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str, int]:
    effective_folds = _effective_fold_count(y, groups, requested_folds)
    if effective_folds < 2:
        raise ValueError("At least two subject-level folds are required.")

    if StratifiedGroupKFold is not None:
        splitter = StratifiedGroupKFold(
            n_splits=effective_folds,
            shuffle=True,
            random_state=random_seed,
        )
        splits = list(splitter.split(np.zeros(len(y)), y, groups))
        return splits, "StratifiedGroupKFold", effective_folds

    LOGGER.warning("StratifiedGroupKFold is unavailable; falling back to GroupKFold.")
    splitter = GroupKFold(n_splits=effective_folds)
    return list(splitter.split(np.zeros(len(y)), y, groups)), "GroupKFold", effective_folds


def _effective_fold_count(y: np.ndarray, groups: np.ndarray, requested_folds: int) -> int:
    group_labels: dict[str, str] = {}
    for label, group in zip(y, groups):
        group_labels.setdefault(str(group), str(label))
    per_class_group_counts = Counter(group_labels.values())
    if not per_class_group_counts:
        return 0
    return int(
        min(
            requested_folds,
            len(group_labels),
            min(per_class_group_counts.values()),
        )
    )


def _image_predictions_for_fold(
    *,
    fold_index: int,
    samples: Sequence[MinimapSample],
    y_pred: Sequence[str],
    y_probability: np.ndarray | None,
    probability_labels: Sequence[str],
) -> list[ImagePrediction]:
    predictions: list[ImagePrediction] = []
    for row_index, sample in enumerate(samples):
        probability_dict = None
        if y_probability is not None:
            probability_dict = {
                label: float(y_probability[row_index, label_index])
                for label_index, label in enumerate(probability_labels)
            }
        predictions.append(
            ImagePrediction(
                fold_index=fold_index,
                subject_id=sample.subject_id,
                task_id=sample.task_id,
                y_true=sample.label,
                y_pred=str(y_pred[row_index]),
                probabilities=probability_dict,
            )
        )
    return predictions


def _predict_probabilities(model: Any, x_matrix: np.ndarray) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(x_matrix)
        except Exception as exc:  # pragma: no cover - defensive guard
            LOGGER.warning("Could not compute SVM probabilities: %s", exc)
    return None


def _subject_probability_matrix(subject_predictions: Sequence[Any]) -> np.ndarray | None:
    if not subject_predictions or any(prediction.probabilities is None for prediction in subject_predictions):
        return None
    return np.asarray(
        [
            [float(prediction.probabilities.get(label, 0.0)) for label in LABELS]
            for prediction in subject_predictions
        ],
        dtype=float,
    )


def _estimate_task_weights(
    *,
    x_matrix: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    task_ids: np.ndarray,
    kernel: SVMKernel,
    labels: Sequence[str],
    requested_folds: int,
    random_seed: int,
) -> tuple[dict[int, float], list[str]]:
    unique_tasks = sorted({int(task_id) for task_id in task_ids})
    if len(unique_tasks) < 2:
        return {task_id: 1.0 for task_id in unique_tasks}, [
            "Only one task was available in the training fold; weighted voting used weight 1.0."
        ]

    try:
        splits, _, _ = _subject_group_splits(
            y,
            groups,
            requested_folds=requested_folds,
            random_seed=random_seed,
        )
    except ValueError:
        return {task_id: 1.0 for task_id in unique_tasks}, [
            "Insufficient training-fold groups for inner validation; weighted voting used weight 1.0."
        ]

    predictions_by_task: dict[int, list[str]] = defaultdict(list)
    truth_by_task: dict[int, list[str]] = defaultdict(list)
    for train_indices, validation_indices in splits:
        model = create_default_svm_pipeline(
            kernel=kernel,
            probability=False,
            random_seed=random_seed,
        )
        model.fit(x_matrix[train_indices], y[train_indices])
        validation_pred = model.predict(x_matrix[validation_indices])
        for local_index, prediction in zip(validation_indices, validation_pred):
            task_id = int(task_ids[local_index])
            predictions_by_task[task_id].append(str(prediction))
            truth_by_task[task_id].append(str(y[local_index]))

    weights: dict[int, float] = {}
    notes: list[str] = []
    for task_id in unique_tasks:
        truth = truth_by_task.get(task_id, [])
        prediction = predictions_by_task.get(task_id, [])
        if len(set(truth)) < 2 or not prediction:
            weights[task_id] = 1.0
            notes.append(
                f"Task {task_id:02d} had insufficient inner-validation class coverage; weight 1.0 was used."
            )
            continue
        score = float(
            f1_score(
                truth,
                prediction,
                labels=list(labels),
                average="macro",
                zero_division=0,
            )
        )
        weights[task_id] = max(score, 1e-6)
    return weights, notes


def _metadata_columns(header: Sequence[Any]) -> tuple[int, int]:
    subject_aliases = {"id", "subject", "subjectid", "participant", "participantid"}
    label_aliases = {
        "disease",
        "class",
        "group",
        "diagnosis",
        "condition",
        "label",
        "pdstatus",
        "status",
    }

    subject_column = None
    label_column = None
    for index, value in enumerate(header):
        normalized = re.sub(r"[^a-z0-9]+", "", str(value or "").lower())
        if subject_column is None and normalized in subject_aliases:
            subject_column = index
        if label_column is None and normalized in label_aliases:
            label_column = index

    if subject_column is None:
        raise ValueError("Could not find a subject ID column in metadata workbook.")
    if label_column is None:
        raise ValueError("Could not find a class label column in metadata workbook.")
    return subject_column, label_column


def _select_experiments(experiments: Sequence[str], *, quick: bool) -> tuple[ExperimentSpec, ...]:
    specs = available_experiment_specs()
    if quick:
        wanted = {"grayscale", "rgb", "spatial"}
    elif not experiments or "all" in experiments:
        wanted = {spec.alias for spec in specs}
    else:
        wanted = {experiment.lower() for experiment in experiments}

    by_alias = {spec.alias: spec for spec in specs}
    selected = []
    for spec in specs:
        if spec.alias in wanted or spec.experiment_id in wanted:
            selected.append(spec)
    unknown = wanted - set(by_alias) - {spec.experiment_id for spec in specs}
    if unknown:
        raise ValueError(f"Unsupported experiment selector(s): {sorted(unknown)}")
    return tuple(selected)


def _prepare_output_dirs(config: ExperimentRunConfig) -> dict[str, Path]:
    output_root = Path(config.output_root)
    dirs = {
        "metrics": output_root / "metrics" / "lbp_svm",
        "reports": output_root / "reports" / "lbp_svm",
        "figures": output_root / "figures" / "lbp_svm",
        "models": output_root / "models" / "lbp_svm",
    }
    summary_path = dirs["metrics"] / "experiment_summary.json"
    if summary_path.exists() and not config.overwrite:
        raise FileExistsError(
            f"Output already exists: {summary_path}. Use --overwrite to replace generated artifacts."
        )
    for directory in dirs.values():
        ensure_directory(directory)
    return dirs


def _rank_summary_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked = [
        row
        for row in rows
        if row.get("macro_f1_mean") not in {None, ""}
    ]
    return sorted(
        ranked,
        key=lambda row: (
            float(row.get("macro_f1_mean") or 0.0),
            float(row.get("accuracy_mean") or 0.0),
        ),
        reverse=True,
    )


def _build_experiment_summary(
    *,
    config: ExperimentRunConfig,
    samples: Sequence[MinimapSample],
    selected_specs: Sequence[ExperimentSpec],
    kernels: Sequence[str],
    warnings: Sequence[str],
    task_level_details: Sequence[dict[str, Any]],
    subject_level_details: Sequence[dict[str, Any]],
    ranking: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "issue_id": config.issue_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "configuration": {
            "minimaps_root": config.minimaps_root,
            "metadata_path": config.metadata_path,
            "tasks": list(config.tasks),
            "output_root": config.output_root,
            "experiments": [spec.alias for spec in selected_specs],
            "svm_kernels": list(kernels),
            "folds": config.folds,
            "random_seed": config.random_seed,
            "image_size": config.image_size,
            "grid_size": config.grid_size,
            "crop_content": config.crop_content,
            "quick": config.quick,
        },
        "n_subjects": len({sample.subject_id for sample in samples}),
        "n_images": len(samples),
        "tasks_used": sorted({sample.task_id for sample in samples}),
        "class_distribution": dict(Counter(sample.label for sample in samples)),
        "experiments_executed": [spec.experiment_id for spec in selected_specs],
        "lbp_parameters": {
            "default_method": "uniform",
            "default_points": 8,
            "default_radius": 1,
            "multiscale": [{"points": 8, "radius": 1}, {"points": 16, "radius": 2}],
            "joint_rgb_levels": 4,
        },
        "svm_parameters": {
            "kernels": list(kernels),
            "class_weight": "balanced",
            "probability": True,
            "scaler": "StandardScaler",
        },
        "task_level_metrics": list(task_level_details),
        "subject_level_metrics": list(subject_level_details),
        "ranking_by_macro_f1": list(ranking),
        "warnings": list(warnings),
        "notes": [
            "This is an exploratory computational classification pipeline, not a medical diagnosis system.",
            "The final joblib models are trained on all labeled data after cross-validation.",
        ],
    }


def _write_reports(
    *,
    config: ExperimentRunConfig,
    output_dirs: dict[str, Path],
    selected_specs: Sequence[ExperimentSpec],
    samples: Sequence[MinimapSample],
    summary_rows: Sequence[dict[str, Any]],
    task_level_details: Sequence[dict[str, Any]],
    subject_level_details: Sequence[dict[str, Any]],
    ranking: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    generated: dict[str, Path] = {}
    generated["reports_readme"] = save_markdown(
        _report_readme(config=config, selected_specs=selected_specs),
        output_dirs["reports"] / "README.md",
    )
    generated["ieee_report"] = save_markdown(
        _ieee_report(
            config=config,
            samples=samples,
            selected_specs=selected_specs,
            summary_rows=summary_rows,
            ranking=ranking,
        ),
        output_dirs["reports"] / "ieee_experiment_report.md",
    )

    details_by_experiment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for detail in task_level_details:
        details_by_experiment[detail["experiment_id"]].append(detail)
    for detail in subject_level_details:
        details_by_experiment[detail["experiment_id"]].append(detail)

    for spec in selected_specs:
        generated[f"{spec.experiment_id}_report"] = save_markdown(
            _experiment_report(spec, details_by_experiment.get(spec.experiment_id, [])),
            output_dirs["reports"] / f"{spec.experiment_id}.md",
        )
    return generated


def _write_comparison_figures(
    *,
    output_dirs: dict[str, Path],
    summary_rows: Sequence[dict[str, Any]],
    task_level_details: Sequence[dict[str, Any]],
    subject_level_details: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    generated: dict[str, Path] = {}
    ordered_rows = _rank_summary_rows(summary_rows)
    labels = [_compact_row_label(row) for row in ordered_rows]
    if ordered_rows:
        generated["comparison_accuracy"] = save_bar_figure(
            labels,
            [float(row.get("accuracy_mean") or 0.0) for row in ordered_rows],
            title="LBP + SVM accuracy comparison",
            ylabel="Accuracy",
            path=output_dirs["figures"] / "comparison_accuracy.png",
        )
        generated["comparison_macro_f1"] = save_bar_figure(
            labels,
            [float(row.get("macro_f1_mean") or 0.0) for row in ordered_rows],
            title="LBP + SVM Macro F1 comparison",
            ylabel="Macro F1",
            path=output_dirs["figures"] / "comparison_macro_f1.png",
        )

    feature_rows = {
        row["experiment_id"]: int(row["n_features"])
        for row in summary_rows
        if row["level"] == "task"
    }
    if feature_rows:
        generated["comparison_feature_dimensions"] = save_bar_figure(
            list(feature_rows.keys()),
            [float(value) for value in feature_rows.values()],
            title="Feature dimensionality by experiment",
            ylabel="Number of features",
            path=output_dirs["figures"] / "comparison_feature_dimensions.png",
        )

    generated.update(_write_task_vs_subject_figure(output_dirs, summary_rows))
    generated.update(_write_ensemble_strategy_figure(output_dirs, summary_rows))
    generated.update(_write_required_subject_confusions(output_dirs, subject_level_details))
    return generated


def _write_task_vs_subject_figure(
    output_dirs: dict[str, Path],
    summary_rows: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    generated: dict[str, Path] = {}
    task_rows = {
        (row["experiment_id"], row["svm_kernel"]): row
        for row in summary_rows
        if row["level"] == "task"
    }
    subject_best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in summary_rows:
        if row["level"] != "subject":
            continue
        key = (row["experiment_id"], row["svm_kernel"])
        if key not in subject_best or float(row.get("macro_f1_mean") or 0.0) > float(
            subject_best[key].get("macro_f1_mean") or 0.0
        ):
            subject_best[key] = row

    keys = [key for key in task_rows if key in subject_best]
    if not keys:
        return generated

    categories = [f"{key[0]}-{key[1]}" for key in keys]
    generated["comparison_task_vs_subject_macro_f1"] = save_grouped_bar_figure(
        categories,
        {
            "task": [float(task_rows[key].get("macro_f1_mean") or 0.0) for key in keys],
            "subject": [
                float(subject_best[key].get("macro_f1_mean") or 0.0) for key in keys
            ],
        },
        title="Task-level vs subject-level Macro F1",
        ylabel="Macro F1",
        path=output_dirs["figures"] / "comparison_task_vs_subject_macro_f1.png",
    )
    return generated


def _write_ensemble_strategy_figure(
    output_dirs: dict[str, Path],
    summary_rows: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    strategy_scores: dict[str, list[float]] = defaultdict(list)
    for row in summary_rows:
        if row["level"] == "subject":
            strategy_scores[row["ensemble_strategy"]].append(
                float(row.get("macro_f1_mean") or 0.0)
            )
    if not strategy_scores:
        return {}
    strategies = sorted(strategy_scores)
    return {
        "comparison_ensemble_strategies": save_bar_figure(
            strategies,
            [float(np.mean(strategy_scores[strategy])) for strategy in strategies],
            title="Average subject-level Macro F1 by ensemble strategy",
            ylabel="Macro F1",
            path=output_dirs["figures"] / "comparison_ensemble_strategies.png",
        )
    }


def _write_required_subject_confusions(
    output_dirs: dict[str, Path],
    subject_level_details: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    generated: dict[str, Path] = {}
    by_strategy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for detail in subject_level_details:
        by_strategy[detail["ensemble_strategy"]].append(detail)

    filename_map = {
        "majority": "confusion_subject_ensemble_majority.png",
        "weighted": "confusion_subject_ensemble_weighted.png",
        "probability_average": "confusion_subject_ensemble_probability_average.png",
    }
    for strategy, filename in filename_map.items():
        candidates = by_strategy.get(strategy, [])
        if not candidates:
            continue
        best = max(
            candidates,
            key=lambda detail: float(detail["summary"].get("macro_f1_mean") or 0.0),
        )
        generated[f"required_{strategy}_confusion"] = save_confusion_matrix_figure(
            best["aggregate_confusion_matrix"],
            labels=LABELS,
            title=f"Best subject ensemble - {strategy}",
            path=output_dirs["figures"] / filename,
        )
    return generated


def _report_readme(
    *,
    config: ExperimentRunConfig,
    selected_specs: Sequence[ExperimentSpec],
) -> str:
    experiment_lines = "\n".join(
        f"- `{spec.experiment_id}`: {spec.description}" for spec in selected_specs
    )
    return f"""# LBP + SVM Experiment Outputs

GitHub issue: {config.issue_id}

This directory contains reports generated by `scripts/run_lbp_svm_experiments.py`.
The pipeline evaluates exploratory LBP + SVM classifiers over generated PaHaW
minimap signatures. It is intended for computational handwriting analysis and
visual analytics support, not medical diagnosis.

## How to Run

```bash
python scripts/run_lbp_svm_experiments.py --minimaps-root dataset/minimaps --metadata dataset/PaHaW/PaHaW_files/corpus_PaHaW.xlsx --tasks 2 --output-root outputs --svm-kernel both --overwrite
```

Use `--quick` to run only E1, E2, and E3 with a linear SVM.

## Experiments

{experiment_lines}

## Output Structure

- `outputs/metrics/lbp_svm/`: JSON and CSV metrics.
- `outputs/reports/lbp_svm/`: Markdown reports.
- `outputs/figures/lbp_svm/`: confusion matrices and comparison plots.
- `outputs/models/lbp_svm/`: final joblib models trained on all labeled data after cross-validation.

## Interpretation Notes

Task-level metrics evaluate individual minimap images. Subject-level metrics
combine multiple task predictions from the same subject after task-level
classification. Weighted ensemble strategies estimate task weights from the
training portion of each outer fold only.

## Limitations

The saved final models are not evaluation folds; they are trained after
cross-validation for later reuse. The dataset size is limited, and all results
should be interpreted as exploratory classification evidence.
"""


def _ieee_report(
    *,
    config: ExperimentRunConfig,
    samples: Sequence[MinimapSample],
    selected_specs: Sequence[ExperimentSpec],
    summary_rows: Sequence[dict[str, Any]],
    ranking: Sequence[dict[str, Any]],
) -> str:
    table = _markdown_results_table(summary_rows)
    class_distribution = dict(Counter(sample.label for sample in samples))
    tasks = ", ".join(f"{task:02d}" for task in sorted({sample.task_id for sample in samples}))
    experiments = "\n".join(f"- {spec.name}: {spec.description}" for spec in selected_specs)
    best = ranking[0] if ranking else None
    best_text = (
        f"The highest Macro F1 in this run was `{best['macro_f1_mean']}` for "
        f"`{best['experiment_id']}` at `{best['level']}` level."
        if best
        else "No ranked result was available."
    )

    return f"""# IEEE-Style LBP + SVM Experiment Report

GitHub issue: {config.issue_id}

## Experimental Setup

This experiment evaluates pseudo-dynamic handwriting minimap signatures with
LBP texture descriptors and SVM classifiers. The task is exploratory
computational classification between PaHaW subjects labeled `H` and `PD`.
The workflow must not be interpreted as medical diagnosis.

## Dataset

The minimaps were read from `{config.minimaps_root}` and labels were read from
`{config.metadata_path}`. This run used {len(samples)} minimap images from
{len({sample.subject_id for sample in samples})} subjects. Tasks: {tasks}.
Class distribution: `{class_distribution}`.

## Minimap Representation

The RGB channels are semantic, not photographic. Red represents velocity,
green represents altitude, and blue represents azimuth. Stroke width represents
pressure. The objective is to test whether local texture patterns in this
representation capture differences between H and PD subject groups.

## Feature Extraction

{experiments}

The default LBP method is `uniform`. E4 adds the scales P=8/R=1 and P=16/R=2.
E6 uses a reduced joint representation with four quantization levels per
channel to avoid dimensional explosion.

## Classifier

Each classifier uses `StandardScaler` followed by `SVC`. SVM kernels are
selected by the CLI (`linear`, `rbf`, or `both`). Class weights are balanced and
probability estimates are enabled to support probability-based subject
ensembles.

## Validation Protocol

Validation is grouped by `subject_id`. All minimaps from the same subject stay
in the same outer fold, avoiding subject leakage across train and test sets.
`StratifiedGroupKFold` is used when available; otherwise the code falls back to
`GroupKFold` and records that choice in the metrics.

## Task-Level Evaluation

Task-level evaluation treats each minimap image as one prediction target while
preserving grouped subject folds. This measures how each individual task image
performs before any subject-level aggregation.

## Subject-Level Ensemble

Combining tasks from the same subject can reduce variability from a single
handwriting task and better represent the subject as the analysis unit. The
task-level classifier first predicts each available minimap. The subject-level
ensemble then combines only predictions belonging to the same held-out subject.

The implemented strategies are simple majority voting, weighted voting, simple
probability averaging, and weighted probability averaging. Majority voting
uses each task as one vote and resolves ties with average probabilities when
available, otherwise with a deterministic label order. Weighted voting uses
Macro F1 task weights estimated only from the training side of each outer fold.
Probability averaging combines SVM class probabilities per subject. No
outer-fold test prediction is used to define task weights.

## Metrics

The reported metrics are accuracy, macro precision, macro recall, Macro F1,
weighted F1, confusion matrix, classification report, and ROC AUC when binary
probabilities are available.

## Results

{table}

{best_text}

## Discussion

E3 is the main initial baseline because it preserves coarse spatial layout while
respecting the semantic RGB channels. Subject-level ensemble results should be
compared against task-level metrics to understand whether aggregating tasks
improves subject-level stability.

## Threats to Validity

The PaHaW dataset is small for machine learning, and SVM probability estimates
can be sensitive to limited data. Feature extraction may still be influenced by
background pixels when `--crop-content` is not enabled. The final saved models
are trained on all labeled data after validation and are not themselves
cross-validation estimates.

## Reproducibility Notes

Random seed: `{config.random_seed}`. Image size: `{config.image_size}`.
Grid size: `{config.grid_size}`. Crop content: `{config.crop_content}`.
Quick mode: `{config.quick}`.
"""


def _experiment_report(spec: ExperimentSpec, details: Sequence[dict[str, Any]]) -> str:
    lines = [
        f"# {spec.name}",
        "",
        f"Experiment ID: `{spec.experiment_id}`",
        "",
        spec.description,
        "",
        f"Notes: {spec.notes}",
        "",
        "## Results",
        "",
    ]
    for detail in details:
        if "ensemble_strategy" in detail:
            heading = f"Subject level - {detail['svm_kernel']} - {detail['ensemble_strategy']}"
        else:
            heading = f"Task level - {detail['svm_kernel']}"
        summary = detail.get("summary", {})
        lines.extend(
            [
                f"### {heading}",
                "",
                f"- Accuracy: {summary.get('accuracy_mean')} +/- {summary.get('accuracy_std')}",
                f"- Macro F1: {summary.get('macro_f1_mean')} +/- {summary.get('macro_f1_std')}",
                f"- Weighted F1: {summary.get('weighted_f1_mean')} +/- {summary.get('weighted_f1_std')}",
                "",
            ]
        )
    return "\n".join(lines)


def _markdown_results_table(rows: Sequence[dict[str, Any]]) -> str:
    header = (
        "| Experiment | Level | Ensemble Strategy | SVM Kernel | Features | Accuracy | "
        "Macro Precision | Macro Recall | Macro F1 | Notes |\n"
        "|---|---|---|---|---:|---:|---:|---:|---:|---|"
    )
    body = []
    for row in _rank_summary_rows(rows):
        note = "Final model trained after CV" if row["level"] == "task" else "Subject ensemble"
        body.append(
            "| {experiment} | {level} | {strategy} | {kernel} | {features} | {acc:.4f} | "
            "{precision:.4f} | {recall:.4f} | {f1:.4f} | {note} |".format(
                experiment=row["experiment_id"],
                level=row["level"],
                strategy=row["ensemble_strategy"],
                kernel=row["svm_kernel"],
                features=row["n_features"],
                acc=float(row.get("accuracy_mean") or 0.0),
                precision=float(row.get("macro_precision_mean") or 0.0),
                recall=float(row.get("macro_recall_mean") or 0.0),
                f1=float(row.get("macro_f1_mean") or 0.0),
                note=note,
            )
        )
    return "\n".join([header, *body])


def _compact_row_label(row: dict[str, Any]) -> str:
    strategy = row["ensemble_strategy"]
    strategy_part = "" if strategy == "none" else f"-{strategy}"
    return f"{row['experiment_id']}-{row['svm_kernel']}-{row['level']}{strategy_part}"
