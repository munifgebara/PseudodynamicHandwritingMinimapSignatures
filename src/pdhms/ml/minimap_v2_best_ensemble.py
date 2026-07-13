"""Fixed Minimap V2 LPQ-RGB visual geometry/width ensemble experiment."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import hashlib
import json
import logging
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from skimage import morphology
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pdhms.features.lpq_rgb import (
    LPQ_BINS,
    LPQ_IMAGE_SIZE,
    LPQ_RGB_DIMENSION,
    LPQ_WINDOW_SIZE,
    extract_lpq_rgb_features_cuda,
    extract_lpq_rgb_features_from_array,
    load_minimap_v2_rgb,
    lpq_rgb_feature_names,
    preprocess_lpq_rgb_image,
)
from pdhms.features.visual_stroke_geometry import (
    colored_foreground_mask,
    extract_visual_geometry_width_features,
    visual_geometry_width_feature_names,
)
from pdhms.ml.evaluation import EXTENDED_SCALAR_METRIC_KEYS, compute_extended_binary_metrics
from pdhms.ml.experiment_runner import load_subject_labels
from pdhms.ml.grouped_subject_statistics import (
    exact_mcnemar_pvalue,
    holm_bonferroni,
    paired_difference_ci,
    paired_permutation_test,
    subject_bootstrap_ci,
)
from pdhms.utils.experiment_io import save_csv, save_json, save_markdown
from pdhms.utils.io import ensure_directory

warnings.filterwarnings(
    "ignore",
    message="'penalty' was deprecated.*",
    category=FutureWarning,
    module="sklearn.linear_model._logistic",
)

LABELS = ("H", "PD")
ENCODING_VERSION = "2.0"
FIXED_TASKS = (1, 3, 7)
DESCRIPTOR_NAME = "lpq_rgb_visual_geometry_width"
THRESHOLD = 0.50
ISSUE_ID = "GH-20"
ISSUE_URL = "https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/20"
REFERENCE_SCREENING = {
    "macro_f1": 0.745,
    "balanced_accuracy": 0.746,
    "pd_recall": 0.676,
    "h_recall": 0.816,
    "mcc": 0.497,
    "roc_auc": 0.755,
}

MINIMAP_V2_RE = re.compile(r"^subject_(?P<subject>\d+)_task_(?P<task>\d+)_v2\.png$", re.IGNORECASE)


@dataclass(frozen=True)
class BestEnsembleConfig:
    """Configuration for the fixed Minimap V2 best ensemble."""

    minimaps_root: Path
    output_root: Path
    metadata: Path
    tasks: tuple[int, ...] = FIXED_TASKS
    outer_folds: int = 5
    inner_folds: int = 3
    repeats: int = 5
    random_seed: int = 42
    device: str = "cuda"
    batch_size: int = 64
    mode: str = "moderate"
    stream_logs: bool = False
    validate_cpu_gpu_equivalence: bool = False
    allow_cpu_fallback: bool = False
    overwrite: bool = False
    resume: bool = False
    github_issue: str = ISSUE_ID


@dataclass(frozen=True)
class OutputDirs:
    """Output namespace for this experiment."""

    metrics: Path
    reports: Path
    figures: Path
    models: Path
    logs: Path
    cache: Path
    manifests: Path


@dataclass(frozen=True)
class MinimapV2BestSample:
    """One allowed Minimap V2 image sample."""

    image_path: Path
    subject_id: str
    task_id: int
    label: str
    encoding_version: str
    checksum_sha256: str
    width: int
    height: int


@dataclass(frozen=True)
class EvaluationRun:
    """Outputs from one repeated grouped validation run."""

    per_task_predictions: list[dict[str, object]]
    ensemble_predictions: list[dict[str, object]]
    task_weights: list[dict[str, object]]
    splits: list[dict[str, object]]
    models: dict[str, Any]


def run_minimap_v2_best_ensemble(config: BestEnsembleConfig) -> dict[str, Any]:
    """Run the fixed LPQ-RGB visual geometry/width ensemble experiment."""

    start_time = time.perf_counter()
    dirs = make_output_dirs(config.output_root)
    logger = configure_logging(dirs.logs / "run.log", stream=config.stream_logs)
    _guard_outputs(config, dirs)
    logger.info("phase=setup issue=%s mode=%s device=%s", config.github_issue, config.mode, config.device)
    write_checkpoint(dirs, "setup", {"status": "started"})

    cuda_info = detect_cuda()
    logger.info("phase=cuda info=%s", json.dumps(cuda_info, sort_keys=True))
    samples, dataset_summary = load_allowed_minimap_v2_samples(config, dirs, logger)
    cpu_cuda_rows = cpu_cuda_equivalence_rows(samples, config, dirs, logger)
    feature_table, feature_matrix, feature_names, feature_summary = compute_feature_table(
        samples,
        config,
        dirs,
        logger,
        cpu_cuda_rows=cpu_cuda_rows,
    )
    save_feature_dictionary(feature_names, dirs)

    screening_config = replace(config, repeats=2)
    screening = run_cross_validation(
        samples=samples,
        feature_matrix=feature_matrix,
        config=screening_config,
        logger=logger,
        save_fold_models=False,
    )
    screening_summary = summarize_screening(screening, screening_config, dirs)
    save_json(screening_summary, dirs.metrics / "screening_reproduction.json")
    save_markdown(screening_reproduction_report(screening_summary), dirs.reports / "screening_reproduction.md")

    evaluation = run_cross_validation(
        samples=samples,
        feature_matrix=feature_matrix,
        config=config,
        logger=logger,
        save_fold_models=True,
    )
    split_checksum = save_cv_splits(evaluation.splits, samples, dirs)
    save_csv(evaluation.task_weights, dirs.metrics / "task_weights_by_fold.csv")
    save_csv(evaluation.per_task_predictions, dirs.metrics / "per_task_predictions.csv")
    save_csv(evaluation.ensemble_predictions, dirs.metrics / "ensemble_predictions.csv")

    task_aggregated = aggregate_task_predictions(evaluation.per_task_predictions, total_repeats=config.repeats)
    subject_aggregated = aggregate_ensemble_predictions(evaluation.ensemble_predictions, total_repeats=config.repeats)
    save_csv(task_aggregated, dirs.metrics / "task_aggregated_predictions.csv")
    save_csv(subject_aggregated, dirs.metrics / "subject_aggregated_predictions.csv")

    repeated_metrics, final_metrics = build_metric_tables(
        per_task_predictions=evaluation.per_task_predictions,
        ensemble_predictions=evaluation.ensemble_predictions,
        task_aggregated=task_aggregated,
        subject_aggregated=subject_aggregated,
    )
    save_csv(repeated_metrics, dirs.metrics / "repeated_metrics.csv")

    confidence_intervals = compute_confidence_interval_table(
        task_aggregated=task_aggregated,
        subject_aggregated=subject_aggregated,
        config=config,
    )
    save_csv(confidence_intervals, dirs.metrics / "confidence_intervals.csv")

    statistical = compare_ensemble_with_tasks(
        task_aggregated=task_aggregated,
        subject_aggregated=subject_aggregated,
        config=config,
    )
    save_json(statistical, dirs.metrics / "statistical_comparison.json")
    save_markdown(statistical_comparison_report(statistical), dirs.reports / "statistical_comparison.md")

    save_models(evaluation, feature_names, samples, config, dirs)
    make_figures(
        samples=samples,
        feature_table=feature_table,
        task_aggregated=task_aggregated,
        subject_aggregated=subject_aggregated,
        task_weights=evaluation.task_weights,
        confidence_intervals=confidence_intervals,
        dirs=dirs,
    )
    write_reports(
        dataset_summary=dataset_summary,
        feature_summary=feature_summary,
        screening_summary=screening_summary,
        final_metrics=final_metrics,
        confidence_intervals=confidence_intervals,
        statistical=statistical,
        cuda_info=cuda_info,
        cpu_cuda_rows=cpu_cuda_rows,
        config=config,
        dirs=dirs,
    )

    manifest = build_run_manifest(
        config=config,
        dirs=dirs,
        samples=samples,
        feature_names=feature_names,
        feature_summary=feature_summary,
        dataset_summary=dataset_summary,
        split_checksum=split_checksum,
        cuda_info=cuda_info,
        cpu_cuda_rows=cpu_cuda_rows,
        final_metrics=final_metrics,
        start_time=start_time,
    )
    save_json(manifest, dirs.metrics / "run_manifest.json")
    save_json(manifest, dirs.manifests / "run_manifest.json")
    write_checkpoint(dirs, "complete", {"status": "completed", "duration_seconds": time.perf_counter() - start_time})
    logger.info("phase=complete duration_seconds=%.2f", time.perf_counter() - start_time)
    return {
        "issue": ISSUE_ID,
        "samples": samples,
        "dataset_summary": dataset_summary,
        "screening": screening_summary,
        "final_metrics": final_metrics,
        "manifest": manifest,
        "cpu_cuda": cpu_cuda_rows,
        "dirs": dirs,
    }


def make_output_dirs(output_root: Path) -> OutputDirs:
    """Create the fixed output namespace."""

    root = Path(output_root)
    dirs = OutputDirs(
        metrics=root / "metrics" / "minimap_v2_best_ensemble",
        reports=root / "reports" / "minimap_v2_best_ensemble",
        figures=root / "figures" / "minimap_v2_best_ensemble",
        models=root / "models" / "minimap_v2_best_ensemble",
        logs=root / "logs" / "minimap_v2_best_ensemble",
        cache=root / "cache" / "minimap_v2_best_ensemble",
        manifests=root / "manifests" / "minimap_v2_best_ensemble",
    )
    for path in asdict(dirs).values():
        ensure_directory(Path(path))
    return dirs


def configure_logging(log_path: Path, *, stream: bool) -> logging.Logger:
    """Configure file and optional terminal logging."""

    ensure_directory(log_path.parent)
    logger = logging.getLogger("pdhms.minimap_v2_best_ensemble")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if stream:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


def resolve_minimap_v2_root(path: Path) -> Path:
    """Resolve a root containing Minimap V2 PNGs."""

    root = Path(path)
    if root.exists() and list(root.rglob("*_v2.png")):
        return root
    sibling = root.parent / "minimaps_v2"
    if sibling.exists() and list(sibling.rglob("*_v2.png")):
        return sibling
    raise FileNotFoundError(f"Minimap V2 root not found from {path}.")


def load_allowed_minimap_v2_samples(
    config: BestEnsembleConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> tuple[list[MinimapV2BestSample], dict[str, Any]]:
    """Load the allowed input table: image path, subject, task, label, version."""

    if tuple(config.tasks) != FIXED_TASKS:
        raise ValueError("This frozen experiment only accepts tasks 1, 3, and 7.")
    labels = load_subject_labels(resolve_metadata_path(config.metadata))
    root = resolve_minimap_v2_root(config.minimaps_root)
    samples: list[MinimapV2BestSample] = []
    corrupt: list[str] = []
    skipped: list[str] = []

    for path in sorted(root.rglob("*.png")):
        match = MINIMAP_V2_RE.match(path.name)
        if match is None:
            skipped.append(str(path))
            continue
        subject_id = str(match.group("subject")).zfill(5)
        task_id = int(match.group("task"))
        if task_id not in FIXED_TASKS:
            continue
        label = labels.get(subject_id)
        if label not in LABELS:
            skipped.append(str(path))
            continue
        try:
            width, height = verify_png(path)
            checksum = file_checksum(path)
        except (OSError, UnidentifiedImageError) as error:
            corrupt.append(f"{path}: {error}")
            continue
        samples.append(
            MinimapV2BestSample(
                image_path=path,
                subject_id=subject_id,
                task_id=task_id,
                label=label,
                encoding_version=ENCODING_VERSION,
                checksum_sha256=checksum,
                width=width,
                height=height,
            )
        )

    samples.sort(key=lambda item: (item.task_id, item.subject_id))
    if not samples:
        raise ValueError("No allowed Minimap V2 PNG samples were found.")
    subject_ids = sorted({sample.subject_id for sample in samples})
    label_by_subject = subject_level_labels(samples)
    missing_tasks = missing_tasks_by_subject(samples, tasks=FIXED_TASKS)
    images_by_task = Counter(sample.task_id for sample in samples)
    class_counts = Counter(label_by_subject.values())
    summary = {
        "minimaps_root": str(root),
        "subjects": len(subject_ids),
        "subjects_by_class": dict(class_counts),
        "images_by_task": {str(task): int(images_by_task.get(task, 0)) for task in FIXED_TASKS},
        "missing_tasks": missing_tasks,
        "missing_task_count": sum(1 for tasks in missing_tasks.values() if tasks),
        "corrupt_images": corrupt,
        "skipped_pngs": skipped,
        "checksums": {f"{sample.subject_id}_task_{sample.task_id:02d}": sample.checksum_sha256 for sample in samples},
    }
    input_rows = [
        {
            "image_path": str(sample.image_path),
            "subject_id": sample.subject_id,
            "task_id": sample.task_id,
            "label": sample.label,
            "encoding_version": sample.encoding_version,
        }
        for sample in samples
    ]
    save_csv(input_rows, dirs.metrics / "input_table.csv")
    save_json(summary, dirs.manifests / "input_manifest.json")
    logger.info(
        "phase=data subjects=%s h=%s pd=%s task_counts=%s corrupt=%s",
        summary["subjects"],
        class_counts.get("H", 0),
        class_counts.get("PD", 0),
        summary["images_by_task"],
        len(corrupt),
    )
    write_checkpoint(dirs, "data", summary)
    return samples, summary


def compute_feature_table(
    samples: Sequence[MinimapV2BestSample],
    config: BestEnsembleConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
    *,
    cpu_cuda_rows: Sequence[dict[str, object]],
) -> tuple[pd.DataFrame, np.ndarray, list[str], dict[str, Any]]:
    """Extract or load the fixed combined feature table."""

    lpq_names = lpq_rgb_feature_names()
    geometry_names = visual_geometry_width_feature_names()
    feature_names = [*lpq_names, *geometry_names]
    cache_key = feature_cache_key(samples, feature_names)
    cache_path = dirs.cache / f"features_{cache_key}.npz"
    feature_csv = dirs.metrics / "features.csv"
    if config.resume and cache_path.exists() and feature_csv.exists():
        matrix = np.load(cache_path)["features"].astype(np.float32)
        frame = pd.read_csv(feature_csv)
        logger.info("phase=features cache=hit shape=%s", matrix.shape)
        return frame, matrix, feature_names, feature_summary(matrix, feature_names, "cache_hit")

    use_cuda = lpq_cuda_passed(cpu_cuda_rows) and config.device == "cuda"
    rows: list[dict[str, object]] = []
    matrix_rows: list[np.ndarray] = []
    lpq_started = time.perf_counter()
    gpu_time = 0.0
    for index, sample in enumerate(samples, start=1):
        image_started = time.perf_counter()
        rgb = load_minimap_v2_rgb(sample.image_path)
        if use_cuda:
            gpu_started = time.perf_counter()
            lpq = extract_lpq_rgb_features_cuda(rgb, allow_cpu_fallback=config.allow_cpu_fallback)
            gpu_time += time.perf_counter() - gpu_started
        else:
            lpq = extract_lpq_rgb_features_from_array(rgb)
        visual = extract_visual_geometry_width_features(rgb)
        vector = np.concatenate([lpq, visual.values]).astype(np.float32)
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"Feature vector contains invalid values for {sample.image_path}.")
        matrix_rows.append(vector)
        row: dict[str, object] = {
            "image_path": str(sample.image_path),
            "subject_id": sample.subject_id,
            "task_id": sample.task_id,
            "label": sample.label,
            "encoding_version": sample.encoding_version,
            "checksum_sha256": sample.checksum_sha256,
            "visual_feature_status": visual.status,
            "visual_feature_warnings": ";".join(visual.warnings),
            "extraction_seconds": time.perf_counter() - image_started,
        }
        row.update({name: float(value) for name, value in zip(feature_names, vector, strict=True)})
        rows.append(row)
        if index % max(config.batch_size, 1) == 0 or index == len(samples):
            logger.info("phase=features extracted=%s/%s backend=%s", index, len(samples), "cuda" if use_cuda else "cpu")

    matrix = np.vstack(matrix_rows).astype(np.float32)
    np.savez_compressed(cache_path, features=matrix, feature_names=np.asarray(feature_names, dtype=object))
    frame = pd.DataFrame(rows)
    frame.to_csv(feature_csv, index=False)
    summary = feature_summary(matrix, feature_names, "computed")
    summary.update(
        {
            "lpq_backend": "cuda_equivalent" if use_cuda else "cpu_reference",
            "lpq_total_seconds": time.perf_counter() - lpq_started,
            "lpq_gpu_extraction_time_seconds": gpu_time,
            "feature_cache": str(cache_path),
        }
    )
    save_json(summary, dirs.manifests / "feature_manifest.json")
    write_checkpoint(dirs, "features", summary)
    return frame, matrix, feature_names, summary


def run_cross_validation(
    *,
    samples: Sequence[MinimapV2BestSample],
    feature_matrix: np.ndarray,
    config: BestEnsembleConfig,
    logger: logging.Logger,
    save_fold_models: bool,
) -> EvaluationRun:
    """Run repeated outer grouped validation with fixed task models."""

    sample_df = samples_to_frame(samples)
    splits = build_repeated_subject_splits(samples, config)
    per_task_rows: list[dict[str, object]] = []
    ensemble_rows: list[dict[str, object]] = []
    weight_rows: list[dict[str, object]] = []
    models: dict[str, Any] = {}

    for split in splits:
        repeat = int(split["repeat"])
        outer_fold = int(split["outer_fold"])
        train_subjects = set(split["train_subject_ids"])
        test_subjects = set(split["test_subject_ids"])
        logger.info(
            "phase=cv repeat=%s/%s fold=%s/%s train_subjects=%s test_subjects=%s",
            repeat,
            config.repeats,
            outer_fold,
            config.outer_folds,
            len(train_subjects),
            len(test_subjects),
        )
        task_scores: dict[int, float] = {}
        task_available_subjects: dict[int, int] = {}
        for task_id in FIXED_TASKS:
            train_mask = task_subject_mask(sample_df, task_id, train_subjects)
            y_train = sample_df.loc[train_mask, "label"].to_numpy()
            groups_train = sample_df.loc[train_mask, "subject_id"].to_numpy()
            task_available_subjects[task_id] = int(len(set(groups_train)))
            if y_train.size == 0 or len(np.unique(y_train)) < 2:
                task_scores[task_id] = 0.5
                continue
            score = inner_task_macro_f1(
                feature_matrix[train_mask],
                y_train,
                groups_train,
                inner_folds=config.inner_folds,
                random_seed=config.random_seed + repeat * 100 + outer_fold + task_id,
            )
            task_scores[task_id] = score
        weights = reliability_weights_from_scores(task_scores)
        for task_id in FIXED_TASKS:
            weight_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": task_id,
                    "inner_macro_f1": task_scores[task_id],
                    "raw_weight": max(task_scores[task_id] - 0.5, 0.01),
                    "normalized_weight": weights[task_id],
                    "training_subjects": len(train_subjects),
                    "available_training_subjects": task_available_subjects[task_id],
                }
            )
        logger.info("phase=weights repeat=%s fold=%s scores=%s weights=%s", repeat, outer_fold, task_scores, weights)

        split_task_rows: list[dict[str, object]] = []
        for task_id in FIXED_TASKS:
            train_mask = task_subject_mask(sample_df, task_id, train_subjects)
            test_mask = task_subject_mask(sample_df, task_id, test_subjects)
            if not np.any(train_mask) or not np.any(test_mask):
                continue
            y_train = sample_df.loc[train_mask, "label"].to_numpy()
            if len(np.unique(y_train)) < 2:
                continue
            model = create_fixed_logistic_regression_pipeline()
            model.fit(feature_matrix[train_mask], y_train)
            probabilities = predict_pd_probability(model, feature_matrix[test_mask])
            predictions = np.where(probabilities >= THRESHOLD, "PD", "H")
            test_rows = sample_df.loc[test_mask].reset_index(drop=True)
            for row_index, row in test_rows.iterrows():
                prediction_row = {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": task_id,
                    "subject_id": str(row["subject_id"]),
                    "image_path": str(row["image_path"]),
                    "y_true": str(row["label"]),
                    "probability_pd": float(probabilities[row_index]),
                    "y_pred": str(predictions[row_index]),
                    "threshold": THRESHOLD,
                    "descriptor": DESCRIPTOR_NAME,
                    "classifier": "LogisticRegression",
                }
                per_task_rows.append(prediction_row)
                split_task_rows.append(prediction_row)
            if save_fold_models:
                models[f"repeat_{repeat}_fold_{outer_fold}_task_{task_id}"] = model
            logger.info("phase=task_model repeat=%s fold=%s task=%s predictions=%s", repeat, outer_fold, task_id, len(test_rows))

        ensemble_rows.extend(fuse_split_predictions(split_task_rows, weights, split, FIXED_TASKS))
        if save_fold_models:
            write_checkpoint(
                make_output_dirs(config.output_root),
                f"repeat_{repeat}_fold_{outer_fold}",
                {"repeat": repeat, "outer_fold": outer_fold, "status": "completed"},
            )
    return EvaluationRun(
        per_task_predictions=per_task_rows,
        ensemble_predictions=ensemble_rows,
        task_weights=weight_rows,
        splits=splits,
        models=models,
    )


def create_fixed_logistic_regression_pipeline() -> Pipeline:
    """Return the frozen classifier pipeline."""

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=0.1,
                    penalty="l2",
                    class_weight="balanced",
                    max_iter=5000,
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )


def inner_task_macro_f1(
    x_train: np.ndarray,
    y_train: Sequence[str],
    groups_train: Sequence[str],
    *,
    inner_folds: int,
    random_seed: int,
) -> float:
    """Estimate one task's reliability using only outer-training subjects."""

    y_array = np.asarray(y_train)
    group_array = np.asarray(groups_train)
    effective_folds = effective_stratified_group_folds(y_array, group_array, inner_folds)
    if effective_folds < 2:
        return 0.5
    splitter = StratifiedGroupKFold(n_splits=effective_folds, shuffle=True, random_state=random_seed)
    oof_pred = np.full(y_array.shape, "", dtype=object)
    for inner_train, inner_valid in splitter.split(x_train, y_array, group_array):
        assert_subject_disjoint(group_array[inner_train], group_array[inner_valid])
        model = create_fixed_logistic_regression_pipeline()
        model.fit(x_train[inner_train], y_array[inner_train])
        oof_pred[inner_valid] = model.predict(x_train[inner_valid])
    filled = oof_pred != ""
    if not np.any(filled):
        return 0.5
    return float(f1_score(y_array[filled], oof_pred[filled], labels=list(LABELS), average="macro", zero_division=0))


def reliability_weights_from_scores(scores: dict[int, float]) -> dict[int, float]:
    """Compute normalized weights from inner Macro F1 scores."""

    raw = {task_id: max(float(score) - 0.5, 0.01) for task_id, score in scores.items()}
    total = sum(raw.values())
    if total <= 0:
        return {task_id: 1.0 / len(raw) for task_id in raw}
    return {task_id: float(value / total) for task_id, value in raw.items()}


def fuse_split_predictions(
    split_task_rows: Sequence[dict[str, object]],
    weights: dict[int, float],
    split: dict[str, object],
    tasks: Sequence[int],
) -> list[dict[str, object]]:
    """Fuse task predictions into one subject prediction for one outer split."""

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in split_task_rows:
        grouped[str(row["subject_id"])].append(row)

    fused: list[dict[str, object]] = []
    for subject_id, rows in sorted(grouped.items()):
        labels = {str(row["y_true"]) for row in rows}
        if len(labels) != 1:
            raise ValueError(f"Inconsistent labels for subject {subject_id}.")
        present_tasks = tuple(sorted(int(row["task_id"]) for row in rows))
        present_weight_sum = sum(weights[task_id] for task_id in present_tasks)
        if present_weight_sum <= 0:
            normalized = {task_id: 1.0 / len(present_tasks) for task_id in present_tasks}
        else:
            normalized = {task_id: weights[task_id] / present_weight_sum for task_id in present_tasks}
        probability = sum(
            normalized[int(row["task_id"])] * float(row["probability_pd"])
            for row in rows
        )
        missing = sorted(set(tasks) - set(present_tasks))
        fused.append(
            {
                "repeat": int(split["repeat"]),
                "outer_fold": int(split["outer_fold"]),
                "subject_id": subject_id,
                "y_true": next(iter(labels)),
                "probability_pd": float(np.clip(probability, 0.0, 1.0)),
                "y_pred": "PD" if probability >= THRESHOLD else "H",
                "threshold": THRESHOLD,
                "tasks_used": " ".join(str(task_id) for task_id in present_tasks),
                "missing_tasks": " ".join(str(task_id) for task_id in missing),
                "task_weights": weights_to_text(normalized),
                "descriptor": DESCRIPTOR_NAME,
                "classifier": "LogisticRegression",
                "ensemble": "reliability_weighted",
            }
        )
    return fused


def build_repeated_subject_splits(
    samples: Sequence[MinimapV2BestSample],
    config: BestEnsembleConfig,
) -> list[dict[str, object]]:
    """Build repeated StratifiedGroupKFold splits at subject level."""

    labels = subject_level_labels(samples)
    subject_ids = np.asarray(sorted(labels))
    y = np.asarray([labels[subject_id] for subject_id in subject_ids])
    groups = subject_ids.copy()
    effective_folds = effective_stratified_group_folds(y, groups, config.outer_folds)
    if effective_folds < 2:
        raise ValueError("At least two subject-grouped folds are required.")
    splits: list[dict[str, object]] = []
    for repeat_index in range(config.repeats):
        seed = config.random_seed + repeat_index
        splitter = StratifiedGroupKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
        for fold_index, (train_index, test_index) in enumerate(splitter.split(subject_ids, y, groups), start=1):
            train_subjects = sorted(subject_ids[train_index].tolist())
            test_subjects = sorted(subject_ids[test_index].tolist())
            assert_subject_disjoint(train_subjects, test_subjects)
            splits.append(
                {
                    "repeat": repeat_index + 1,
                    "outer_fold": fold_index,
                    "random_seed": seed,
                    "splitter": "StratifiedGroupKFold",
                    "train_subject_ids": train_subjects,
                    "test_subject_ids": test_subjects,
                    "train_class_distribution": dict(Counter(y[train_index])),
                    "test_class_distribution": dict(Counter(y[test_index])),
                }
            )
    return splits


def aggregate_ensemble_predictions(
    rows: Sequence[dict[str, object]],
    *,
    total_repeats: int,
) -> list[dict[str, object]]:
    """Aggregate repeated ensemble probabilities into one row per subject."""

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["subject_id"])].append(row)
    aggregated: list[dict[str, object]] = []
    for subject_id, subject_rows in sorted(grouped.items()):
        labels = {str(row["y_true"]) for row in subject_rows}
        repeat_prob = {int(row["repeat"]): float(row["probability_pd"]) for row in subject_rows}
        probabilities = [repeat_prob[repeat] for repeat in sorted(repeat_prob)]
        mean_probability = float(np.mean(probabilities)) if probabilities else 0.5
        tasks = sorted({task for row in subject_rows for task in str(row["tasks_used"]).split() if task})
        row: dict[str, object] = {
            "subject_id": subject_id,
            "true_label": next(iter(labels)) if labels else "",
        }
        for repeat in range(1, total_repeats + 1):
            row[f"probability_repeat_{repeat}"] = repeat_prob.get(repeat, "")
        row.update(
            {
                "mean_probability": mean_probability,
                "final_prediction": "PD" if mean_probability >= THRESHOLD else "H",
                "available_tasks": " ".join(tasks),
                "mean_task_weights": mean_weights_text(subject_rows),
            }
        )
        aggregated.append(row)
    return aggregated


def aggregate_task_predictions(
    rows: Sequence[dict[str, object]],
    *,
    total_repeats: int,
) -> list[dict[str, object]]:
    """Aggregate isolated task predictions by subject and task."""

    grouped: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["task_id"]), str(row["subject_id"]))].append(row)
    aggregated: list[dict[str, object]] = []
    for (task_id, subject_id), subject_rows in sorted(grouped.items()):
        labels = {str(row["y_true"]) for row in subject_rows}
        repeat_prob = {int(row["repeat"]): float(row["probability_pd"]) for row in subject_rows}
        probabilities = [repeat_prob[repeat] for repeat in sorted(repeat_prob)]
        mean_probability = float(np.mean(probabilities)) if probabilities else 0.5
        row: dict[str, object] = {
            "method": f"task_{task_id}",
            "task_id": task_id,
            "subject_id": subject_id,
            "true_label": next(iter(labels)) if labels else "",
        }
        for repeat in range(1, total_repeats + 1):
            row[f"probability_repeat_{repeat}"] = repeat_prob.get(repeat, "")
        row.update(
            {
                "mean_probability": mean_probability,
                "final_prediction": "PD" if mean_probability >= THRESHOLD else "H",
                "available_tasks": str(task_id),
                "mean_task_weights": f"{task_id}:1.000000",
            }
        )
        aggregated.append(row)
    return aggregated


def build_metric_tables(
    *,
    per_task_predictions: Sequence[dict[str, object]],
    ensemble_predictions: Sequence[dict[str, object]],
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, dict[str, Any]]]:
    """Build repeated and final metric tables."""

    repeated_rows: list[dict[str, object]] = []
    final_metrics: dict[str, dict[str, Any]] = {}
    for task_id in FIXED_TASKS:
        task_rows = [row for row in per_task_predictions if int(row["task_id"]) == task_id]
        repeated_rows.extend(repeated_metric_rows(task_rows, method=f"task_{task_id}"))
        aggregate_rows = [row for row in task_aggregated if int(row["task_id"]) == task_id]
        metrics = metrics_from_aggregated_rows(aggregate_rows)
        final_metrics[f"task_{task_id}"] = metrics
        repeated_rows.append(metric_table_row(f"task_{task_id}", "subject_aggregated", metrics, len(aggregate_rows)))

    repeated_rows.extend(repeated_metric_rows(ensemble_predictions, method="weighted_ensemble"))
    ensemble_metrics = metrics_from_aggregated_rows(subject_aggregated)
    final_metrics["weighted_ensemble"] = ensemble_metrics
    repeated_rows.append(
        metric_table_row("weighted_ensemble", "subject_aggregated", ensemble_metrics, len(subject_aggregated))
    )
    repeated_rows.extend(metric_distribution_summary(repeated_rows))
    return repeated_rows, final_metrics


def repeated_metric_rows(rows: Sequence[dict[str, object]], *, method: str) -> list[dict[str, object]]:
    """Compute one row per repeat for one method."""

    grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["repeat"])].append(row)
    result: list[dict[str, object]] = []
    for repeat, repeat_rows in sorted(grouped.items()):
        y_true = [str(row["y_true"]) for row in repeat_rows]
        y_pred = [str(row["y_pred"]) for row in repeat_rows]
        prob = [float(row["probability_pd"]) for row in repeat_rows]
        metrics = compute_extended_binary_metrics(y_true, y_pred, probability_pd=prob)
        result.append(metric_table_row(method, f"repeat_{repeat}", metrics, len(repeat_rows)))
    return result


def metric_table_row(method: str, evaluation: str, metrics: dict[str, Any], n_subjects: int) -> dict[str, object]:
    """Format metrics for CSV."""

    row: dict[str, object] = {"method": method, "evaluation": evaluation, "n_subjects": n_subjects}
    for key in EXTENDED_SCALAR_METRIC_KEYS:
        row[key] = metrics.get(key)
    row["confusion_matrix"] = json.dumps(metrics.get("confusion_matrix", []))
    return row


def metric_distribution_summary(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """Add mean, standard deviation, and median over repeat rows."""

    summaries: list[dict[str, object]] = []
    methods = sorted({str(row["method"]) for row in rows if str(row["evaluation"]).startswith("repeat_")})
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method and str(row["evaluation"]).startswith("repeat_")]
        for label, reducer in (
            ("repeat_mean", np.mean),
            ("repeat_std", lambda values: np.std(values, ddof=1) if len(values) > 1 else 0.0),
            ("repeat_median", np.median),
        ):
            summary = {"method": method, "evaluation": label, "n_subjects": ""}
            for key in EXTENDED_SCALAR_METRIC_KEYS:
                values = [float(row[key]) for row in method_rows if row.get(key) not in {None, ""}]
                finite = [value for value in values if np.isfinite(value)]
                summary[key] = float(reducer(finite)) if finite else ""
            summary["confusion_matrix"] = ""
            summaries.append(summary)
    return summaries


def metrics_from_aggregated_rows(rows: Sequence[dict[str, object]]) -> dict[str, Any]:
    """Compute metrics from one-row-per-subject aggregate rows."""

    y_true = [str(row["true_label"]) for row in rows]
    y_pred = [str(row["final_prediction"]) for row in rows]
    probabilities = [float(row["mean_probability"]) for row in rows]
    return compute_extended_binary_metrics(y_true, y_pred, probability_pd=probabilities)


def compute_confidence_interval_table(
    *,
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
    config: BestEnsembleConfig,
) -> list[dict[str, object]]:
    """Compute percentile bootstrap confidence intervals by subject."""

    rows: list[dict[str, object]] = []
    bootstrap_n = bootstrap_count(config)
    metric_names = ("macro_f1", "balanced_accuracy", "pd_recall", "h_recall", "mcc", "roc_auc", "pr_auc")
    for method, aggregate_rows in aggregated_method_groups(task_aggregated, subject_aggregated).items():
        y_true = [str(row["true_label"]) for row in aggregate_rows]
        y_pred = [str(row["final_prediction"]) for row in aggregate_rows]
        probabilities = [float(row["mean_probability"]) for row in aggregate_rows]
        for metric in metric_names:
            ci = subject_bootstrap_ci(
                y_true,
                y_pred,
                probabilities=probabilities,
                metric=metric,
                n_bootstrap=bootstrap_n,
                seed=config.random_seed,
            )
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "estimate": ci.estimate,
                    "ci_low": ci.ci_low,
                    "ci_high": ci.ci_high,
                    "n_bootstrap": bootstrap_n,
                }
            )
    return rows


def compare_ensemble_with_tasks(
    *,
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
    config: BestEnsembleConfig,
) -> dict[str, Any]:
    """Compare the final ensemble with each isolated task by subject."""

    ensemble = pd.DataFrame(subject_aggregated).rename(
        columns={
            "true_label": "true_label_ensemble",
            "final_prediction": "prediction_ensemble",
            "mean_probability": "probability_ensemble",
        }
    )
    task_df = pd.DataFrame(task_aggregated)
    comparisons: list[dict[str, object]] = []
    p_values: list[float] = []
    for task_id in FIXED_TASKS:
        task = task_df[task_df["task_id"] == task_id].rename(
            columns={
                "true_label": "true_label_task",
                "final_prediction": "prediction_task",
                "mean_probability": "probability_task",
            }
        )
        aligned = ensemble.merge(task, on="subject_id", how="inner")
        if aligned.empty:
            continue
        ci = paired_difference_ci(
            aligned["true_label_ensemble"],
            aligned["prediction_ensemble"],
            aligned["prediction_task"],
            probabilities_a=aligned["probability_ensemble"],
            probabilities_b=aligned["probability_task"],
            metric="macro_f1",
            n_bootstrap=bootstrap_count(config),
            seed=config.random_seed,
        )
        p_perm = paired_permutation_test(
            aligned["true_label_ensemble"],
            aligned["prediction_ensemble"],
            aligned["prediction_task"],
            metric="macro_f1",
            n_permutations=permutation_count(config),
            seed=config.random_seed,
        )
        p_values.append(p_perm)
        comparisons.append(
            {
                "comparison": f"ensemble_vs_task_{task_id}",
                "method_a": "weighted_ensemble",
                "method_b": f"task_{task_id}",
                "n_subjects": int(len(aligned)),
                "delta_macro_f1": ci.estimate,
                "delta_macro_f1_ci_low": ci.ci_low,
                "delta_macro_f1_ci_high": ci.ci_high,
                "permutation_p": p_perm,
                "mcnemar_p": exact_mcnemar_pvalue(
                    aligned["true_label_ensemble"],
                    aligned["prediction_ensemble"],
                    aligned["prediction_task"],
                ),
            }
        )
    adjusted = holm_bonferroni(p_values) if p_values else []
    for row, adjusted_p in zip(comparisons, adjusted, strict=False):
        row["holm_adjusted_p"] = adjusted_p
        row["supports_ensemble_improvement"] = (
            float(row["delta_macro_f1_ci_low"]) > 0.0 and float(adjusted_p) < 0.05
        )
    return {
        "comparisons": comparisons,
        "method": "paired permutation, exact McNemar, paired subject bootstrap, Holm-Bonferroni",
        "unit": "subject",
        "limitations": [
            "Task 1 has fewer available subjects, so task 1 comparisons use the paired intersection.",
            "No improvement is claimed when the confidence interval contains zero or adjusted p-values do not support it.",
        ],
    }


def summarize_screening(
    screening: EvaluationRun,
    config: BestEnsembleConfig,
    dirs: OutputDirs,
) -> dict[str, Any]:
    """Summarize the two-repeat screening reproduction."""

    aggregated = aggregate_ensemble_predictions(screening.ensemble_predictions, total_repeats=config.repeats)
    metrics = metrics_from_aggregated_rows(aggregated)
    macro_diff = abs(float(metrics["macro_f1"]) - REFERENCE_SCREENING["macro_f1"])
    balanced_diff = abs(float(metrics["balanced_accuracy"]) - REFERENCE_SCREENING["balanced_accuracy"])
    status = "within_descriptive_tolerance" if macro_diff <= 0.03 and balanced_diff <= 0.03 else "outside_descriptive_tolerance"
    payload = {
        "status": status,
        "screening_repeats": config.repeats,
        "reference": REFERENCE_SCREENING,
        "reproduced": {key: metrics.get(key) for key in REFERENCE_SCREENING},
        "differences": {
            "macro_f1": float(metrics["macro_f1"]) - REFERENCE_SCREENING["macro_f1"],
            "balanced_accuracy": float(metrics["balanced_accuracy"]) - REFERENCE_SCREENING["balanced_accuracy"],
        },
        "notes": [
            "The reference values were not used for tuning.",
            "If outside tolerance, this report documents the divergence without changing the frozen protocol.",
        ],
    }
    save_csv(aggregated, dirs.metrics / "screening_aggregated_predictions.csv")
    return payload


def validate_cpu_cuda_equivalence(
    samples: Sequence[MinimapV2BestSample],
    config: BestEnsembleConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> list[dict[str, object]]:
    """Validate LPQ CPU/CUDA equivalence on at least 10 subjects where possible."""

    rows: list[dict[str, object]] = []
    if config.device != "cuda":
        rows.append({"status": "skipped", "reason": "device is not cuda"})
        save_csv(rows, dirs.metrics / "cpu_cuda_equivalence.csv")
        return rows
    selected_subjects = sorted({sample.subject_id for sample in samples})[:10]
    selected = [sample for sample in samples if sample.subject_id in set(selected_subjects) and sample.task_id in FIXED_TASKS]
    if not selected:
        rows.append({"status": "skipped", "reason": "no selected samples"})
    for sample in selected:
        rgb = load_minimap_v2_rgb(sample.image_path)
        cpu = extract_lpq_rgb_features_from_array(rgb)
        try:
            cuda = extract_lpq_rgb_features_cuda(rgb, allow_cpu_fallback=config.allow_cpu_fallback)
            diff = np.abs(cpu - cuda)
            cosine = cosine_similarity(cpu, cuda)
            status = (
                "passed"
                if cpu.shape == cuda.shape
                and np.all(np.isfinite(cuda))
                and float(np.max(diff)) <= 1e-6
                and cosine >= 0.999999
                else "cpu_reference_used"
            )
            rows.append(
                {
                    "subject_id": sample.subject_id,
                    "task_id": sample.task_id,
                    "dimension_cpu": int(cpu.size),
                    "dimension_cuda": int(cuda.size),
                    "max_abs_difference": float(np.max(diff)),
                    "cosine_similarity": cosine,
                    "nan": bool(np.isnan(cuda).any()),
                    "infinite": bool(np.isinf(cuda).any()),
                    "status": status,
                }
            )
        except Exception as error:
            rows.append(
                {
                    "subject_id": sample.subject_id,
                    "task_id": sample.task_id,
                    "status": "cpu_reference_used",
                    "reason": str(error),
                }
            )
    save_csv(rows, dirs.metrics / "cpu_cuda_equivalence.csv")
    save_markdown(cpu_cuda_report(rows, detect_cuda()), dirs.reports / "cpu_cuda_equivalence.md")
    logger.info("phase=cpu_cuda rows=%s passed=%s", len(rows), sum(row.get("status") == "passed" for row in rows))
    write_checkpoint(dirs, "cpu_cuda", {"rows": rows})
    return rows


def cpu_cuda_equivalence_rows(
    samples: Sequence[MinimapV2BestSample],
    config: BestEnsembleConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> list[dict[str, object]]:
    """Return fresh or resumed CPU/CUDA equivalence rows."""

    path = dirs.metrics / "cpu_cuda_equivalence.csv"
    if config.validate_cpu_gpu_equivalence:
        return validate_cpu_cuda_equivalence(samples, config, dirs, logger)
    if config.resume and path.exists():
        rows = pd.read_csv(path).to_dict(orient="records")
        logger.info("phase=cpu_cuda cache=resume rows=%s", len(rows))
        return rows
    return [{"status": "skipped", "reason": "validation not requested"}]


def save_cv_splits(
    splits: Sequence[dict[str, object]],
    samples: Sequence[MinimapV2BestSample],
    dirs: OutputDirs,
) -> str:
    """Save CV splits and return a checksum."""

    payload = {"splits": list(splits), "subjects": sorted({sample.subject_id for sample in samples})}
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    checksum = hashlib.sha256(raw).hexdigest()
    payload["checksum"] = checksum
    save_json(payload, dirs.metrics / "cv_splits.json")
    return checksum


def save_feature_dictionary(feature_names: Sequence[str], dirs: OutputDirs) -> None:
    """Write a feature dictionary report."""

    lines = [
        "# Feature Dictionary",
        "",
        f"Feature set: `{DESCRIPTOR_NAME}`",
        "",
        "| Name | Block | Formula | Dimensionality | Visual interpretation | Missing values |",
        "|---|---|---|---:|---|---|",
        "| `LPQ_R` | LPQ RGB | window=5 LPQ codes, 256-bin L1 histogram, sqrt transform | 256 | Red pressure texture after fixed crop/pad/resize | zero-filled only if histogram empty |",
        "| `LPQ_G` | LPQ RGB | window=5 LPQ codes, 256-bin L1 histogram, sqrt transform | 256 | Green altitude texture after fixed crop/pad/resize | zero-filled only if histogram empty |",
        "| `LPQ_B` | LPQ RGB | window=5 LPQ codes, 256-bin L1 histogram, sqrt transform | 256 | Blue azimuth texture after fixed crop/pad/resize | zero-filled only if histogram empty |",
        "| geometry | visual geometry | foreground, bbox, centroid, components, skeleton, orientation ratios | 22 | PNG foreground layout and structure | zeros when foreground is empty |",
        "| stroke width | visual width | 2 x distance transform sampled on colored foreground skeleton | 22 | Raster-estimated stroke thickness distribution | zeros with explicit warning when skeleton is empty |",
        "",
        "## Full Feature Names",
        "",
    ]
    for index, name in enumerate(feature_names, start=1):
        block = "lpq_rgb" if index <= LPQ_RGB_DIMENSION else "visual_geometry_width"
        lines.append(f"- {index:03d}. `{name}` ({block})")
    save_markdown("\n".join(lines), dirs.reports / "feature_dictionary.md")


def save_models(
    evaluation: EvaluationRun,
    feature_names: Sequence[str],
    samples: Sequence[MinimapV2BestSample],
    config: BestEnsembleConfig,
    dirs: OutputDirs,
) -> None:
    """Save only objects needed to reproduce fold predictions."""

    artifact = {
        "issue": ISSUE_ID,
        "descriptor": DESCRIPTOR_NAME,
        "feature_names": list(feature_names),
        "models_by_fold": evaluation.models,
        "task_weights": evaluation.task_weights,
        "splits": evaluation.splits,
        "feature_specification": fixed_configuration_dict(),
        "encoding_manifest": {
            "encoding_version": ENCODING_VERSION,
            "samples": [
                {
                    "image_path": str(sample.image_path),
                    "subject_id": sample.subject_id,
                    "task_id": sample.task_id,
                    "checksum_sha256": sample.checksum_sha256,
                }
                for sample in samples
            ],
        },
        "config": {**asdict(config), "minimaps_root": str(config.minimaps_root), "output_root": str(config.output_root), "metadata": str(config.metadata)},
    }
    joblib.dump(artifact, dirs.models / "fold_models_and_feature_specification.joblib")
    save_json(
        {
            "artifact": str(dirs.models / "fold_models_and_feature_specification.joblib"),
            "model_count": len(evaluation.models),
            "descriptor": DESCRIPTOR_NAME,
            "classifier": "LogisticRegression",
        },
        dirs.models / "model_manifest.json",
    )


def make_figures(
    *,
    samples: Sequence[MinimapV2BestSample],
    feature_table: pd.DataFrame,
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
    task_weights: Sequence[dict[str, object]],
    confidence_intervals: Sequence[dict[str, object]],
    dirs: OutputDirs,
) -> None:
    """Create required figures."""

    make_lpq_channel_examples(samples, dirs.figures / "lpq_rgb_channel_examples.png")
    make_stroke_width_examples(samples, dirs.figures / "stroke_width_examples.png")
    make_task_performance_figure(task_aggregated, subject_aggregated, dirs.figures / "task_performance.png")
    make_task_weights_figure(task_weights, dirs.figures / "task_weights.png")
    make_task_performance_figure(
        task_aggregated,
        subject_aggregated,
        dirs.figures / "ensemble_vs_isolated_tasks.png",
        title="Weighted Ensemble vs Isolated Tasks",
    )
    make_confidence_interval_figure(confidence_intervals, dirs.figures / "confidence_intervals.png")
    for task_id in FIXED_TASKS:
        rows = [row for row in task_aggregated if int(row["task_id"]) == task_id]
        save_confusion_figure(rows, dirs.figures / f"confusion_matrix_task{task_id}.png", f"Task {task_id}")
    save_confusion_figure(subject_aggregated, dirs.figures / "confusion_matrix_ensemble.png", "Weighted ensemble")
    make_calibration_figure(subject_aggregated, dirs.figures / "calibration_ensemble.png")
    if not feature_table.empty:
        make_placeholder_feature_figure(feature_table, dirs.figures / "feature_value_summary.png")


def write_reports(
    *,
    dataset_summary: dict[str, Any],
    feature_summary: dict[str, Any],
    screening_summary: dict[str, Any],
    final_metrics: dict[str, dict[str, Any]],
    confidence_intervals: Sequence[dict[str, object]],
    statistical: dict[str, Any],
    cuda_info: dict[str, object],
    cpu_cuda_rows: Sequence[dict[str, object]],
    config: BestEnsembleConfig,
    dirs: OutputDirs,
) -> None:
    """Write all required Markdown reports."""

    save_markdown(readme_report(dataset_summary, feature_summary, final_metrics, config), dirs.reports / "README.md")
    save_markdown(per_task_analysis_report(final_metrics, confidence_intervals), dirs.reports / "per_task_analysis.md")
    save_markdown(ensemble_analysis_report(final_metrics, confidence_intervals), dirs.reports / "ensemble_analysis.md")
    save_markdown(
        ieee_report(dataset_summary, feature_summary, screening_summary, final_metrics, confidence_intervals, statistical, cuda_info),
        dirs.reports / "ieee_minimap_v2_best_ensemble_report.md",
    )
    save_markdown(
        execution_summary_report(dataset_summary, feature_summary, screening_summary, final_metrics, cuda_info, cpu_cuda_rows),
        dirs.reports / "execution_summary.md",
    )


def build_run_manifest(
    *,
    config: BestEnsembleConfig,
    dirs: OutputDirs,
    samples: Sequence[MinimapV2BestSample],
    feature_names: Sequence[str],
    feature_summary: dict[str, Any],
    dataset_summary: dict[str, Any],
    split_checksum: str,
    cuda_info: dict[str, object],
    cpu_cuda_rows: Sequence[dict[str, object]],
    final_metrics: dict[str, dict[str, Any]],
    start_time: float,
) -> dict[str, Any]:
    """Build a reproducibility manifest."""

    return {
        "issue": ISSUE_ID,
        "issue_url": ISSUE_URL,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": git_output(["rev-parse", "HEAD"]),
        "branch": git_output(["branch", "--show-current"]),
        "configuration": {
            **asdict(config),
            "minimaps_root": str(config.minimaps_root),
            "output_root": str(config.output_root),
            "metadata": str(config.metadata),
        },
        "fixed_configuration": fixed_configuration_dict(),
        "dataset": dataset_summary,
        "subjects": len({sample.subject_id for sample in samples}),
        "minimaps": len(samples),
        "feature_count": len(feature_names),
        "feature_summary": feature_summary,
        "split_checksum": split_checksum,
        "cuda": cuda_info,
        "cpu_cuda_equivalence": list(cpu_cuda_rows),
        "final_metrics": final_metrics,
        "duration_seconds": time.perf_counter() - start_time,
        "outputs": {key: str(value) for key, value in asdict(dirs).items()},
        "code_checksums": {
            "lpq_rgb": source_checksum(Path("src/pdhms/features/lpq_rgb.py")),
            "visual_stroke_geometry": source_checksum(Path("src/pdhms/features/visual_stroke_geometry.py")),
            "runner": source_checksum(Path("src/pdhms/ml/minimap_v2_best_ensemble.py")),
        },
    }


def fixed_configuration_dict() -> dict[str, Any]:
    """Return the frozen scientific configuration."""

    return {
        "encoding": "Minimap Encoding V2.0",
        "tasks": list(FIXED_TASKS),
        "descriptor": DESCRIPTOR_NAME,
        "lpq": {
            "window_size": LPQ_WINDOW_SIZE,
            "bins_per_channel": LPQ_BINS,
            "channels": ["R pressure", "G altitude", "B azimuth"],
            "dimension": LPQ_RGB_DIMENSION,
        },
        "preprocessing": {
            "foreground_threshold": 250,
            "margin_fraction": 0.05,
            "resize": [LPQ_IMAGE_SIZE, LPQ_IMAGE_SIZE],
            "padding": "white",
            "interpolation": "bilinear",
        },
        "geometry_features": list(visual_geometry_width_feature_names()[:22]),
        "stroke_width_features": list(visual_geometry_width_feature_names()[22:]),
        "classifier": "LogisticRegression",
        "classifier_parameters": {
            "C": 0.1,
            "penalty": "l2",
            "class_weight": "balanced",
            "max_iter": 5000,
            "solver": "liblinear",
            "random_state": 42,
        },
        "threshold": THRESHOLD,
    }


def detect_cuda() -> dict[str, object]:
    """Detect CUDA information."""

    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch is not installed"}
    info: dict[str, object] = {"available": bool(torch.cuda.is_available()), "torch_cuda_version": torch.version.cuda}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "device": torch.cuda.get_device_name(0),
                "total_memory_bytes": int(props.total_memory),
                "compute_capability": f"{props.major}.{props.minor}",
                "peak_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
            }
        )
    return info


def samples_to_frame(samples: Sequence[MinimapV2BestSample]) -> pd.DataFrame:
    """Convert samples to a model table."""

    return pd.DataFrame(
        [
            {
                "row_index": index,
                "image_path": str(sample.image_path),
                "subject_id": sample.subject_id,
                "task_id": sample.task_id,
                "label": sample.label,
                "encoding_version": sample.encoding_version,
            }
            for index, sample in enumerate(samples)
        ]
    )


def task_subject_mask(sample_df: pd.DataFrame, task_id: int, subjects: set[str]) -> np.ndarray:
    """Return a boolean mask for one task and subject set."""

    return (
        (sample_df["task_id"].to_numpy() == task_id)
        & sample_df["subject_id"].isin(subjects).to_numpy()
    )


def predict_pd_probability(model: Pipeline, x_matrix: np.ndarray) -> np.ndarray:
    """Return PD probabilities from a fitted pipeline."""

    probabilities = model.predict_proba(x_matrix)
    classes = list(model.named_steps["classifier"].classes_)
    pd_index = classes.index("PD")
    return probabilities[:, pd_index].astype(float)


def effective_stratified_group_folds(
    y: Sequence[str],
    groups: Sequence[str],
    requested_folds: int,
) -> int:
    """Return a valid grouped fold count for the label distribution."""

    group_labels: dict[str, str] = {}
    for label, group in zip(y, groups, strict=True):
        group_labels.setdefault(str(group), str(label))
    class_counts = Counter(group_labels.values())
    if not class_counts:
        return 0
    return int(min(requested_folds, len(group_labels), min(class_counts.values())))


def assert_subject_disjoint(train_subjects: Sequence[str], test_subjects: Sequence[str]) -> None:
    """Raise on train/test subject leakage."""

    overlap = set(train_subjects) & set(test_subjects)
    if overlap:
        raise ValueError(f"Subject leakage detected: {sorted(overlap)}")


def subject_level_labels(samples: Sequence[MinimapV2BestSample]) -> dict[str, str]:
    """Return one H/PD label per subject."""

    labels: dict[str, str] = {}
    for sample in samples:
        current = labels.get(sample.subject_id)
        if current is not None and current != sample.label:
            raise ValueError(f"Inconsistent label for subject {sample.subject_id}.")
        labels[sample.subject_id] = sample.label
    return labels


def missing_tasks_by_subject(samples: Sequence[MinimapV2BestSample], *, tasks: Sequence[int]) -> dict[str, list[int]]:
    """Return missing selected tasks for every included subject."""

    present: dict[str, set[int]] = defaultdict(set)
    for sample in samples:
        present[sample.subject_id].add(sample.task_id)
    return {subject_id: sorted(set(tasks) - task_set) for subject_id, task_set in sorted(present.items())}


def aggregated_method_groups(
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    """Return aggregate rows grouped by method."""

    groups: dict[str, list[dict[str, object]]] = {"weighted_ensemble": list(subject_aggregated)}
    for task_id in FIXED_TASKS:
        groups[f"task_{task_id}"] = [row for row in task_aggregated if int(row["task_id"]) == task_id]
    return groups


def weights_to_text(weights: dict[int, float]) -> str:
    """Format task weights."""

    return " ".join(f"{task_id}:{weights[task_id]:.6f}" for task_id in sorted(weights))


def mean_weights_text(rows: Sequence[dict[str, object]]) -> str:
    """Average per-subject task weights across repeats."""

    values: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        for item in str(row["task_weights"]).split():
            if ":" not in item:
                continue
            task_text, weight_text = item.split(":", 1)
            values[int(task_text)].append(float(weight_text))
    return " ".join(f"{task_id}:{np.mean(weights):.6f}" for task_id, weights in sorted(values.items()))


def lpq_cuda_passed(rows: Sequence[dict[str, object]]) -> bool:
    """Return true when all attempted equivalence rows passed."""

    attempted = [row for row in rows if row.get("status") != "skipped"]
    return bool(attempted) and all(row.get("status") == "passed" for row in attempted)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity with a zero-vector guard."""

    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1e-12:
        return 1.0
    return float(np.dot(a, b) / denominator)


def bootstrap_count(config: BestEnsembleConfig) -> int:
    """Return bootstrap count by mode."""

    return 250 if config.mode == "quick" else 10000


def permutation_count(config: BestEnsembleConfig) -> int:
    """Return paired permutation count by mode."""

    return 500 if config.mode == "quick" else 5000


def resolve_metadata_path(path: Path) -> Path:
    """Resolve the label workbook path."""

    candidate = Path(path)
    if candidate.exists():
        return candidate
    default = Path("dataset") / "PaHaW" / "PaHaW_files" / "corpus_PaHaW.xlsx"
    if default.exists():
        return default
    raise FileNotFoundError(f"Metadata workbook not found: {path}")


def verify_png(path: Path) -> tuple[int, int]:
    """Verify that a path is a readable PNG and return width/height."""

    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        return int(image.width), int(image.height)


def file_checksum(path: Path) -> str:
    """Return SHA-256 for a file."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_cache_key(samples: Sequence[MinimapV2BestSample], feature_names: Sequence[str]) -> str:
    """Build a cache key for the fixed feature table."""

    payload = {
        "descriptor": DESCRIPTOR_NAME,
        "encoding_version": ENCODING_VERSION,
        "checksums": [sample.checksum_sha256 for sample in samples],
        "feature_names": list(feature_names),
        "version": 1,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def feature_summary(matrix: np.ndarray, feature_names: Sequence[str], source: str) -> dict[str, Any]:
    """Return feature extraction summary."""

    return {
        "source": source,
        "feature_set": DESCRIPTOR_NAME,
        "rows": int(matrix.shape[0]),
        "columns": int(matrix.shape[1]),
        "lpq_features": LPQ_RGB_DIMENSION,
        "visual_geometry_width_features": int(len(feature_names) - LPQ_RGB_DIMENSION),
        "nan_count": int(np.isnan(matrix).sum()),
        "infinite_count": int(np.isinf(matrix).sum()),
    }


def source_checksum(path: Path) -> str:
    """Return SHA-256 for a source file if present."""

    if not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_checkpoint(dirs: OutputDirs, phase: str, payload: dict[str, Any]) -> None:
    """Write checkpoint files after important phases."""

    checkpoint = {
        "phase": phase,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "payload": payload,
    }
    save_json(checkpoint, dirs.metrics / "checkpoint.json")
    save_json(checkpoint, dirs.manifests / "checkpoint.json")


def _guard_outputs(config: BestEnsembleConfig, dirs: OutputDirs) -> None:
    if config.overwrite or config.resume:
        return
    existing = dirs.metrics / "run_manifest.json"
    if existing.exists():
        raise FileExistsError(f"Output already exists: {existing}. Use --overwrite or --resume.")


def git_output(args: Sequence[str]) -> str:
    """Return git command output or an empty string."""

    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def make_lpq_channel_examples(samples: Sequence[MinimapV2BestSample], path: Path) -> None:
    """Save LPQ preprocessing channel examples."""

    ensure_directory(path.parent)
    selected = list(samples[:2])
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 4, figsize=(9, 2.4 * len(selected)), dpi=150)
    axes_array = np.atleast_2d(axes)
    for row_index, sample in enumerate(selected):
        rgb = load_minimap_v2_rgb(sample.image_path)
        preprocessed = preprocess_lpq_rgb_image(rgb).image
        images = [preprocessed, preprocessed[:, :, 0], preprocessed[:, :, 1], preprocessed[:, :, 2]]
        titles = [f"{sample.subject_id} task {sample.task_id}", "R pressure", "G altitude", "B azimuth"]
        for col_index, (image, title) in enumerate(zip(images, titles, strict=True)):
            axis = axes_array[row_index, col_index]
            axis.imshow(image, cmap=None if col_index == 0 else "gray", vmin=0, vmax=255)
            axis.set_title(title)
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_stroke_width_examples(samples: Sequence[MinimapV2BestSample], path: Path) -> None:
    """Save visual stroke-width examples."""

    ensure_directory(path.parent)
    selected = list(samples[:2])
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 3, figsize=(8, 2.5 * len(selected)), dpi=150)
    axes_array = np.atleast_2d(axes)
    for row_index, sample in enumerate(selected):
        rgb = load_minimap_v2_rgb(sample.image_path)
        colored = colored_foreground_mask(rgb)
        skeleton = morphology.skeletonize(colored.astype(bool)) if np.any(colored) else colored
        for col_index, (image, title) in enumerate(
            ((rgb, "original"), (colored, "colored foreground"), (skeleton, "skeleton")),
        ):
            axis = axes_array[row_index, col_index]
            axis.imshow(image, cmap=None if col_index == 0 else "gray")
            axis.set_title(f"{sample.subject_id} {title}")
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_task_performance_figure(
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
    path: Path,
    *,
    title: str = "Task and Ensemble Macro F1",
) -> None:
    """Save task/ensemble performance bar chart."""

    ensure_directory(path.parent)
    methods = []
    values = []
    for task_id in FIXED_TASKS:
        rows = [row for row in task_aggregated if int(row["task_id"]) == task_id]
        if rows:
            methods.append(f"Task {task_id}")
            values.append(float(metrics_from_aggregated_rows(rows)["macro_f1"]))
    methods.append("Weighted ensemble")
    values.append(float(metrics_from_aggregated_rows(subject_aggregated)["macro_f1"]))
    fig, axis = plt.subplots(figsize=(7, 4), dpi=150)
    axis.bar(methods, values, color=["#486f88", "#486f88", "#486f88", "#7a4f9a"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Macro F1")
    axis.set_title(title)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_task_weights_figure(task_weights: Sequence[dict[str, object]], path: Path) -> None:
    """Save average task weights."""

    ensure_directory(path.parent)
    df = pd.DataFrame(task_weights)
    if df.empty:
        return
    grouped = df.groupby("task_id")["normalized_weight"].mean().reset_index()
    fig, axis = plt.subplots(figsize=(6, 4), dpi=150)
    axis.bar(grouped["task_id"].astype(str), grouped["normalized_weight"], color="#5c8f68")
    axis.set_ylim(0, 1)
    axis.set_xlabel("Task")
    axis.set_ylabel("Mean normalized weight")
    axis.set_title("Reliability weights by task")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_confidence_interval_figure(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save confidence interval chart for Macro F1."""

    ensure_directory(path.parent)
    df = pd.DataFrame(rows)
    if df.empty:
        return
    macro = df[df["metric"] == "macro_f1"].copy()
    fig, axis = plt.subplots(figsize=(8, 4), dpi=150)
    y = np.arange(len(macro))
    axis.errorbar(
        macro["estimate"],
        y,
        xerr=[macro["estimate"] - macro["ci_low"], macro["ci_high"] - macro["estimate"]],
        fmt="o",
        color="#315f72",
        ecolor="black",
        capsize=3,
    )
    axis.set_yticks(y, labels=macro["method"])
    axis.set_xlim(0, 1)
    axis.set_xlabel("Macro F1")
    axis.set_title("Subject bootstrap confidence intervals")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_confusion_figure(rows: Sequence[dict[str, object]], path: Path, title: str) -> None:
    """Save a confusion matrix figure from aggregate rows."""

    ensure_directory(path.parent)
    y_true = [str(row["true_label"]) for row in rows]
    y_pred = [str(row["final_prediction"]) for row in rows]
    matrix = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    fig, axis = plt.subplots(figsize=(4.5, 4), dpi=150)
    image = axis.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(np.arange(2), labels=LABELS)
    axis.set_yticks(np.arange(2), labels=LABELS)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(title)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(2):
        for col_index in range(2):
            color = "white" if matrix[row_index, col_index] > threshold else "black"
            axis.text(col_index, row_index, str(matrix[row_index, col_index]), ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_calibration_figure(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save a simple calibration curve for the ensemble."""

    ensure_directory(path.parent)
    probabilities = np.asarray([float(row["mean_probability"]) for row in rows])
    truth = np.asarray([1 if row["true_label"] == "PD" else 0 for row in rows])
    bins = np.linspace(0, 1, 6)
    centers: list[float] = []
    observed: list[float] = []
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        mask = (probabilities >= low) & (probabilities < high if high < 1 else probabilities <= high)
        if not np.any(mask):
            continue
        centers.append(float(np.mean(probabilities[mask])))
        observed.append(float(np.mean(truth[mask])))
    fig, axis = plt.subplots(figsize=(5, 5), dpi=150)
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.plot(centers, observed, marker="o", color="#7a4f9a")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Mean predicted PD probability")
    axis.set_ylabel("Observed PD fraction")
    axis.set_title("Weighted ensemble calibration")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_placeholder_feature_figure(feature_table: pd.DataFrame, path: Path) -> None:
    """Save a compact feature summary figure."""

    ensure_directory(path.parent)
    numeric = feature_table.select_dtypes(include=[np.number])
    fig, axis = plt.subplots(figsize=(7, 3), dpi=150)
    axis.hist(numeric.to_numpy().ravel(), bins=40, color="#486f88")
    axis.set_title("Feature value distribution")
    axis.set_xlabel("Value")
    axis.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def readme_report(
    dataset_summary: dict[str, Any],
    feature_summary: dict[str, Any],
    final_metrics: dict[str, dict[str, Any]],
    config: BestEnsembleConfig,
) -> str:
    """Render output README."""

    ensemble = final_metrics["weighted_ensemble"]
    return f"""# Minimap V2 Best Ensemble

GitHub issue: {ISSUE_ID} ({ISSUE_URL})

This namespace contains the fixed LPQ RGB plus visual geometry/stroke-width
Minimap Encoding V2 ensemble. Only rendered V2 PNG images, subject IDs, task
IDs, and H/PD labels are used.

## Dataset

- Subjects: {dataset_summary['subjects']}
- H: {dataset_summary['subjects_by_class'].get('H', 0)}
- PD: {dataset_summary['subjects_by_class'].get('PD', 0)}
- Images by task: {dataset_summary['images_by_task']}
- Missing tasks: {dataset_summary['missing_task_count']} subject(s)

## Configuration

- Descriptor: `{DESCRIPTOR_NAME}`
- Tasks: {config.tasks}
- Classifier: fixed Logistic Regression with C=0.1
- Threshold: {THRESHOLD}
- Feature columns: {feature_summary['columns']}

## Weighted Ensemble

- Macro F1: {float(ensemble['macro_f1']):.4f}
- Balanced accuracy: {float(ensemble['balanced_accuracy']):.4f}
- PD recall: {float(ensemble['pd_recall']):.4f}
- H recall: {float(ensemble['h_recall']):.4f}
- MCC: {float(ensemble['mcc']):.4f}
- ROC AUC: {float(ensemble['roc_auc']):.4f}
"""


def per_task_analysis_report(
    final_metrics: dict[str, dict[str, Any]],
    confidence_intervals: Sequence[dict[str, object]],
) -> str:
    """Render per-task report."""

    rows = []
    ci_lookup = ci_lookup_by_method_metric(confidence_intervals)
    for task_id in FIXED_TASKS:
        method = f"task_{task_id}"
        metrics = final_metrics[method]
        ci = ci_lookup.get((method, "macro_f1"), {})
        rows.append(
            f"| Task {task_id} | {metrics['macro_f1']:.4f} | {format_ci(ci)} | {metrics['balanced_accuracy']:.4f} | {metrics['pd_recall']:.4f} | {metrics['h_recall']:.4f} | {metrics['mcc']:.4f} | {metrics['roc_auc']:.4f} |"
        )
    return "\n".join(
        [
            "# Per-Task Analysis",
            "",
            "| Method | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Each task uses a separate fixed Logistic Regression model. Task 1 may have fewer paired subjects.",
        ]
    )


def ensemble_analysis_report(
    final_metrics: dict[str, dict[str, Any]],
    confidence_intervals: Sequence[dict[str, object]],
) -> str:
    """Render ensemble report."""

    metrics = final_metrics["weighted_ensemble"]
    ci_lookup = ci_lookup_by_method_metric(confidence_intervals)
    return f"""# Weighted Ensemble Analysis

The ensemble averages available task probabilities using weights estimated only
from inner grouped folds inside each outer training fold. Missing tasks are
removed and remaining weights are renormalized per subject.

| Metric | Value | 95% CI |
|---|---:|---|
| Macro F1 | {metrics['macro_f1']:.4f} | {format_ci(ci_lookup.get(('weighted_ensemble', 'macro_f1'), {}))} |
| Balanced Accuracy | {metrics['balanced_accuracy']:.4f} | {format_ci(ci_lookup.get(('weighted_ensemble', 'balanced_accuracy'), {}))} |
| PD Recall | {metrics['pd_recall']:.4f} | {format_ci(ci_lookup.get(('weighted_ensemble', 'pd_recall'), {}))} |
| H Recall | {metrics['h_recall']:.4f} | {format_ci(ci_lookup.get(('weighted_ensemble', 'h_recall'), {}))} |
| MCC | {metrics['mcc']:.4f} | {format_ci(ci_lookup.get(('weighted_ensemble', 'mcc'), {}))} |
| ROC AUC | {metrics['roc_auc']:.4f} | {format_ci(ci_lookup.get(('weighted_ensemble', 'roc_auc'), {}))} |
| PR AUC | {metrics['pr_auc']:.4f} | {format_ci(ci_lookup.get(('weighted_ensemble', 'pr_auc'), {}))} |
"""


def statistical_comparison_report(payload: dict[str, Any]) -> str:
    """Render statistical comparison report."""

    lines = [
        "# Statistical Comparison",
        "",
        "Comparisons use one aggregated prediction per subject. Holm-Bonferroni is applied across the three task comparisons.",
        "",
        "| Comparison | N | Delta Macro F1 | 95% CI | Permutation p | McNemar p | Holm p | Supports improvement |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for row in payload.get("comparisons", []):
        lines.append(
            "| {comparison} | {n_subjects} | {delta_macro_f1:.4f} | [{delta_macro_f1_ci_low:.4f}, {delta_macro_f1_ci_high:.4f}] | {permutation_p:.4f} | {mcnemar_p:.4f} | {holm_adjusted_p:.4f} | {supports_ensemble_improvement} |".format(
                **row
            )
        )
    lines.extend(["", "## Limitations", ""])
    for item in payload.get("limitations", []):
        lines.append(f"- {item}")
    return "\n".join(lines)


def screening_reproduction_report(payload: dict[str, Any]) -> str:
    """Render screening reproduction report."""

    reproduced = payload["reproduced"]
    differences = payload["differences"]
    return f"""# Screening Reproduction

Status: `{payload['status']}`

The screening reproduction uses two repeats, five outer folds, fixed Logistic
Regression, tasks 1, 3, and 7, threshold 0.50, and the same fixed descriptor.
The reference metrics are descriptive targets from exploratory triage and were
not used to tune any outer-test result.

| Metric | Reference | Reproduced | Difference |
|---|---:|---:|---:|
| Macro F1 | {REFERENCE_SCREENING['macro_f1']:.4f} | {reproduced['macro_f1']:.4f} | {differences['macro_f1']:.4f} |
| Balanced Accuracy | {REFERENCE_SCREENING['balanced_accuracy']:.4f} | {reproduced['balanced_accuracy']:.4f} | {differences['balanced_accuracy']:.4f} |
| PD Recall | {REFERENCE_SCREENING['pd_recall']:.4f} | {reproduced['pd_recall']:.4f} | {reproduced['pd_recall'] - REFERENCE_SCREENING['pd_recall']:.4f} |
| H Recall | {REFERENCE_SCREENING['h_recall']:.4f} | {reproduced['h_recall']:.4f} | {reproduced['h_recall'] - REFERENCE_SCREENING['h_recall']:.4f} |
| MCC | {REFERENCE_SCREENING['mcc']:.4f} | {reproduced['mcc']:.4f} | {reproduced['mcc'] - REFERENCE_SCREENING['mcc']:.4f} |
| ROC AUC | {REFERENCE_SCREENING['roc_auc']:.4f} | {reproduced['roc_auc']:.4f} | {reproduced['roc_auc'] - REFERENCE_SCREENING['roc_auc']:.4f} |

If the reproduction is outside tolerance, the frozen protocol remains unchanged.
"""


def ieee_report(
    dataset_summary: dict[str, Any],
    feature_summary: dict[str, Any],
    screening_summary: dict[str, Any],
    final_metrics: dict[str, dict[str, Any]],
    confidence_intervals: Sequence[dict[str, object]],
    statistical: dict[str, Any],
    cuda_info: dict[str, object],
) -> str:
    """Render the requested IEEE-style report."""

    ci_lookup = ci_lookup_by_method_metric(confidence_intervals)
    table_rows = []
    for method, label in (("task_1", "Task 1"), ("task_3", "Task 3"), ("task_7", "Task 7"), ("weighted_ensemble", "Weighted ensemble")):
        metrics = final_metrics[method]
        table_rows.append(
            f"| {label} | {metrics['macro_f1']:.4f} | {format_ci(ci_lookup.get((method, 'macro_f1'), {}))} | {metrics['balanced_accuracy']:.4f} | {metrics['pd_recall']:.4f} | {metrics['h_recall']:.4f} | {metrics['mcc']:.4f} | {metrics['roc_auc']:.4f} |"
        )
    return f"""# IEEE Minimap V2 Best Ensemble Report

## Motivation

This report evaluates a fixed pseudo-dynamic handwriting minimap descriptor and
subject-level ensemble for exploratory Parkinson's disease handwriting analysis.

## Project Focus

The focus is Minimap Encoding V2 only. The task is computational classification
support and visual analytics, not clinical diagnosis.

## Minimap Encoding V2

Only rendered Minimap V2 PNG files were used. The red channel represents
pressure, green represents altitude, blue represents azimuth, and stroke width
is estimated visually from the raster image.

## Fixed Descriptor Configuration

Descriptor: `{DESCRIPTOR_NAME}`. Feature columns: {feature_summary['columns']}.
Tasks 1, 3, and 7 were previously selected in exploratory analysis and were not
selected again using outer test folds.

## RGB Local Phase Quantization

LPQ is computed separately on R, G, and B after fixed foreground crop, 5% margin,
white padding, and 64 x 64 bilinear resize. Window size is 5 and each channel
contributes 256 Hellinger-transformed histogram features.

## Visual Geometry and Stroke-Width Features

Geometry and visual stroke-width features are computed from the original PNG
without resizing. Pen-up gray is identified from high-intensity low-channel-
difference pixels. No original signal feature is used.

## Selected Handwriting Tasks

Tasks: 1, 3, and 7. Task 1 can have fewer subjects; missing tasks are handled by
renormalizing ensemble weights over available task predictions.

## Task-Specific Models

Each task uses SimpleImputer, StandardScaler, and fixed Logistic Regression with
C=0.1, L2 penalty, balanced class weights, liblinear solver, max_iter=5000, and
random_state=42.

## Reliability-Weighted Ensemble

Weights are estimated inside each outer training fold using inner grouped folds.
The formula is max(inner Macro F1 - 0.5, 0.01), normalized over tasks.

## Subject-Grouped Validation

Outer validation uses 5 repeated StratifiedGroupKFold splits by subject for five
repetitions. No subject is present in train and test at the same time.

## Screening Reproduction

Status: `{screening_summary['status']}`. Reference metrics were not used to tune
the outer test behavior.

## Individual Task Results

| Method | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |
|---|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(table_rows)}

## Subject-Level Ensemble Results

The weighted ensemble uses one aggregated prediction per subject for inference.

## Confidence Intervals

Confidence intervals use percentile bootstrap resampling by subject.

## Statistical Analysis

{len(statistical.get('comparisons', []))} paired task comparisons were run with
paired permutation tests, exact McNemar tests, paired subject bootstrap CIs, and
Holm-Bonferroni correction.

## Discussion

The evaluation is an exploratory within-corpus analysis. It does not constitute
external validation.

## Threats to Validity

Tasks were preselected in an exploratory analysis of the same corpus. The sample
size is limited. External validation remains necessary.

## Reproducibility

CUDA available: {cuda_info.get('available')}. CUDA version:
{cuda_info.get('torch_cuda_version', 'N/A')}. The run manifest records checksums,
splits, configuration, and output paths.

## Conclusions

The fixed descriptor and reliability-weighted ensemble provide an honest
subject-level estimate for Minimap V2 tasks 1, 3, and 7 without direct access to
original handwriting signals or demographic covariates.
"""


def execution_summary_report(
    dataset_summary: dict[str, Any],
    feature_summary: dict[str, Any],
    screening_summary: dict[str, Any],
    final_metrics: dict[str, dict[str, Any]],
    cuda_info: dict[str, object],
    cpu_cuda_rows: Sequence[dict[str, object]],
) -> str:
    """Render execution summary."""

    ensemble = final_metrics["weighted_ensemble"]
    passed_equivalence = sum(row.get("status") == "passed" for row in cpu_cuda_rows)
    return f"""# Execution Summary

- GitHub issue: {ISSUE_ID}
- Subjects: {dataset_summary['subjects']}
- Feature rows: {feature_summary['rows']}
- Feature columns: {feature_summary['columns']}
- CUDA available: {cuda_info.get('available')}
- CPU/CUDA equivalence rows passed: {passed_equivalence}
- Screening status: {screening_summary['status']}
- Weighted ensemble Macro F1: {ensemble['macro_f1']:.4f}
- Weighted ensemble balanced accuracy: {ensemble['balanced_accuracy']:.4f}
"""


def cpu_cuda_report(rows: Sequence[dict[str, object]], cuda_info: dict[str, object]) -> str:
    """Render CPU/CUDA equivalence report."""

    passed = sum(row.get("status") == "passed" for row in rows)
    return f"""# CPU/CUDA Equivalence

- CUDA available: {cuda_info.get('available')}
- Device: {cuda_info.get('device', 'N/A')}
- CUDA version: {cuda_info.get('torch_cuda_version', 'N/A')}
- Rows validated: {len(rows)}
- Rows passed: {passed}

The scientific result uses the CPU reference whenever exact LPQ equivalence is
not available.
"""


def ci_lookup_by_method_metric(rows: Sequence[dict[str, object]]) -> dict[tuple[str, str], dict[str, object]]:
    """Index CI rows."""

    return {(str(row["method"]), str(row["metric"])): dict(row) for row in rows}


def format_ci(row: dict[str, object]) -> str:
    """Format a CI row."""

    if not row:
        return "N/A"
    return f"[{float(row['ci_low']):.4f}, {float(row['ci_high']):.4f}]"
