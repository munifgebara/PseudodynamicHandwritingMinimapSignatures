"""Corrected V2 evaluation, audit, and reporting runner."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import platform
import sys
import time
from typing import Any, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from pdhms.features.foreground_mask import ForegroundMaskConfig, foreground_mask
from pdhms.features.lbp_features import FeatureExtractionConfig, load_minimap_rgb
from pdhms.ml.baseline_runner import (
    BaselineMethod,
    aggregate_subject_rows,
    feature_for_method,
    fit_predict_rows,
)
from pdhms.ml.controlled_ablation import (
    assert_single_level,
    fusion_ablation_specs,
    modeling_ablation_specs,
    task_descriptor_ablation_specs,
    unavailable_row,
)
from pdhms.ml.evaluation import (
    bootstrap_metric_ci_by_subject,
    compute_extended_binary_metrics,
)
from pdhms.ml.experiment_runner import MinimapSample, load_labeled_minimaps, load_subject_labels
from pdhms.ml.nested_group_cv import repeated_stratified_group_splits
from pdhms.ml.sensitivity_analysis import filter_invalid_subject_tasks, sensitivity_metrics
from pdhms.ml.statistical_analysis import (
    align_subject_level_predictions,
    align_task_level_predictions,
    paired_comparison_from_aligned,
)
from pdhms.pahaw.svc_integrity import (
    SVCIntegrityRecord,
    audit_svc_tree,
    invalid_svc_subject_tasks,
    summarize_svc_integrity,
)
from pdhms.utils.experiment_io import (
    save_bar_figure,
    save_confusion_matrix_figure,
    save_csv,
    save_json,
    save_markdown,
)
from pdhms.utils.io import ensure_directory
from pdhms.utils.report_validation import (
    ResultStatus,
    assert_report_not_raw_dump,
    markdown_value,
    rank_completed_rows,
    validate_result_rows,
)

LOGGER = logging.getLogger(__name__)

GH8_REFERENCES = {
    "gh8_e1_grayscale_linear_task": {
        "issue": "GH-8",
        "experiment": "E1 - Grayscale LBP + Linear SVM",
        "level": "task",
        "classifier": "linear_svm",
        "ensemble_strategy": "none",
        "metrics": {
            "accuracy": 0.4857703081232493,
            "macro_f1": 0.48327547518507885,
            "weighted_f1": 0.4838277786977908,
        },
    },
    "gh8_e2_rgb_channel_linear_task": {
        "issue": "GH-8",
        "experiment": "E2 - RGB Channel LBP + Linear SVM",
        "level": "task",
        "classifier": "linear_svm",
        "ensemble_strategy": "none",
        "metrics": {
            "accuracy": 0.5192156862745099,
            "macro_f1": 0.5158477993296552,
            "weighted_f1": 0.5171285065693364,
        },
    },
    "gh8_e4_multiscale_rbf_majority_subject": {
        "issue": "GH-8",
        "experiment": "E4 - RGB Multiscale LBP + RBF SVM + Majority Voting",
        "level": "subject",
        "classifier": "rbf_svm",
        "ensemble_strategy": "majority",
        "metrics": {
            "accuracy": 0.56,
            "macro_f1": 0.5501822523881348,
            "weighted_f1": 0.5502961526490939,
        },
    },
}


@dataclass(frozen=True)
class CorrectionRunConfig:
    """Configuration for corrected V2 runs."""

    issue_id: str
    issue_url: str
    minimaps_root: Path
    dataset_root: Path
    metadata_path: Path
    gh8_metrics: Path
    gh9_metrics: Path
    output_root: Path
    tasks: tuple[int, ...]
    outer_folds: int = 5
    inner_folds: int = 3
    repeats: int = 1
    random_seed: int = 42
    mode: str = "quick"
    n_jobs: int = 1
    run_baselines: bool = True
    run_controlled_ablation: bool = True
    run_foreground_validation: bool = True
    run_svc_audit: bool = True
    run_sensitivity_analysis: bool = True
    run_statistical_comparison: bool = True
    overwrite: bool = False
    foreground_include_air: bool = True
    foreground_empty_policy: str = "fallback_full"


@dataclass(frozen=True)
class CorrectionRunResult:
    """Summary returned to the CLI."""

    issue_id: str
    issue_url: str
    output_dirs: dict[str, Path]
    historical_baselines: dict[str, Any]
    svc_summary: dict[str, Any]
    foreground_summary: dict[str, Any]
    best_task: dict[str, Any] | None
    best_subject: dict[str, Any] | None
    statistical_comparison: dict[str, Any]
    sensitivity: list[dict[str, Any]]
    generated_outputs: dict[str, Path]
    duration_seconds: float


def run_corrections(config: CorrectionRunConfig, *, command: str = "") -> CorrectionRunResult:
    """Run corrected V2 auditing, ablation, and reporting."""

    started = time.time()
    output_dirs = _prepare_output_dirs(config)
    LOGGER.info("GH-10 corrected run started. Outputs: %s", output_dirs["metrics"])

    labels_by_subject = load_subject_labels(config.metadata_path)
    samples, sample_warnings = load_labeled_minimaps(
        config.minimaps_root,
        labels_by_subject=labels_by_subject,
        tasks=config.tasks,
    )
    LOGGER.info("Loaded %s labeled minimaps for corrected run.", len(samples))

    subject_ids, subject_labels = _subject_rows(samples)
    splits = repeated_stratified_group_splits(
        subject_labels,
        subject_ids,
        n_splits=config.outer_folds,
        repeats=config.repeats,
        random_seed=config.random_seed,
    )
    split_records = [split.to_record(subject_ids=subject_ids, labels=subject_labels) for split in splits]
    split_checksum = _checksum_json(split_records)
    LOGGER.info("Prepared %s shared outer splits. checksum=%s", len(splits), split_checksum)

    rgb_cache = {
        index: load_minimap_rgb(sample.path, FeatureExtractionConfig(image_size=256))
        for index, sample in enumerate(samples)
    }

    historical = _historical_baselines(config.gh8_metrics)
    foreground_rows = (
        _foreground_audit(samples, rgb_cache, include_air=config.foreground_include_air)
        if config.run_foreground_validation
        else []
    )
    foreground_summary = _foreground_summary(foreground_rows)
    svc_records = audit_svc_tree(config.dataset_root) if config.run_svc_audit else []
    svc_summary = summarize_svc_integrity(svc_records)
    invalid_pairs = invalid_svc_subject_tasks(svc_records)

    all_task_rows: list[dict[str, Any]] = []
    if config.run_baselines or config.run_controlled_ablation:
        all_task_rows = _run_corrected_oof_predictions(
            config=config,
            samples=samples,
            rgb_cache=rgb_cache,
            subject_ids=subject_ids,
            splits=splits,
        )
    LOGGER.info("Generated %s task-level OOF prediction rows.", len(all_task_rows))

    ablation = _controlled_ablation_tables(all_task_rows)
    subject_rows = _subject_fusion_rows(all_task_rows)
    rerun_rows = _rerun_baseline_rows(all_task_rows, subject_rows)
    paired_predictions = [*_export_prediction_rows(all_task_rows), *_export_prediction_rows(subject_rows)]
    statistical = (
        _statistical_comparison(all_task_rows, subject_rows)
        if config.run_statistical_comparison
        else {"status": "not_run"}
    )
    sensitivity = (
        _sensitivity_outputs(all_task_rows, invalid_pairs)
        if config.run_sensitivity_analysis
        else []
    )

    best_task = _best_completed(ablation["task_descriptor"])
    best_subject = _best_completed(ablation["fusion"])
    generated_outputs = _write_outputs(
        config=config,
        output_dirs=output_dirs,
        samples=samples,
        split_records=split_records,
        split_checksum=split_checksum,
        historical=historical,
        foreground_rows=foreground_rows,
        foreground_summary=foreground_summary,
        svc_records=svc_records,
        svc_summary=svc_summary,
        all_task_rows=all_task_rows,
        subject_rows=subject_rows,
        ablation=ablation,
        rerun_rows=rerun_rows,
        paired_predictions=paired_predictions,
        statistical=statistical,
        sensitivity=sensitivity,
        sample_warnings=sample_warnings,
        command=command,
        started=started,
        duration_seconds=time.time() - started,
    )
    duration = time.time() - started
    LOGGER.info("GH-10 corrected run finished in %.1f seconds.", duration)

    return CorrectionRunResult(
        issue_id=config.issue_id,
        issue_url=config.issue_url,
        output_dirs=output_dirs,
        historical_baselines=historical,
        svc_summary=svc_summary,
        foreground_summary=foreground_summary,
        best_task=best_task,
        best_subject=best_subject,
        statistical_comparison=statistical,
        sensitivity=sensitivity,
        generated_outputs=generated_outputs,
        duration_seconds=duration,
    )


def _prepare_output_dirs(config: CorrectionRunConfig) -> dict[str, Path]:
    dirs = {
        "metrics": config.output_root / "metrics" / "lbp_svm_v2_corrected",
        "reports": config.output_root / "reports" / "lbp_svm_v2_corrected",
        "figures": config.output_root / "figures" / "lbp_svm_v2_corrected",
        "models": config.output_root / "models" / "lbp_svm_v2_corrected",
    }
    sentinel = dirs["metrics"] / "run_manifest.json"
    if sentinel.exists() and not config.overwrite:
        raise FileExistsError(f"Corrected outputs already exist: {sentinel}. Use --overwrite.")
    for directory in dirs.values():
        ensure_directory(directory)
    return dirs


def _subject_rows(samples: Sequence[MinimapSample]) -> tuple[list[str], list[str]]:
    labels_by_subject = {}
    for sample in samples:
        labels_by_subject.setdefault(sample.subject_id, sample.label)
    subjects = sorted(labels_by_subject)
    return subjects, [labels_by_subject[subject] for subject in subjects]


def _historical_baselines(gh8_metrics: Path) -> dict[str, Any]:
    output = {}
    summary_rows = _read_gh8_summary_rows(gh8_metrics / "experiment_summary.csv")
    selectors = {
        "gh8_e1_grayscale_linear_task": {
            "experiment_id": "e1_grayscale_lbp_svm",
            "level": "task",
            "ensemble_strategy": "none",
            "svm_kernel": "linear",
        },
        "gh8_e2_rgb_channel_linear_task": {
            "experiment_id": "e2_rgb_channel_lbp_svm",
            "level": "task",
            "ensemble_strategy": "none",
            "svm_kernel": "linear",
        },
        "gh8_e4_multiscale_rbf_majority_subject": {
            "experiment_id": "e4_rgb_multiscale_lbp_svm",
            "level": "subject",
            "ensemble_strategy": "majority",
            "svm_kernel": "rbf",
        },
    }
    for key, reference in GH8_REFERENCES.items():
        matched = _match_gh8_row(summary_rows, selectors[key])
        metrics = dict(reference["metrics"])
        read_status = "constant_reference"
        source_path = str(gh8_metrics)
        if matched:
            metrics = {
                "accuracy": float(matched["accuracy_mean"]),
                "macro_f1": float(matched["macro_f1_mean"]),
                "weighted_f1": float(matched["weighted_f1_mean"]),
            }
            read_status = "read_from_experiment_summary"
            source_path = str(gh8_metrics / "experiment_summary.csv")
        output[key] = {
            **reference,
            "metrics": metrics,
            "source_path": source_path,
            "read_status": read_status,
            "note": "Historical GH-8 references are descriptive and not inserted into V2 ablation.",
        }
    # Keep constants authoritative but note whether the directory was available.
    output["source_available"] = Path(gh8_metrics).exists()
    return output


def _read_gh8_summary_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _match_gh8_row(
    rows: Sequence[dict[str, str]],
    selector: dict[str, str],
) -> dict[str, str] | None:
    for row in rows:
        if all(row.get(key) == value for key, value in selector.items()):
            return row
    return None


def _foreground_audit(
    samples: Sequence[MinimapSample],
    rgb_cache: dict[int, np.ndarray],
    *,
    include_air: bool,
) -> list[dict[str, Any]]:
    rows = []
    for index, sample in enumerate(samples):
        rgb = rgb_cache[index].copy()
        if not include_air:
            air_mask = np.all(rgb[:, :, :3] >= 220, axis=2) & np.any(rgb[:, :, :3] < 255, axis=2)
            rgb[air_mask] = [255, 255, 255]
        for threshold in (245, 250, 253):
            for dilation in (0, 1, 2):
                mask, found = foreground_mask(
                    rgb,
                    ForegroundMaskConfig(
                        threshold=threshold,
                        dilation_radius=dilation,
                        minimum_pixels=8,
                    ),
                )
                full_count = mask.size
                foreground_count = int(np.sum(mask))
                fallback_used = not found
                bbox = _mask_bbox(mask) if found else None
                rows.append(
                    {
                        "subject_id": sample.subject_id,
                        "task_id": sample.task_id,
                        "path": str(sample.path),
                        "threshold": threshold,
                        "dilation_radius": dilation,
                        "include_air": include_air,
                        "foreground_pixel_count": foreground_count,
                        "foreground_percentage": foreground_count / full_count,
                        "fallback_used": fallback_used,
                        "empty_mask": fallback_used,
                        "bbox": "" if bbox is None else " ".join(str(item) for item in bbox),
                        "status": "completed",
                    }
                )
    return rows


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    if not np.any(mask):
        return None
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _foreground_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"status": "not_run"}
    percentages = [float(row["foreground_percentage"]) for row in rows]
    return {
        "status": "completed",
        "rows": len(rows),
        "fallback_count": sum(bool(row["fallback_used"]) for row in rows),
        "mean_foreground_percentage": float(np.mean(percentages)),
        "min_foreground_percentage": float(np.min(percentages)),
        "max_foreground_percentage": float(np.max(percentages)),
    }


def _run_corrected_oof_predictions(
    *,
    config: CorrectionRunConfig,
    samples: Sequence[MinimapSample],
    rgb_cache: dict[int, np.ndarray],
    subject_ids: Sequence[str],
    splits: Sequence[Any],
) -> list[dict[str, Any]]:
    methods = [
        BaselineMethod("B1_rgb_channel_linear_shared", "task", "shared", "rgb_channel", "linear_svm", "l1", False),
        BaselineMethod("B2_rgb_multiscale_rbf_shared", "task", "shared", "rgb_multiscale", "rbf_svm", "l1", False),
        BaselineMethod("M0_multiscale_logreg_shared", "task", "shared", "rgb_multiscale", "logistic_regression", "l1", False),
        BaselineMethod("C1_task3_multiscale_logreg", "task", "task_specific", "rgb_multiscale", "logistic_regression", "l1", False),
        BaselineMethod("C2_multiscale_logreg_task_specific", "task", "task_specific", "rgb_multiscale", "logistic_regression", "l1", False),
        BaselineMethod("T0_grayscale_logreg", "task", "task_specific", "grayscale", "logistic_regression", "l1", False),
        BaselineMethod("T1_rgb_channel_logreg", "task", "task_specific", "rgb_channel", "logistic_regression", "l1", False),
        BaselineMethod("T2_multiscale_l1_logreg", "task", "task_specific", "rgb_multiscale", "logistic_regression", "l1", False),
        BaselineMethod("T3_multiscale_hellinger_logreg", "task", "task_specific", "rgb_multiscale", "logistic_regression", "hellinger", False),
        BaselineMethod("T4_multiscale_l1_fg_logreg", "task", "task_specific", "rgb_multiscale", "logistic_regression", "l1", True),
        BaselineMethod("T5_multiscale_hellinger_fg_logreg", "task", "task_specific", "rgb_multiscale", "logistic_regression", "hellinger", True),
    ]
    all_rows: list[dict[str, Any]] = []
    for split in splits:
        train_subjects = {subject_ids[index] for index in split.train_indices}
        test_subjects = {subject_ids[index] for index in split.test_indices}
        LOGGER.info(
            "Corrected fold repeat=%s fold=%s train_subjects=%s test_subjects=%s",
            split.repeat,
            split.fold,
            len(train_subjects),
            len(test_subjects),
        )
        fold_task_scores = _estimate_inner_task_scores(
            config=config,
            samples=samples,
            rgb_cache=rgb_cache,
            train_subjects=train_subjects,
            repeat=split.repeat,
            outer_fold=split.fold,
        )
        fold_top_tasks = tuple(
            task_id
            for task_id, _ in sorted(
                fold_task_scores.items(),
                key=lambda item: (-item[1], item[0]),
            )[:3]
        )
        for method in methods:
            task_scope = (3,) if method.method_id.startswith(("C1", "T")) else config.tasks
            if method.modeling == "shared":
                train_indices = [
                    i for i, sample in enumerate(samples)
                    if sample.subject_id in train_subjects and sample.task_id in task_scope
                ]
                test_indices = [
                    i for i, sample in enumerate(samples)
                    if sample.subject_id in test_subjects and sample.task_id in task_scope
                ]
                all_rows.extend(
                    _fit_predict_for_indices(
                        method,
                        samples,
                        rgb_cache,
                        train_indices,
                        test_indices,
                        repeat=split.repeat,
                        outer_fold=split.fold,
                        random_seed=config.random_seed,
                    )
                )
            else:
                for task_id in task_scope:
                    train_indices = [
                        i for i, sample in enumerate(samples)
                        if sample.subject_id in train_subjects and sample.task_id == task_id
                    ]
                    test_indices = [
                        i for i, sample in enumerate(samples)
                        if sample.subject_id in test_subjects and sample.task_id == task_id
                    ]
                    predicted = _fit_predict_for_indices(
                        method,
                        samples,
                        rgb_cache,
                        train_indices,
                        test_indices,
                        repeat=split.repeat,
                        outer_fold=split.fold,
                        random_seed=config.random_seed,
                    )
                    if method.method_id == "C2_multiscale_logreg_task_specific":
                        task_score = fold_task_scores.get(task_id, 0.5)
                        for row in predicted:
                            row["inner_task_macro_f1"] = task_score
                            row["task_weight"] = max(task_score - 0.5, 0.0) + 0.01
                            row["fold_top_tasks"] = " ".join(str(item) for item in fold_top_tasks)
                    all_rows.extend(predicted)
    return all_rows


def _estimate_inner_task_scores(
    *,
    config: CorrectionRunConfig,
    samples: Sequence[MinimapSample],
    rgb_cache: dict[int, np.ndarray],
    train_subjects: set[str],
    repeat: int,
    outer_fold: int,
) -> dict[int, float]:
    """Estimate task reliability from the outer-train subjects only."""

    scores: dict[int, float] = {}
    method = BaselineMethod(
        "inner_multiscale_logreg",
        "task",
        "task_specific",
        "rgb_multiscale",
        "logistic_regression",
        "l1",
        False,
    )
    for task_id in config.tasks:
        task_indices = [
            index
            for index, sample in enumerate(samples)
            if sample.subject_id in train_subjects and sample.task_id == task_id
        ]
        task_subjects, task_labels = _subject_rows([samples[index] for index in task_indices])
        if len(task_subjects) < config.inner_folds or len(set(task_labels)) < 2:
            scores[task_id] = 0.5
            continue
        inner_splits = repeated_stratified_group_splits(
            task_labels,
            task_subjects,
            n_splits=min(config.inner_folds, len(task_subjects)),
            repeats=1,
            random_seed=config.random_seed + repeat * 100 + outer_fold,
        )
        fold_scores = []
        for inner in inner_splits:
            inner_train_subjects = {task_subjects[index] for index in inner.train_indices}
            inner_test_subjects = {task_subjects[index] for index in inner.test_indices}
            inner_train_indices = [
                index for index in task_indices if samples[index].subject_id in inner_train_subjects
            ]
            inner_test_indices = [
                index for index in task_indices if samples[index].subject_id in inner_test_subjects
            ]
            rows = _fit_predict_for_indices(
                method,
                samples,
                rgb_cache,
                inner_train_indices,
                inner_test_indices,
                repeat=repeat,
                outer_fold=outer_fold,
                random_seed=config.random_seed,
            )
            if rows:
                metrics = compute_extended_binary_metrics(
                    [row["y_true"] for row in rows],
                    [row["y_pred"] for row in rows],
                    probability_pd=[float(row["probability_pd"]) for row in rows],
                )
                fold_scores.append(float(metrics.get("macro_f1") or 0.0))
        scores[task_id] = float(np.mean(fold_scores)) if fold_scores else 0.5
    return scores


def _fit_predict_for_indices(
    method: BaselineMethod,
    samples: Sequence[MinimapSample],
    rgb_cache: dict[int, np.ndarray],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    *,
    repeat: int,
    outer_fold: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    if not train_indices or not test_indices:
        return []
    y_train = [samples[index].label for index in train_indices]
    if len(set(y_train)) < 2:
        return []
    x_train = np.vstack([feature_for_method(rgb_cache[index], method) for index in train_indices])
    x_test = np.vstack([feature_for_method(rgb_cache[index], method) for index in test_indices])
    test_rows = [
        {
            "subject_id": samples[index].subject_id,
            "task_id": samples[index].task_id,
            "y_true": samples[index].label,
        }
        for index in test_indices
    ]
    return fit_predict_rows(
        method=method,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        test_rows=test_rows,
        repeat=repeat,
        outer_fold=outer_fold,
        random_seed=random_seed,
    )


def _subject_fusion_rows(task_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    by_method = defaultdict(list)
    for row in task_rows:
        by_method[row["method_id"]].append(row)
    for method_id, method_rows in by_method.items():
        if method_id == "B2_rgb_multiscale_rbf_shared":
            rows.extend(aggregate_subject_rows(method_rows, method_id="B2_subject_majority", ensemble="majority"))
        if method_id == "C2_multiscale_logreg_task_specific":
            rows.extend(aggregate_subject_rows(method_rows, method_id="S0_majority_all_tasks", ensemble="majority"))
            rows.extend(aggregate_subject_rows(method_rows, method_id="S1_probability_all_tasks", ensemble="probability_average"))
            rows.extend(
                _aggregate_subject_rows_with_fold_top_tasks(
                    method_rows,
                    method_id="S2_probability_top3",
                    weighted=False,
                )
            )
            rows.extend(
                _aggregate_subject_rows_with_fold_top_tasks(
                    method_rows,
                    method_id="S3_weighted_top3",
                    weighted=True,
                )
            )
    # Stacking is intentionally unavailable unless a separate OOF meta-model is run.
    return rows


def _aggregate_subject_rows_with_fold_top_tasks(
    task_rows: Sequence[dict[str, Any]],
    *,
    method_id: str,
    weighted: bool,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    for row in task_rows:
        top_tasks = {
            int(item)
            for item in str(row.get("fold_top_tasks", "")).split()
            if item.strip()
        }
        if top_tasks and int(row["task_id"]) not in top_tasks:
            continue
        key = (int(row["repeat"]), int(row["outer_fold"]), str(row["subject_id"]))
        grouped.setdefault(key, []).append(row)

    rows = []
    for (repeat, outer_fold, subject_id), group in sorted(grouped.items()):
        probabilities = np.asarray([float(row["probability_pd"]) for row in group], dtype=float)
        if weighted:
            weights = np.asarray([float(row.get("task_weight", 1.0)) for row in group], dtype=float)
            if float(np.sum(weights)) <= 0:
                weights = np.ones_like(probabilities)
            probability_pd = float(np.average(probabilities, weights=weights))
            ensemble = "reliability_weighted_probability_top3"
        else:
            probability_pd = float(np.mean(probabilities)) if len(probabilities) else 0.5
            ensemble = "probability_top3"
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
                "selected_tasks": group[0].get("fold_top_tasks", ""),
                "selected_threshold": threshold,
                "status": "completed",
            }
        )
    return rows


def _controlled_ablation_tables(task_rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    task_table = []
    for spec in task_descriptor_ablation_specs():
        mapping = {
            "T0": "T0_grayscale_logreg",
            "T1": "T1_rgb_channel_logreg",
            "T2": "T2_multiscale_l1_logreg",
            "T3": "T3_multiscale_hellinger_logreg",
            "T4": "T4_multiscale_l1_fg_logreg",
            "T5": "T5_multiscale_hellinger_fg_logreg",
        }
        rows = [row for row in task_rows if row["method_id"] == mapping[spec.experiment_id]]
        task_table.append(_metric_row_from_predictions(spec.experiment_id, spec.level, rows, spec.__dict__))

    modeling_table = []
    for spec in modeling_ablation_specs():
        method_id = "M0_multiscale_logreg_shared" if spec.experiment_id == "M0" else "C2_multiscale_logreg_task_specific"
        rows = [row for row in task_rows if row["method_id"] == method_id]
        modeling_table.append(_metric_row_from_predictions(spec.experiment_id, spec.level, rows, spec.__dict__))

    subject_rows = _subject_fusion_rows(task_rows)
    fusion_table = []
    mapping = {
        "S0": "S0_majority_all_tasks",
        "S1": "S1_probability_all_tasks",
        "S2": "S2_probability_top3",
        "S3": "S3_weighted_top3",
    }
    for spec in fusion_ablation_specs():
        if spec.experiment_id == "S4":
            fusion_table.append(unavailable_row(spec, reason="Stacking was not executed in corrected moderate run."))
            continue
        rows = [row for row in subject_rows if row["method_id"] == mapping[spec.experiment_id]]
        fusion_table.append(_metric_row_from_predictions(spec.experiment_id, spec.level, rows, spec.__dict__))

    assert_single_level(task_table, "task")
    assert_single_level(modeling_table, "task")
    assert_single_level(fusion_table, "subject")
    validate_result_rows(task_table + modeling_table + fusion_table)
    return {"task_descriptor": task_table, "modeling": modeling_table, "fusion": fusion_table}


def _metric_row_from_predictions(
    experiment_id: str,
    level: str,
    rows: Sequence[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if not rows:
        base = unavailable_row(type("Spec", (), metadata), reason="No paired predictions were available.")  # type: ignore[arg-type]
        base["experiment_id"] = experiment_id
        return base
    metrics = compute_extended_binary_metrics(
        [row["y_true"] for row in rows],
        [row["y_pred"] for row in rows],
        probability_pd=[float(row["probability_pd"]) for row in rows],
    )
    low, high = bootstrap_metric_ci_by_subject(rows, metric_name="macro_f1", n_bootstrap=300)
    output = {
        **metadata,
        "experiment_id": experiment_id,
        "level": level,
        "status": ResultStatus.COMPLETED.value,
        "n_predictions": len(rows),
        **{key: metrics.get(key) for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "pd_recall", "h_recall", "mcc", "roc_auc")},
        "macro_f1_ci95_low": low,
        "macro_f1_ci95_high": high,
        "confusion_matrix": metrics["confusion_matrix"],
    }
    return output


def _rerun_baseline_rows(task_rows: Sequence[dict[str, Any]], subject_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for method_id in ("B1_rgb_channel_linear_shared", "B2_rgb_multiscale_rbf_shared", "C1_task3_multiscale_logreg"):
        rows = [row for row in task_rows if row["method_id"] == method_id]
        selected.append(_metric_row_from_predictions(method_id, "task", rows, {"method_id": method_id}))
    subject_selected = [row for row in subject_rows if row["method_id"] == "B2_subject_majority"]
    selected.append(_metric_row_from_predictions("B2_subject_majority", "subject", subject_selected, {"method_id": "B2_subject_majority"}))
    candidate_subject = [row for row in subject_rows if row["method_id"] == "S3_weighted_top3"]
    selected.append(_metric_row_from_predictions("C2_subject_weighted_top3", "subject", candidate_subject, {"method_id": "C2_subject_weighted_top3"}))
    validate_result_rows(selected)
    return selected


def _sensitivity_outputs(
    task_rows: Sequence[dict[str, Any]],
    invalid_pairs: set[tuple[str, int]],
) -> list[dict[str, Any]]:
    candidate_task_rows = [
        row for row in task_rows if row["method_id"] == "C2_multiscale_logreg_task_specific"
    ]
    filtered_task_rows = filter_invalid_subject_tasks(candidate_task_rows, invalid_pairs)
    task_sensitivity = sensitivity_metrics(candidate_task_rows, filtered_task_rows)
    for row in task_sensitivity:
        row["level"] = "task"
        row["method_id"] = "C2_multiscale_logreg_task_specific"

    subject_all = [
        row for row in _subject_fusion_rows(candidate_task_rows)
        if row["method_id"] == "S3_weighted_top3"
    ]
    subject_filtered = [
        row for row in _subject_fusion_rows(filtered_task_rows)
        if row["method_id"] == "S3_weighted_top3"
    ]
    subject_sensitivity = sensitivity_metrics(subject_all, subject_filtered)
    for row in subject_sensitivity:
        row["level"] = "subject"
        row["method_id"] = "S3_weighted_top3"
    return [*task_sensitivity, *subject_sensitivity]


def _statistical_comparison(task_rows: Sequence[dict[str, Any]], subject_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    task_candidate = [row for row in task_rows if row["method_id"] == "C1_task3_multiscale_logreg"]
    task_baseline = [
        row for row in task_rows
        if row["method_id"] == "B1_rgb_channel_linear_shared" and int(row["task_id"]) == 3
    ]
    subject_candidate = [row for row in subject_rows if row["method_id"] == "S3_weighted_top3"]
    subject_baseline = [row for row in subject_rows if row["method_id"] == "B2_subject_majority"]

    paired_task = align_task_level_predictions(task_candidate, task_baseline)
    paired_subject = align_subject_level_predictions(subject_candidate, subject_baseline)
    return {
        "historical_comparison": {
            "status": "descriptive_only",
            "note": "Historical GH-8 values use a different protocol and are not tested as paired predictions.",
            "references": GH8_REFERENCES,
        },
        "paired_task_level_comparison": paired_comparison_from_aligned(
            paired_task,
            n_permutations=1000,
        ),
        "paired_subject_level_comparison": paired_comparison_from_aligned(
            paired_subject,
            n_permutations=1000,
        ),
        "limitations": [
            "Only aligned OOF predictions are used for paired tests.",
            "Repeated predictions from the same subject should be summarized cautiously.",
            "Moderate run does not claim full exhaustive search.",
        ],
    }


def _best_completed(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    ranked = rank_completed_rows(rows, metric="macro_f1")
    return ranked[0] if ranked else None


def _write_outputs(
    *,
    config: CorrectionRunConfig,
    output_dirs: dict[str, Path],
    samples: Sequence[MinimapSample],
    split_records: Sequence[dict[str, Any]],
    split_checksum: str,
    historical: dict[str, Any],
    foreground_rows: Sequence[dict[str, Any]],
    foreground_summary: dict[str, Any],
    svc_records: Sequence[SVCIntegrityRecord],
    svc_summary: dict[str, Any],
    all_task_rows: Sequence[dict[str, Any]],
    subject_rows: Sequence[dict[str, Any]],
    ablation: dict[str, list[dict[str, Any]]],
    rerun_rows: Sequence[dict[str, Any]],
    paired_predictions: Sequence[dict[str, Any]],
    statistical: dict[str, Any],
    sensitivity: Sequence[dict[str, Any]],
    sample_warnings: Sequence[str],
    command: str,
    started: float,
    duration_seconds: float,
) -> dict[str, Path]:
    metrics = output_dirs["metrics"]
    reports = output_dirs["reports"]
    figures = output_dirs["figures"]
    generated = {
        "historical_baselines": save_json(historical, metrics / "historical_baselines.json"),
        "experiment_summary_json": save_json(
            _experiment_summary(config, historical, ablation, rerun_rows, statistical, sensitivity, svc_summary, foreground_summary),
            metrics / "experiment_summary.json",
        ),
        "experiment_summary_csv": save_csv(
            [
                *ablation["task_descriptor"],
                *ablation["modeling"],
                *ablation["fusion"],
                *rerun_rows,
            ],
            metrics / "experiment_summary.csv",
        ),
        "foreground_mask_audit_csv": save_csv(foreground_rows, metrics / "foreground_mask_audit.csv"),
        "foreground_mask_audit_json": save_json({"summary": foreground_summary, "rows": foreground_rows}, metrics / "foreground_mask_audit.json"),
        "svc_integrity_csv": save_csv([record.to_dict() for record in svc_records], metrics / "svc_integrity_audit.csv"),
        "svc_integrity_json": save_json({"summary": svc_summary, "records": [record.to_dict() for record in svc_records]}, metrics / "svc_integrity_audit.json"),
        "task_descriptor_ablation": save_csv(ablation["task_descriptor"], metrics / "task_descriptor_ablation.csv"),
        "modeling_ablation": save_csv(ablation["modeling"], metrics / "modeling_ablation.csv"),
        "fusion_ablation": save_csv(ablation["fusion"], metrics / "fusion_ablation.csv"),
        "rerun_baselines_csv": save_csv(rerun_rows, metrics / "rerun_baselines.csv"),
        "rerun_baselines_json": save_json(rerun_rows, metrics / "rerun_baselines.json"),
        "all_paired_oof": save_csv(paired_predictions, metrics / "all_paired_oof_predictions.csv"),
        "statistical": save_json(statistical, metrics / "statistical_comparison.json"),
        "sensitivity": save_csv(sensitivity, metrics / "svc_sensitivity_analysis.csv"),
        "cv_splits": save_json(split_records, metrics / "cv_splits.json"),
    }
    manifest = _manifest(
        config=config,
        split_checksum=split_checksum,
        command=command,
        started=started,
        duration_seconds=duration_seconds,
        samples=samples,
        generated=generated,
        warnings=sample_warnings,
    )
    generated["manifest"] = save_json(manifest, metrics / "run_manifest.json")
    generated.update(_write_figures(figures, samples, foreground_rows, svc_summary, ablation, rerun_rows, statistical, all_task_rows, subject_rows, sensitivity))
    generated.update(_write_reports(reports, historical, ablation, statistical, svc_summary, sensitivity, foreground_summary, manifest))
    return generated


def _experiment_summary(
    config: CorrectionRunConfig,
    historical: dict[str, Any],
    ablation: dict[str, list[dict[str, Any]]],
    rerun_rows: Sequence[dict[str, Any]],
    statistical: dict[str, Any],
    sensitivity: Sequence[dict[str, Any]],
    svc_summary: dict[str, Any],
    foreground_summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "github_issue": config.issue_id,
        "mode": config.mode,
        "tasks": list(config.tasks),
        "outer_folds": config.outer_folds,
        "inner_folds": config.inner_folds,
        "repeats": config.repeats,
        "historical_baselines": historical,
        "controlled_ablation": ablation,
        "rerun_baselines": list(rerun_rows),
        "statistical_comparison": statistical,
        "sensitivity_analysis": list(sensitivity),
        "svc_integrity": svc_summary,
        "foreground_mask": foreground_summary,
    }


def _write_figures(
    figures: Path,
    samples: Sequence[MinimapSample],
    foreground_rows: Sequence[dict[str, Any]],
    svc_summary: dict[str, Any],
    ablation: dict[str, list[dict[str, Any]]],
    rerun_rows: Sequence[dict[str, Any]],
    statistical: dict[str, Any],
    task_rows: Sequence[dict[str, Any]],
    subject_rows: Sequence[dict[str, Any]],
    sensitivity: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    generated = {
        "task_descriptor_ablation_fig": _bar_completed(ablation["task_descriptor"], figures / "task_descriptor_ablation.png", "Task descriptor ablation"),
        "modeling_ablation_fig": _bar_completed(ablation["modeling"], figures / "modeling_ablation.png", "Modeling ablation"),
        "fusion_ablation_fig": _bar_completed(ablation["fusion"], figures / "fusion_ablation.png", "Fusion ablation"),
        "historical_vs_rerun": _bar_completed(rerun_rows, figures / "historical_vs_rerun_baselines.png", "Corrected rerun baselines"),
        "svc_integrity_summary": _svc_integrity_figure(svc_summary, figures / "svc_integrity_summary.png"),
        "svc_sensitivity": _sensitivity_figure(sensitivity, figures / "svc_sensitivity_comparison.png"),
        "foreground_examples": _foreground_examples_figure(foreground_rows, figures / "foreground_mask_examples.png"),
        "task_level_paired": _paired_figure(statistical.get("paired_task_level_comparison", {}), figures / "task_level_paired_comparison.png"),
        "subject_level_paired": _paired_figure(statistical.get("paired_subject_level_comparison", {}), figures / "subject_level_paired_comparison.png"),
    }
    best_task = _best_completed(ablation["task_descriptor"])
    best_subject = _best_completed(ablation["fusion"])
    if best_task:
        rows = [row for row in task_rows if row["method_id"].startswith(best_task["experiment_id"])]
        rows = rows or [row for row in task_rows if row.get("method_id") == "T2_multiscale_l1_logreg"]
        generated["confusion_best_task"] = _confusion(rows, figures / "confusion_matrix_best_task_model.png", "Best corrected task model")
    if best_subject:
        rows = [row for row in subject_rows if row.get("method_id") == "S1_probability_all_tasks"]
        generated["confusion_best_subject"] = _confusion(rows, figures / "confusion_matrix_best_subject_model.png", "Best corrected subject model")
    return generated


def _bar_completed(rows: Sequence[dict[str, Any]], path: Path, title: str) -> Path:
    completed = [row for row in rows if row.get("status") == "completed" and row.get("macro_f1") is not None]
    labels = [str(row.get("experiment_id", row.get("method_id", ""))) for row in completed]
    values = [float(row["macro_f1"]) for row in completed]
    if not labels:
        return _save_na_figure(path, title)
    return save_bar_figure(labels, values, title=title, ylabel="Macro F1", path=path)


def _svc_integrity_figure(summary: dict[str, Any], path: Path) -> Path:
    labels = ["valid", "inconsistent", "malformed", "empty"]
    values = [
        float(summary.get("valid_files", 0)),
        float(summary.get("inconsistent_files", 0)),
        float(summary.get("malformed_row_files", 0)),
        float(summary.get("empty_files", 0)),
    ]
    return save_bar_figure(labels, values, title="SVC integrity summary", ylabel="Files", path=path)


def _sensitivity_figure(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    completed = [row for row in rows if row.get("status") == "completed" and row.get("macro_f1") is not None]
    if not completed:
        return _save_na_figure(path, "SVC sensitivity comparison")
    labels = [f"{row.get('level')}:{row.get('scenario')}" for row in completed]
    values = [float(row["macro_f1"]) for row in completed]
    return save_bar_figure(labels, values, title="SVC sensitivity comparison", ylabel="Macro F1", path=path)


def _foreground_examples_figure(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    selected = next((row for row in rows if not row.get("fallback_used")), None)
    if selected is None:
        return _save_na_figure(path, "Foreground mask examples")

    rgb = load_minimap_rgb(Path(str(selected["path"])), FeatureExtractionConfig(image_size=256))
    threshold = int(selected["threshold"])
    dilation_radius = int(selected["dilation_radius"])
    mask, found = foreground_mask(
        rgb,
        ForegroundMaskConfig(
            threshold=threshold,
            dilation_radius=dilation_radius,
            minimum_pixels=8,
        ),
    )
    bbox = _mask_bbox(mask) if found else None
    overlay = rgb.copy()
    overlay[mask] = (0.55 * overlay[mask] + np.array([255, 0, 0]) * 0.45).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=150)
    axes[0].imshow(rgb)
    axes[0].set_title("Original")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Mask")
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[3].imshow(rgb)
    axes[3].set_title("Bounding box")
    if bbox is not None:
        left, top, right, bottom = bbox
        axes[3].add_patch(
            Rectangle(
                (left, top),
                right - left,
                bottom - top,
                fill=False,
                edgecolor="red",
                linewidth=1.5,
            )
        )
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"Foreground threshold={threshold}, dilation={dilation_radius}")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _paired_figure(result: dict[str, Any], path: Path) -> Path:
    if result.get("status") != "completed":
        return _save_na_figure(path, "Paired Macro F1 comparison")
    return save_bar_figure(
        ["baseline", "candidate"],
        [
            float(result["baseline_macro_f1"]),
            float(result["candidate_macro_f1"]),
        ],
        title="Paired Macro F1 comparison",
        ylabel="Macro F1",
        path=path,
    )


def _save_na_figure(path: Path, title: str) -> Path:
    ensure_directory(path.parent)
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=150)
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=18)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _confusion(rows: Sequence[dict[str, Any]], path: Path, title: str) -> Path:
    if not rows:
        matrix = [[0, 0], [0, 0]]
    else:
        metrics = compute_extended_binary_metrics(
            [row["y_true"] for row in rows],
            [row["y_pred"] for row in rows],
        )
        matrix = metrics["confusion_matrix"]
    return save_confusion_matrix_figure(matrix, labels=("H", "PD"), title=title, path=path)


def _write_reports(
    reports: Path,
    historical: dict[str, Any],
    ablation: dict[str, list[dict[str, Any]]],
    statistical: dict[str, Any],
    svc_summary: dict[str, Any],
    sensitivity: Sequence[dict[str, Any]],
    foreground_summary: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Path]:
    docs = {
        "README.md": _readme(historical, ablation, statistical, svc_summary, sensitivity, foreground_summary),
        "ieee_corrected_report.md": _ieee_report(historical, ablation, statistical, svc_summary, sensitivity, foreground_summary, manifest),
        "correction_summary.md": _correction_summary(historical, statistical, svc_summary, sensitivity),
        "task_descriptor_ablation.md": _table_report("Task Descriptor Ablation", ablation["task_descriptor"]),
        "modeling_ablation.md": _table_report("Modeling Ablation", ablation["modeling"]),
        "fusion_ablation.md": _table_report("Fusion Ablation", ablation["fusion"]),
        "statistical_comparison.md": _statistical_report(statistical),
        "svc_integrity_audit.md": _svc_report(svc_summary),
        "svc_sensitivity_analysis.md": _table_report("SVC Sensitivity Analysis", sensitivity),
    }
    output = {}
    for name, markdown in docs.items():
        assert_report_not_raw_dump(markdown)
        output[name] = save_markdown(markdown, reports / name)
    return output


def _readme(historical, ablation, statistical, svc_summary, sensitivity, foreground_summary) -> str:
    return f"""# Corrected LBP SVM V2 Results

This corrected namespace preserves GH-8 and GH-9 outputs and writes all new
artifacts under `lbp_svm_v2_corrected`.

Key corrections:

- Historical GH-8 references are separated from rerun baselines.
- Grayscale GH-8 Macro F1 is `0.48327547518507885`, not `0.5158`.
- RGB Channel GH-8 Macro F1 is `0.5158477993296552`.
- Missing or unavailable experiments use explicit statuses and null metrics.
- Task-level and subject-level ablations are separate.
- Paired statistics use aligned OOF predictions only.

Foreground mask status: {foreground_summary.get('status')}.

SVC audit: {svc_summary.get('total_files')} files, {svc_summary.get('inconsistent_files')} inconsistent.
"""


def _ieee_report(historical, ablation, statistical, svc_summary, sensitivity, foreground_summary, manifest) -> str:
    best_task = _best_completed(ablation["task_descriptor"])
    best_subject = _best_completed(ablation["fusion"])
    return f"""# IEEE Corrected Report

## Correction Scope

This report corrects baseline labeling, ablation structure, foreground-mask
validation, PaHaW SVC integrity, sensitivity analysis, and paired statistical
comparison for the exploratory LBP minimap study.

## Historical GH-8 References

Historical values are descriptive and not inserted into V2 ablations:

| Reference | Level | Macro F1 |
|---|---|---:|
| GH-8 E1 Grayscale Linear | task | 0.4833 |
| GH-8 E2 RGB Channel Linear | task | 0.5158 |
| GH-8 E4 Multiscale RBF Majority | subject | 0.5502 |

## Corrected Experimental Protocol

The corrected run uses subject-grouped outer splits. GH-8 and GH-9 outputs are
preserved. Corrected outputs use `lbp_svm_v2_corrected`.

## Controlled Ablation

Task-level descriptor, modeling, and subject-level fusion ablations are written
as separate tables. Results absent from a run are marked as N/A, never zero.

Best task-level corrected row:

{_markdown_table([best_task] if best_task else [])}

Best subject-level corrected row:

{_markdown_table([best_subject] if best_subject else [])}

## Foreground Mask Validation

Foreground masks were evaluated with thresholds 245, 250, and 253 and dilation
radii 0, 1, and 2.

{_dict_to_bullets(foreground_summary)}

## Task-Specific Results

Task-level predictions are compared only with task-level predictions aligned by
repeat, fold, subject, and task.

## Subject-Level Fusion

Subject-level fusion uses the same task-level OOF predictions and is evaluated
separately from task-level ablations.

## PaHaW SVC Integrity Audit

Total files: {svc_summary.get('total_files')}. Inconsistent files:
{svc_summary.get('inconsistent_files')}. Max absolute mismatch:
{svc_summary.get('max_mismatch_absolute')}.

## Sensitivity Analysis

{_markdown_table(sensitivity)}

## Statistical Comparison

Historical comparison is descriptive. Paired tests are run only for aligned OOF
predictions.

{_dict_to_bullets(statistical)}

## Encoding Fidelity

Encoding fidelity remains covered by the V2 audit; this corrected report focuses
on evaluation and data-integrity corrections.

## Results

The corrected results should be interpreted as exploratory computational
classification support, not diagnosis.

## Discussion

No improvement should be claimed when the confidence interval includes zero or
the paired p-value does not support the difference.

## Threats to Validity

The dataset is small and split sensitivity remains important.

## Reproducibility

Manifest checksum of splits: {manifest.get('split_checksum')}.

## Recommended Next Experiment

Run the corrected script in full mode with more repeats only after confirming
that the moderate corrected protocol is stable.
"""


def _correction_summary(historical, statistical, svc_summary, sensitivity) -> str:
    return f"""# Correction Summary

Historical GH-8 baselines were corrected and separated from rerun baselines.

Statistical comparison:

{_dict_to_bullets(statistical)}

SVC integrity:

- Total files: {svc_summary.get('total_files')}
- Inconsistent files: {svc_summary.get('inconsistent_files')}

Sensitivity:

{_markdown_table(sensitivity)}
"""


def _table_report(title: str, rows: Sequence[dict[str, Any]]) -> str:
    return f"# {title}\n\n{_markdown_table(rows)}\n"


def _statistical_report(statistical: dict[str, Any]) -> str:
    return f"# Statistical Comparison\n\n{_dict_to_bullets(statistical)}\n"


def _svc_report(summary: dict[str, Any]) -> str:
    affected = summary.get("affected_files", [])
    return f"""# SVC Integrity Audit

- Total files: {summary.get('total_files')}
- Valid files: {summary.get('valid_files')}
- Inconsistent files: {summary.get('inconsistent_files')}
- Files with mismatched declared counts: {summary.get('declared_count_mismatch_files')}
- Files with malformed rows: {summary.get('malformed_row_files')}
- Max mismatch absolute: {summary.get('max_mismatch_absolute')}
- Max mismatch percentage: {markdown_value(summary.get('max_mismatch_percentage'))}

## Affected Files

{_markdown_table(affected)}
"""


def _markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return "N/A"
    keys = list(rows[0].keys())
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(markdown_value(row.get(key)) for key in keys) + " |")
    return "\n".join(lines)


def _dict_to_bullets(data: dict[str, Any], prefix: str = "") -> str:
    lines = []
    for key, value in data.items():
        if isinstance(value, dict):
            lines.append(f"- {prefix}{key}:")
            lines.append(_dict_to_bullets(value, prefix="  "))
        elif isinstance(value, list):
            lines.append(f"- {prefix}{key}:")
            if not value:
                lines.append(f"  - {prefix}N/A")
            else:
                for item in value:
                    if isinstance(item, dict):
                        lines.append(_dict_to_bullets(item, prefix=f"{prefix}  "))
                    else:
                        lines.append(f"  - {prefix}{markdown_value(item)}")
        else:
            lines.append(f"- {prefix}{key}: {markdown_value(value)}")
    return "\n".join(lines)


def _export_prediction_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "repeat", "outer_fold", "subject_id", "task_id", "method_id", "level",
        "descriptor", "classifier", "y_true", "y_pred", "probability_pd",
        "ensemble_strategy", "selected_tasks", "selected_threshold",
        "inner_task_macro_f1", "task_weight", "fold_top_tasks", "status",
    ]
    return [{field: row.get(field, "") for field in fields} for row in rows]


def _manifest(
    *,
    config: CorrectionRunConfig,
    split_checksum: str,
    command: str,
    started: float,
    duration_seconds: float,
    samples: Sequence[MinimapSample],
    generated: dict[str, Path],
    warnings: Sequence[str],
) -> dict[str, Any]:
    return {
        "github_issue": config.issue_id,
        "issue_url": config.issue_url,
        "branch": _git_value("git branch --show-current"),
        "git_commit": _git_value("git rev-parse HEAD"),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": command,
        "python_version": sys.version,
        "platform": platform.platform(),
        "seed": config.random_seed,
        "outer_folds": config.outer_folds,
        "inner_folds": config.inner_folds,
        "repeats": config.repeats,
        "tasks": list(config.tasks),
        "split_checksum": split_checksum,
        "input_checksum": _checksum_json([str(sample.path) for sample in samples]),
        "mode": config.mode,
        "duration_seconds": duration_seconds,
        "generated_files": {key: str(value) for key, value in generated.items()},
        "warnings": list(warnings),
    }


def _checksum_json(data: Any) -> str:
    payload = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_value(command: str) -> str:
    import subprocess

    try:
        result = subprocess.run(command.split(), capture_output=True, text=True, check=False)
    except OSError:
        return "unavailable"
    return result.stdout.strip() or "unavailable"
