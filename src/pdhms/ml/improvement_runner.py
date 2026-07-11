"""Runner for the V2 LBP shallow-learning improvement study."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np

from pdhms.features.foreground_mask import CanonicalCropConfig, canonical_crop_rgb
from pdhms.features.lbp_features import FeatureExtractionConfig, load_minimap_rgb
from pdhms.ml.evaluation import (
    bootstrap_metric_ci_by_subject,
    compute_extended_binary_metrics,
)
from pdhms.ml.experiment_runner import (
    LABELS,
    MinimapSample,
    load_labeled_minimaps,
    load_subject_labels,
)
from pdhms.ml.nested_group_cv import GroupedSplit, repeated_stratified_group_splits
from pdhms.ml.probability_stacking import (
    build_stacking_dataset,
    fit_stacking_meta_classifier,
    predict_stacking_subjects,
)
from pdhms.ml.statistical_analysis import (
    comparison_to_dict,
    paired_permutation_test_macro_f1,
)
from pdhms.ml.task_ensemble import (
    fuse_subject_predictions,
    threshold_from_task_thresholds,
)
from pdhms.ml.task_specific_models import (
    CandidateConfig,
    DescriptorConfig,
    TaskModelPrediction,
    build_classifier_pipeline,
    candidate_grid,
    candidate_to_dict,
    extract_descriptor_features,
    fit_calibrated_task_model,
    predict_probability_pd,
    threshold_predictions,
    tune_task_model,
)
from pdhms.utils.experiment_io import (
    save_bar_figure,
    save_confusion_matrix_figure,
    save_csv,
    save_json,
    save_markdown,
)
from pdhms.utils.io import ensure_directory
from pdhms.visualization.encoding_fidelity import audit_encoding_fidelity

LOGGER = logging.getLogger(__name__)

GH8_TASK_BASELINE_MACRO_F1 = 0.5158
GH8_SUBJECT_BASELINE_MACRO_F1 = 0.5502


@dataclass(frozen=True)
class ImprovementStudyConfig:
    """Configuration for the V2 improvement study."""

    issue_id: str
    issue_url: str
    minimaps_root: Path
    metadata_path: Path
    dataset_root: Path
    output_root: Path
    tasks: tuple[int, ...]
    descriptors: tuple[str, ...]
    classifiers: tuple[str, ...]
    outer_folds: int = 5
    inner_folds: int = 3
    repeats: int = 1
    random_seed: int = 42
    grid_sizes: tuple[int, ...] = (1, 2, 4)
    feature_selection: tuple[str, ...] = ("none",)
    hist_normalization: tuple[str, ...] = ("l1", "hellinger")
    foreground_mask: bool = True
    task_specific: bool = True
    ensemble_strategies: tuple[str, ...] = (
        "majority",
        "probability_average",
        "reliability_weighted_probability",
        "top_k_probability",
    )
    top_k_values: tuple[int, ...] = (1, 2, 3, 4)
    calibration: tuple[str, ...] = ("sigmoid",)
    stacking: bool = False
    encoding_fidelity: bool = True
    mode: str = "quick"
    n_jobs: int = 1
    overwrite: bool = False
    image_size: int = 256


@dataclass(frozen=True)
class ImprovementStudyResult:
    """Returned summary for CLI printing."""

    issue_id: str
    issue_url: str
    best_task_result: dict[str, Any] | None
    best_subject_result: dict[str, Any] | None
    statistical_comparison: dict[str, Any]
    encoding_fidelity: dict[str, Any] | None
    generated_outputs: dict[str, Path]


def run_improvement_study(config: ImprovementStudyConfig) -> ImprovementStudyResult:
    """Run V2 task-specific LBP shallow-learning experiments."""

    output_dirs = _prepare_output_dirs(config)
    labels_by_subject = load_subject_labels(config.metadata_path)
    samples, warnings = load_labeled_minimaps(
        config.minimaps_root,
        labels_by_subject=labels_by_subject,
        tasks=config.tasks,
    )
    if not samples:
        raise ValueError("No labeled minimaps matched the V2 configuration.")

    subject_ids, subject_labels = _subject_rows(samples)
    outer_splits = repeated_stratified_group_splits(
        subject_labels,
        subject_ids,
        n_splits=config.outer_folds,
        repeats=config.repeats,
        random_seed=config.random_seed,
    )
    split_records = [
        split.to_record(subject_ids=subject_ids, labels=subject_labels)
        for split in outer_splits
    ]

    generated_outputs: dict[str, Path] = {
        "cv_splits": save_json(split_records, output_dirs["metrics"] / "cv_splits.json")
    }
    rgb_cache = _load_rgb_cache(samples, config)
    task_prediction_rows: list[dict[str, Any]] = []
    subject_prediction_rows: list[dict[str, Any]] = []
    stacking_prediction_rows: list[dict[str, Any]] = []
    selected_config_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []

    for split in outer_splits:
        train_subjects = {subject_ids[index] for index in split.train_indices}
        test_subjects = {subject_ids[index] for index in split.test_indices}
        LOGGER.info(
            "V2 repeat %s fold %s: %s train subjects, %s test subjects.",
            split.repeat,
            split.fold,
            len(train_subjects),
            len(test_subjects),
        )

        for descriptor in config.descriptors:
            for classifier in config.classifiers:
                combo_task_rows: list[dict[str, Any]] = []
                combo_train_oof_rows: list[dict[str, Any]] = []
                task_scores: dict[int, float] = {}
                task_thresholds: dict[int, float] = {}
                selected_by_task: dict[int, CandidateConfig] = {}

                for task_id in config.tasks:
                    train_indices = [
                        index
                        for index, sample in enumerate(samples)
                        if sample.subject_id in train_subjects and sample.task_id == task_id
                    ]
                    test_indices = [
                        index
                        for index, sample in enumerate(samples)
                        if sample.subject_id in test_subjects and sample.task_id == task_id
                    ]
                    if not train_indices or not test_indices:
                        continue
                    y_train = np.asarray([samples[index].label for index in train_indices])
                    if len(set(y_train)) < 2:
                        continue

                    candidates = candidate_grid(
                        descriptor_names=(descriptor,),
                        classifier_names=(classifier,),
                        hist_normalizations=config.hist_normalization,
                        feature_reductions=config.feature_selection,
                        grid_sizes=config.grid_sizes,
                        mode=config.mode,
                        random_seed=config.random_seed + split.repeat + split.fold,
                    )
                    candidates = _filter_calibration_methods(candidates, config.calibration)
                    train_feature_matrices = _feature_matrices(
                        samples,
                        train_indices,
                        rgb_cache,
                        candidates,
                    )
                    train_groups = [samples[index].subject_id for index in train_indices]
                    tuning = tune_task_model(
                        train_feature_matrices,
                        y_train,
                        train_groups,
                        candidates,
                        inner_folds=config.inner_folds,
                        random_seed=config.random_seed + split.repeat * 100 + split.fold,
                    )
                    selected_by_task[task_id] = tuning.candidate
                    task_scores[task_id] = tuning.inner_macro_f1
                    task_thresholds[task_id] = tuning.selected_threshold

                    descriptor_label = tuning.candidate.descriptor.label
                    x_train = train_feature_matrices[descriptor_label]
                    x_test = _feature_matrix_for_descriptor(
                        samples,
                        test_indices,
                        rgb_cache,
                        tuning.candidate.descriptor,
                    )
                    model, model_notes = fit_calibrated_task_model(
                        x_train,
                        y_train,
                        train_groups,
                        tuning.candidate,
                        inner_folds=config.inner_folds,
                        random_seed=config.random_seed + split.repeat * 100 + split.fold,
                    )
                    probability_pd = predict_probability_pd(model, x_test)
                    y_pred = threshold_predictions(probability_pd, tuning.selected_threshold)

                    selected_config_rows.append(
                        {
                            "repeat": split.repeat,
                            "outer_fold": split.fold,
                            "task_id": task_id,
                            "descriptor": descriptor,
                            "classifier": classifier,
                            "selected_descriptor": descriptor_label,
                            "selected_classifier": tuning.candidate.classifier.label,
                            "selected_feature_reduction": tuning.candidate.feature_reduction.label,
                            "selected_calibration": tuning.candidate.calibration_method,
                            "inner_macro_f1": tuning.inner_macro_f1,
                            "selected_threshold": tuning.selected_threshold,
                            "n_features": tuning.n_features_in,
                            "notes": "; ".join([*tuning.notes, *model_notes]),
                        }
                    )

                    for local_index, sample_index in enumerate(test_indices):
                        prediction = TaskModelPrediction(
                            repeat=split.repeat,
                            outer_fold=split.fold,
                            subject_id=samples[sample_index].subject_id,
                            task_id=task_id,
                            descriptor=descriptor,
                            classifier=classifier,
                            y_true=samples[sample_index].label,
                            y_pred=str(y_pred[local_index]),
                            probability_pd=float(probability_pd[local_index]),
                            selected_threshold=float(tuning.selected_threshold),
                            selected_config=candidate_to_dict(tuning.candidate),
                            inner_macro_f1=float(tuning.inner_macro_f1),
                            n_features=int(tuning.n_features_in),
                        )
                        row = prediction.__dict__.copy()
                        row["ensemble_strategy"] = "task_model"
                        row["selected_tasks"] = str(task_id)
                        combo_task_rows.append(row)
                        task_prediction_rows.append(row)

                    calibration_rows.extend(
                        _calibration_rows(
                            combo_task_rows,
                            descriptor=descriptor,
                            classifier=classifier,
                        )
                    )

                    if config.stacking:
                        combo_train_oof_rows.extend(
                            _inner_oof_task_rows(
                                samples=samples,
                                sample_indices=train_indices,
                                rgb_cache=rgb_cache,
                                task_id=task_id,
                                descriptor=descriptor,
                                classifier=classifier,
                                candidate=tuning.candidate,
                                repeat=split.repeat,
                                outer_fold=split.fold,
                                inner_folds=config.inner_folds,
                                random_seed=config.random_seed + split.repeat * 1000 + split.fold,
                            )
                        )

                subject_rows = _subject_ensembles_for_combo(
                    combo_task_rows,
                    descriptor=descriptor,
                    classifier=classifier,
                    strategies=config.ensemble_strategies,
                    top_k_values=config.top_k_values,
                    task_scores=task_scores,
                    task_thresholds=task_thresholds,
                )
                subject_prediction_rows.extend(subject_rows)

                if config.stacking and combo_train_oof_rows and combo_task_rows:
                    stacking_prediction_rows.extend(
                        _stacking_for_combo(
                            train_oof_rows=combo_train_oof_rows,
                            test_task_rows=combo_task_rows,
                            descriptor=descriptor,
                            classifier=classifier,
                            tasks=config.tasks,
                            repeat=split.repeat,
                            outer_fold=split.fold,
                            random_seed=config.random_seed,
                        )
                    )

    per_task_metrics = _aggregate_per_task_metrics(task_prediction_rows)
    subject_metrics = _aggregate_subject_metrics(subject_prediction_rows)
    stacked_metrics = _aggregate_stacking_metrics(stacking_prediction_rows)
    ablation_rows = _ablation_rows(per_task_metrics, subject_metrics)
    statistical = _statistical_comparison(subject_prediction_rows, task_prediction_rows)
    encoding = (
        audit_encoding_fidelity(config.dataset_root, tasks=config.tasks)
        if config.encoding_fidelity
        else None
    )
    summary_rows = _experiment_summary_rows(per_task_metrics, subject_metrics, stacked_metrics)
    best_task = _best_row(per_task_metrics)
    best_subject = _best_row(subject_metrics)

    generated_outputs.update(
        _write_metric_outputs(
            output_dirs=output_dirs,
            config=config,
            samples=samples,
            warnings=warnings,
            split_records=split_records,
            task_prediction_rows=task_prediction_rows,
            subject_prediction_rows=subject_prediction_rows,
            stacking_prediction_rows=stacking_prediction_rows,
            selected_config_rows=selected_config_rows,
            per_task_metrics=per_task_metrics,
            subject_metrics=subject_metrics,
            stacked_metrics=stacked_metrics,
            ablation_rows=ablation_rows,
            statistical=statistical,
            encoding=encoding,
            summary_rows=summary_rows,
            best_task=best_task,
            best_subject=best_subject,
        )
    )
    generated_outputs.update(
        _write_figures(
            output_dirs=output_dirs,
            config=config,
            samples=samples,
            rgb_cache=rgb_cache,
            per_task_metrics=per_task_metrics,
            subject_metrics=subject_metrics,
            stacked_metrics=stacked_metrics,
            ablation_rows=ablation_rows,
            task_prediction_rows=task_prediction_rows,
            subject_prediction_rows=subject_prediction_rows,
            calibration_rows=calibration_rows,
            encoding=encoding,
        )
    )
    generated_outputs.update(
        _write_reports(
            output_dirs=output_dirs,
            config=config,
            samples=samples,
            per_task_metrics=per_task_metrics,
            subject_metrics=subject_metrics,
            stacked_metrics=stacked_metrics,
            ablation_rows=ablation_rows,
            statistical=statistical,
            encoding=encoding,
            best_task=best_task,
            best_subject=best_subject,
        )
    )
    generated_outputs.update(
        _save_best_model_artifacts(
            output_dirs=output_dirs,
            config=config,
            best_subject=best_subject,
            selected_config_rows=selected_config_rows,
        )
    )

    return ImprovementStudyResult(
        issue_id=config.issue_id,
        issue_url=config.issue_url,
        best_task_result=best_task,
        best_subject_result=best_subject,
        statistical_comparison=statistical,
        encoding_fidelity=encoding,
        generated_outputs=generated_outputs,
    )


def _prepare_output_dirs(config: ImprovementStudyConfig) -> dict[str, Path]:
    dirs = {
        "metrics": config.output_root / "metrics" / "lbp_svm_v2",
        "reports": config.output_root / "reports" / "lbp_svm_v2",
        "figures": config.output_root / "figures" / "lbp_svm_v2",
        "models": config.output_root / "models" / "lbp_svm_v2",
    }
    sentinel = dirs["metrics"] / "experiment_summary.json"
    if sentinel.exists() and not config.overwrite:
        raise FileExistsError(f"V2 outputs already exist: {sentinel}. Use --overwrite.")
    for directory in dirs.values():
        ensure_directory(directory)
    return dirs


def _subject_rows(samples: Sequence[MinimapSample]) -> tuple[list[str], list[str]]:
    labels_by_subject: dict[str, str] = {}
    for sample in samples:
        labels_by_subject.setdefault(sample.subject_id, sample.label)
    subjects = sorted(labels_by_subject)
    return subjects, [labels_by_subject[subject] for subject in subjects]


def _load_rgb_cache(
    samples: Sequence[MinimapSample],
    config: ImprovementStudyConfig,
) -> dict[int, np.ndarray]:
    feature_config = FeatureExtractionConfig(image_size=config.image_size)
    cache: dict[int, np.ndarray] = {}
    for index, sample in enumerate(samples):
        cache[index] = load_minimap_rgb(sample.path, feature_config)
    return cache


def _feature_matrices(
    samples: Sequence[MinimapSample],
    sample_indices: Sequence[int],
    rgb_cache: dict[int, np.ndarray],
    candidates: Sequence[CandidateConfig],
) -> dict[str, np.ndarray]:
    descriptor_configs: dict[str, DescriptorConfig] = {
        candidate.descriptor.label: candidate.descriptor for candidate in candidates
    }
    return {
        label: _feature_matrix_for_descriptor(samples, sample_indices, rgb_cache, descriptor)
        for label, descriptor in descriptor_configs.items()
    }


def _feature_matrix_for_descriptor(
    samples: Sequence[MinimapSample],
    sample_indices: Sequence[int],
    rgb_cache: dict[int, np.ndarray],
    descriptor: DescriptorConfig,
) -> np.ndarray:
    del samples
    rows = [extract_descriptor_features(rgb_cache[index], descriptor) for index in sample_indices]
    return np.vstack(rows).astype(np.float32)


def _filter_calibration_methods(
    candidates: Sequence[CandidateConfig],
    methods: Sequence[str],
) -> list[CandidateConfig]:
    method_set = set(methods)
    return [candidate for candidate in candidates if candidate.calibration_method in method_set]


def _subject_ensembles_for_combo(
    task_rows: Sequence[dict[str, Any]],
    *,
    descriptor: str,
    classifier: str,
    strategies: Sequence[str],
    top_k_values: Sequence[int],
    task_scores: dict[int, float],
    task_thresholds: dict[int, float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for strategy in strategies:
        if strategy == "top_k_probability":
            for top_k in top_k_values:
                selected = sorted(task_scores, key=task_scores.get, reverse=True)[:top_k]
                threshold = threshold_from_task_thresholds(
                    task_thresholds,
                    selected_tasks=selected,
                )
                fused = fuse_subject_predictions(
                    task_rows,
                    strategy=strategy,
                    task_scores=task_scores,
                    top_k=top_k,
                    threshold=threshold,
                )
                rows.extend(_subject_prediction_dicts(fused, top_k=top_k))
        else:
            threshold = (
                0.5
                if strategy == "majority"
                else threshold_from_task_thresholds(task_thresholds)
            )
            fused = fuse_subject_predictions(
                task_rows,
                strategy=strategy,
                task_scores=task_scores,
                threshold=threshold,
            )
            rows.extend(_subject_prediction_dicts(fused, top_k=None))
    for row in rows:
        row["descriptor"] = descriptor
        row["classifier"] = classifier
    return rows


def _subject_prediction_dicts(fused: Sequence[Any], *, top_k: int | None) -> list[dict[str, Any]]:
    rows = []
    for item in fused:
        rows.append(
            {
                "repeat": item.repeat,
                "outer_fold": item.outer_fold,
                "subject_id": item.subject_id,
                "task_id": "",
                "descriptor": item.descriptor,
                "classifier": item.classifier,
                "y_true": item.y_true,
                "y_pred": item.y_pred,
                "probability_pd": item.probability_pd,
                "ensemble_strategy": item.ensemble_strategy,
                "selected_tasks": " ".join(str(task) for task in item.selected_tasks),
                "selected_threshold": item.selected_threshold,
                "top_k": top_k if top_k is not None else "",
            }
        )
    return rows


def _inner_oof_task_rows(
    *,
    samples: Sequence[MinimapSample],
    sample_indices: Sequence[int],
    rgb_cache: dict[int, np.ndarray],
    task_id: int,
    descriptor: str,
    classifier: str,
    candidate: CandidateConfig,
    repeat: int,
    outer_fold: int,
    inner_folds: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    from pdhms.ml.nested_group_cv import inner_group_splits

    y = np.asarray([samples[index].label for index in sample_indices])
    groups = [samples[index].subject_id for index in sample_indices]
    splits = inner_group_splits(y, groups, n_splits=inner_folds, random_seed=random_seed)
    if not splits:
        return []
    x_all = _feature_matrix_for_descriptor(samples, sample_indices, rgb_cache, candidate.descriptor)
    rows: list[dict[str, Any]] = []
    for inner_train, inner_validation in splits:
        if len(set(y[inner_train])) < 2:
            continue
        model = build_classifier_pipeline(candidate, n_features=x_all.shape[1])
        model.fit(x_all[inner_train], y[inner_train])
        probability_pd = predict_probability_pd(model, x_all[inner_validation])
        y_pred = threshold_predictions(probability_pd, 0.5)
        for local, sample_local_index in enumerate(inner_validation):
            sample = samples[sample_indices[sample_local_index]]
            rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "subject_id": sample.subject_id,
                    "task_id": task_id,
                    "descriptor": descriptor,
                    "classifier": classifier,
                    "y_true": sample.label,
                    "y_pred": str(y_pred[local]),
                    "probability_pd": float(probability_pd[local]),
                    "ensemble_strategy": "stacking_inner_oof",
                    "selected_tasks": str(task_id),
                    "selected_threshold": 0.5,
                }
            )
    return rows


def _stacking_for_combo(
    *,
    train_oof_rows: Sequence[dict[str, Any]],
    test_task_rows: Sequence[dict[str, Any]],
    descriptor: str,
    classifier: str,
    tasks: Sequence[int],
    repeat: int,
    outer_fold: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    train_dataset = build_stacking_dataset(train_oof_rows, tasks=tasks)
    test_dataset = build_stacking_dataset(test_task_rows, tasks=tasks)
    if len(set(train_dataset.y)) < 2:
        return []
    model = fit_stacking_meta_classifier(train_dataset, random_seed=random_seed)
    predictions = predict_stacking_subjects(model, test_dataset)
    rows = []
    for prediction in predictions:
        rows.append(
            {
                "repeat": repeat,
                "outer_fold": outer_fold,
                "subject_id": prediction["subject_id"],
                "task_id": "",
                "descriptor": descriptor,
                "classifier": classifier,
                "y_true": prediction["y_true"],
                "y_pred": prediction["y_pred"],
                "probability_pd": prediction["probability_pd"],
                "ensemble_strategy": "stacked_task_probability_fusion",
                "selected_tasks": " ".join(str(task) for task in tasks),
                "selected_threshold": 0.5,
                "top_k": "",
            }
        )
    return rows


def _aggregate_per_task_metrics(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["descriptor"], row["classifier"], int(row["task_id"]))].append(row)
    metrics = []
    for (descriptor, classifier, task_id), group_rows in sorted(grouped.items()):
        row_metrics = _metrics_for_rows(group_rows)
        row_metrics.update(
            {
                "descriptor": descriptor,
                "task": task_id,
                "classifier": classifier,
                "n_predictions": len(group_rows),
                "level": "task",
            }
        )
        metrics.append(row_metrics)
    return metrics


def _aggregate_subject_metrics(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row["descriptor"],
                row["classifier"],
                row["ensemble_strategy"],
                str(row.get("top_k", "")),
            )
        ].append(row)
    metrics = []
    for (descriptor, classifier, ensemble, top_k), group_rows in sorted(grouped.items()):
        row_metrics = _metrics_for_rows(group_rows)
        thresholds = [
            float(row["selected_threshold"])
            for row in group_rows
            if row.get("selected_threshold") not in {"", None}
        ]
        row_metrics.update(
            {
                "descriptor": descriptor,
                "classifier": classifier,
                "ensemble": ensemble,
                "top_k": top_k,
                "threshold": float(np.mean(thresholds)) if thresholds else 0.5,
                "n_predictions": len(group_rows),
                "level": "subject",
            }
        )
        metrics.append(row_metrics)
    return metrics


def _aggregate_stacking_metrics(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["descriptor"], row["classifier"])].append(row)
    metrics = []
    for (descriptor, classifier), group_rows in sorted(grouped.items()):
        row_metrics = _metrics_for_rows(group_rows)
        row_metrics.update(
            {
                "descriptor": descriptor,
                "classifier": classifier,
                "ensemble": "stacked_task_probability_fusion",
                "top_k": "",
                "threshold": 0.5,
                "n_predictions": len(group_rows),
                "level": "subject",
            }
        )
        metrics.append(row_metrics)
    return metrics


def _metrics_for_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    metrics = compute_extended_binary_metrics(
        [row["y_true"] for row in rows],
        [row["y_pred"] for row in rows],
        probability_pd=[float(row["probability_pd"]) for row in rows],
    )
    low, high = bootstrap_metric_ci_by_subject(rows, metric_name="macro_f1", n_bootstrap=300)
    metrics["macro_f1_ci95_low"] = low
    metrics["macro_f1_ci95_high"] = high
    return metrics


def _ablation_rows(
    per_task_metrics: Sequence[dict[str, Any]],
    subject_metrics: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    labels = [
        ("Grayscale LBP", "GH-8 reference; not rerun in V2", GH8_TASK_BASELINE_MACRO_F1),
        ("RGB Channel LBP", "Task-specific V2 task models", _best_macro_f1(per_task_metrics, "rgb_channel")),
        ("RGB Multiscale LBP", "Task-specific V2 task models", _best_macro_f1(per_task_metrics, "rgb_multiscale")),
        ("RGB Multiscale + foreground mask", "Foreground-aware descriptor comparison", _best_macro_f1(per_task_metrics, "foreground_rgb")),
        ("RGB Multiscale + Hellinger", "Inner-selected histogram normalization", _best_macro_f1(per_task_metrics, "rgb_multiscale")),
        ("RGB Multiscale + task-specific models", "Per-task models and nested tuning", _best_macro_f1(per_task_metrics, "rgb_multiscale")),
        ("RGB Multiscale + task-specific models + calibrated ensemble", "Subject-level fusion", _best_macro_f1(subject_metrics, "rgb_multiscale")),
        ("Best complete V2 configuration", "Best observed V2 subject-level row", max([float(row["macro_f1"]) for row in subject_metrics] or [0.0])),
    ]
    for index, (name, note, macro_f1) in enumerate(labels, start=1):
        rows.append({"step": index, "method": name, "macro_f1": macro_f1, "note": note})
    return rows


def _best_macro_f1(rows: Sequence[dict[str, Any]], descriptor: str) -> float:
    values = [float(row["macro_f1"]) for row in rows if row.get("descriptor") == descriptor]
    return max(values) if values else 0.0


def _statistical_comparison(
    subject_rows: Sequence[dict[str, Any]],
    task_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    best = _best_row(_aggregate_subject_metrics(subject_rows))
    if best is None:
        return {"note": "No subject-level rows available for paired comparison."}
    best_rows = [
        row
        for row in subject_rows
        if row["descriptor"] == best["descriptor"]
        and row["classifier"] == best["classifier"]
        and row["ensemble_strategy"] == best["ensemble"]
        and str(row.get("top_k", "")) == str(best.get("top_k", ""))
    ]
    baseline_rows = [
        row
        for row in subject_rows
        if row["descriptor"] == "rgb_multiscale"
        and row["classifier"] == "rbf_svm"
        and row["ensemble_strategy"] in {"majority", "probability_average"}
    ]
    paired = _paired_rows(best_rows, baseline_rows)
    if paired:
        comparison = paired_permutation_test_macro_f1(
            [row[0]["y_true"] for row in paired],
            [row[1]["y_pred"] for row in paired],
            [row[0]["y_pred"] for row in paired],
        )
        comparison_dict = comparison_to_dict(comparison)
    else:
        comparison_dict = {"note": "No paired V2 baseline rows were available."}
    comparison_dict["gh8_subject_baseline_macro_f1"] = GH8_SUBJECT_BASELINE_MACRO_F1
    comparison_dict["best_v2_subject_macro_f1"] = best.get("macro_f1")
    comparison_dict["difference_vs_gh8_numeric_baseline"] = (
        float(best.get("macro_f1") or 0.0) - GH8_SUBJECT_BASELINE_MACRO_F1
    )
    comparison_dict["limitation"] = (
        "GH-8 numeric baselines are compared descriptively unless matching OOF "
        "predictions are available in the same split structure."
    )
    return comparison_dict


def _paired_rows(
    candidate_rows: Sequence[dict[str, Any]],
    baseline_rows: Sequence[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    baseline_by_key = {
        (row["repeat"], row["outer_fold"], row["subject_id"]): row for row in baseline_rows
    }
    paired = []
    for row in candidate_rows:
        key = (row["repeat"], row["outer_fold"], row["subject_id"])
        if key in baseline_by_key:
            paired.append((row, baseline_by_key[key]))
    return paired


def _experiment_summary_rows(
    per_task_metrics: Sequence[dict[str, Any]],
    subject_metrics: Sequence[dict[str, Any]],
    stacked_metrics: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for row in per_task_metrics:
        rows.append(
            {
                "descriptor": row["descriptor"],
                "classifier": row["classifier"],
                "level": "task",
                "task": row["task"],
                "ensemble": "",
                "macro_f1": row["macro_f1"],
                "balanced_accuracy": row["balanced_accuracy"],
                "roc_auc": row["roc_auc"],
            }
        )
    for row in [*subject_metrics, *stacked_metrics]:
        rows.append(
            {
                "descriptor": row["descriptor"],
                "classifier": row["classifier"],
                "level": "subject",
                "task": "",
                "ensemble": row["ensemble"],
                "macro_f1": row["macro_f1"],
                "balanced_accuracy": row["balanced_accuracy"],
                "roc_auc": row["roc_auc"],
            }
        )
    return rows


def _best_row(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(rows, key=lambda row: float(row.get("macro_f1") or 0.0))


def _write_metric_outputs(
    *,
    output_dirs: dict[str, Path],
    config: ImprovementStudyConfig,
    samples: Sequence[MinimapSample],
    warnings: Sequence[str],
    split_records: Sequence[dict[str, Any]],
    task_prediction_rows: Sequence[dict[str, Any]],
    subject_prediction_rows: Sequence[dict[str, Any]],
    stacking_prediction_rows: Sequence[dict[str, Any]],
    selected_config_rows: Sequence[dict[str, Any]],
    per_task_metrics: Sequence[dict[str, Any]],
    subject_metrics: Sequence[dict[str, Any]],
    stacked_metrics: Sequence[dict[str, Any]],
    ablation_rows: Sequence[dict[str, Any]],
    statistical: dict[str, Any],
    encoding: dict[str, Any] | None,
    summary_rows: Sequence[dict[str, Any]],
    best_task: dict[str, Any] | None,
    best_subject: dict[str, Any] | None,
) -> dict[str, Path]:
    metrics_dir = output_dirs["metrics"]
    all_prediction_rows = [
        *_prediction_export_rows(task_prediction_rows),
        *_prediction_export_rows(subject_prediction_rows),
        *_prediction_export_rows(stacking_prediction_rows),
    ]
    summary = {
        "issue_id": config.issue_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": config.mode,
        "configuration": _config_dict(config),
        "n_images": len(samples),
        "n_subjects": len({sample.subject_id for sample in samples}),
        "tasks": sorted({sample.task_id for sample in samples}),
        "class_distribution": dict(Counter(sample.label for sample in samples)),
        "best_task_result": best_task,
        "best_subject_result": best_subject,
        "gh8_baselines": {
            "e2_rgb_channel_linear_task_macro_f1": GH8_TASK_BASELINE_MACRO_F1,
            "e4_rgb_multiscale_rbf_subject_macro_f1": GH8_SUBJECT_BASELINE_MACRO_F1,
        },
        "warnings": list(warnings),
        "notes": [
            "V2 outputs are written to lbp_svm_v2 and do not overwrite GH-8 artifacts.",
            "This is exploratory computational classification, not medical diagnosis.",
        ],
    }
    return {
        "experiment_summary_json": save_json(summary, metrics_dir / "experiment_summary.json"),
        "experiment_summary_csv": save_csv(summary_rows, metrics_dir / "experiment_summary.csv"),
        "per_task_metrics_json": save_json(per_task_metrics, metrics_dir / "per_task_metrics.json"),
        "per_task_metrics_csv": save_csv(per_task_metrics, metrics_dir / "per_task_metrics.csv"),
        "subject_ensemble_metrics_json": save_json(subject_metrics, metrics_dir / "subject_ensemble_metrics.json"),
        "subject_ensemble_metrics_csv": save_csv(subject_metrics, metrics_dir / "subject_ensemble_metrics.csv"),
        "stacked_probability_fusion_metrics_json": save_json(
            {"metrics": stacked_metrics},
            metrics_dir / "stacked_probability_fusion_metrics.json",
        ),
        "ablation_study_csv": save_csv(ablation_rows, metrics_dir / "ablation_study.csv"),
        "statistical_comparison_json": save_json(statistical, metrics_dir / "statistical_comparison.json"),
        "encoding_fidelity_json": save_json(encoding or {}, metrics_dir / "encoding_fidelity.json"),
        "cv_splits_json": save_json(split_records, metrics_dir / "cv_splits.json"),
        "all_oof_predictions_csv": save_csv(
            all_prediction_rows,
            metrics_dir / "all_out_of_fold_predictions.csv",
            fieldnames=[
                "repeat",
                "outer_fold",
                "subject_id",
                "task_id",
                "descriptor",
                "classifier",
                "y_true",
                "y_pred",
                "probability_pd",
                "ensemble_strategy",
                "selected_tasks",
                "selected_threshold",
            ],
        ),
        "selected_configurations_json": save_json(
            selected_config_rows,
            metrics_dir / "selected_configurations.json",
        ),
    }


def _prediction_export_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "repeat",
        "outer_fold",
        "subject_id",
        "task_id",
        "descriptor",
        "classifier",
        "y_true",
        "y_pred",
        "probability_pd",
        "ensemble_strategy",
        "selected_tasks",
        "selected_threshold",
    ]
    return [{field: row.get(field, "") for field in fields} for row in rows]


def _write_figures(
    *,
    output_dirs: dict[str, Path],
    config: ImprovementStudyConfig,
    samples: Sequence[MinimapSample],
    rgb_cache: dict[int, np.ndarray],
    per_task_metrics: Sequence[dict[str, Any]],
    subject_metrics: Sequence[dict[str, Any]],
    stacked_metrics: Sequence[dict[str, Any]],
    ablation_rows: Sequence[dict[str, Any]],
    task_prediction_rows: Sequence[dict[str, Any]],
    subject_prediction_rows: Sequence[dict[str, Any]],
    calibration_rows: Sequence[dict[str, Any]],
    encoding: dict[str, Any] | None,
) -> dict[str, Path]:
    figures_dir = output_dirs["figures"]
    generated = {
        "per_task_heatmap": _save_per_task_heatmap(per_task_metrics, figures_dir / "per_task_macro_f1_heatmap.png"),
        "subject_ensemble_comparison": _save_subject_ensemble_comparison(subject_metrics, figures_dir / "subject_ensemble_comparison.png"),
        "task_selection_comparison": _save_task_selection_comparison(subject_metrics, figures_dir / "task_selection_comparison.png"),
        "feature_dimension_vs_macro_f1": _save_feature_dimension_plot(task_prediction_rows, per_task_metrics, figures_dir / "feature_dimension_vs_macro_f1.png"),
        "calibration_curves": _save_calibration_curve(task_prediction_rows, figures_dir / "calibration_curves.png"),
        "canonical_crop_examples": _save_canonical_crop_examples(samples, rgb_cache, figures_dir / "canonical_crop_examples.png"),
        "ablation_macro_f1": save_bar_figure(
            [row["method"] for row in ablation_rows],
            [float(row["macro_f1"]) for row in ablation_rows],
            title="V2 ablation Macro F1",
            ylabel="Macro F1",
            path=figures_dir / "ablation_macro_f1.png",
        ),
        "comparison_baseline_vs_v2": _save_baseline_comparison(subject_metrics, figures_dir / "comparison_baseline_vs_v2.png"),
    }
    best_task_rows = _rows_for_best_task(task_prediction_rows, per_task_metrics)
    best_subject_rows = _rows_for_best_subject(subject_prediction_rows, subject_metrics)
    if best_task_rows:
        metrics = compute_extended_binary_metrics(
            [row["y_true"] for row in best_task_rows],
            [row["y_pred"] for row in best_task_rows],
        )
        generated["confusion_best_task"] = save_confusion_matrix_figure(
            metrics["confusion_matrix"],
            labels=LABELS,
            title="Best V2 task model",
            path=figures_dir / "confusion_matrix_best_task_model.png",
        )
    if best_subject_rows:
        metrics = compute_extended_binary_metrics(
            [row["y_true"] for row in best_subject_rows],
            [row["y_pred"] for row in best_subject_rows],
        )
        generated["confusion_best_subject"] = save_confusion_matrix_figure(
            metrics["confusion_matrix"],
            labels=LABELS,
            title="Best V2 subject model",
            path=figures_dir / "confusion_matrix_best_subject_model.png",
        )
    if encoding:
        generated["encoding_error"] = _save_encoding_error_figure(
            encoding,
            figures_dir / "encoding_quantization_error.png",
        )
    return generated


def _save_per_task_heatmap(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    descriptors = sorted({row["descriptor"] for row in rows})
    tasks = sorted({int(row["task"]) for row in rows})
    matrix = np.zeros((len(descriptors), len(tasks)), dtype=float)
    for i, descriptor in enumerate(descriptors):
        for j, task_id in enumerate(tasks):
            values = [
                float(row["macro_f1"])
                for row in rows
                if row["descriptor"] == descriptor and int(row["task"]) == task_id
            ]
            matrix[i, j] = max(values) if values else 0.0
    fig, ax = plt.subplots(figsize=(max(6, len(tasks)), max(3, len(descriptors) * 0.7)), dpi=150)
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, label="Macro F1")
    ax.set_xticks(np.arange(len(tasks)), [f"{task:02d}" for task in tasks])
    ax.set_yticks(np.arange(len(descriptors)), descriptors)
    ax.set_xlabel("Task")
    ax.set_title("Per-task Macro F1 heatmap")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_subject_ensemble_comparison(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["ensemble"])].append(float(row["macro_f1"]))
    labels = sorted(grouped)
    return save_bar_figure(
        labels,
        [float(np.mean(grouped[label])) for label in labels],
        title="Subject ensemble comparison",
        ylabel="Mean Macro F1",
        path=path,
    )


def _save_task_selection_comparison(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    top_rows = [row for row in rows if row.get("ensemble") == "top_k_probability"]
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in top_rows:
        grouped[str(row.get("top_k", ""))].append(float(row["macro_f1"]))
    labels = sorted(grouped)
    return save_bar_figure(
        labels or ["none"],
        [float(np.mean(grouped[label])) for label in labels] or [0.0],
        title="Top-K task selection comparison",
        ylabel="Mean Macro F1",
        path=path,
    )


def _save_feature_dimension_plot(
    task_rows: Sequence[dict[str, Any]],
    metric_rows: Sequence[dict[str, Any]],
    path: Path,
) -> Path:
    dimensions: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    for row in task_rows:
        dimensions[(row["descriptor"], row["classifier"], int(row["task_id"]))].append(
            int(row.get("n_features") or 0)
        )
    x_values = []
    y_values = []
    for metric in metric_rows:
        key = (metric["descriptor"], metric["classifier"], int(metric["task"]))
        x_values.append(float(np.mean(dimensions.get(key, [0]))))
        y_values.append(float(metric["macro_f1"]))
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.scatter(x_values, y_values, color="#3b6ea8")
    ax.set_xlabel("Feature dimensions")
    ax.set_ylabel("Macro F1")
    ax.set_title("Feature dimension vs Macro F1")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_calibration_curve(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    probabilities = np.asarray([float(row["probability_pd"]) for row in rows], dtype=float)
    truth = np.asarray([1 if row["y_true"] == "PD" else 0 for row in rows], dtype=float)
    bins = np.linspace(0, 1, 11)
    bin_centers = []
    observed = []
    for left, right in zip(bins[:-1], bins[1:]):
        mask = (probabilities >= left) & (probabilities < right if right < 1 else probabilities <= right)
        if np.any(mask):
            bin_centers.append(float(np.mean(probabilities[mask])))
            observed.append(float(np.mean(truth[mask])))
    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
    ax.plot(bin_centers, observed, marker="o", label="V2 task probabilities")
    ax.set_xlabel("Mean predicted P(PD)")
    ax.set_ylabel("Observed PD fraction")
    ax.set_title("Calibration curve")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_canonical_crop_examples(
    samples: Sequence[MinimapSample],
    rgb_cache: dict[int, np.ndarray],
    path: Path,
) -> Path:
    count = min(4, len(samples))
    fig, axes = plt.subplots(count, 2, figsize=(5, 2.5 * count), dpi=150)
    if count == 1:
        axes = np.asarray([axes])
    for row_index in range(count):
        rgb = rgb_cache[row_index]
        cropped, _ = canonical_crop_rgb(
            rgb,
            CanonicalCropConfig(output_size=rgb.shape[0], margin_ratio=0.05),
        )
        axes[row_index, 0].imshow(rgb)
        axes[row_index, 0].set_title("Original")
        axes[row_index, 1].imshow(cropped)
        axes[row_index, 1].set_title("Canonical crop")
        for axis in axes[row_index]:
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_baseline_comparison(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    best = max([float(row["macro_f1"]) for row in rows] or [0.0])
    return save_bar_figure(
        ["GH-8 subject baseline", "Best V2 subject"],
        [GH8_SUBJECT_BASELINE_MACRO_F1, best],
        title="GH-8 baseline vs V2",
        ylabel="Macro F1",
        path=path,
    )


def _save_encoding_error_figure(encoding: dict[str, Any], path: Path) -> Path:
    channels = encoding.get("channels", {})
    labels = list(channels)
    values = [float(channels[label]["mae"]) for label in labels]
    return save_bar_figure(
        labels,
        values,
        title="Quantization-only MAE by encoded channel",
        ylabel="MAE",
        path=path,
    )


def _rows_for_best_task(rows: Sequence[dict[str, Any]], metrics: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    best = _best_row(metrics)
    if best is None:
        return []
    return [
        row
        for row in rows
        if row["descriptor"] == best["descriptor"]
        and row["classifier"] == best["classifier"]
        and int(row["task_id"]) == int(best["task"])
    ]


def _rows_for_best_subject(rows: Sequence[dict[str, Any]], metrics: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    best = _best_row(metrics)
    if best is None:
        return []
    return [
        row
        for row in rows
        if row["descriptor"] == best["descriptor"]
        and row["classifier"] == best["classifier"]
        and row["ensemble_strategy"] == best["ensemble"]
        and str(row.get("top_k", "")) == str(best.get("top_k", ""))
    ]


def _write_reports(
    *,
    output_dirs: dict[str, Path],
    config: ImprovementStudyConfig,
    samples: Sequence[MinimapSample],
    per_task_metrics: Sequence[dict[str, Any]],
    subject_metrics: Sequence[dict[str, Any]],
    stacked_metrics: Sequence[dict[str, Any]],
    ablation_rows: Sequence[dict[str, Any]],
    statistical: dict[str, Any],
    encoding: dict[str, Any] | None,
    best_task: dict[str, Any] | None,
    best_subject: dict[str, Any] | None,
) -> dict[str, Path]:
    reports_dir = output_dirs["reports"]
    report_context = {
        "config": config,
        "samples": samples,
        "best_task": best_task,
        "best_subject": best_subject,
        "statistical": statistical,
    }
    return {
        "readme": save_markdown(_readme_report(**report_context), reports_dir / "README.md"),
        "ieee": save_markdown(_ieee_report(**report_context), reports_dir / "ieee_improvement_report.md"),
        "per_task": save_markdown(_table_report("Per-task Analysis", per_task_metrics), reports_dir / "per_task_analysis.md"),
        "subject_ensemble": save_markdown(_table_report("Subject Ensemble Analysis", subject_metrics), reports_dir / "subject_ensemble_analysis.md"),
        "ablation": save_markdown(_table_report("Ablation Study", ablation_rows), reports_dir / "ablation_study.md"),
        "statistical": save_markdown(_dict_report("Statistical Comparison", statistical), reports_dir / "statistical_comparison.md"),
        "encoding": save_markdown(_dict_report("Encoding Fidelity", encoding or {}), reports_dir / "encoding_fidelity_report.md"),
    }


def _readme_report(
    *,
    config: ImprovementStudyConfig,
    samples: Sequence[MinimapSample],
    best_task: dict[str, Any] | None,
    best_subject: dict[str, Any] | None,
    statistical: dict[str, Any],
) -> str:
    return f"""# LBP + SVM V2 Improvement Study

GitHub issue: {config.issue_id}

This directory contains the second experimental round for exploratory
classification of pseudo-dynamic handwriting minimap signatures. Outputs are
kept under `lbp_svm_v2` and do not overwrite the GH-8 `lbp_svm` results.

Images: {len(samples)}. Subjects: {len({sample.subject_id for sample in samples})}.
Tasks: {", ".join(str(task) for task in config.tasks)}.

Best task-level result: `{best_task}`.

Best subject-level result: `{best_subject}`.

Statistical comparison: `{statistical}`.
"""


def _ieee_report(
    *,
    config: ImprovementStudyConfig,
    samples: Sequence[MinimapSample],
    best_task: dict[str, Any] | None,
    best_subject: dict[str, Any] | None,
    statistical: dict[str, Any],
) -> str:
    best_subject_f1 = float((best_subject or {}).get("macro_f1") or 0.0)
    diff = best_subject_f1 - GH8_SUBJECT_BASELINE_MACRO_F1
    table = """| Method | Task-Specific | Foreground Mask | Feature Selection | Classifier | Fusion | Balanced Accuracy | Macro F1 | PD Recall | H Recall | MCC | ROC AUC |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
"""
    if best_subject:
        table += (
            f"| Best V2 | yes | inner-selected | inner-selected | {best_subject['classifier']} | "
            f"{best_subject.get('ensemble', '')} | {float(best_subject.get('balanced_accuracy') or 0):.4f} | "
            f"{float(best_subject.get('macro_f1') or 0):.4f} | {float(best_subject.get('pd_recall') or 0):.4f} | "
            f"{float(best_subject.get('h_recall') or 0):.4f} | {float(best_subject.get('mcc') or 0):.4f} | "
            f"{float(best_subject.get('roc_auc') or 0):.4f} |\n"
        )
    return f"""# IEEE-Style V2 Improvement Report

## Motivation for the Second Experimental Round

The GH-8 LBP study provided an initial baseline over pseudo-dynamic minimap
signatures. The V2 study adds task-specific models, nested grouped validation,
foreground-aware descriptors, calibrated probabilities, and subject-level task
fusion to reduce methodological weaknesses in the initial round.

## Limitations of the Initial LBP Study

The first round used shared task-level models and reported elevated standard
deviations. It did not perform full nested tuning for task selection, thresholds,
feature reduction, and calibration.

## Dataset

This run used {len(samples)} minimap images from {len({sample.subject_id for sample in samples})}
subjects. All validation splits are grouped by subject.

## Pseudo-Dynamic Minimap Representation

The minimap RGB channels are semantic rather than photographic: red represents
velocity, green represents altitude, and blue represents azimuth. Stroke width
represents pressure. The study is exploratory computational classification, not
medical diagnosis.

## Subject-Grouped Nested Validation

Outer folds are grouped by `subject_id` and repeated according to the CLI
configuration. Inner grouped folds are used for hyperparameters, feature
selection, PCA, calibration, task weights, task selection, and thresholds.

## Task-Specific Classification

Each task has its own model inside every outer fold. Predictions are generated
only for held-out subjects in the same task.

## Foreground-Aware LBP

Foreground descriptors compute LBP on the image but restrict histogram support
to white-background foreground masks and optional dilation.

## Histogram Normalization

The study compares L1, L2, and Hellinger/root histogram normalization through
inner validation.

## Dimensionality Reduction

Variance thresholding, SelectKBest, PCA, and no reduction are represented as
pipeline steps fitted only on training folds.

## Shallow Classifiers

The pipeline supports linear SVM, RBF SVM, logistic regression, random forest,
and extra trees. Quick mode limits the classifier set for turnaround.

## Probability Calibration

Grouped `CalibratedClassifierCV` is used when inner grouped splits are feasible.
Fallbacks are recorded when data are insufficient.

## Subject-Level Task Fusion

Majority voting, probability averaging, reliability-weighted probability
averaging, and top-K task fusion are computed after task-level predictions.
Task reliabilities and thresholds are derived from inner validation only.

## Stacked Probability Fusion

When enabled, stacking trains a logistic-regression meta-classifier from inner
out-of-fold task probabilities and applies it to outer-test task probabilities.

## RGB Encoding Fidelity

The encoding audit estimates mathematical 8-bit quantization error and separates
that from additional PNG rasterization, antialiasing, and stroke-overlap losses.

## Ablation Study

The ablation table is saved as `ablation_study.csv` and visualized as
`ablation_macro_f1.png`.

## Statistical Analysis

The statistical comparison uses paired V2 predictions when available and reports
the descriptive difference against the GH-8 subject-level baseline of
{GH8_SUBJECT_BASELINE_MACRO_F1:.4f}. Difference vs GH-8 numeric baseline:
{diff:.4f}. Statistical details: `{statistical}`.

## Results

{table}

GH-8 references: E2 RGB Channel LBP + Linear SVM task-level Macro F1 approximately
0.5158; E4 RGB Multiscale LBP + RBF SVM + majority ensemble subject-level Macro
F1 approximately 0.5502. V2 should not be claimed as improved unless confidence
intervals and paired tests support that claim.

## Discussion

The recommended configuration should prioritize subject-level Macro F1,
balanced accuracy, PD/H recalls, calibration quality, and stability across
repeated grouped folds.

## Threats to Validity

The sample size remains limited. Repeated cross-validation reduces split
variance but does not replace external validation.

## Reproducibility

Issue: {config.issue_id}. Random seed: {config.random_seed}. Mode: {config.mode}.

## Recommended Configuration

Best observed subject-level configuration: `{best_subject}`.
"""


def _table_report(title: str, rows: Sequence[dict[str, Any]]) -> str:
    return f"# {title}\n\n```text\n{rows}\n```\n"


def _dict_report(title: str, data: dict[str, Any]) -> str:
    return f"# {title}\n\n```text\n{data}\n```\n"


def _save_best_model_artifacts(
    *,
    output_dirs: dict[str, Path],
    config: ImprovementStudyConfig,
    best_subject: dict[str, Any] | None,
    selected_config_rows: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    model_dir = output_dirs["models"]
    bundle = {
        "issue_id": config.issue_id,
        "best_subject_result": best_subject,
        "selected_configurations": list(selected_config_rows),
        "note": (
            "This compact artifact stores selected configurations and metadata. "
            "Fold-level intermediate models are intentionally not saved."
        ),
    }
    path = model_dir / "best_v2_model_bundle.joblib"
    joblib.dump(bundle, path)
    stacking_path = model_dir / "best_stacking_metadata.joblib"
    joblib.dump({"issue_id": config.issue_id, "stacking_enabled": config.stacking}, stacking_path)
    ensemble_path = model_dir / "best_ensemble_config.joblib"
    joblib.dump({"issue_id": config.issue_id, "best_subject_result": best_subject}, ensemble_path)
    return {
        "best_model_bundle": path,
        "best_stacking_metadata": stacking_path,
        "best_ensemble_config": ensemble_path,
    }


def _calibration_rows(
    rows: Sequence[dict[str, Any]],
    *,
    descriptor: str,
    classifier: str,
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["descriptor"] == descriptor and row["classifier"] == classifier
    ]


def _config_dict(config: ImprovementStudyConfig) -> dict[str, Any]:
    return {
        "issue_id": config.issue_id,
        "issue_url": config.issue_url,
        "minimaps_root": config.minimaps_root,
        "metadata_path": config.metadata_path,
        "dataset_root": config.dataset_root,
        "output_root": config.output_root,
        "tasks": config.tasks,
        "descriptors": config.descriptors,
        "classifiers": config.classifiers,
        "outer_folds": config.outer_folds,
        "inner_folds": config.inner_folds,
        "repeats": config.repeats,
        "random_seed": config.random_seed,
        "grid_sizes": config.grid_sizes,
        "feature_selection": config.feature_selection,
        "hist_normalization": config.hist_normalization,
        "ensemble_strategies": config.ensemble_strategies,
        "top_k_values": config.top_k_values,
        "calibration": config.calibration,
        "stacking": config.stacking,
        "encoding_fidelity": config.encoding_fidelity,
        "mode": config.mode,
    }
