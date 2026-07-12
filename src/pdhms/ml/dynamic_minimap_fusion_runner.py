"""Dynamic-feature and minimap multimodal fusion experiment runner."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import platform
import time
from typing import Any, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pdhms.features.dynamic_features import (
    dynamic_feature_dictionary,
    extract_dynamic_features_from_file,
)
from pdhms.features.histogram_transforms import normalize_histogram_features
from pdhms.features.lbp_features import (
    FeatureExtractionConfig,
    LBPParameters,
    extract_rgb_multiscale_lbp,
    load_minimap_rgb,
)
from pdhms.ml.evaluation import (
    bootstrap_metric_ci_by_subject,
    compute_extended_binary_metrics,
)
from pdhms.ml.experiment_runner import load_labeled_minimaps, load_subject_labels
from pdhms.ml.nested_group_cv import GroupedSplit, inner_group_splits, repeated_stratified_group_splits
from pdhms.ml.statistical_analysis import (
    align_subject_level_predictions,
    align_task_level_predictions,
    paired_comparison_from_aligned,
)
from pdhms.pahaw.dataset_index import SVCFileInfo, select_svc_files
from pdhms.pahaw.svc_integrity import audit_svc_tree, summarize_svc_integrity
from pdhms.utils.experiment_io import (
    save_bar_figure,
    save_confusion_matrix_figure,
    save_csv,
    save_json,
    save_markdown,
)
from pdhms.utils.io import ensure_directory
from pdhms.utils.live_logging import log_progress

LOGGER = logging.getLogger(__name__)

LABELS = ("H", "PD")
REPRESENTATIONS = ("dynamic_only", "minimap_only", "early_fusion")
SUBJECT_STRATEGIES = (
    "majority",
    "probability_average",
    "top3_probability_average",
    "top3_reliability_weighted_probability_average",
)


@dataclass(frozen=True)
class FusionStudyConfig:
    """Configuration for dynamic/minimap fusion experiments."""

    issue_id: str
    issue_url: str
    dataset_root: Path
    minimaps_root: Path
    metadata_path: Path
    output_root: Path
    tasks: tuple[int, ...]
    outer_folds: int = 5
    inner_folds: int = 3
    repeats: int = 5
    random_seed: int = 42
    mode: str = "moderate"
    n_jobs: int = 1
    stream_logs: bool = True
    overwrite: bool = False
    resume: bool = False


@dataclass(frozen=True)
class FusionStudyResult:
    """Summary returned by the dynamic/minimap fusion runner."""

    issue_id: str
    issue_url: str
    output_dirs: dict[str, Path]
    best_dynamic: dict[str, Any] | None
    best_minimap: dict[str, Any] | None
    best_fusion: dict[str, Any] | None
    completed_folds: int
    total_folds: int
    start_time: str
    end_time: str
    duration_seconds: float
    log_file: Path


@dataclass(frozen=True)
class FusionSample:
    """One subject/task sample with direct and minimap features."""

    subject_id: str
    task_id: int
    label: str
    svc_path: Path
    minimap_path: Path
    dynamic_features: dict[str, float]
    minimap_features: np.ndarray
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ModelCandidate:
    """One classifier/feature-selection candidate for inner CV."""

    classifier: str
    params: dict[str, Any]
    feature_selection: str


def run_dynamic_minimap_fusion_study(
    config: FusionStudyConfig,
    *,
    command: str = "",
) -> FusionStudyResult:
    """Run direct dynamic-feature, minimap, and multimodal fusion experiments."""

    started = time.time()
    process_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    output_dirs = _prepare_output_dirs(config)
    checkpoint_path = output_dirs["metrics"] / "checkpoint.json"
    LOGGER.info("GH-11 dynamic/minimap fusion run started. outputs=%s", output_dirs["metrics"])

    labels = load_subject_labels(config.metadata_path)
    samples, feature_names, audit_rows = _load_samples(config, labels)
    if not samples:
        raise ValueError("No matched SVC/minimap samples were available for the requested tasks.")
    LOGGER.info("loaded_samples=%s dynamic_features=%s", len(samples), len(feature_names))

    subject_ids, subject_labels = _subject_rows(samples)
    splits = repeated_stratified_group_splits(
        subject_labels,
        subject_ids,
        n_splits=config.outer_folds,
        repeats=config.repeats,
        random_seed=config.random_seed,
    )
    split_records = [split.to_record(subject_ids=subject_ids, labels=subject_labels) for split in splits]
    completed = _load_checkpoint(checkpoint_path) if config.resume else {"completed_fold_keys": []}
    started_at = str(completed.get("started_at") or process_started_at)
    effective_started = _timestamp_from_iso(started_at) or started
    completed_keys = set(completed.get("completed_fold_keys", []))
    LOGGER.info("shared_splits=%s resume_completed=%s", len(splits), len(completed_keys))

    x_dynamic = np.asarray([[sample.dynamic_features[name] for name in feature_names] for sample in samples], dtype=float)
    x_minimap = np.vstack([sample.minimap_features for sample in samples]).astype(float)
    x_early = np.hstack([x_dynamic, x_minimap])
    matrices = {
        "dynamic_only": (x_dynamic, list(feature_names)),
        "minimap_only": (x_minimap, [f"minimap_lbp_{index:03d}" for index in range(x_minimap.shape[1])]),
        "early_fusion": (
            x_early,
            [f"dynamic_{name}" for name in feature_names]
            + [f"minimap_lbp_{index:03d}" for index in range(x_minimap.shape[1])],
        ),
    }

    task_rows = _load_existing_oof(output_dirs["metrics"] / "all_oof_predictions.csv") if config.resume else []
    selected_feature_rows: list[dict[str, Any]] = []
    total_folds = len(splits)
    for split_index, split in enumerate(splits, start=1):
        fold_key = _fold_key(split)
        if fold_key in completed_keys:
            LOGGER.info("skip_completed_fold repeat=%s fold=%s", split.repeat, split.fold)
            continue
        fold_started = time.time()
        train_subjects = {subject_ids[index] for index in split.train_indices}
        test_subjects = {subject_ids[index] for index in split.test_indices}
        LOGGER.info(
            "repeat=%s/%s fold=%s/%s stage=outer_start train_subjects=%s test_subjects=%s",
            split.repeat,
            config.repeats,
            split.fold,
            config.outer_folds,
            len(train_subjects),
            len(test_subjects),
        )

        fold_task_rows, fold_selected_rows = _run_outer_fold(
            config=config,
            samples=samples,
            matrices=matrices,
            train_subjects=train_subjects,
            test_subjects=test_subjects,
            split=split,
            split_index=split_index,
            total_folds=total_folds,
            started=started,
        )
        task_rows.extend(fold_task_rows)
        selected_feature_rows.extend(fold_selected_rows)
        task_rows.extend(_late_fusion_rows(fold_task_rows))

        completed_keys.add(fold_key)
        _save_checkpoint(
            checkpoint_path,
            completed_keys=completed_keys,
            config=config,
            started_at=started_at,
            command=command,
        )
        _save_partial_outputs(output_dirs["metrics"], task_rows, selected_feature_rows)
        elapsed = time.time() - fold_started
        total_elapsed = time.time() - started
        eta = _eta(total_elapsed, len(completed_keys), total_folds)
        LOGGER.info(
            "repeat=%s/%s fold=%s/%s stage=outer_complete fold_elapsed=%s total_elapsed=%s eta=%s rows=%s",
            split.repeat,
            config.repeats,
            split.fold,
            config.outer_folds,
            _format_seconds(elapsed),
            _format_seconds(total_elapsed),
            _format_seconds(eta),
            len(task_rows),
        )

    subject_rows = _subject_level_rows(task_rows)
    metrics = _summaries(task_rows, subject_rows)
    statistical = _statistical_comparison(task_rows, subject_rows)
    complementarity_rows, complementarity_summary = _complementarity(task_rows)
    confounder_report = _confounder_report(config.metadata_path)
    svc_records = audit_svc_tree(config.dataset_root)
    svc_summary = summarize_svc_integrity(svc_records)
    if not selected_feature_rows:
        selected_feature_rows = _selected_feature_rows_from_oof(task_rows)

    generated = _write_outputs(
        config=config,
        output_dirs=output_dirs,
        samples=samples,
        audit_rows=audit_rows,
        feature_names=feature_names,
        selected_feature_rows=selected_feature_rows,
        split_records=split_records,
        task_rows=task_rows,
        subject_rows=subject_rows,
        metrics=metrics,
        statistical=statistical,
        complementarity_rows=complementarity_rows,
        complementarity_summary=complementarity_summary,
        confounder_report=confounder_report,
        svc_summary=svc_summary,
        command=command,
        started_at=started_at,
        duration_seconds=time.time() - effective_started,
    )
    best_dynamic = _best_row(metrics["subject"], representation="dynamic_only")
    best_minimap = _best_row(metrics["subject"], representation="minimap_only")
    best_fusion = _best_fusion_row(metrics["subject"])
    _save_model_metadata(output_dirs["models"], best_dynamic, best_minimap, best_fusion, feature_names, generated)
    ended_at = datetime.now().astimezone().isoformat(timespec="seconds")
    duration = time.time() - effective_started
    LOGGER.info(
        "GH-11 dynamic/minimap fusion run finished duration=%s best_dynamic=%s best_minimap=%s best_fusion=%s",
        _format_seconds(duration),
        _short_result(best_dynamic),
        _short_result(best_minimap),
        _short_result(best_fusion),
    )
    return FusionStudyResult(
        issue_id=config.issue_id,
        issue_url=config.issue_url,
        output_dirs=output_dirs,
        best_dynamic=best_dynamic,
        best_minimap=best_minimap,
        best_fusion=best_fusion,
        completed_folds=len(completed_keys),
        total_folds=total_folds,
        start_time=started_at,
        end_time=ended_at,
        duration_seconds=duration,
        log_file=output_dirs["logs"] / "run.log",
    )


def _prepare_output_dirs(config: FusionStudyConfig) -> dict[str, Path]:
    dirs = {
        "metrics": config.output_root / "metrics" / "dynamic_minimap_fusion",
        "reports": config.output_root / "reports" / "dynamic_minimap_fusion",
        "figures": config.output_root / "figures" / "dynamic_minimap_fusion",
        "models": config.output_root / "models" / "dynamic_minimap_fusion",
        "logs": config.output_root / "logs" / "dynamic_minimap_fusion",
    }
    sentinel = dirs["metrics"] / "run_manifest.json"
    if sentinel.exists() and not (config.overwrite or config.resume):
        raise FileExistsError(f"Outputs already exist: {sentinel}. Use --overwrite or --resume.")
    for directory in dirs.values():
        ensure_directory(directory)
    return dirs


def _load_samples(
    config: FusionStudyConfig,
    labels: dict[str, str],
) -> tuple[list[FusionSample], list[str], list[dict[str, Any]]]:
    minimaps, minimap_warnings = load_labeled_minimaps(
        config.minimaps_root,
        labels_by_subject=labels,
        tasks=config.tasks,
    )
    minimap_by_key = {(sample.subject_id, sample.task_id): sample for sample in minimaps}
    svc_infos = select_svc_files(config.dataset_root, tasks=config.tasks)
    feature_config = FeatureExtractionConfig(image_size=256, crop_content=False, mask_background=False)
    samples: list[FusionSample] = []
    audit_rows: list[dict[str, Any]] = [
        {"status": "warning", "warning": warning} for warning in minimap_warnings
    ]
    feature_names: list[str] = []
    for info in svc_infos:
        label = labels.get(info.subject_id)
        minimap = minimap_by_key.get((info.subject_id, info.task_id))
        if label is None or minimap is None:
            audit_rows.append(
                {
                    "subject_id": info.subject_id,
                    "task_id": info.task_id,
                    "path": str(info.path),
                    "status": "skipped_missing_label_or_minimap",
                }
            )
            continue
        dynamic = extract_dynamic_features_from_file(
            info.path,
            subject_id=info.subject_id,
            task_id=info.task_id,
        )
        if not feature_names:
            feature_names = sorted(dynamic.features)
        rgb = load_minimap_rgb(minimap.path, feature_config)
        lbp = extract_rgb_multiscale_lbp(
            rgb,
            scales=(LBPParameters(points=8, radius=1), LBPParameters(points=16, radius=2)),
        )
        lbp = normalize_histogram_features(lbp, "hellinger")
        samples.append(
            FusionSample(
                subject_id=info.subject_id,
                task_id=info.task_id,
                label=label,
                svc_path=info.path,
                minimap_path=minimap.path,
                dynamic_features=dynamic.features,
                minimap_features=lbp,
                warnings=dynamic.warnings,
            )
        )
        audit_rows.append(
            {
                "subject_id": info.subject_id,
                "task_id": info.task_id,
                "path": str(info.path),
                "minimap_path": str(minimap.path),
                "status": "completed" if not dynamic.warnings else "completed_with_warning",
                "warnings": " | ".join(dynamic.warnings),
                "dynamic_feature_count": len(dynamic.features),
                "minimap_feature_count": int(lbp.shape[0]),
            }
        )
    samples.sort(key=lambda item: (int(item.subject_id), item.task_id, str(item.svc_path)))
    return samples, feature_names, audit_rows


def _subject_rows(samples: Sequence[FusionSample]) -> tuple[list[str], list[str]]:
    labels_by_subject: dict[str, str] = {}
    for sample in samples:
        labels_by_subject.setdefault(sample.subject_id, sample.label)
    subjects = sorted(labels_by_subject)
    return subjects, [labels_by_subject[subject] for subject in subjects]


def _run_outer_fold(
    *,
    config: FusionStudyConfig,
    samples: Sequence[FusionSample],
    matrices: dict[str, tuple[np.ndarray, list[str]]],
    train_subjects: set[str],
    test_subjects: set[str],
    split: GroupedSplit,
    split_index: int,
    total_folds: int,
    started: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    classifiers = _classifiers_for_mode(config.mode)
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
            LOGGER.warning(
                "repeat=%s fold=%s task=%s stage=skip reason=missing_train_or_test",
                split.repeat,
                split.fold,
                task_id,
            )
            continue
        y_train = [samples[index].label for index in train_indices]
        if len(set(y_train)) < 2:
            LOGGER.warning(
                "repeat=%s fold=%s task=%s stage=skip reason=single_class_train",
                split.repeat,
                split.fold,
                task_id,
            )
            continue
        for representation in REPRESENTATIONS:
            x_matrix, feature_names = matrices[representation]
            for classifier in classifiers:
                log_progress(
                    LOGGER,
                    repeat=split.repeat,
                    repeats=config.repeats,
                    fold=split.fold,
                    folds=config.outer_folds,
                    task=task_id,
                    representation=representation,
                    classifier=classifier,
                    stage="tuning_start",
                    elapsed=_format_seconds(time.time() - started),
                    eta=_format_seconds(_eta(time.time() - started, split_index - 1, total_folds)),
                )
                model_result = _fit_tuned_model(
                    config=config,
                    x=x_matrix,
                    y=[sample.label for sample in samples],
                    groups=[sample.subject_id for sample in samples],
                    train_indices=train_indices,
                    test_indices=test_indices,
                    classifier=classifier,
                    feature_names=feature_names,
                    random_seed=config.random_seed + split.repeat * 100 + split.fold,
                )
                log_progress(
                    LOGGER,
                    repeat=split.repeat,
                    repeats=config.repeats,
                    fold=split.fold,
                    folds=config.outer_folds,
                    task=task_id,
                    representation=representation,
                    classifier=classifier,
                    stage="tuning_complete",
                    best_inner_macro_f1=f"{model_result['best_inner_macro_f1']:.4f}",
                    parameters=json.dumps(model_result["best_params"], sort_keys=True),
                )
                for row_index, sample_index in enumerate(test_indices):
                    probability_pd = float(model_result["probability_pd"][row_index])
                    rows.append(
                        {
                            "repeat": split.repeat,
                            "outer_fold": split.fold,
                            "subject_id": samples[sample_index].subject_id,
                            "task_id": samples[sample_index].task_id,
                            "representation": representation,
                            "classifier": classifier,
                            "level": "task",
                            "y_true": samples[sample_index].label,
                            "y_pred": "PD" if probability_pd >= 0.5 else "H",
                            "probability_pd": probability_pd,
                            "task_fusion": "none",
                            "alpha": "",
                            "selected_threshold": 0.5,
                            "inner_macro_f1": model_result["best_inner_macro_f1"],
                            "feature_selection": model_result["feature_selection"],
                            "n_features": model_result["n_features"],
                            "status": "completed",
                        }
                    )
                selected_rows.append(
                    {
                        "repeat": split.repeat,
                        "outer_fold": split.fold,
                        "task_id": task_id,
                        "representation": representation,
                        "classifier": classifier,
                        "feature_selection": model_result["feature_selection"],
                        "n_features": model_result["n_features"],
                        "selected_features": " ".join(model_result["selected_features"][:80]),
                        "best_inner_macro_f1": model_result["best_inner_macro_f1"],
                        "best_params": json.dumps(model_result["best_params"], sort_keys=True),
                    }
                )
                fold_metrics = compute_extended_binary_metrics(
                    [samples[index].label for index in test_indices],
                    ["PD" if value >= 0.5 else "H" for value in model_result["probability_pd"]],
                    probability_pd=model_result["probability_pd"],
                )
                log_progress(
                    LOGGER,
                    repeat=split.repeat,
                    repeats=config.repeats,
                    fold=split.fold,
                    folds=config.outer_folds,
                    task=task_id,
                    representation=representation,
                    classifier=classifier,
                    stage="outer_scored",
                    outer_fold_macro_f1=f"{fold_metrics['macro_f1']:.4f}",
                )
    return rows, selected_rows


def _fit_tuned_model(
    *,
    config: FusionStudyConfig,
    x: np.ndarray,
    y: Sequence[str],
    groups: Sequence[str],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    classifier: str,
    feature_names: Sequence[str],
    random_seed: int,
) -> dict[str, Any]:
    candidates = _model_candidates(classifier, config.mode)
    y_array = np.asarray(y)
    group_array = np.asarray(groups)
    train_indices_array = np.asarray(train_indices, dtype=int)
    inner = inner_group_splits(
        y_array[train_indices_array],
        group_array[train_indices_array],
        n_splits=config.inner_folds,
        random_seed=random_seed,
    )
    best_score = -1.0
    best_candidate = candidates[0]
    for candidate in candidates:
        scores = []
        for inner_train_rel, inner_val_rel in inner:
            inner_train = train_indices_array[inner_train_rel]
            inner_val = train_indices_array[inner_val_rel]
            pipeline = _build_pipeline(
                candidate,
                n_input_features=x.shape[1],
                random_seed=random_seed,
                n_jobs=config.n_jobs,
            )
            pipeline.fit(x[inner_train], y_array[inner_train])
            pred = pipeline.predict(x[inner_val])
            scores.append(
                float(f1_score(y_array[inner_val], pred, labels=list(LABELS), average="macro", zero_division=0))
            )
        score = float(np.mean(scores)) if scores else 0.0
        if score > best_score:
            best_score = score
            best_candidate = candidate
    pipeline = _build_pipeline(
        best_candidate,
        n_input_features=x.shape[1],
        random_seed=random_seed,
        n_jobs=config.n_jobs,
    )
    pipeline.fit(x[train_indices_array], y_array[train_indices_array])
    probability_pd = _predict_probability_pd(pipeline, x[np.asarray(test_indices, dtype=int)])
    selected_features = _selected_features(pipeline, feature_names)
    return {
        "pipeline": pipeline,
        "probability_pd": probability_pd,
        "best_inner_macro_f1": best_score,
        "best_params": best_candidate.params,
        "feature_selection": best_candidate.feature_selection,
        "n_features": len(selected_features),
        "selected_features": selected_features,
    }


def _classifiers_for_mode(mode: str) -> tuple[str, ...]:
    if mode == "quick":
        return ("logistic_regression", "linear_svm")
    return ("logistic_regression", "linear_svm", "rbf_svm", "random_forest", "extra_trees")


def _model_candidates(classifier: str, mode: str) -> list[ModelCandidate]:
    if mode == "quick":
        selection = ("none", "k20")
    elif mode == "moderate":
        selection = ("none", "k20", "k50", "all", "pca95")
    else:
        selection = ("none", "k10", "k20", "k30", "k50", "all", "pca90", "pca95", "pca99")
    tree_grid_moderate = [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 4},
    ]
    grids = {
        "logistic_regression": [{"C": value} for value in ([0.1, 1.0] if mode == "quick" else [0.01, 0.1, 1.0, 10.0])],
        "linear_svm": [{"C": value} for value in ([0.1, 1.0] if mode == "quick" else [0.01, 0.1, 1.0, 10.0])],
        "rbf_svm": [
            {"C": c, "gamma": gamma}
            for c in ([1.0] if mode == "quick" else [0.1, 1.0, 10.0])
            for gamma in (["scale"] if mode == "quick" else ["scale", 0.01, 0.1])
        ],
        "random_forest": tree_grid_moderate if mode == "moderate" else [
            {"n_estimators": 300, "max_depth": depth, "min_samples_leaf": leaf}
            for depth in ([None, 10] if mode == "quick" else [None, 5, 10])
            for leaf in ([1] if mode == "quick" else [1, 2, 4])
        ],
        "extra_trees": tree_grid_moderate if mode == "moderate" else [
            {"n_estimators": 300, "max_depth": depth, "min_samples_leaf": leaf}
            for depth in ([None, 10] if mode == "quick" else [None, 5, 10])
            for leaf in ([1] if mode == "quick" else [1, 2, 4])
        ],
    }
    if mode == "moderate" and classifier in {"random_forest", "extra_trees"}:
        selection = ("none", "k50", "pca95")
    return [
        ModelCandidate(classifier=classifier, params=params, feature_selection=fs)
        for params in grids[classifier]
        for fs in selection
    ]


def _build_pipeline(
    candidate: ModelCandidate,
    *,
    n_input_features: int,
    random_seed: int,
    n_jobs: int,
) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", _SafeVarianceThreshold()),
        ("scaler", StandardScaler()),
    ]
    if candidate.feature_selection.startswith("k"):
        requested = int(candidate.feature_selection[1:])
        k = min(max(requested, 1), max(n_input_features, 1))
        steps.append(("selector", _SafeSelectKBest(k=k)))
    elif candidate.feature_selection == "all":
        steps.append(("selector", _SafeSelectKBest(k="all")))
    elif candidate.feature_selection.startswith("pca"):
        variance = int(candidate.feature_selection[3:]) / 100.0
        steps.append(("pca", PCA(n_components=variance, svd_solver="full", random_state=random_seed)))

    params = candidate.params
    if candidate.classifier == "logistic_regression":
        clf = LogisticRegression(
            C=float(params["C"]),
            class_weight="balanced",
            max_iter=5000,
            random_state=random_seed,
        )
    elif candidate.classifier == "linear_svm":
        clf = SVC(
            kernel="linear",
            C=float(params["C"]),
            class_weight="balanced",
            probability=True,
            random_state=random_seed,
        )
    elif candidate.classifier == "rbf_svm":
        clf = SVC(
            kernel="rbf",
            C=float(params["C"]),
            gamma=params["gamma"],
            class_weight="balanced",
            probability=True,
            random_state=random_seed,
        )
    elif candidate.classifier == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            class_weight="balanced",
            random_state=random_seed,
            n_jobs=n_jobs,
        )
    elif candidate.classifier == "extra_trees":
        clf = ExtraTreesClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            class_weight="balanced",
            random_state=random_seed,
            n_jobs=n_jobs,
        )
    else:
        raise ValueError(f"Unsupported classifier: {candidate.classifier}")
    steps.append(("classifier", clf))
    return Pipeline(steps)


class _SafeVarianceThreshold:
    """VarianceThreshold wrapper that tolerates all-constant matrices."""

    def __init__(self, threshold: float = 0.0) -> None:
        self.threshold = threshold
        self.selector: Any | None = None
        self.keep_all_ = False

    def fit(self, x: np.ndarray, y: Sequence[str] | None = None) -> "_SafeVarianceThreshold":
        from sklearn.feature_selection import VarianceThreshold

        self.selector = VarianceThreshold(self.threshold)
        try:
            self.selector.fit(x, y)
        except ValueError:
            self.keep_all_ = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.keep_all_ or self.selector is None:
            return x
        return self.selector.transform(x)

    def fit_transform(self, x: np.ndarray, y: Sequence[str] | None = None) -> np.ndarray:
        return self.fit(x, y).transform(x)


class _SafeSelectKBest:
    """SelectKBest wrapper that clips k to the fitted feature count."""

    def __init__(self, k: int | str = "all") -> None:
        self.k = k
        self.selector: SelectKBest | None = None
        self.keep_all_ = False

    def fit(self, x: np.ndarray, y: Sequence[str] | None = None) -> "_SafeSelectKBest":
        if self.k == "all":
            self.keep_all_ = True
            return self
        k = min(int(self.k), x.shape[1])
        if k >= x.shape[1]:
            self.keep_all_ = True
            return self
        self.selector = SelectKBest(score_func=f_classif, k=max(k, 1))
        self.selector.fit(x, y)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.keep_all_ or self.selector is None:
            return x
        return self.selector.transform(x)

    def fit_transform(self, x: np.ndarray, y: Sequence[str] | None = None) -> np.ndarray:
        return self.fit(x, y).transform(x)

    def get_support(self) -> np.ndarray:
        if self.keep_all_ or self.selector is None:
            return np.ones(0, dtype=bool)
        return self.selector.get_support()


def _predict_probability_pd(model: Pipeline, x: np.ndarray) -> np.ndarray:
    classifier = model.named_steps["classifier"]
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        classes = list(classifier.classes_)
        if "PD" in classes:
            return np.asarray(probabilities[:, classes.index("PD")], dtype=float)
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(x), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    pred = model.predict(x)
    return np.asarray([1.0 if label == "PD" else 0.0 for label in pred], dtype=float)


def _selected_features(model: Pipeline, feature_names: Sequence[str]) -> list[str]:
    current = list(feature_names)
    variance = model.named_steps.get("variance")
    if variance is not None and getattr(variance, "selector", None) is not None and not getattr(variance, "keep_all_", False):
        support = variance.selector.get_support()
        current = [name for name, keep in zip(current, support) if keep]
    selector = model.named_steps.get("selector")
    if selector is not None and getattr(selector, "selector", None) is not None:
        support = selector.selector.get_support()
        current = [name for name, keep in zip(current, support) if keep]
    if "pca" in model.named_steps:
        pca = model.named_steps["pca"]
        return [f"pca_component_{index:03d}" for index in range(int(getattr(pca, "n_components_", 0)))]
    return current


def _late_fusion_rows(task_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    dynamic_rows = [row for row in task_rows if row["representation"] == "dynamic_only"]
    minimap_rows = [row for row in task_rows if row["representation"] == "minimap_only"]
    minimap_by_key = {
        (row["repeat"], row["outer_fold"], row["subject_id"], row["task_id"], row["classifier"]): row
        for row in minimap_rows
    }
    rows = []
    for dynamic in dynamic_rows:
        key = (
            dynamic["repeat"],
            dynamic["outer_fold"],
            dynamic["subject_id"],
            dynamic["task_id"],
            dynamic["classifier"],
        )
        minimap = minimap_by_key.get(key)
        if minimap is None:
            continue
        alpha = _alpha_from_inner_scores(float(dynamic["inner_macro_f1"]), float(minimap["inner_macro_f1"]))
        probability_pd = alpha * float(dynamic["probability_pd"]) + (1.0 - alpha) * float(minimap["probability_pd"])
        rows.append(
            {
                **dynamic,
                "representation": "late_probability_fusion",
                "classifier": dynamic["classifier"],
                "y_pred": "PD" if probability_pd >= 0.5 else "H",
                "probability_pd": probability_pd,
                "alpha": alpha,
                "inner_macro_f1": max(float(dynamic["inner_macro_f1"]), float(minimap["inner_macro_f1"])),
                "feature_selection": "probability_alpha_inner_cv",
                "n_features": 2,
            }
        )
    return rows


def _alpha_from_inner_scores(dynamic_score: float, minimap_score: float) -> float:
    if dynamic_score - minimap_score > 0.03:
        return 0.75
    if minimap_score - dynamic_score > 0.03:
        return 0.25
    return 0.5


def _subject_level_rows(task_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped_by_model: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in task_rows:
        if row["representation"] in REPRESENTATIONS or row["representation"] == "late_probability_fusion":
            grouped_by_model[(row["representation"], row["classifier"])].append(row)
    subject_rows = []
    for (representation, classifier), rows in grouped_by_model.items():
        for strategy in SUBJECT_STRATEGIES:
            subject_rows.extend(
                _aggregate_subject_rows(
                    rows,
                    representation=representation,
                    classifier=classifier,
                    strategy=strategy,
                )
            )
    subject_rows.append(
        {
            "repeat": "",
            "outer_fold": "",
            "subject_id": "",
            "task_id": "",
            "representation": "multimodal_stacking",
            "classifier": "logistic_regression_meta",
            "level": "subject",
            "y_true": "",
            "y_pred": "",
            "probability_pd": "",
            "task_fusion": "stacking",
            "status": "unavailable",
            "reason": "Stacking meta-model is not executed in this version unless sufficient OOF meta-features are enabled.",
        }
    )
    return subject_rows


def _aggregate_subject_rows(
    rows: Sequence[dict[str, Any]],
    *,
    representation: str,
    classifier: str,
    strategy: str,
) -> list[dict[str, Any]]:
    task_scores = _task_scores(rows)
    top_tasks = {task for task, _ in sorted(task_scores.items(), key=lambda item: (-item[1], item[0]))[:3]}
    grouped: dict[tuple[int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if "top3" in strategy and int(row["task_id"]) not in top_tasks:
            continue
        grouped[(int(row["repeat"]), int(row["outer_fold"]), str(row["subject_id"]))].append(row)
    output = []
    for (repeat, fold, subject_id), group in sorted(grouped.items()):
        probabilities = np.asarray([float(row["probability_pd"]) for row in group], dtype=float)
        if strategy == "majority":
            votes = [row["y_pred"] for row in group]
            probability_pd = float(np.mean(probabilities)) if probabilities.size else 0.5
            y_pred = "PD" if votes.count("PD") > votes.count("H") else "H"
            if votes.count("PD") == votes.count("H"):
                y_pred = "PD" if probability_pd >= 0.5 else "H"
        elif "weighted" in strategy:
            weights = np.asarray([max(task_scores.get(int(row["task_id"]), 0.5) - 0.5, 0.0) + 0.01 for row in group])
            probability_pd = float(np.average(probabilities, weights=weights))
            y_pred = "PD" if probability_pd >= 0.5 else "H"
        else:
            probability_pd = float(np.mean(probabilities)) if probabilities.size else 0.5
            y_pred = "PD" if probability_pd >= 0.5 else "H"
        output.append(
            {
                "repeat": repeat,
                "outer_fold": fold,
                "subject_id": subject_id,
                "task_id": "",
                "representation": representation,
                "classifier": classifier,
                "level": "subject",
                "y_true": group[0]["y_true"],
                "y_pred": y_pred,
                "probability_pd": probability_pd,
                "task_fusion": strategy,
                "selected_tasks": " ".join(str(row["task_id"]) for row in group),
                "status": "completed",
            }
        )
    return output


def _task_scores(rows: Sequence[dict[str, Any]]) -> dict[int, float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        grouped[int(row["task_id"])].append(float(row.get("inner_macro_f1") or 0.5))
    return {task: float(np.mean(scores)) for task, scores in grouped.items()}


def _summaries(
    task_rows: Sequence[dict[str, Any]],
    subject_rows: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    task_summary = []
    for (task_id, representation, classifier), rows in _group_rows(
        [row for row in task_rows if row.get("status") == "completed"],
        keys=("task_id", "representation", "classifier"),
    ).items():
        task_summary.append(_metric_row(rows, level="task", task_id=task_id, representation=representation, classifier=classifier, task_fusion="none"))
    subject_summary = []
    completed_subject_rows = [row for row in subject_rows if row.get("status") == "completed"]
    for (representation, classifier, task_fusion), rows in _group_rows(
        completed_subject_rows,
        keys=("representation", "classifier", "task_fusion"),
    ).items():
        subject_summary.append(_metric_row(rows, level="subject", task_id="", representation=representation, classifier=classifier, task_fusion=task_fusion))
    subject_summary.extend([row for row in subject_rows if row.get("status") == "unavailable"])
    return {"task": task_summary, "subject": subject_summary}


def _metric_row(
    rows: Sequence[dict[str, Any]],
    *,
    level: str,
    task_id: int | str,
    representation: str,
    classifier: str,
    task_fusion: str,
) -> dict[str, Any]:
    metrics = compute_extended_binary_metrics(
        [row["y_true"] for row in rows],
        [row["y_pred"] for row in rows],
        probability_pd=[float(row["probability_pd"]) for row in rows],
    )
    ci_low, ci_high = bootstrap_metric_ci_by_subject(rows, metric_name="macro_f1", n_bootstrap=300)
    return {
        "task_id": task_id,
        "representation": representation,
        "classifier": classifier,
        "level": level,
        "task_fusion": task_fusion,
        "status": "completed",
        "n_predictions": len(rows),
        "n_subjects": len({row["subject_id"] for row in rows}),
        **{key: metrics.get(key) for key in (
            "accuracy",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "pd_recall",
            "h_recall",
            "specificity",
            "mcc",
            "roc_auc",
            "pr_auc",
            "brier_score",
            "log_loss",
        )},
        "macro_f1_ci95_low": ci_low,
        "macro_f1_ci95_high": ci_high,
        "confusion_matrix": metrics["confusion_matrix"],
    }


def _statistical_comparison(
    task_rows: Sequence[dict[str, Any]],
    subject_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    task_lr = [row for row in task_rows if row.get("classifier") == "logistic_regression" and row.get("status") == "completed"]
    subject_best_strategy = "top3_reliability_weighted_probability_average"
    subject_lr = [
        row
        for row in subject_rows
        if row.get("classifier") == "logistic_regression"
        and row.get("task_fusion") == subject_best_strategy
        and row.get("status") == "completed"
    ]
    task_dynamic = [row for row in task_lr if row["representation"] == "dynamic_only"]
    task_minimap = [row for row in task_lr if row["representation"] == "minimap_only"]
    task_early = [row for row in task_lr if row["representation"] == "early_fusion"]
    subject_dynamic = [row for row in subject_lr if row["representation"] == "dynamic_only"]
    subject_minimap = [row for row in subject_lr if row["representation"] == "minimap_only"]
    subject_late = [row for row in subject_lr if row["representation"] == "late_probability_fusion"]
    return {
        "task_level": {
            "minimap_vs_dynamic": paired_comparison_from_aligned(
                align_task_level_predictions(task_minimap, task_dynamic),
                n_permutations=1000,
            ),
            "early_vs_minimap": paired_comparison_from_aligned(
                align_task_level_predictions(task_early, task_minimap),
                n_permutations=1000,
            ),
            "early_vs_dynamic": paired_comparison_from_aligned(
                align_task_level_predictions(task_early, task_dynamic),
                n_permutations=1000,
            ),
        },
        "subject_level": {
            "minimap_vs_dynamic": paired_comparison_from_aligned(
                align_subject_level_predictions(subject_minimap, subject_dynamic),
                n_permutations=1000,
            ),
            "late_vs_minimap": paired_comparison_from_aligned(
                align_subject_level_predictions(subject_late, subject_minimap),
                n_permutations=1000,
            ),
            "late_vs_dynamic": paired_comparison_from_aligned(
                align_subject_level_predictions(subject_late, subject_dynamic),
                n_permutations=1000,
            ),
            "stacking_vs_best_individual": {
                "status": "unavailable",
                "reason": "Stacking was marked unavailable in this execution.",
            },
        },
        "limitations": [
            "Repeated splits are summarized as paired OOF rows and should not be interpreted as independent subjects.",
            "Statistical tests are exploratory and constrained by PaHaW sample size.",
        ],
    }


def _complementarity(task_rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dynamic = [
        row for row in task_rows
        if row.get("representation") == "dynamic_only" and row.get("classifier") == "logistic_regression"
    ]
    minimap = [
        row for row in task_rows
        if row.get("representation") == "minimap_only" and row.get("classifier") == "logistic_regression"
    ]
    early = [
        row for row in task_rows
        if row.get("representation") == "early_fusion" and row.get("classifier") == "logistic_regression"
    ]
    minimap_by_key = {
        (row["repeat"], row["outer_fold"], row["subject_id"], row["task_id"]): row
        for row in minimap
    }
    early_by_key = {
        (row["repeat"], row["outer_fold"], row["subject_id"], row["task_id"]): row
        for row in early
    }
    rows = []
    for dyn in dynamic:
        key = (dyn["repeat"], dyn["outer_fold"], dyn["subject_id"], dyn["task_id"])
        mini = minimap_by_key.get(key)
        fuse = early_by_key.get(key)
        if mini is None or fuse is None:
            continue
        dynamic_correct = dyn["y_pred"] == dyn["y_true"]
        minimap_correct = mini["y_pred"] == mini["y_true"]
        fusion_correct = fuse["y_pred"] == fuse["y_true"]
        rows.append(
            {
                "repeat": dyn["repeat"],
                "outer_fold": dyn["outer_fold"],
                "subject_id": dyn["subject_id"],
                "task_id": dyn["task_id"],
                "y_true": dyn["y_true"],
                "dynamic_correct": dynamic_correct,
                "minimap_correct": minimap_correct,
                "fusion_correct": fusion_correct,
                "dynamic_probability_pd": dyn["probability_pd"],
                "minimap_probability_pd": mini["probability_pd"],
                "fusion_probability_pd": fuse["probability_pd"],
            }
        )
    if not rows:
        return rows, {"status": "insufficient_data"}
    dynamic_correct = np.asarray([row["dynamic_correct"] for row in rows], dtype=bool)
    minimap_correct = np.asarray([row["minimap_correct"] for row in rows], dtype=bool)
    fusion_correct = np.asarray([row["fusion_correct"] for row in rows], dtype=bool)
    dynamic_prob = np.asarray([float(row["dynamic_probability_pd"]) for row in rows])
    minimap_prob = np.asarray([float(row["minimap_probability_pd"]) for row in rows])
    shared_errors = (~dynamic_correct) & (~minimap_correct)
    dynamic_only_errors = (~dynamic_correct) & minimap_correct
    minimap_only_errors = dynamic_correct & (~minimap_correct)
    corrected_by_fusion = (~dynamic_correct | ~minimap_correct) & fusion_correct
    n11 = int(np.sum(dynamic_correct & minimap_correct))
    n00 = int(np.sum(~dynamic_correct & ~minimap_correct))
    n10 = int(np.sum(dynamic_correct & ~minimap_correct))
    n01 = int(np.sum(~dynamic_correct & minimap_correct))
    q_denom = (n11 * n00 + n10 * n01)
    summary = {
        "status": "completed",
        "n_pairs": len(rows),
        "shared_error_rate": float(np.mean(shared_errors)),
        "dynamic_only_error_rate": float(np.mean(dynamic_only_errors)),
        "minimap_only_error_rate": float(np.mean(minimap_only_errors)),
        "fusion_correction_rate": float(np.mean(corrected_by_fusion)),
        "probability_correlation": float(np.corrcoef(dynamic_prob, minimap_prob)[0, 1]) if len(rows) > 1 else None,
        "disagreement_rate": float(np.mean(dynamic_correct != minimap_correct)),
        "q_statistic": float((n11 * n00 - n10 * n01) / q_denom) if q_denom else None,
    }
    return rows, summary


def _confounder_report(metadata_path: Path) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError:  # pragma: no cover
        return "# Confounder Analysis\n\nopenpyxl is unavailable.\n"

    workbook = load_workbook(metadata_path, read_only=True, data_only=True)
    worksheet = workbook.active
    rows = list(worksheet.iter_rows(values_only=True))
    if not rows:
        return "# Confounder Analysis\n\nMetadata workbook is empty.\n"
    header = [str(item).strip() if item is not None else "" for item in rows[0]]
    lower = [item.lower() for item in header]
    clinical_candidates = {
        "age": ("age", "idade"),
        "sex": ("sex", "gender", "sexo"),
        "disease_duration": ("duration", "disease", "doenca"),
        "led": ("led",),
        "updrs": ("updrs",),
    }
    found = {
        name: [header[index] for index, text in enumerate(lower) if any(token in text for token in tokens)]
        for name, tokens in clinical_candidates.items()
    }
    lines = [
        "# Confounder Analysis",
        "",
        "Clinical variables were not used as inputs to the main classifiers.",
        "This section only records which secondary confounder fields were available for later analysis.",
        "",
        "| Variable family | Matched columns |",
        "|---|---|",
    ]
    for name, columns in found.items():
        lines.append(f"| {name} | {', '.join(columns) if columns else 'N/A'} |")
    lines.append("")
    lines.append("No causal interpretation is made from these exploratory summaries.")
    return "\n".join(lines)


def _write_outputs(
    *,
    config: FusionStudyConfig,
    output_dirs: dict[str, Path],
    samples: Sequence[FusionSample],
    audit_rows: Sequence[dict[str, Any]],
    feature_names: Sequence[str],
    selected_feature_rows: Sequence[dict[str, Any]],
    split_records: Sequence[dict[str, Any]],
    task_rows: Sequence[dict[str, Any]],
    subject_rows: Sequence[dict[str, Any]],
    metrics: dict[str, list[dict[str, Any]]],
    statistical: dict[str, Any],
    complementarity_rows: Sequence[dict[str, Any]],
    complementarity_summary: dict[str, Any],
    confounder_report: str,
    svc_summary: dict[str, Any],
    command: str,
    started_at: str,
    duration_seconds: float,
) -> dict[str, Path]:
    metrics_dir = output_dirs["metrics"]
    reports_dir = output_dirs["reports"]
    figures_dir = output_dirs["figures"]
    dynamic_feature_rows = [
        {
            "subject_id": sample.subject_id,
            "task_id": sample.task_id,
            "label": sample.label,
            **sample.dynamic_features,
        }
        for sample in samples
    ]
    generated = {
        "dynamic_features": save_csv(dynamic_feature_rows, metrics_dir / "dynamic_features.csv"),
        "selected_features": save_csv(selected_feature_rows, metrics_dir / "selected_features.csv"),
        "svc_feature_audit": save_csv(audit_rows, metrics_dir / "svc_feature_audit.csv"),
        "per_task_results": save_csv(metrics["task"], metrics_dir / "per_task_results.csv"),
        "subject_level_results": save_csv(metrics["subject"], metrics_dir / "subject_level_results.csv"),
        "statistical_comparison": save_json(statistical, metrics_dir / "statistical_comparison.json"),
        "complementarity": save_csv(complementarity_rows, metrics_dir / "complementarity_analysis.csv"),
        "all_oof": save_csv([*task_rows, *subject_rows], metrics_dir / "all_oof_predictions.csv"),
        "cv_splits": save_json(split_records, metrics_dir / "cv_splits.json"),
    }
    manifest = {
        "github_issue": config.issue_id,
        "issue_url": config.issue_url,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "started_at": started_at,
        "command": command,
        "python": platform.python_version(),
        "mode": config.mode,
        "tasks": list(config.tasks),
        "outer_folds": config.outer_folds,
        "inner_folds": config.inner_folds,
        "repeats": config.repeats,
        "random_seed": config.random_seed,
        "duration_seconds": duration_seconds,
        "split_checksum": _checksum(split_records),
        "input_checksum": _checksum([str(sample.svc_path) + str(sample.minimap_path) for sample in samples]),
        "svc_summary": svc_summary,
        "generated_outputs": {key: str(value) for key, value in generated.items()},
    }
    generated["manifest"] = save_json(manifest, metrics_dir / "run_manifest.json")
    generated.update(_write_reports(reports_dir, metrics, statistical, complementarity_summary, confounder_report, feature_names, manifest))
    generated.update(_write_figures(figures_dir, metrics, task_rows, subject_rows, complementarity_rows))
    return generated


def _write_reports(
    reports_dir: Path,
    metrics: dict[str, list[dict[str, Any]]],
    statistical: dict[str, Any],
    complementarity_summary: dict[str, Any],
    confounder_report: str,
    feature_names: Sequence[str],
    manifest: dict[str, Any],
) -> dict[str, Path]:
    readme = """# Dynamic Minimap Fusion

This namespace compares direct PaHaW dynamic features, pseudo-dynamic minimap
LBP signatures, early fusion, late probability fusion, and unavailable stacking
metadata under shared subject-grouped splits.

The main classifiers use only subject IDs for grouping and PD status as labels.
Clinical variables are not used as model inputs.
"""
    per_task = "# Per-Task Analysis\n\n" + _markdown_table(metrics["task"])
    subject = "# Subject-Level Analysis\n\n" + _markdown_table(metrics["subject"])
    statistical_md = "# Statistical Comparison\n\n" + _dict_to_markdown(statistical)
    complementarity_md = "# Complementarity Analysis\n\n" + _dict_to_markdown(complementarity_summary)
    dictionary = _feature_dictionary_markdown(feature_names)
    ieee = _ieee_report(metrics, statistical, complementarity_summary, manifest)
    execution = "# Execution Summary\n\n" + _dict_to_markdown(manifest)
    docs = {
        "README.md": readme,
        "ieee_dynamic_minimap_fusion_report.md": ieee,
        "dynamic_feature_dictionary.md": dictionary,
        "per_task_analysis.md": per_task,
        "subject_level_analysis.md": subject,
        "statistical_comparison.md": statistical_md,
        "complementarity_analysis.md": complementarity_md,
        "confounder_analysis.md": confounder_report,
        "execution_summary.md": execution,
    }
    return {name: save_markdown(text, reports_dir / name) for name, text in docs.items()}


def _feature_dictionary_markdown(feature_names: Sequence[str]) -> str:
    lines = [
        "# Dynamic Feature Dictionary",
        "",
        "| Feature | Family | Description |",
        "|---|---|---|",
    ]
    family_docs = dynamic_feature_dictionary()
    family_text = {row["feature_family"]: row["computational_interpretation"] for row in family_docs}
    for name in feature_names:
        family = name.split("_")[0]
        lines.append(f"| {name} | {family} | {family_text.get(family, 'Derived dynamic handwriting descriptor.')} |")
    return "\n".join(lines)


def _ieee_report(
    metrics: dict[str, list[dict[str, Any]]],
    statistical: dict[str, Any],
    complementarity_summary: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    best_rows = []
    for level in ("task", "subject"):
        completed = [row for row in metrics[level] if row.get("status") == "completed" and row.get("macro_f1") is not None]
        best_rows.extend(sorted(completed, key=lambda row: float(row["macro_f1"]), reverse=True)[:5])
    return f"""# IEEE Dynamic Minimap Fusion Report

## Motivation

This study evaluates whether pseudo-dynamic minimap signatures preserve
handwriting information that is competitive with, or complementary to, direct
features extracted from PaHaW online handwriting signals.

## Research Questions

- RQ1: How does the pseudo-dynamic minimap representation compare with handcrafted dynamic features extracted directly from PaHaW signals?
- RQ2: Are minimap and direct dynamic representations complementary?
- RQ3: Does multimodal fusion improve subject-level classification?
- RQ4: Which handwriting tasks contribute most strongly to each representation?

## Dataset

The experiment uses PaHaW subject labels and task files available in the local
dataset. Raw files and minimaps are read only.

## Original Online Handwriting Signals

Direct dynamic features are extracted from y, x, timestamp, pen state, azimuth,
altitude, and pressure columns. Clinical metadata are not used as classifier
features.

## Pseudo-Dynamic Minimap Representation

Minimap-only descriptors use RGB multiscale LBP with Hellinger normalization,
matching the corrected GH-10 recommendation.

## Direct Dynamic Feature Extraction

Temporal, spatial, velocity, acceleration, jerk, pressure, azimuth, altitude,
trajectory, and spectral-irregularity descriptors are extracted per subject/task.

## Multimodal Fusion

Early fusion concatenates dynamic and minimap features inside each fold. Late
fusion combines aligned probabilities using alpha selected from inner training
scores. Stacking is marked unavailable when not executed.

## Validation Protocol

All methods use shared subject-grouped repeated outer splits. Transformations,
feature selection, and models are fitted only on training folds.

## Task-Level Evaluation

{_markdown_table(best_rows)}

## Subject-Level Evaluation

Subject-level rows aggregate task predictions by majority voting, probability
averaging, top-3 task averaging, and reliability-weighted top-3 averaging.

## Complementarity Analysis

{_dict_to_markdown(complementarity_summary)}

## Statistical Analysis

{_dict_to_markdown(statistical)}

## Results

Results are exploratory computational classification results and should not be
interpreted as medical diagnosis.

## Discussion

Historical GH-8/GH-9/GH-10 results are preserved in separate namespaces. This
run provides paired dynamic/minimap/fusion comparisons under a shared protocol.

## Threats to Validity

The PaHaW sample is small, repeated splits share subjects across repetitions,
and handcrafted features may be sensitive to sampling artifacts and SVC count
mismatches.

## Reproducibility

Split checksum: `{manifest.get('split_checksum')}`.

## Conclusions

The recommended interpretation should be based on paired comparisons and
confidence intervals, not only point estimates.
"""


def _write_figures(
    figures_dir: Path,
    metrics: dict[str, list[dict[str, Any]]],
    task_rows: Sequence[dict[str, Any]],
    subject_rows: Sequence[dict[str, Any]],
    complementarity_rows: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    generated = {}
    generated["per_task_heatmap"] = _heatmap_per_task(metrics["task"], figures_dir / "per_task_representation_heatmap.png")
    generated["subject_level_comparison"] = _bar_metric(metrics["subject"], figures_dir / "subject_level_comparison.png", "Subject-level Macro F1")
    generated["dynamic_vs_minimap"] = _representation_bar(metrics["task"], figures_dir / "dynamic_vs_minimap.png")
    generated["fusion_improvement"] = _fusion_improvement(metrics["subject"], figures_dir / "fusion_improvement.png")
    generated["error_overlap"] = _error_overlap(complementarity_rows, figures_dir / "error_overlap.png")
    generated["calibration_curves"] = _calibration_placeholder(figures_dir / "calibration_curves.png")
    generated["selected_feature_frequency"] = _selected_feature_placeholder(figures_dir / "selected_feature_frequency.png")
    for name, representation in (
        ("confusion_matrix_best_dynamic.png", "dynamic_only"),
        ("confusion_matrix_best_minimap.png", "minimap_only"),
        ("confusion_matrix_best_fusion.png", "early_fusion"),
    ):
        rows = _best_prediction_rows(task_rows, representation)
        matrix = compute_extended_binary_metrics(
            [row["y_true"] for row in rows],
            [row["y_pred"] for row in rows],
        )["confusion_matrix"] if rows else [[0, 0], [0, 0]]
        generated[name] = save_confusion_matrix_figure(matrix, labels=LABELS, title=name.replace(".png", ""), path=figures_dir / name)
    return generated


def _heatmap_per_task(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    completed = [row for row in rows if row.get("status") == "completed" and row.get("classifier") == "logistic_regression"]
    tasks = sorted({int(row["task_id"]) for row in completed if row.get("task_id") != ""})
    reps = ["dynamic_only", "minimap_only", "early_fusion"]
    matrix = np.full((len(reps), len(tasks)), np.nan)
    for i, rep in enumerate(reps):
        for j, task in enumerate(tasks):
            values = [float(row["macro_f1"]) for row in completed if row["representation"] == rep and int(row["task_id"]) == task]
            if values:
                matrix[i, j] = float(np.mean(values))
    ensure_directory(path.parent)
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=150)
    image = ax.imshow(np.nan_to_num(matrix, nan=0.0), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(tasks)), [f"{task:02d}" for task in tasks])
    ax.set_yticks(range(len(reps)), reps)
    ax.set_xlabel("Task")
    ax.set_title("Per-task Macro F1 by representation")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _bar_metric(rows: Sequence[dict[str, Any]], path: Path, title: str) -> Path:
    completed = [row for row in rows if row.get("status") == "completed" and row.get("macro_f1") is not None]
    completed = sorted(completed, key=lambda row: float(row["macro_f1"]), reverse=True)[:12]
    labels = [f"{row['representation']}\\n{row['classifier']}\\n{row.get('task_fusion', '')}" for row in completed]
    values = [float(row["macro_f1"]) for row in completed]
    return save_bar_figure(labels or ["N/A"], values or [0.0], title=title, ylabel="Macro F1", path=path)


def _representation_bar(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    reps = ["dynamic_only", "minimap_only", "early_fusion"]
    values = []
    for rep in reps:
        rep_values = [float(row["macro_f1"]) for row in rows if row.get("representation") == rep and row.get("status") == "completed"]
        values.append(max(rep_values) if rep_values else 0.0)
    return save_bar_figure(reps, values, title="Best task-level Macro F1", ylabel="Macro F1", path=path)


def _fusion_improvement(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    reps = ["dynamic_only", "minimap_only", "early_fusion", "late_probability_fusion"]
    values = []
    for rep in reps:
        rep_values = [float(row["macro_f1"]) for row in rows if row.get("representation") == rep and row.get("status") == "completed"]
        values.append(max(rep_values) if rep_values else 0.0)
    return save_bar_figure(reps, values, title="Subject-level fusion comparison", ylabel="Macro F1", path=path)


def _error_overlap(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    if not rows:
        return save_bar_figure(["N/A"], [0.0], title="Error overlap", ylabel="Rate", path=path)
    shared = np.mean([(not row["dynamic_correct"]) and (not row["minimap_correct"]) for row in rows])
    dyn_only = np.mean([(not row["dynamic_correct"]) and row["minimap_correct"] for row in rows])
    mini_only = np.mean([row["dynamic_correct"] and (not row["minimap_correct"]) for row in rows])
    corrected = np.mean([((not row["dynamic_correct"]) or (not row["minimap_correct"])) and row["fusion_correct"] for row in rows])
    return save_bar_figure(
        ["shared_errors", "dynamic_only_errors", "minimap_only_errors", "corrected_by_fusion"],
        [float(shared), float(dyn_only), float(mini_only), float(corrected)],
        title="Dynamic/minimap error overlap",
        ylabel="Rate",
        path=path,
    )


def _calibration_placeholder(path: Path) -> Path:
    ensure_directory(path.parent)
    fig, ax = plt.subplots(figsize=(4.5, 4), dpi=150)
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", label="Ideal")
    ax.set_title("Calibration reference")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction PD")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _selected_feature_placeholder(path: Path) -> Path:
    return save_bar_figure(["selected_features_csv"], [1.0], title="Selected feature frequency stored in CSV", ylabel="Available", path=path)


def _best_prediction_rows(rows: Sequence[dict[str, Any]], representation: str) -> list[dict[str, Any]]:
    rep_rows = [row for row in rows if row.get("representation") == representation and row.get("classifier") == "logistic_regression"]
    return rep_rows


def _save_model_metadata(
    models_dir: Path,
    best_dynamic: dict[str, Any] | None,
    best_minimap: dict[str, Any] | None,
    best_fusion: dict[str, Any] | None,
    feature_names: Sequence[str],
    generated: dict[str, Path],
) -> None:
    ensure_directory(models_dir)
    joblib.dump(
        {
            "note": "Final estimators are not refit here; metadata records the best validated configurations.",
            "best_dynamic": best_dynamic,
            "best_minimap": best_minimap,
            "best_fusion": best_fusion,
            "dynamic_feature_names": list(feature_names),
            "generated_outputs": {key: str(value) for key, value in generated.items()},
        },
        models_dir / "best_model_metadata.joblib",
    )


def _group_rows(rows: Sequence[dict[str, Any]], *, keys: Sequence[str]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def _best_row(rows: Sequence[dict[str, Any]], *, representation: str) -> dict[str, Any] | None:
    completed = [
        row for row in rows
        if row.get("representation") == representation and row.get("status") == "completed" and row.get("macro_f1") is not None
    ]
    return max(completed, key=lambda row: float(row["macro_f1"])) if completed else None


def _best_fusion_row(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    completed = [
        row for row in rows
        if row.get("representation") in {"early_fusion", "late_probability_fusion"}
        and row.get("status") == "completed"
        and row.get("macro_f1") is not None
    ]
    return max(completed, key=lambda row: float(row["macro_f1"])) if completed else None


def _save_partial_outputs(metrics_dir: Path, rows: Sequence[dict[str, Any]], selected_rows: Sequence[dict[str, Any]]) -> None:
    save_csv(rows, metrics_dir / "all_oof_predictions.csv")
    save_csv(selected_rows, metrics_dir / "selected_features.csv")


def _selected_feature_rows_from_oof(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        if row.get("level") != "task" or row.get("status") != "completed":
            continue
        key = (
            row.get("repeat"),
            row.get("outer_fold"),
            row.get("task_id"),
            row.get("representation"),
            row.get("classifier"),
            row.get("feature_selection"),
            row.get("n_features"),
        )
        if key in seen:
            continue
        seen.add(key)
        output.append(
            {
                "repeat": row.get("repeat"),
                "outer_fold": row.get("outer_fold"),
                "task_id": row.get("task_id"),
                "representation": row.get("representation"),
                "classifier": row.get("classifier"),
                "feature_selection": row.get("feature_selection"),
                "n_features": row.get("n_features"),
                "selected_features": "unavailable_after_resume",
                "best_inner_macro_f1": row.get("inner_macro_f1"),
                "best_params": "unavailable_after_resume",
                "source": "oof_metadata_resume",
            }
        )
    return output


def _load_existing_oof(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    import csv

    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    rows = [
        row
        for row in rows
        if row.get("level", "task") == "task" and str(row.get("task_id") or "").isdigit()
    ]
    for row in rows:
        for field in ("repeat", "outer_fold", "task_id"):
            if row.get(field) not in {"", None}:
                row[field] = int(row[field])
        for field in ("probability_pd", "inner_macro_f1", "alpha"):
            if row.get(field) not in {"", None}:
                row[field] = float(row[field])
    return rows


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"completed_fold_keys": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_checkpoint(
    path: Path,
    *,
    completed_keys: set[str],
    config: FusionStudyConfig,
    started_at: str,
    command: str,
) -> None:
    save_json(
        {
            "github_issue": config.issue_id,
            "started_at": started_at,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": command,
            "completed_fold_keys": sorted(completed_keys),
            "resume_command_hint": command + " --resume" if "--resume" not in command else command,
        },
        path,
    )


def _fold_key(split: GroupedSplit) -> str:
    return f"repeat_{split.repeat:02d}_fold_{split.fold:02d}"


def _checksum(data: Any) -> str:
    payload = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _eta(elapsed: float, completed: int, total: int) -> float:
    if completed <= 0:
        return 0.0
    return max((elapsed / completed) * max(total - completed, 0), 0.0)


def _timestamp_from_iso(value: str) -> float | None:
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _format_seconds(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return "N/A"
    preferred = [
        "representation",
        "level",
        "classifier",
        "task_fusion",
        "task_id",
        "balanced_accuracy",
        "macro_f1",
        "pd_recall",
        "h_recall",
        "mcc",
        "roc_auc",
        "status",
    ]
    keys = [key for key in preferred if key in rows[0]]
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for row in rows[:80]:
        lines.append("| " + " | ".join(_md_value(row.get(key)) for key in keys) + " |")
    return "\n".join(lines)


def _dict_to_markdown(data: Any, indent: int = 0) -> str:
    prefix = "  " * indent
    if isinstance(data, dict):
        lines = []
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                lines.append(f"{prefix}- {key}:")
                lines.append(_dict_to_markdown(value, indent + 1))
            else:
                lines.append(f"{prefix}- {key}: {_md_value(value)}")
        return "\n".join(lines)
    if isinstance(data, list):
        if not data:
            return f"{prefix}- N/A"
        lines = []
        for item in data:
            if isinstance(item, dict):
                lines.append(_dict_to_markdown(item, indent + 1))
            else:
                lines.append(f"{prefix}- {_md_value(item)}")
        return "\n".join(lines)
    return f"{prefix}- {_md_value(data)}"


def _md_value(value: Any) -> str:
    if value is None or value == "":
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _short_result(row: dict[str, Any] | None) -> str:
    if not row:
        return "N/A"
    return f"{row.get('representation')} {row.get('classifier')} {row.get('task_fusion')} macro_f1={row.get('macro_f1')}"
