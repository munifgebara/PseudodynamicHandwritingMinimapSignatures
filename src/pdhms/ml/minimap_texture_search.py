"""Nested grouped grid search for minimap texture descriptors and demographics."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import logging
import platform
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from pdhms.features.texture_descriptors import (
    TextureImageConfig,
    descriptor_inventory,
    extract_descriptor_block,
    load_minimap_texture_image,
)
from pdhms.ml.evaluation import (
    bootstrap_metric_ci_by_subject,
    compute_extended_binary_metrics,
    summarize_metric_distribution,
)
from pdhms.ml.experiment_runner import normalize_class_label, parse_minimap_filename
from pdhms.ml.minimap_subject_fusion import fuse_task_predictions, reliability_weights
from pdhms.ml.nested_group_cv import GroupedSplit, inner_group_splits, repeated_stratified_group_splits
from pdhms.ml.statistical_analysis import (
    align_subject_level_predictions,
    paired_comparison_from_aligned,
)
from pdhms.pahaw.dataset_index import normalize_subject_id
from pdhms.utils.experiment_io import (
    save_confusion_matrix_figure,
    save_csv,
    save_json,
    save_markdown,
)
from pdhms.utils.gpu import ComputeDevice, resolve_compute_device
from pdhms.utils.io import ensure_directory
from pdhms.utils.search_logging import log_search_event

LOGGER = logging.getLogger(__name__)
LABELS = ("H", "PD")


@dataclass(frozen=True)
class MinimapTextureSearchConfig:
    """Configuration for the minimap texture grid search."""

    issue_id: str
    issue_url: str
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
    device: str = "auto"
    stream_logs: bool = True
    resume: bool = False
    overwrite: bool = False


@dataclass(frozen=True)
class TextureSearchSample:
    """One labeled minimap sample with allowed demographic covariates."""

    path: Path
    subject_id: str
    task_id: int
    label: str
    age: float | None
    sex: str | None


@dataclass(frozen=True)
class TextureSearchResult:
    """Summary returned after a minimap texture search run."""

    issue_id: str
    issue_url: str
    output_dirs: dict[str, Path]
    best_texture_only: dict[str, Any] | None
    age_sex_only: dict[str, Any] | None
    best_texture_age_sex: dict[str, Any] | None
    start_time: str
    end_time: str
    duration_seconds: float
    completed_folds: int
    total_folds: int
    log_file: Path


def run_minimap_texture_search(
    config: MinimapTextureSearchConfig,
    *,
    command: str = "",
) -> TextureSearchResult:
    """Run the minimap texture grid-search study."""

    started = time.time()
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    output_dirs = _prepare_output_dirs(config)
    LOGGER.info("%s minimap texture search started outputs=%s", config.issue_id, output_dirs["metrics"])
    device_info = resolve_compute_device(config.device)
    LOGGER.info(
        "device_requested=%s selected=%s backend=%s gpu=%s reason=%s",
        device_info.requested,
        device_info.selected,
        device_info.backend,
        device_info.gpu_name,
        device_info.reason,
    )

    metadata, metadata_audit = load_allowed_metadata(config.metadata_path)
    samples, warnings = load_texture_samples(config.minimaps_root, config.tasks, metadata)
    if not samples:
        raise ValueError("No labeled minimap samples were found for the requested tasks.")
    subject_ids, subject_labels = _subject_rows(samples)
    splits = repeated_stratified_group_splits(
        subject_labels,
        subject_ids,
        n_splits=config.outer_folds,
        repeats=config.repeats,
        random_seed=config.random_seed,
    )
    split_records = [split.to_record(subject_ids=subject_ids, labels=subject_labels) for split in splits]
    save_json(split_records, output_dirs["metrics"] / "cv_splits.json")
    save_json(metadata_audit, output_dirs["metrics"] / "metadata_audit.json")
    save_markdown(_metadata_audit_markdown(metadata_audit), output_dirs["reports"] / "metadata_audit.md")

    LOGGER.info("samples=%s subjects=%s splits=%s", len(samples), len(subject_ids), len(splits))
    image_config = _image_config_for_mode(config.mode)
    descriptor_sets = descriptor_sets_for_mode(config.mode)
    descriptor_blocks = sorted({block for blocks in descriptor_sets.values() for block in blocks})
    descriptor_cache = {
        block: _load_or_create_descriptor_cache(block, samples, image_config, output_dirs["cache"], device_info)
        for block in descriptor_blocks
    }
    descriptor_cache_manifest = {
        block: payload["manifest"] for block, payload in descriptor_cache.items()
    }
    save_json(descriptor_cache_manifest, output_dirs["metrics"] / "descriptor_cache_manifest.json")
    save_json(
        {"blocks": descriptor_inventory(), "sets": descriptor_sets},
        output_dirs["metrics"] / "descriptor_inventory.json",
    )

    checkpoint_path = output_dirs["metrics"] / "checkpoint.json"
    completed_keys = set()
    task_rows: list[dict[str, Any]] = []
    subject_rows_out: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    if config.resume and checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        completed_keys = set(checkpoint.get("completed_config_keys", []))
        task_rows = _read_csv_dicts(output_dirs["metrics"] / "all_oof_predictions.csv", level="task")
        subject_rows_out = _read_csv_dicts(output_dirs["metrics"] / "all_oof_predictions.csv", level="subject")
        grid_rows = _read_csv_dicts(output_dirs["metrics"] / "grid_search_results.csv")
        LOGGER.info("resume completed_configs=%s task_rows=%s subject_rows=%s", len(completed_keys), len(task_rows), len(subject_rows_out))
    elif config.overwrite:
        for path in (
            output_dirs["metrics"] / "all_oof_predictions.csv",
            output_dirs["metrics"] / "grid_search_results.csv",
        ):
            if path.exists():
                path.unlink()

    total_configs = _estimated_config_count(config, descriptor_sets, splits)
    processed_configs = len(completed_keys)
    for split_index, split in enumerate(splits, start=1):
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

        fold_task_rows, fold_subject_rows, fold_grid_rows, processed_configs = _run_split(
            config=config,
            samples=samples,
            descriptor_sets=descriptor_sets,
            descriptor_cache=descriptor_cache,
            split=split,
            train_subjects=train_subjects,
            test_subjects=test_subjects,
            completed_keys=completed_keys,
            processed_configs=processed_configs,
            total_configs=total_configs,
            started=started,
        )
        task_rows.extend(fold_task_rows)
        subject_rows_out.extend(fold_subject_rows)
        grid_rows.extend(fold_grid_rows)
        completed_keys.update(str(row["config_key"]) for row in fold_grid_rows)
        _save_partial_outputs(output_dirs, task_rows, subject_rows_out, grid_rows)
        _save_checkpoint(
            checkpoint_path,
            config=config,
            started_at=started_at,
            completed_keys=completed_keys,
            split_records=split_records,
            command=command,
            device_info=device_info,
        )

    summary_payload = _save_final_outputs(
        config=config,
        output_dirs=output_dirs,
        samples=samples,
        warnings=warnings,
        metadata_audit=metadata_audit,
        descriptor_sets=descriptor_sets,
        descriptor_cache_manifest=descriptor_cache_manifest,
        task_rows=task_rows,
        subject_rows=subject_rows_out,
        grid_rows=grid_rows,
        split_records=split_records,
        started_at=started_at,
        started=started,
        command=command,
        device_info=device_info,
    )
    end_time = summary_payload["run_manifest"]["end_time"]
    duration = float(summary_payload["run_manifest"]["duration_seconds"])
    return TextureSearchResult(
        issue_id=config.issue_id,
        issue_url=config.issue_url,
        output_dirs=output_dirs,
        best_texture_only=summary_payload["best_texture_only"],
        age_sex_only=summary_payload["age_sex_only"],
        best_texture_age_sex=summary_payload["best_texture_age_sex"],
        start_time=started_at,
        end_time=end_time,
        duration_seconds=duration,
        completed_folds=len(splits),
        total_folds=len(splits),
        log_file=output_dirs["logs"] / "run.log",
    )


def load_allowed_metadata(metadata_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load only subject ID, label, Age, and Sex from the PaHaW workbook."""

    workbook = load_workbook(metadata_path, read_only=True, data_only=True)
    worksheet = workbook.active
    rows = worksheet.iter_rows(values_only=True)
    header = next(rows, None)
    if header is None:
        raise ValueError(f"Metadata workbook has no header row: {metadata_path}")
    column_map = _detect_metadata_columns(header)
    for required in ("subject_id", "label", "age", "sex"):
        if required not in column_map:
            raise ValueError(f"Could not detect required metadata column {required!r}.")

    values_by_column: dict[str, list[Any]] = defaultdict(list)
    metadata: dict[str, dict[str, Any]] = {}
    sex_mapping: dict[str, str] = {}
    label_mapping: dict[str, str] = {}
    for row in rows:
        subject_value = row[column_map["subject_id"]] if column_map["subject_id"] < len(row) else None
        if subject_value is None:
            continue
        subject_id = normalize_subject_id(subject_value)
        raw_label = row[column_map["label"]] if column_map["label"] < len(row) else None
        raw_age = row[column_map["age"]] if column_map["age"] < len(row) else None
        raw_sex = row[column_map["sex"]] if column_map["sex"] < len(row) else None
        label = normalize_class_label(raw_label)
        sex = normalize_sex(raw_sex)
        age = _to_float(raw_age)
        for key, value in (("label", raw_label), ("age", raw_age), ("sex", raw_sex)):
            if value is not None:
                values_by_column[key].append(value)
        if raw_sex is not None:
            sex_mapping[str(raw_sex)] = sex
        if raw_label is not None and label is not None:
            label_mapping[str(raw_label)] = label
        if label is None:
            continue
        metadata[subject_id] = {
            "subject_id": subject_id,
            "label": label,
            "age": age,
            "sex": sex,
        }

    audit = {
        "metadata_path": str(metadata_path),
        "detected_columns": {key: str(header[index]) for key, index in column_map.items()},
        "used_columns": ["subject_id", "label", "age", "sex"],
        "excluded_columns": [str(name) for idx, name in enumerate(header) if idx not in set(column_map.values())],
        "original_values": {
            key: sorted({str(value) for value in values})
            for key, values in values_by_column.items()
        },
        "label_mapping": label_mapping,
        "sex_mapping": sex_mapping,
        "missing_age_subjects": sum(1 for item in metadata.values() if item["age"] is None),
        "missing_sex_subjects": sum(1 for item in metadata.values() if item["sex"] is None),
        "sex_counts": dict(Counter(str(item["sex"]) for item in metadata.values())),
        "age_by_class": _age_by_class(metadata.values()),
        "note": "Only subject ID, class label, Age, and Sex are loaded. Other clinical variables are excluded from feature matrices.",
    }
    return metadata, audit


def normalize_sex(value: Any) -> str | None:
    """Normalize sex values without inferring numeric code semantics."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    normalized = "".join(ch for ch in text.lower() if ch.isalnum())
    if normalized in {"m", "male", "man", "masculino", "hombre"}:
        return "M"
    if normalized in {"f", "female", "woman", "feminino", "mujer"}:
        return "F"
    if normalized in {"0", "1"}:
        return f"code_{normalized}"
    return text.upper()


def load_texture_samples(
    minimaps_root: Path,
    tasks: Sequence[int],
    metadata: dict[str, dict[str, Any]],
) -> tuple[list[TextureSearchSample], list[str]]:
    """Load minimap samples with allowed covariates."""

    task_filter = set(int(task) for task in tasks)
    samples = []
    warnings = []
    for path in sorted(Path(minimaps_root).rglob("*.png")):
        parsed = parse_minimap_filename(path)
        if parsed is None:
            warnings.append(f"Skipped unrecognized minimap filename: {path}")
            continue
        subject_id, task_id = parsed
        if task_filter and task_id not in task_filter:
            continue
        row = metadata.get(subject_id)
        if row is None:
            warnings.append(f"Skipped minimap without allowed metadata: {path}")
            continue
        samples.append(
            TextureSearchSample(
                path=path,
                subject_id=subject_id,
                task_id=int(task_id),
                label=str(row["label"]),
                age=row["age"],
                sex=row["sex"],
            )
        )
    samples.sort(key=lambda item: (int(item.subject_id), item.task_id, str(item.path)))
    return samples, warnings


def descriptor_sets_for_mode(mode: str) -> dict[str, tuple[str, ...]]:
    """Return controlled descriptor sets for a run mode."""

    base = {
        "D1_grayscale_lbp": ("grayscale_lbp",),
        "D2_rgb_lbp": ("rgb_lbp",),
        "D3_rgb_multiscale_lbp": ("rgb_multiscale_lbp",),
        "D4_opponent_lbp": ("opponent_lbp",),
        "D5_glcm_grayscale": ("glcm_grayscale",),
        "D6_glcm_rgb": ("glcm_rgb",),
        "D7_gabor_grayscale": ("gabor_grayscale",),
        "D8_gabor_rgb": ("gabor_rgb",),
        "D9_hog": ("hog",),
        "D10_lpq": ("lpq",),
        "D11_wavelet_grayscale": ("wavelet_grayscale",),
        "D12_wavelet_rgb": ("wavelet_rgb",),
        "D13_semantic_color_statistics": ("semantic_color_statistics",),
    }
    if mode == "quick":
        return {key: base[key] for key in ("D1_grayscale_lbp", "D2_rgb_lbp", "D3_rgb_multiscale_lbp", "D5_glcm_grayscale", "D7_gabor_grayscale")}
    combos = {
        "C1_lbp_glcm_rgb": ("rgb_multiscale_lbp", "glcm_rgb"),
        "C2_lbp_gabor_rgb": ("rgb_multiscale_lbp", "gabor_rgb"),
        "C3_lbp_hog": ("rgb_multiscale_lbp", "hog"),
        "C4_lbp_wavelet_rgb": ("rgb_multiscale_lbp", "wavelet_rgb"),
        "C5_lbp_color_stats": ("rgb_multiscale_lbp", "semantic_color_statistics"),
        "C6_lbp_glcm_gabor_rgb": ("rgb_multiscale_lbp", "glcm_rgb", "gabor_rgb"),
        "C7_lbp_glcm_wavelet_rgb": ("rgb_multiscale_lbp", "glcm_rgb", "wavelet_rgb"),
        "C8_lbp_gabor_color": ("rgb_multiscale_lbp", "gabor_rgb", "semantic_color_statistics"),
        "C9_inner_selected_lbp_non_lbp": ("rgb_multiscale_lbp", "glcm_rgb"),
        "C10_compact_complete": (
            "rgb_multiscale_lbp",
            "glcm_rgb",
            "gabor_rgb",
            "wavelet_rgb",
            "semantic_color_statistics",
        ),
    }
    return {**base, **combos}


def scenario_parts_for_mode(mode: str) -> tuple[str, ...]:
    """Return scenarios to evaluate."""

    if mode == "quick":
        return ("texture_only", "texture_age_sex")
    if mode == "full":
        return ("texture_only", "texture_age", "texture_sex", "texture_age_sex")
    return ("texture_only", "texture_age_sex")


def _scenarios_for_descriptor(mode: str, descriptor_set: str) -> tuple[str, ...]:
    """Return scenarios for one descriptor set."""

    scenarios = list(scenario_parts_for_mode(mode))
    if mode == "moderate" and descriptor_set == "D3_rgb_multiscale_lbp":
        scenarios.extend(["texture_age", "texture_sex"])
    return tuple(dict.fromkeys(scenarios))


def _modeling_strategies_for_descriptor(mode: str, descriptor_set: str) -> tuple[str, ...]:
    """Return modeling strategies evaluated for one descriptor set."""

    if mode == "full" or mode == "quick":
        return ("shared_task", "task_specific")
    task_specific_sets = {
        "D3_rgb_multiscale_lbp",
        "C5_lbp_color_stats",
        "C10_compact_complete",
    }
    if descriptor_set in task_specific_sets:
        return ("shared_task", "task_specific")
    return ("shared_task",)


def classifier_names_for_mode(mode: str) -> tuple[str, ...]:
    """Return classifier family names included in the nested grid."""

    if mode == "quick":
        return ("logistic_regression", "linear_svm")
    return ("logistic_regression", "linear_svm", "rbf_svm", "random_forest", "extra_trees")


def _fusion_thresholds_for_mode(mode: str) -> tuple[float, ...]:
    """Return subject-fusion thresholds evaluated in each mode."""

    if mode == "full":
        return (0.40, 0.45, 0.50, 0.55, 0.60)
    return (0.50,)


def _run_split(
    *,
    config: MinimapTextureSearchConfig,
    samples: Sequence[TextureSearchSample],
    descriptor_sets: dict[str, tuple[str, ...]],
    descriptor_cache: dict[str, dict[str, Any]],
    split: GroupedSplit,
    train_subjects: set[str],
    test_subjects: set[str],
    completed_keys: set[str],
    processed_configs: int,
    total_configs: int,
    started: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int]:
    task_rows: list[dict[str, Any]] = []
    subject_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    sample_index = {sample.path: idx for idx, sample in enumerate(samples)}

    # Age/sex-only baseline is subject-level and does not load texture features.
    config_key = _config_key(split, "subject", "none", "age_sex_only")
    if config_key not in completed_keys:
        rows, grid_row = _fit_predict_age_sex_only(config, samples, split, train_subjects, test_subjects, config_key)
        subject_rows.extend(rows)
        grid_rows.append(grid_row)
        processed_configs += 1
        _log_config_progress(config, split, processed_configs, total_configs, started, config_key, grid_row)

    for descriptor_set, blocks in descriptor_sets.items():
        matrix = _descriptor_set_matrix(descriptor_cache, blocks)
        feature_names = _descriptor_set_feature_names(descriptor_cache, blocks)
        if matrix.shape[1] == 0:
            continue
        for scenario in _scenarios_for_descriptor(config.mode, descriptor_set):
            for modeling in _modeling_strategies_for_descriptor(config.mode, descriptor_set):
                config_key = _config_key(split, modeling, descriptor_set, scenario)
                if config_key in completed_keys:
                    continue
                if modeling == "shared_task":
                    fold_task_rows, grid_row, task_scores = _fit_predict_shared_task(
                        config=config,
                        samples=samples,
                        matrix=matrix,
                        feature_names=feature_names,
                        scenario=scenario,
                        descriptor_set=descriptor_set,
                        split=split,
                        train_subjects=train_subjects,
                        test_subjects=test_subjects,
                        config_key=config_key,
                    )
                else:
                    fold_task_rows, grid_row, task_scores = _fit_predict_task_specific(
                        config=config,
                        samples=samples,
                        matrix=matrix,
                        feature_names=feature_names,
                        scenario=scenario,
                        descriptor_set=descriptor_set,
                        split=split,
                        train_subjects=train_subjects,
                        test_subjects=test_subjects,
                        sample_index=sample_index,
                        config_key=config_key,
                    )
                weights = reliability_weights(task_scores)
                fold_subject_rows = fuse_task_predictions(
                    fold_task_rows,
                    task_weights=weights,
                    thresholds=_fusion_thresholds_for_mode(config.mode),
                )
                task_rows.extend(fold_task_rows)
                subject_rows.extend(fold_subject_rows)
                grid_rows.append(grid_row)
                processed_configs += 1
                _log_config_progress(config, split, processed_configs, total_configs, started, config_key, grid_row)
    return task_rows, subject_rows, grid_rows, processed_configs


def _fit_predict_age_sex_only(
    config: MinimapTextureSearchConfig,
    samples: Sequence[TextureSearchSample],
    split: GroupedSplit,
    train_subjects: set[str],
    test_subjects: set[str],
    config_key: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    subject_samples = _unique_subject_samples(samples)
    train_indices = [i for i, sample in enumerate(subject_samples) if sample.subject_id in train_subjects]
    test_indices = [i for i, sample in enumerate(subject_samples) if sample.subject_id in test_subjects]
    frame = _feature_frame(np.zeros((len(subject_samples), 0)), [], subject_samples, "age_sex_only")
    labels = np.asarray([sample.label for sample in subject_samples])
    groups = np.asarray([sample.subject_id for sample in subject_samples])
    model, grid_record = _fit_grid_model(
        config=config,
        frame=frame,
        labels=labels,
        groups=groups,
        train_indices=np.asarray(train_indices, dtype=int),
        scenario="age_sex_only",
        descriptor_set="none",
        config_key=config_key,
        task_id="subject",
    )
    pred_rows = _predict_rows(
        model,
        frame.iloc[test_indices],
        [subject_samples[i] for i in test_indices],
        split=split,
        scenario="age_sex_only",
        descriptor_set="none",
        modeling="subject_only",
        level="subject",
        fusion="none",
        selected_threshold=0.5,
    )
    return pred_rows, grid_record


def _fit_predict_shared_task(
    *,
    config: MinimapTextureSearchConfig,
    samples: Sequence[TextureSearchSample],
    matrix: np.ndarray,
    feature_names: Sequence[str],
    scenario: str,
    descriptor_set: str,
    split: GroupedSplit,
    train_subjects: set[str],
    test_subjects: set[str],
    config_key: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[int, float]]:
    train_indices = np.asarray([i for i, sample in enumerate(samples) if sample.subject_id in train_subjects], dtype=int)
    test_indices = np.asarray([i for i, sample in enumerate(samples) if sample.subject_id in test_subjects], dtype=int)
    frame = _feature_frame(matrix, feature_names, samples, scenario)
    labels = np.asarray([sample.label for sample in samples])
    groups = np.asarray([sample.subject_id for sample in samples])
    model, grid_record = _fit_grid_model(
        config=config,
        frame=frame,
        labels=labels,
        groups=groups,
        train_indices=train_indices,
        scenario=scenario,
        descriptor_set=descriptor_set,
        config_key=config_key,
        task_id="all",
    )
    rows = _predict_rows(
        model,
        frame.iloc[test_indices],
        [samples[i] for i in test_indices],
        split=split,
        scenario=scenario,
        descriptor_set=descriptor_set,
        modeling="shared_task",
        level="task",
        fusion="none",
        selected_threshold=0.5,
    )
    task_scores = _task_scores_from_train_predictions(model, frame, labels, samples, train_indices)
    return rows, grid_record, task_scores


def _fit_predict_task_specific(
    *,
    config: MinimapTextureSearchConfig,
    samples: Sequence[TextureSearchSample],
    matrix: np.ndarray,
    feature_names: Sequence[str],
    scenario: str,
    descriptor_set: str,
    split: GroupedSplit,
    train_subjects: set[str],
    test_subjects: set[str],
    sample_index: dict[Path, int],
    config_key: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[int, float]]:
    labels = np.asarray([sample.label for sample in samples])
    groups = np.asarray([sample.subject_id for sample in samples])
    frame = _feature_frame(matrix, feature_names, samples, scenario)
    rows: list[dict[str, Any]] = []
    task_scores: dict[int, float] = {}
    task_grid_records: list[dict[str, Any]] = []
    for task_id in sorted({sample.task_id for sample in samples}):
        task_indices = np.asarray([sample_index[sample.path] for sample in samples if sample.task_id == task_id], dtype=int)
        train_indices = np.asarray([idx for idx in task_indices if samples[idx].subject_id in train_subjects], dtype=int)
        test_indices = np.asarray([idx for idx in task_indices if samples[idx].subject_id in test_subjects], dtype=int)
        if len(train_indices) < 4 or len(test_indices) == 0 or len(set(labels[train_indices])) < 2:
            continue
        model, grid_record = _fit_grid_model(
            config=config,
            frame=frame,
            labels=labels,
            groups=groups,
            train_indices=train_indices,
            scenario=scenario,
            descriptor_set=descriptor_set,
            config_key=f"{config_key}_task{task_id:02d}",
            task_id=task_id,
        )
        task_scores[int(task_id)] = float(grid_record.get("best_inner_macro_f1") or 0.5)
        task_grid_records.append(grid_record)
        rows.extend(
            _predict_rows(
                model,
                frame.iloc[test_indices],
                [samples[i] for i in test_indices],
                split=split,
                scenario=scenario,
                descriptor_set=descriptor_set,
                modeling="task_specific",
                level="task",
                fusion="none",
                selected_threshold=0.5,
            )
        )
    aggregate_grid = _aggregate_task_grid_records(config_key, task_grid_records, descriptor_set, scenario, split)
    return rows, aggregate_grid, task_scores


def _fit_grid_model(
    *,
    config: MinimapTextureSearchConfig,
    frame: pd.DataFrame,
    labels: np.ndarray,
    groups: np.ndarray,
    train_indices: np.ndarray,
    scenario: str,
    descriptor_set: str,
    config_key: str,
    task_id: int | str,
) -> tuple[BaseEstimator, dict[str, Any]]:
    train_frame = frame.iloc[train_indices]
    train_labels = labels[train_indices]
    train_groups = groups[train_indices]
    inner_cv = inner_group_splits(
        train_labels,
        train_groups,
        n_splits=config.inner_folds,
        random_seed=config.random_seed + int(abs(hash(config_key)) % 10000),
    )
    pipeline = Pipeline(
        [
            ("preprocess", _preprocessor(train_frame)),
            ("selector", "passthrough"),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced")),
        ]
    )
    if inner_cv:
        grid = GridSearchCV(
            pipeline,
            param_grid=_param_grid(config, train_frame),
            scoring={
                "macro_f1": "f1_macro",
                "balanced_accuracy": "balanced_accuracy",
                "mcc": "matthews_corrcoef",
                "roc_auc": "roc_auc",
            },
            refit="macro_f1",
            cv=inner_cv,
            n_jobs=config.n_jobs,
            error_score=np.nan,
        )
        LOGGER.info(
            "repeat=%s fold=%s scenario=%s descriptor=%s task=%s stage=grid_start candidates=%s",
            config_key.split("_")[0],
            config_key.split("_")[1] if "_" in config_key else "",
            scenario,
            descriptor_set,
            task_id,
            len(grid.get_params()["param_grid"]),
        )
        grid.fit(train_frame, train_labels, groups=train_groups)
        model: BaseEstimator = grid.best_estimator_
        best_params = _json_safe_params(grid.best_params_)
        best_score = float(grid.best_score_) if np.isfinite(grid.best_score_) else None
    else:
        model = pipeline.set_params(**_first_param_candidate(config, train_frame))
        model.fit(train_frame, train_labels)
        best_params = _json_safe_params(model.get_params())
        best_score = None
    return model, {
        "config_key": config_key,
        "repeat": _split_part(config_key, "r"),
        "outer_fold": _split_part(config_key, "f"),
        "task_id": task_id,
        "scenario": scenario,
        "descriptor_set": descriptor_set,
        "modeling": "task_specific" if "task" in str(task_id) else "",
        "best_inner_macro_f1": best_score,
        "best_classifier": _best_classifier_name(model),
        "best_params": json.dumps(best_params, sort_keys=True),
        "n_train_rows": int(len(train_indices)),
        "n_features_input": int(train_frame.shape[1]),
    }


def _predict_rows(
    model: BaseEstimator,
    frame: pd.DataFrame,
    samples: Sequence[TextureSearchSample],
    *,
    split: GroupedSplit,
    scenario: str,
    descriptor_set: str,
    modeling: str,
    level: str,
    fusion: str,
    selected_threshold: float,
) -> list[dict[str, Any]]:
    predictions = model.predict(frame)
    probabilities = _probability_pd(model, frame)
    rows = []
    selected_classifier = _best_classifier_name(model)
    for sample, y_pred, probability in zip(samples, predictions, probabilities):
        rows.append(
            {
                "repeat": split.repeat,
                "outer_fold": split.fold,
                "subject_id": sample.subject_id,
                "task_id": sample.task_id if level == "task" else "",
                "scenario": scenario,
                "descriptor_set": descriptor_set,
                "classifier": "nested_grid",
                "selected_classifier": selected_classifier,
                "modeling": modeling,
                "level": level,
                "fusion": fusion,
                "selected_tasks": str(sample.task_id) if level == "task" else "",
                "selected_threshold": selected_threshold,
                "y_true": sample.label,
                "y_pred": str(y_pred),
                "probability_pd": float(probability),
            }
        )
    return rows


def _probability_pd(model: BaseEstimator, frame: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(frame)
        classes = list(getattr(model, "classes_", LABELS))
        if "PD" in classes:
            return np.asarray(probabilities[:, classes.index("PD")], dtype=float)
    decision = model.decision_function(frame)
    decision = np.asarray(decision, dtype=float)
    return 1.0 / (1.0 + np.exp(-decision))


def _param_grid(config: MinimapTextureSearchConfig, frame: pd.DataFrame) -> list[dict[str, Any]]:
    classifier_names = classifier_names_for_mode(config.mode)
    selectors = _selectors_for_mode(config.mode, _estimated_preprocessed_width(frame))
    grid: list[dict[str, Any]] = []
    if "logistic_regression" in classifier_names:
        c_values = [0.1, 1.0] if config.mode in {"quick", "moderate"} else [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        grid.append(
            {
                "selector": selectors,
                "clf": [LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear")],
                "clf__C": c_values,
            }
        )
    if "linear_svm" in classifier_names:
        c_values = [0.1, 1.0] if config.mode in {"quick", "moderate"} else [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        grid.append(
            {
                "selector": selectors,
                "clf": [SVC(kernel="linear", class_weight="balanced", probability=True)],
                "clf__C": c_values,
            }
        )
    if "rbf_svm" in classifier_names:
        grid.append(
            {
                "selector": selectors,
                "clf": [SVC(kernel="rbf", class_weight="balanced", probability=True)],
                "clf__C": [1.0] if config.mode != "full" else [0.1, 1.0, 10.0, 100.0],
                "clf__gamma": ["scale"] if config.mode != "full" else ["scale", "auto", 0.001, 0.01, 0.1],
            }
        )
    if "random_forest" in classifier_names:
        grid.append(
            {
                "selector": ["passthrough"],
                "clf": [RandomForestClassifier(n_estimators=200 if config.mode == "moderate" else 300, class_weight="balanced", random_state=config.random_seed, n_jobs=1)],
                "clf__max_depth": [None] if config.mode == "moderate" else ([None, 10] if config.mode == "quick" else [None, 5, 10, 20]),
                "clf__min_samples_leaf": [1] if config.mode == "moderate" else ([1, 2] if config.mode == "quick" else [1, 2, 4]),
                "clf__max_features": ["sqrt"],
            }
        )
    if "extra_trees" in classifier_names:
        grid.append(
            {
                "selector": ["passthrough"],
                "clf": [ExtraTreesClassifier(n_estimators=200 if config.mode == "moderate" else 300, class_weight="balanced", random_state=config.random_seed, n_jobs=1)],
                "clf__max_depth": [None] if config.mode == "moderate" else ([None, 10] if config.mode == "quick" else [None, 5, 10, 20]),
                "clf__min_samples_leaf": [1] if config.mode == "moderate" else ([1, 2] if config.mode == "quick" else [1, 2, 4]),
                "clf__max_features": ["sqrt"],
            }
        )
    return grid


def _selectors_for_mode(mode: str, n_features: int) -> list[Any]:
    selectors: list[Any] = ["passthrough", VarianceThreshold()]
    if mode == "moderate":
        if n_features > 100:
            selectors.append(SelectKBest(score_func=_safe_f_classif, k=100))
        return selectors
    k_values = [10, 30] if mode == "quick" else [10, 20, 50, 100, 200]
    if mode == "full":
        k_values = [10, 20, 30, 50, 100, 200]
    for k in k_values:
        if k < n_features:
            selectors.append(SelectKBest(score_func=_safe_f_classif, k=k))
    if n_features > 20 and mode != "quick":
        selectors.append(SelectKBest(score_func=mutual_info_classif, k=min(50, n_features - 1)))
    for variance in ((0.95,) if mode == "quick" else (0.90, 0.95, 0.99)):
        if n_features > 3:
            selectors.append(PCA(n_components=variance, random_state=42))
    return selectors


def _safe_f_classif(x_matrix: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run f_classif while converting constant-feature warnings to finite values."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(divide="ignore", invalid="ignore"):
            scores, p_values = f_classif(x_matrix, y)
    return (
        np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(p_values, nan=1.0, posinf=1.0, neginf=1.0),
    )


def _first_param_candidate(config: MinimapTextureSearchConfig, frame: pd.DataFrame) -> dict[str, Any]:
    grid = _param_grid(config, frame)[0]
    return {key: value[0] if isinstance(value, list) else value for key, value in grid.items()}


def _preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = [column for column in frame.columns if column != "sex"]
    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if "sex" in frame.columns:
        transformers.append(
            (
                "sex",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                ["sex"],
            )
        )
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


def _feature_frame(
    matrix: np.ndarray,
    feature_names: Sequence[str],
    samples: Sequence[TextureSearchSample],
    scenario: str,
) -> pd.DataFrame:
    data: dict[str, Any] = {}
    if "texture" in scenario:
        for index, name in enumerate(feature_names):
            data[name] = matrix[:, index]
    if scenario in {"age_sex_only", "texture_age", "texture_age_sex"}:
        data["age"] = [sample.age for sample in samples]
    if scenario in {"age_sex_only", "texture_sex", "texture_age_sex"}:
        data["sex"] = [sample.sex for sample in samples]
    return pd.DataFrame(data)


def _load_or_create_descriptor_cache(
    block: str,
    samples: Sequence[TextureSearchSample],
    image_config: Any,
    cache_dir: Path,
    device_info: ComputeDevice | None = None,
) -> dict[str, Any]:
    ensure_directory(cache_dir)
    if device_info is None:
        device_info = resolve_compute_device("cpu")
    block_device = _descriptor_device(block, device_info)
    checksum_extra = {"block": block, **image_config.__dict__}
    if block_device.selected == "cuda":
        checksum_extra.update({"device": block_device.selected, "backend": block_device.backend})
    checksum = _input_checksum([sample.path for sample in samples], extra=checksum_extra)
    device_suffix = f"_{block_device.backend}_{block_device.selected}" if block_device.selected == "cuda" else ""
    stem = f"{block}_size{image_config.image_size}_{image_config.crop_mode}{device_suffix}"
    npz_path = cache_dir / f"{stem}.npz"
    manifest_path = cache_dir / f"{stem}.json"
    if npz_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("checksum") == checksum:
            payload = np.load(npz_path, allow_pickle=True)
            LOGGER.info("descriptor_cache_hit block=%s features=%s", block, int(payload["matrix"].shape[1]))
            return {
                "matrix": payload["matrix"],
                "feature_names": list(payload["feature_names"]),
                "manifest": manifest,
            }
    LOGGER.info(
        "descriptor_cache_build block=%s samples=%s device=%s backend=%s",
        block,
        len(samples),
        block_device.selected,
        block_device.backend,
    )
    rows = []
    feature_names: tuple[str, ...] | None = None
    statuses = []
    notes = []
    cache_started = time.time()
    for sample_index, sample in enumerate(samples, start=1):
        rgb = load_minimap_texture_image(sample.path, image_config)
        result = extract_descriptor_block(rgb, block, device=block_device.selected)
        statuses.append(result.status)
        notes.append(result.note)
        if result.status != "completed":
            rows.append(np.empty(0, dtype=np.float64))
            feature_names = ()
        else:
            rows.append(result.values)
            feature_names = result.feature_names
        if sample_index == len(samples) or sample_index % 50 == 0:
            LOGGER.info(
                "descriptor_cache_progress block=%s processed=%s/%s elapsed_seconds=%.1f",
                block,
                sample_index,
                len(samples),
                time.time() - cache_started,
            )
    matrix = np.vstack(rows) if rows and rows[0].size else np.zeros((len(samples), 0), dtype=np.float64)
    names = list(feature_names or ())
    manifest = {
        "descriptor": block,
        "parameters": image_config.__dict__,
        "checksum": checksum,
        "n_samples": len(samples),
        "n_features": int(matrix.shape[1]),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status_counts": dict(Counter(statuses)),
        "notes": sorted({note for note in notes if note}),
        "compute_device": block_device.to_dict(),
        "accelerated": block_device.selected == "cuda",
    }
    np.savez_compressed(npz_path, matrix=matrix, feature_names=np.asarray(names, dtype=object))
    save_json(manifest, manifest_path)
    return {"matrix": matrix, "feature_names": names, "manifest": manifest}


def _descriptor_device(block: str, device_info: ComputeDevice) -> ComputeDevice:
    if block in {"gabor_grayscale", "gabor_rgb"} and device_info.selected == "cuda":
        return device_info
    if block in {"gabor_grayscale", "gabor_rgb"}:
        return device_info
    return ComputeDevice(
        requested=device_info.requested,
        selected="cpu",
        backend="numpy",
        cuda_available=device_info.cuda_available,
        gpu_name=device_info.gpu_name,
        reason="Descriptor block has no GPU implementation; using CPU.",
    )


def _descriptor_set_matrix(descriptor_cache: dict[str, dict[str, Any]], blocks: Sequence[str]) -> np.ndarray:
    matrices = [descriptor_cache[block]["matrix"] for block in blocks]
    matrices = [matrix for matrix in matrices if matrix.shape[1] > 0]
    if not matrices:
        first = next(iter(descriptor_cache.values()))["matrix"]
        return np.zeros((first.shape[0], 0), dtype=float)
    return np.hstack(matrices).astype(np.float64)


def _descriptor_set_feature_names(descriptor_cache: dict[str, dict[str, Any]], blocks: Sequence[str]) -> list[str]:
    names = []
    for block in blocks:
        names.extend([f"{block}_{name}" for name in descriptor_cache[block]["feature_names"]])
    return names


def _save_final_outputs(
    *,
    config: MinimapTextureSearchConfig,
    output_dirs: dict[str, Path],
    samples: Sequence[TextureSearchSample],
    warnings: Sequence[str],
    metadata_audit: dict[str, Any],
    descriptor_sets: dict[str, tuple[str, ...]],
    descriptor_cache_manifest: dict[str, Any],
    task_rows: Sequence[dict[str, Any]],
    subject_rows: Sequence[dict[str, Any]],
    grid_rows: Sequence[dict[str, Any]],
    split_records: Sequence[dict[str, Any]],
    started_at: str,
    started: float,
    command: str,
    device_info: ComputeDevice,
) -> dict[str, Any]:
    per_task = _group_metrics(task_rows, keys=("scenario", "descriptor_set", "classifier", "modeling", "task_id"))
    subject_level = _group_metrics(subject_rows, keys=("scenario", "descriptor_set", "classifier", "modeling", "fusion", "selected_threshold"))
    save_csv(per_task, output_dirs["metrics"] / "per_task_results.csv")
    save_csv(subject_level, output_dirs["metrics"] / "subject_level_results.csv")
    save_csv(_modeling_strategy_rows(subject_level), output_dirs["metrics"] / "modeling_strategy_comparison.csv")
    demographic_ablation = _demographic_ablation_rows(subject_level)
    save_csv(demographic_ablation, output_dirs["metrics"] / "demographic_ablation.csv")

    best_texture_only = _best_row(subject_level, scenario="texture_only")
    age_sex_only = _best_row(subject_level, scenario="age_sex_only")
    best_texture_age_sex = _best_row(subject_level, scenario="texture_age_sex")
    best_rows = [row for row in (best_texture_only, age_sex_only, best_texture_age_sex) if row]
    save_csv(best_rows, output_dirs["metrics"] / "best_configurations.csv")

    comparison = _statistical_comparison(subject_rows, best_texture_only, age_sex_only, best_texture_age_sex)
    save_json(comparison, output_dirs["metrics"] / "statistical_comparison.json")
    save_markdown(_statistical_markdown(comparison), output_dirs["reports"] / "statistical_comparison.md")

    _save_figures(output_dirs, subject_level, per_task, demographic_ablation, subject_rows, best_texture_only, age_sex_only, best_texture_age_sex)
    save_markdown(_descriptor_analysis_markdown(descriptor_cache_manifest, descriptor_sets), output_dirs["reports"] / "descriptor_analysis.md")
    save_markdown(_per_task_markdown(per_task), output_dirs["reports"] / "per_task_analysis.md")
    save_markdown(_subject_level_markdown(subject_level), output_dirs["reports"] / "subject_level_analysis.md")
    save_markdown(_demographic_ablation_markdown(demographic_ablation), output_dirs["reports"] / "demographic_ablation.md")
    save_markdown(_readme_markdown(config, best_texture_only, age_sex_only, best_texture_age_sex), output_dirs["reports"] / "README.md")
    save_markdown(
        _ieee_report_markdown(config, metadata_audit, best_texture_only, age_sex_only, best_texture_age_sex, comparison),
        output_dirs["reports"] / "ieee_minimap_texture_report.md",
    )
    end_time = datetime.now().astimezone().isoformat(timespec="seconds")
    run_manifest = {
        "github_issue": config.issue_id,
        "issue_url": config.issue_url,
        "started_at": started_at,
        "end_time": end_time,
        "duration_seconds": round(time.time() - started, 4),
        "command": command,
        "python": platform.python_version(),
        "mode": config.mode,
        "tasks": list(config.tasks),
        "outer_folds": config.outer_folds,
        "inner_folds": config.inner_folds,
        "repeats": config.repeats,
        "random_seed": config.random_seed,
        "n_samples": len(samples),
        "n_subjects": len({sample.subject_id for sample in samples}),
        "split_checksum": _hash_json(split_records),
        "compute_device": device_info.to_dict(),
        "descriptor_sets": descriptor_sets,
        "warnings": list(warnings),
        "generated_files": _list_generated_files(output_dirs),
    }
    save_json(run_manifest, output_dirs["metrics"] / "run_manifest.json")
    save_markdown(_execution_summary_markdown(run_manifest, best_texture_only, age_sex_only, best_texture_age_sex), output_dirs["reports"] / "execution_summary.md")
    joblib.dump(
        {
            "best_texture_only": best_texture_only,
            "age_sex_only": age_sex_only,
            "best_texture_age_sex": best_texture_age_sex,
            "descriptor_sets": descriptor_sets,
            "note": "This file stores metadata for the selected configurations, not refit estimators.",
        },
        output_dirs["models"] / "best_model_metadata.joblib",
    )
    save_json(
        {
            "run_manifest": run_manifest,
            "best_texture_only": best_texture_only,
            "age_sex_only": age_sex_only,
            "best_texture_age_sex": best_texture_age_sex,
        },
        output_dirs["metrics"] / "experiment_summary.json",
    )
    return {
        "run_manifest": run_manifest,
        "best_texture_only": best_texture_only,
        "age_sex_only": age_sex_only,
        "best_texture_age_sex": best_texture_age_sex,
    }


def _save_partial_outputs(
    output_dirs: dict[str, Path],
    task_rows: Sequence[dict[str, Any]],
    subject_rows: Sequence[dict[str, Any]],
    grid_rows: Sequence[dict[str, Any]],
) -> None:
    all_rows = list(task_rows) + list(subject_rows)
    save_csv(all_rows, output_dirs["metrics"] / "all_oof_predictions.csv")
    save_csv(grid_rows, output_dirs["metrics"] / "grid_search_results.csv")


def _save_checkpoint(
    checkpoint_path: Path,
    *,
    config: MinimapTextureSearchConfig,
    started_at: str,
    completed_keys: set[str],
    split_records: Sequence[dict[str, Any]],
    command: str,
    device_info: ComputeDevice | None = None,
) -> None:
    save_json(
        {
            "github_issue": config.issue_id,
            "started_at": started_at,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "mode": config.mode,
            "command": command,
            "device": device_info.to_dict() if device_info else None,
            "completed_config_keys": sorted(completed_keys),
            "split_checksum": _hash_json(split_records),
        },
        checkpoint_path,
    )


def _group_metrics(rows: Sequence[dict[str, Any]], *, keys: Sequence[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key, "") for key in keys)].append(row)
    result = []
    for key, group in grouped.items():
        if len({row["y_true"] for row in group}) < 2:
            continue
        metrics = compute_extended_binary_metrics(
            [row["y_true"] for row in group],
            [row["y_pred"] for row in group],
            probability_pd=[float(row["probability_pd"]) for row in group],
        )
        out = {name: value for name, value in zip(keys, key)}
        out.update({metric: metrics.get(metric) for metric in (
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
        )})
        # Per-row bootstrap across every configuration is expensive because this
        # search can generate thousands of grouped rows. Detailed paired
        # uncertainty is reported in statistical_comparison.json for the final
        # selected configurations.
        out["macro_f1_ci95_low"] = None
        out["macro_f1_ci95_high"] = None
        out["n_rows"] = len(group)
        out["n_subjects"] = len({row["subject_id"] for row in group})
        out["selected_classifier"] = Counter(
            str(row.get("selected_classifier", row.get("classifier", ""))) for row in group
        ).most_common(1)[0][0]
        out["status"] = "completed"
        result.append(out)
    return sorted(result, key=lambda row: (str(row.get("scenario")), -float(row.get("macro_f1") or -1)))


def _modeling_strategy_rows(subject_level: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for row in subject_level:
        grouped[(row.get("scenario"), row.get("modeling"))].append(row)
    rows = []
    for (scenario, modeling), group in grouped.items():
        best = max(group, key=lambda row: float(row.get("macro_f1") or -1))
        rows.append({"scenario": scenario, "modeling": modeling, **{f"best_{k}": v for k, v in best.items() if k not in {"scenario", "modeling"}}})
    return rows


def _demographic_ablation_rows(subject_level: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    scenarios = ("age_sex_only", "texture_only", "texture_age", "texture_sex", "texture_age_sex")
    return [_best_row(subject_level, scenario=scenario) or {"scenario": scenario, "status": "unavailable"} for scenario in scenarios]


def _best_row(rows: Sequence[dict[str, Any]], *, scenario: str) -> dict[str, Any] | None:
    candidates = [
        row for row in rows
        if row.get("scenario") == scenario and row.get("status", "completed") == "completed" and row.get("macro_f1") is not None
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda row: float(row["macro_f1"]))


def _statistical_comparison(
    subject_rows: Sequence[dict[str, Any]],
    best_texture_only: dict[str, Any] | None,
    age_sex_only: dict[str, Any] | None,
    best_texture_age_sex: dict[str, Any] | None,
) -> dict[str, Any]:
    comparisons = {}
    specs = [
        ("texture_only_vs_age_sex_only", best_texture_only, age_sex_only),
        ("texture_age_sex_vs_texture_only", best_texture_age_sex, best_texture_only),
        ("texture_age_sex_vs_age_sex_only", best_texture_age_sex, age_sex_only),
    ]
    for name, candidate, baseline in specs:
        if not candidate or not baseline:
            comparisons[name] = {"status": "unavailable"}
            continue
        candidate_rows = _matching_subject_rows(subject_rows, candidate)
        baseline_rows = _matching_subject_rows(subject_rows, baseline)
        aligned = align_subject_level_predictions(candidate_rows, baseline_rows)
        comparisons[name] = paired_comparison_from_aligned(aligned, n_permutations=1000)
    return {
        "comparisons": comparisons,
        "note": "Comparisons are paired by repeat, outer fold, and subject_id.",
    }


def _matching_subject_rows(rows: Sequence[dict[str, Any]], summary: dict[str, Any]) -> list[dict[str, Any]]:
    keys = ("scenario", "descriptor_set", "classifier", "modeling", "fusion", "selected_threshold")
    return [
        row for row in rows
        if all(str(row.get(key, "")) == str(summary.get(key, "")) for key in keys)
    ]


def _save_figures(
    output_dirs: dict[str, Path],
    subject_level: Sequence[dict[str, Any]],
    per_task: Sequence[dict[str, Any]],
    demographic_ablation: Sequence[dict[str, Any]],
    subject_rows: Sequence[dict[str, Any]],
    best_texture_only: dict[str, Any] | None,
    age_sex_only: dict[str, Any] | None,
    best_texture_age_sex: dict[str, Any] | None,
) -> None:
    figures = output_dirs["figures"]
    _bar_figure(subject_level, "descriptor_set", "macro_f1", figures / "descriptor_macro_f1_comparison.png", top_n=20)
    _scatter_dimension(subject_level, figures / "descriptor_dimension_vs_macro_f1.png")
    _heatmap_per_task(per_task, figures / "per_task_descriptor_heatmap.png")
    _bar_figure(subject_level, "selected_classifier", "macro_f1", figures / "classifier_comparison.png", top_n=12)
    _bar_figure(subject_level, "scenario", "macro_f1", figures / "texture_vs_demographics.png", top_n=10)
    _bar_figure(demographic_ablation, "scenario", "macro_f1", figures / "demographic_ablation.png", top_n=10)
    _bar_figure(subject_level, "modeling", "macro_f1", figures / "modeling_strategy_comparison.png", top_n=10)
    _bar_figure(subject_level, "fusion", "macro_f1", figures / "subject_fusion_comparison.png", top_n=12)
    for name, row in (
        ("confusion_matrix_best_texture_only.png", best_texture_only),
        ("confusion_matrix_best_age_sex_only.png", age_sex_only),
        ("confusion_matrix_best_combined.png", best_texture_age_sex),
    ):
        if row:
            matching = _matching_subject_rows(subject_rows, row)
            metrics = compute_extended_binary_metrics(
                [item["y_true"] for item in matching],
                [item["y_pred"] for item in matching],
                probability_pd=[float(item["probability_pd"]) for item in matching],
            )
            save_confusion_matrix_figure(
                metrics["confusion_matrix"],
                labels=LABELS,
                title=name.replace(".png", "").replace("_", " ").title(),
                path=figures / name,
            )
    _calibration_placeholder(figures / "calibration_best_combined.png", subject_rows, best_texture_age_sex)


def _bar_figure(rows: Sequence[dict[str, Any]], category: str, metric: str, path: Path, *, top_n: int) -> None:
    ensure_directory(path.parent)
    candidates = [row for row in rows if row.get(metric) is not None]
    candidates = sorted(candidates, key=lambda row: float(row[metric]), reverse=True)[:top_n]
    labels = [str(row.get(category, ""))[:45] for row in candidates]
    values = [float(row[metric]) for row in candidates]
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.45), 4.5), dpi=150)
    ax.bar(np.arange(len(labels)), values, color="#3f6f9f")
    ax.set_xticks(np.arange(len(labels)), labels, rotation=45, ha="right")
    ax.set_ylabel(metric)
    ax.set_ylim(0, max(1.0, max(values) * 1.1 if values else 1.0))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _scatter_dimension(rows: Sequence[dict[str, Any]], path: Path) -> None:
    ensure_directory(path.parent)
    x = [float(row.get("n_features_input") or 0.0) for row in rows if row.get("macro_f1") is not None]
    y = [float(row["macro_f1"]) for row in rows if row.get("macro_f1") is not None]
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    ax.scatter(x, y, alpha=0.7)
    ax.set_xlabel("Input feature count")
    ax.set_ylabel("Macro F1")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _heatmap_per_task(rows: Sequence[dict[str, Any]], path: Path) -> None:
    ensure_directory(path.parent)
    task_rows = [row for row in rows if row.get("task_id") not in {"", None} and row.get("macro_f1") is not None]
    tasks = sorted({int(row["task_id"]) for row in task_rows})
    descriptors = sorted({str(row["descriptor_set"]) for row in task_rows})[:25]
    matrix = np.full((len(descriptors), len(tasks)), np.nan)
    for i, descriptor in enumerate(descriptors):
        for j, task in enumerate(tasks):
            values = [float(row["macro_f1"]) for row in task_rows if row["descriptor_set"] == descriptor and int(row["task_id"]) == task]
            if values:
                matrix[i, j] = max(values)
    fig, ax = plt.subplots(figsize=(9, max(4.5, len(descriptors) * 0.25)), dpi=150)
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, label="Macro F1")
    ax.set_xticks(np.arange(len(tasks)), [f"{task:02d}" for task in tasks])
    ax.set_yticks(np.arange(len(descriptors)), descriptors)
    ax.set_xlabel("Task")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _calibration_placeholder(path: Path, subject_rows: Sequence[dict[str, Any]], best: dict[str, Any] | None) -> None:
    ensure_directory(path.parent)
    rows = _matching_subject_rows(subject_rows, best) if best else []
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    if rows:
        prob = np.asarray([float(row["probability_pd"]) for row in rows])
        true = np.asarray([1 if row["y_true"] == "PD" else 0 for row in rows])
        bins = np.linspace(0, 1, 6)
        centers = []
        observed = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
            if np.any(mask):
                centers.append((lo + hi) / 2)
                observed.append(float(np.mean(true[mask])))
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.plot(centers, observed, marker="o")
    ax.set_xlabel("Predicted P(PD)")
    ax.set_ylabel("Observed PD fraction")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _prepare_output_dirs(config: MinimapTextureSearchConfig) -> dict[str, Path]:
    keys = ("metrics", "reports", "figures", "models", "logs", "cache")
    dirs = {key: ensure_directory(config.output_root / key / "minimap_texture_search") for key in keys}
    if not config.overwrite and not config.resume and (dirs["metrics"] / "run_manifest.json").exists():
        raise FileExistsError("minimap_texture_search outputs already exist. Use --overwrite or --resume.")
    return dirs


def _image_config_for_mode(mode: str) -> Any:
    image_size = 128 if mode in {"quick", "moderate"} else 256
    return __import__("pdhms.features.texture_descriptors", fromlist=["TextureImageConfig"]).TextureImageConfig(
        image_size=image_size,
        crop_mode="full",
    )


def _subject_rows(samples: Sequence[TextureSearchSample]) -> tuple[list[str], list[str]]:
    labels = {}
    for sample in samples:
        labels.setdefault(sample.subject_id, sample.label)
    subjects = sorted(labels)
    return subjects, [labels[subject] for subject in subjects]


def _unique_subject_samples(samples: Sequence[TextureSearchSample]) -> list[TextureSearchSample]:
    by_subject = {}
    for sample in samples:
        by_subject.setdefault(sample.subject_id, sample)
    return [by_subject[subject_id] for subject_id in sorted(by_subject)]


def _task_scores_from_train_predictions(
    model: BaseEstimator,
    frame: pd.DataFrame,
    labels: np.ndarray,
    samples: Sequence[TextureSearchSample],
    train_indices: np.ndarray,
) -> dict[int, float]:
    pred = model.predict(frame.iloc[train_indices])
    scores = {}
    for task_id in sorted({samples[index].task_id for index in train_indices}):
        local = [offset for offset, index in enumerate(train_indices) if samples[index].task_id == task_id]
        if local:
            metrics = compute_extended_binary_metrics(labels[train_indices][local], pred[local])
            scores[int(task_id)] = float(metrics["macro_f1"])
    return scores


def _aggregate_task_grid_records(
    config_key: str,
    task_records: Sequence[dict[str, Any]],
    descriptor_set: str,
    scenario: str,
    split: GroupedSplit,
) -> dict[str, Any]:
    scores = [float(row["best_inner_macro_f1"]) for row in task_records if row.get("best_inner_macro_f1") is not None]
    selected = Counter(str(row.get("best_classifier")) for row in task_records)
    return {
        "config_key": config_key,
        "repeat": split.repeat,
        "outer_fold": split.fold,
        "task_id": "task_specific",
        "scenario": scenario,
        "descriptor_set": descriptor_set,
        "modeling": "task_specific",
        "best_inner_macro_f1": float(np.mean(scores)) if scores else None,
        "best_classifier": selected.most_common(1)[0][0] if selected else None,
        "best_params": json.dumps({"task_records": list(task_records)}, sort_keys=True),
        "n_train_rows": sum(int(row.get("n_train_rows") or 0) for row in task_records),
        "n_features_input": max([int(row.get("n_features_input") or 0) for row in task_records] or [0]),
    }


def _config_key(split: GroupedSplit, modeling: str, descriptor_set: str, scenario: str) -> str:
    return f"r{split.repeat}_f{split.fold}_{modeling}_{descriptor_set}_{scenario}"


def _estimated_config_count(
    config: MinimapTextureSearchConfig,
    descriptor_sets: dict[str, tuple[str, ...]],
    splits: Sequence[GroupedSplit],
) -> int:
    per_split = 1
    for descriptor_set in descriptor_sets:
        per_split += len(_scenarios_for_descriptor(config.mode, descriptor_set)) * len(
            _modeling_strategies_for_descriptor(config.mode, descriptor_set)
        )
    return per_split * len(splits)


def _log_config_progress(
    config: MinimapTextureSearchConfig,
    split: GroupedSplit,
    processed: int,
    total: int,
    started: float,
    config_key: str,
    grid_row: dict[str, Any],
) -> None:
    elapsed = time.time() - started
    eta = (elapsed / max(processed, 1)) * max(total - processed, 0)
    log_search_event(
        LOGGER,
        repeat=f"{split.repeat}/{config.repeats}",
        fold=f"{split.fold}/{config.outer_folds}",
        config=config_key,
        stage="completed",
        best_inner_macro_f1=grid_row.get("best_inner_macro_f1"),
        best_classifier=grid_row.get("best_classifier"),
        elapsed_seconds=round(elapsed, 1),
        eta_seconds=round(eta, 1),
        progress=f"{processed}/{total}",
    )


def _detect_metadata_columns(header: Sequence[Any]) -> dict[str, int]:
    aliases = {
        "subject_id": {"id", "subject", "subjectid", "participantid"},
        "label": {"disease", "class", "group", "diagnosis", "pdstatus", "status"},
        "age": {"age"},
        "sex": {"sex", "gender"},
    }
    result = {}
    for index, name in enumerate(header):
        normalized = "".join(ch for ch in str(name or "").lower() if ch.isalnum())
        for key, names in aliases.items():
            if normalized in names and key not in result:
                result[key] = index
    return result


def _age_by_class(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    result = {}
    for label in LABELS:
        values = np.asarray([row["age"] for row in rows if row["label"] == label and row["age"] is not None], dtype=float)
        if values.size == 0:
            result[label] = {"n": 0, "mean": None, "median": None, "std": None}
        else:
            result[label] = {
                "n": int(values.size),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
            }
    return result


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _estimated_preprocessed_width(frame: pd.DataFrame) -> int:
    width = len([column for column in frame.columns if column != "sex"])
    if "sex" in frame.columns:
        width += max(1, frame["sex"].dropna().nunique())
    return max(width, 1)


def _best_classifier_name(model: BaseEstimator) -> str:
    clf = model.named_steps["clf"] if hasattr(model, "named_steps") and "clf" in model.named_steps else model
    if isinstance(clf, LogisticRegression):
        return "logistic_regression"
    if isinstance(clf, SVC):
        return "linear_svm" if clf.kernel == "linear" else "rbf_svm"
    if isinstance(clf, RandomForestClassifier):
        return "random_forest"
    if isinstance(clf, ExtraTreesClassifier):
        return "extra_trees"
    return clf.__class__.__name__


def _json_safe_params(params: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, value in params.items():
        if key.endswith("clf") or key.endswith("selector"):
            result[key] = value.__class__.__name__ if value != "passthrough" else "passthrough"
        else:
            result[key] = value
    return result


def _split_part(config_key: str, prefix: str) -> int | None:
    for part in config_key.split("_"):
        if part.startswith(prefix) and part[1:].isdigit():
            return int(part[1:])
    return None


def _read_csv_dicts(path: Path, *, level: str | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = pd.read_csv(path, low_memory=False).replace({np.nan: ""}).to_dict("records")
    if level is not None:
        rows = [row for row in rows if row.get("level") == level]
    return rows


def _input_checksum(paths: Sequence[Path], *, extra: dict[str, Any]) -> str:
    digest = hashlib.sha256(json.dumps(extra, sort_keys=True).encode("utf-8"))
    for path in sorted(paths, key=lambda item: str(item)):
        digest.update(str(path).encode("utf-8"))
        try:
            stat = path.stat()
        except OSError:
            continue
        digest.update(str(stat.st_size).encode("utf-8"))
        digest.update(str(stat.st_mtime_ns).encode("utf-8"))
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _list_generated_files(output_dirs: dict[str, Path]) -> list[str]:
    files = []
    for directory in output_dirs.values():
        files.extend(str(path) for path in sorted(directory.rglob("*")) if path.is_file())
    return files


def _metadata_audit_markdown(audit: dict[str, Any]) -> str:
    return f"""# Metadata Audit

Detected columns:

{_markdown_table([{"field": key, "column": value} for key, value in audit["detected_columns"].items()])}

Used columns: subject ID, label, Age, and Sex.

Excluded columns are not used as model features:

{', '.join(audit["excluded_columns"])}

Sex mapping:

{_markdown_table([{"raw": key, "normalized": value} for key, value in audit["sex_mapping"].items()])}

Age by class:

{_markdown_table([{"class": key, **value} for key, value in audit["age_by_class"].items()])}
"""


def _descriptor_analysis_markdown(manifest: dict[str, Any], descriptor_sets: dict[str, tuple[str, ...]]) -> str:
    rows = [
        {
            "descriptor": name,
            "features": payload.get("n_features"),
            "status": payload.get("status_counts"),
        }
        for name, payload in manifest.items()
    ]
    sets = [{"set": name, "blocks": ", ".join(blocks)} for name, blocks in descriptor_sets.items()]
    return f"""# Descriptor Analysis

Descriptor blocks:

{_markdown_table(rows)}

Descriptor sets:

{_markdown_table(sets)}
"""


def _per_task_markdown(rows: Sequence[dict[str, Any]]) -> str:
    best = sorted(rows, key=lambda row: float(row.get("macro_f1") or -1), reverse=True)[:20]
    return "# Per-Task Analysis\n\n" + _markdown_table(best)


def _subject_level_markdown(rows: Sequence[dict[str, Any]]) -> str:
    best = sorted(rows, key=lambda row: float(row.get("macro_f1") or -1), reverse=True)[:25]
    return "# Subject-Level Analysis\n\n" + _markdown_table(best)


def _demographic_ablation_markdown(rows: Sequence[dict[str, Any]]) -> str:
    return "# Demographic Ablation\n\n" + _markdown_table(rows)


def _statistical_markdown(comparison: dict[str, Any]) -> str:
    rows = []
    for name, payload in comparison.get("comparisons", {}).items():
        rows.append({"comparison": name, **payload})
    return "# Paired Statistical Comparison\n\n" + _markdown_table(rows)


def _readme_markdown(
    config: MinimapTextureSearchConfig,
    best_texture_only: dict[str, Any] | None,
    age_sex_only: dict[str, Any] | None,
    best_texture_age_sex: dict[str, Any] | None,
) -> str:
    return f"""# Minimap Texture Search

GitHub issue: {config.issue_id}

This namespace contains exploratory classification experiments using only
minimap image descriptors and the allowed demographic covariates Age and Sex.
No `.svc` dynamic-signal features are used.

Optional GPU support is controlled with `--device auto|cpu|cuda`. CUDA is used
only for descriptor blocks with a GPU implementation, currently Gabor, and only
when a CUDA-enabled PyTorch installation is available. The nested scikit-learn
grid search and shallow classifiers remain CPU-based.

Best texture-only:

{_markdown_table([best_texture_only] if best_texture_only else [])}

Age-sex-only baseline:

{_markdown_table([age_sex_only] if age_sex_only else [])}

Best texture-age-sex:

{_markdown_table([best_texture_age_sex] if best_texture_age_sex else [])}
"""


def _ieee_report_markdown(
    config: MinimapTextureSearchConfig,
    metadata_audit: dict[str, Any],
    best_texture_only: dict[str, Any] | None,
    age_sex_only: dict[str, Any] | None,
    best_texture_age_sex: dict[str, Any] | None,
    comparison: dict[str, Any],
) -> str:
    table_rows = []
    for scenario, row in (
        ("texture_only", best_texture_only),
        ("age_sex_only", age_sex_only),
        ("texture_age_sex", best_texture_age_sex),
    ):
        if row:
            table_rows.append(
                {
                    "Scenario": scenario,
                    "Descriptor Set": row.get("descriptor_set"),
                    "Classifier": row.get("classifier"),
                    "Modeling": row.get("modeling"),
                    "Task Fusion": row.get("fusion"),
                    "Balanced Accuracy": _fmt(row.get("balanced_accuracy")),
                    "Macro F1": _fmt(row.get("macro_f1")),
                    "PD Recall": _fmt(row.get("pd_recall")),
                    "H Recall": _fmt(row.get("h_recall")),
                    "MCC": _fmt(row.get("mcc")),
                    "ROC AUC": _fmt(row.get("roc_auc")),
                }
            )
    return f"""# IEEE Minimap Texture Report

## Motivation

This study evaluates pseudo-dynamic handwriting minimaps with several texture
descriptors and the allowed covariates Age and Sex.

## Research Questions

- RQ1: Which texture descriptor or descriptor combination performs best?
- RQ2: Does combining descriptors improve over RGB Multiscale LBP?
- RQ3: How much information is provided by Age and Sex alone?
- RQ4: Do Age and Sex improve minimap-based classification?
- RQ5: Do minimaps add information beyond Age and Sex?
- RQ6: Which handwriting tasks are most informative?

## Dataset

Only minimap PNGs and the workbook columns subject ID, Disease, Age, and Sex
are used. The following columns were excluded from the feature matrices:
{', '.join(metadata_audit.get('excluded_columns', []))}.

## Pseudo-Dynamic Minimap Representation

The RGB channels are semantic rather than photographic: R encodes velocity, G
encodes altitude, and B encodes azimuth in the rendered minimap. Original `.svc`
signals are not used as features in this study.

## Age and Sex Covariates

Age and Sex are treated as covariates. The age-sex-only baseline is reported
separately to quantify demographic-only classification performance.

## Texture Descriptors

The search includes LBP, semantic RGB LBP, opponent LBP, GLCM, Gabor, HOG, LPQ,
wavelet texture descriptors, and semantic color statistics.

Gabor descriptor extraction can use optional PyTorch CUDA acceleration when
`--device auto` resolves to CUDA or when `--device cuda` is explicitly selected.
Other descriptor blocks and scikit-learn model selection run on CPU.

## Grid Search

Nested grouped grid search is used with Macro F1 as the refit metric.

## Validation Protocol

Validation is grouped by subject ID. All transformations in the scikit-learn
pipelines are fit only on the training portion of each fold.

## Results

{_markdown_table(table_rows)}

## Statistical Analysis

{_statistical_markdown(comparison)}

## Discussion

Results should be interpreted as exploratory computational classification. A
gain from Age and Sex does not imply that the minimap alone is responsible for
the performance. Incremental minimap value is assessed through paired
comparisons against age-sex-only.

## Threats to Validity

The sample size is limited, and repeated folds must not be interpreted as
independent subjects. Some descriptor and grid choices are deliberately compact
to keep the search reproducible.

## Reproducibility

Command mode: `{config.mode}`. Outputs are saved under
`outputs/*/minimap_texture_search/`.

## Conclusions

The recommended configuration is the best paired subject-level configuration
with cautious interpretation of paired statistical evidence.
"""


def _execution_summary_markdown(
    manifest: dict[str, Any],
    best_texture_only: dict[str, Any] | None,
    age_sex_only: dict[str, Any] | None,
    best_texture_age_sex: dict[str, Any] | None,
) -> str:
    return f"""# Execution Summary

- issue: {manifest["github_issue"]}
- mode: {manifest["mode"]}
- started_at: {manifest["started_at"]}
- end_time: {manifest["end_time"]}
- duration_seconds: {manifest["duration_seconds"]}
- compute_device: {manifest.get("compute_device")}
- command: `{manifest["command"]}`

## Best Texture-Only

{_markdown_table([best_texture_only] if best_texture_only else [])}

## Age-Sex-Only

{_markdown_table([age_sex_only] if age_sex_only else [])}

## Best Texture-Age-Sex

{_markdown_table([best_texture_age_sex] if best_texture_age_sex else [])}
"""


def _markdown_table(rows: Sequence[dict[str, Any] | None]) -> str:
    rows = [row for row in rows if row]
    if not rows:
        return "N/A"
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(header)) for header in headers) + " |")
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        if np.isnan(value):
            return "N/A"
        return f"{value:.4f}"
    return str(value)
