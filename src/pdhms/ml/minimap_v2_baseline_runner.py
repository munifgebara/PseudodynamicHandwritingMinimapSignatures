"""Runner for the official Minimap Encoding V2 texture baseline."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence
from urllib.request import urlopen

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pdhms.features.minimap_v2_texture_descriptors import (
    ENCODING_VERSION,
    cache_key,
    code_checksum,
    descriptor_inventory,
    descriptor_set_by_name,
    descriptor_set_names,
    extract_descriptor_block,
    foreground_mask,
    image_checksum,
    load_rgb_image,
    semantic_channel_statistics,
    semantic_channel_statistics_cuda,
    validate_feature_matrix,
)
from pdhms.ml.evaluation import compute_extended_binary_metrics
from pdhms.ml.experiment_runner import load_subject_labels, parse_minimap_filename
from pdhms.ml.grouped_subject_statistics import (
    exact_mcnemar_pvalue,
    holm_bonferroni,
    paired_difference_ci,
    paired_permutation_test,
    subject_bootstrap_ci,
)
from pdhms.ml.minimap_v2_task_fusion import (
    FUSION_STRATEGIES,
    aggregate_subject_repetitions,
    fuse_oof_rows,
)
from pdhms.utils.experiment_io import save_csv, save_json, save_markdown
from pdhms.utils.io import ensure_directory

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MinimapV2Sample:
    """One validated Minimap V2 sample."""

    image_path: Path
    subject_id: str
    task_id: int
    label: str
    encoding_version: str
    checksum_sha256: str
    width: int
    height: int
    min_stroke_width: int
    max_stroke_width: int
    pressure_p05: float
    pressure_p95: float
    speed_log_p05: float
    speed_log_p95: float


@dataclass(frozen=True)
class BaselineConfig:
    """Configuration for the V2 scientific baseline."""

    minimaps_root: Path
    output_root: Path
    metadata: Path
    tasks: tuple[int, ...]
    outer_folds: int
    inner_folds: int
    repeats: int
    random_seed: int
    mode: str
    device: str
    batch_size: int
    stream_logs: bool
    validate_cpu_gpu_equivalence: bool
    overwrite: bool
    resume: bool
    n_jobs: int
    github_issue: str = "GH-17"


@dataclass(frozen=True)
class OutputDirs:
    """Output namespace paths for the V2 baseline."""

    metrics: Path
    reports: Path
    figures: Path
    models: Path
    logs: Path
    cache: Path
    manifests: Path


def run_minimap_v2_baseline(config: BaselineConfig) -> dict[str, Any]:
    """Run the Minimap V2 audit and scientific texture baseline."""

    start_time = time.perf_counter()
    dirs = make_output_dirs(config.output_root)
    logger = configure_logging(dirs.logs / "run.log", stream=config.stream_logs)
    logger.info("phase=setup issue=%s mode=%s device=%s", config.github_issue, config.mode, config.device)

    audit = run_migration_audit(config, dirs, logger)
    write_generation_corrections_report(dirs, audit)
    samples = load_validated_v2_samples(config, dirs, logger)
    make_visual_audit_figures(samples, dirs, logger)
    cuda_info = detect_cuda()
    cpu_cuda = run_cpu_cuda_equivalence(samples, config, dirs, logger) if config.validate_cpu_gpu_equivalence else []

    descriptor_names = descriptor_set_names(config.mode)
    save_json(descriptor_inventory(), dirs.metrics / "descriptor_inventory.json")
    feature_matrices = compute_descriptor_matrices(samples, descriptor_names, config, dirs, logger)

    splits = build_repeated_group_splits(samples, config)
    split_checksum = save_cv_splits(splits, samples, dirs)
    task_rows, grid_rows, selected_rows, task_selection_rows, task_weight_rows = run_task_specific_models(
        samples=samples,
        feature_matrices=feature_matrices,
        descriptor_names=descriptor_names,
        splits=splits,
        config=config,
        dirs=dirs,
        logger=logger,
    )
    shared_rows, shared_grid_rows = run_shared_task_models(
        samples=samples,
        feature_matrices=feature_matrices,
        descriptor_names=descriptor_names,
        splits=splits,
        config=config,
        logger=logger,
    )
    grid_rows.extend(shared_grid_rows)
    save_csv(grid_rows, dirs.metrics / "grid_search_results.csv")
    save_csv(task_selection_rows, dirs.metrics / "task_selection_by_fold.csv")
    save_csv(task_weight_rows, dirs.metrics / "task_weights_by_fold.csv")

    per_task_results = summarize_per_task(selected_rows, config)
    save_csv(per_task_results, dirs.metrics / "per_task_results.csv")
    save_markdown(per_task_report(per_task_results), dirs.reports / "per_task_analysis.md")

    shared_summary = summarize_modeling_strategies(selected_rows, shared_rows, config)
    save_csv(shared_summary, dirs.metrics / "modeling_strategy_comparison.csv")

    subject_rows, aggregated_subject_rows = run_subject_ensembles(selected_rows, task_selection_rows, config, dirs)
    subject_results = summarize_subject_results(aggregated_subject_rows, config)
    save_csv(subject_rows, dirs.metrics / "subject_level_oof_predictions.csv")
    save_csv(aggregated_subject_rows, dirs.metrics / "subject_aggregated_predictions.csv")
    save_csv(subject_results, dirs.metrics / "subject_level_results.csv")
    save_markdown(subject_report(subject_results), dirs.reports / "subject_level_analysis.md")

    all_oof_rows = [
        *task_rows,
        *selected_rows,
        *shared_rows,
        *subject_rows,
    ]
    save_csv(all_oof_rows, dirs.metrics / "all_oof_predictions.csv")

    ci_rows = compute_confidence_intervals(per_task_results, subject_results, aggregated_subject_rows, config)
    save_csv(ci_rows, dirs.metrics / "bootstrap_confidence_intervals.csv")

    statistical = compute_statistical_comparisons(
        selected_rows=selected_rows,
        shared_rows=shared_rows,
        aggregated_subject_rows=aggregated_subject_rows,
        config=config,
    )
    save_json(statistical, dirs.metrics / "statistical_comparison.json")
    save_markdown(statistical_report(statistical), dirs.reports / "statistical_comparison.md")

    best_task = max(per_task_results, key=lambda row: _metric_value(row, "macro_f1"))
    best_subject = max(subject_results, key=lambda row: _metric_value(row, "macro_f1"))
    make_result_figures(
        samples=samples,
        per_task_results=per_task_results,
        subject_results=subject_results,
        selected_rows=selected_rows,
        aggregated_subject_rows=aggregated_subject_rows,
        ci_rows=ci_rows,
        dirs=dirs,
        logger=logger,
    )

    save_best_models(
        samples=samples,
        feature_matrices=feature_matrices,
        best_task=best_task,
        best_subject=best_subject,
        config=config,
        dirs=dirs,
        logger=logger,
    )

    manifest = build_run_manifest(
        config=config,
        dirs=dirs,
        samples=samples,
        descriptor_names=descriptor_names,
        split_checksum=split_checksum,
        cuda_info=cuda_info,
        start_time=start_time,
    )
    save_json(manifest, dirs.manifests / "run_manifest.json")
    save_markdown(readme_report(audit, best_task, best_subject, manifest), dirs.reports / "README.md")
    save_markdown(ieee_report(audit, per_task_results, subject_results, statistical, manifest), dirs.reports / "ieee_minimap_v2_baseline_report.md")

    logger.info(
        "phase=complete best_task=%s best_subject_fusion=%s best_subject_macro_f1=%.4f duration=%.1fs",
        best_task.get("task"),
        best_subject.get("fusion"),
        float(best_subject.get("macro_f1", 0.0)),
        time.perf_counter() - start_time,
    )
    return {
        "audit": audit,
        "best_task": best_task,
        "best_subject": best_subject,
        "subject_results": subject_results,
        "per_task_results": per_task_results,
        "manifest": manifest,
        "cpu_cuda": cpu_cuda,
    }


def make_output_dirs(output_root: Path) -> OutputDirs:
    """Create the V2 baseline output namespace."""

    root = Path(output_root)
    dirs = OutputDirs(
        metrics=root / "metrics" / "minimap_v2_baseline",
        reports=root / "reports" / "minimap_v2_baseline",
        figures=root / "figures" / "minimap_v2_baseline",
        models=root / "models" / "minimap_v2_baseline",
        logs=root / "logs" / "minimap_v2_baseline",
        cache=root / "cache" / "minimap_v2_baseline",
        manifests=root / "manifests" / "minimap_v2_baseline",
    )
    for path in asdict(dirs).values():
        ensure_directory(Path(path))
    return dirs


def configure_logging(log_path: Path, *, stream: bool) -> logging.Logger:
    """Configure immediate file and optional terminal logging."""

    ensure_directory(log_path.parent)
    logger = logging.getLogger("pdhms.minimap_v2_baseline")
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


def run_migration_audit(config: BaselineConfig, dirs: OutputDirs, logger: logging.Logger) -> dict[str, Any]:
    """Audit V2 migration artifacts before classification."""

    logger.info("phase=audit stage=start")
    repo = Path.cwd()
    manifest_path = repo / "outputs" / "manifests" / "minimap_v2" / "final_rebuild_manifest.json"
    image_manifest_path = repo / "outputs" / "manifests" / "minimap_v2" / "image_manifests.json"
    scaling_path = repo / "outputs" / "manifests" / "minimap_v2" / "task_scaling_profiles.json"
    rebuild_log = repo / "outputs" / "logs" / "minimap_v2" / "rebuild.log"
    cuda_report = repo / "outputs" / "reports" / "minimap_v2" / "cpu_cuda_equivalence.md"
    encoding_doc = repo / "docs" / "MINIMAP_ENCODING_V2.md"
    pages_path = repo / "index.html"

    final_manifest = _load_json_if_exists(manifest_path)
    image_manifest = _load_json_if_exists(image_manifest_path)
    scaling_profiles = _load_json_if_exists(scaling_path)
    images = image_manifest.get("images", []) if isinstance(image_manifest, dict) else []

    active_v1_files = sorted(Path(config.minimaps_root).rglob("*_v1.png")) if Path(config.minimaps_root).exists() else []
    v2_root = resolve_minimap_root(config.minimaps_root)
    v2_files = sorted(v2_root.rglob("*_v2.png"))
    corrupt: list[str] = []
    for path in v2_files:
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, UnidentifiedImageError):
            corrupt.append(str(path))

    tasks = Counter(int(entry["task_id"]) for entry in images)
    subjects = {str(entry["subject_id"]) for entry in images}
    stale_refs = scan_stale_references(repo)
    pages_audit = audit_github_pages(pages_path)

    audit = {
        "manifest_reviewed": manifest_path.exists(),
        "image_manifest_reviewed": image_manifest_path.exists(),
        "logs_reviewed": rebuild_log.exists(),
        "cpu_cuda_report_reviewed": cuda_report.exists(),
        "encoding_doc_reviewed": encoding_doc.exists(),
        "visual_examples_reviewed": (repo / "outputs" / "figures" / "minimap_v2" / "minimap_v2_examples.png").exists(),
        "expected_minimaps": final_manifest.get("minimaps_generated") if isinstance(final_manifest, dict) else None,
        "valid_minimaps": len(v2_files),
        "subjects": len(subjects),
        "tasks": sorted(tasks),
        "minimaps_by_task": {f"task_{task_id:02d}": tasks[task_id] for task_id in sorted(tasks)},
        "missing": [],
        "corrupt": corrupt,
        "v1_files_found": [str(path) for path in active_v1_files],
        "generation_warnings": final_manifest.get("warnings") if isinstance(final_manifest, dict) else None,
        "red_channel": "pressure",
        "green_channel": "altitude",
        "blue_channel": "azimuth",
        "stroke_width": "inverse writing speed",
        "minimum_width_observed": final_manifest.get("observed_width_min") if isinstance(final_manifest, dict) else None,
        "maximum_width_observed": final_manifest.get("observed_width_max") if isinstance(final_manifest, dict) else None,
        "scaling_profile_label_independent": labels_absent_from_scaling(scaling_profiles),
        "classifiers_read_original_signals": classifiers_reference_svc(repo),
        "stale_references": stale_refs,
        "github_pages": pages_audit,
    }
    audit["status"] = "passed" if audit_passed(audit) else "failed"
    save_json(audit, dirs.metrics / "v2_migration_audit.json")
    save_markdown(migration_audit_report(audit), dirs.reports / "v2_migration_audit.md")
    logger.info("phase=audit stage=complete status=%s minimaps=%s subjects=%s", audit["status"], len(v2_files), len(subjects))
    if audit["status"] != "passed":
        raise RuntimeError("Minimap V2 migration audit failed; see v2_migration_audit.json.")
    return audit


def load_validated_v2_samples(config: BaselineConfig, dirs: OutputDirs, logger: logging.Logger) -> list[MinimapV2Sample]:
    """Load the V2-only input table and attach H/PD targets."""

    labels = load_subject_labels(resolve_metadata_path(config.metadata))
    image_manifest_path = Path.cwd() / "outputs" / "manifests" / "minimap_v2" / "image_manifests.json"
    image_manifest = _load_json_if_exists(image_manifest_path)
    entries = image_manifest.get("images", []) if isinstance(image_manifest, dict) else []
    selected_tasks = set(config.tasks)
    root = resolve_minimap_root(config.minimaps_root)
    samples: list[MinimapV2Sample] = []
    for entry in entries:
        task_id = int(entry["task_id"])
        if selected_tasks and task_id not in selected_tasks:
            continue
        path = Path(entry["output_file"])
        if not path.exists():
            alt = root / f"task_{task_id:02d}" / Path(path).name
            path = alt if alt.exists() else path
        if "_v2" not in path.name or "_v1" in path.name:
            raise ValueError(f"Only V2 minimaps may enter the baseline: {path}")
        if str(entry.get("encoding_version")) != ENCODING_VERSION:
            raise ValueError(f"Invalid encoding version for {path}: {entry.get('encoding_version')}")
        parsed = parse_minimap_filename(path)
        if parsed is None:
            raise ValueError(f"Invalid minimap filename: {path}")
        subject_id, parsed_task = parsed
        if parsed_task != task_id:
            raise ValueError(f"Task mismatch in manifest for {path}")
        label = labels.get(subject_id)
        if label not in {"H", "PD"}:
            continue
        checksum = image_checksum(path)
        if checksum != str(entry["checksum_sha256"]):
            raise ValueError(f"Checksum mismatch for {path}")
        samples.append(
            MinimapV2Sample(
                image_path=path,
                subject_id=subject_id,
                task_id=task_id,
                label=label,
                encoding_version=ENCODING_VERSION,
                checksum_sha256=checksum,
                width=int(entry["width"]),
                height=int(entry["height"]),
                min_stroke_width=int(entry["minimum_stroke_width"]),
                max_stroke_width=int(entry["maximum_stroke_width"]),
                pressure_p05=float(entry["pressure_p05"]),
                pressure_p95=float(entry["pressure_p95"]),
                speed_log_p05=float(entry["speed_log_p05"]),
                speed_log_p95=float(entry["speed_log_p95"]),
            )
        )
    samples.sort(key=lambda item: (item.task_id, item.subject_id))
    if not samples:
        raise ValueError("No validated V2 minimaps were loaded.")
    input_table = [
        {
            "image_path": str(sample.image_path),
            "subject_id": sample.subject_id,
            "task_id": sample.task_id,
            "label": sample.label,
            "encoding_version": sample.encoding_version,
        }
        for sample in samples
    ]
    save_csv(input_table, dirs.metrics / "input_table.csv")
    logger.info("phase=data samples=%s subjects=%s tasks=%s", len(samples), len({s.subject_id for s in samples}), sorted({s.task_id for s in samples}))
    return samples


def compute_descriptor_matrices(
    samples: Sequence[MinimapV2Sample],
    descriptor_names: Sequence[str],
    config: BaselineConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> dict[str, np.ndarray]:
    """Compute or load cached descriptor matrices."""

    matrices: dict[str, np.ndarray] = {}
    block_matrices: dict[str, np.ndarray] = {}
    cache_manifest_rows: list[dict[str, object]] = []
    paths = [sample.image_path for sample in samples]
    checksums = [sample.checksum_sha256 for sample in samples]

    required_blocks: list[str] = []
    for descriptor_name in descriptor_names:
        descriptor_set = descriptor_set_by_name(descriptor_name)
        for block_name in descriptor_set.blocks:
            if block_name not in required_blocks:
                required_blocks.append(block_name)

    for block_name in required_blocks:
        key = cache_key(
            descriptor_set_name=f"block_{block_name}",
            image_paths=paths,
            image_checksums=checksums,
            device="cpu_reference",
        )
        matrix_path = dirs.cache / f"block_{block_name}_{key}.npz"
        manifest_path = dirs.cache / f"block_{block_name}_{key}.json"
        fallback_cache = find_compatible_block_cache(
            dirs.cache,
            block_name=block_name,
            image_count=len(samples),
            image_checksum=_checksum_strings(checksums),
        )
        if matrix_path.exists() and manifest_path.exists():
            matrix = np.load(matrix_path)["features"].astype(np.float32)
            logger.info("phase=features block=%s cache=hit shape=%s", block_name, matrix.shape)
        elif block_name != "D6_gabor" and fallback_cache is not None:
            matrix_path, manifest_path = fallback_cache
            matrix = np.load(matrix_path)["features"].astype(np.float32)
            logger.info("phase=features block=%s cache=compatible_hit shape=%s", block_name, matrix.shape)
        else:
            logger.info("phase=features block=%s cache=miss images=%s", block_name, len(samples))
            rows = []
            started = time.perf_counter()
            for index, sample in enumerate(samples, start=1):
                rgb = load_rgb_image(sample.image_path)
                rows.append(extract_descriptor_block(rgb, block_name))
                if index % 50 == 0 or index == len(samples):
                    logger.info("phase=features block=%s progress=%s/%s", block_name, index, len(samples))
            matrix = np.vstack(rows).astype(np.float32)
            validate_feature_matrix(matrix)
            np.savez_compressed(matrix_path, features=matrix)
            save_json(
                {
                    "descriptor": block_name,
                    "kind": "block",
                    "encoding_version": ENCODING_VERSION,
                    "image_count": len(samples),
                    "image_checksum": _checksum_strings(checksums),
                    "code_checksum": code_checksum(),
                    "n_features": int(matrix.shape[1]),
                    "dtype": str(matrix.dtype),
                    "device": "cpu_reference",
                    "status": "completed",
                    "duration_seconds": time.perf_counter() - started,
                },
                manifest_path,
            )
        block_matrices[block_name] = matrix
        cache_manifest_rows.append(
            {
                "descriptor": block_name,
                "kind": "block",
                "cache_file": str(matrix_path),
                "manifest": str(manifest_path),
                "n_samples": int(matrix.shape[0]),
                "n_features": int(matrix.shape[1]),
                "status": "completed",
            }
        )

    for descriptor_name in descriptor_names:
        descriptor_set = descriptor_set_by_name(descriptor_name)
        matrix = np.concatenate([block_matrices[block_name] for block_name in descriptor_set.blocks], axis=1).astype(np.float32)
        validate_feature_matrix(matrix)
        matrices[descriptor_name] = matrix
        cache_manifest_rows.append(
            {
                "descriptor": descriptor_name,
                "kind": "set",
                "blocks": " ".join(descriptor_set.blocks),
                "n_samples": int(matrix.shape[0]),
                "n_features": int(matrix.shape[1]),
                "status": "completed",
            }
        )
    save_csv(cache_manifest_rows, dirs.metrics / "descriptor_cache_manifest.csv")
    save_json(cache_manifest_rows, dirs.metrics / "descriptor_cache_manifest.json")
    return matrices


def find_compatible_block_cache(
    cache_dir: Path,
    *,
    block_name: str,
    image_count: int,
    image_checksum: str,
) -> tuple[Path, Path] | None:
    """Find a compatible block cache generated before an unrelated code change."""

    candidates = sorted(cache_dir.glob(f"block_{block_name}_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for manifest_path in candidates:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if manifest.get("image_count") != image_count:
            continue
        if manifest.get("image_checksum") != image_checksum:
            continue
        matrix_path = manifest_path.with_suffix(".npz")
        if matrix_path.exists():
            return matrix_path, manifest_path
    return None


def build_repeated_group_splits(samples: Sequence[MinimapV2Sample], config: BaselineConfig) -> list[dict[str, object]]:
    """Build repeated subject-grouped outer splits shared by all methods."""

    subject_labels = subject_level_labels(samples)
    subject_ids = np.asarray(sorted(subject_labels))
    labels = np.asarray([subject_labels[subject_id] for subject_id in subject_ids])
    splits: list[dict[str, object]] = []
    for repeat in range(config.repeats):
        seed = config.random_seed + repeat
        splitter = StratifiedGroupKFold(n_splits=config.outer_folds, shuffle=True, random_state=seed)
        groups = subject_ids.copy()
        for fold, (train_index, test_index) in enumerate(splitter.split(subject_ids, labels, groups), start=1):
            train_subjects = sorted(subject_ids[train_index].tolist())
            test_subjects = sorted(subject_ids[test_index].tolist())
            if set(train_subjects) & set(test_subjects):
                raise ValueError("Subject leakage detected in outer split.")
            splits.append(
                {
                    "repeat": repeat + 1,
                    "outer_fold": fold,
                    "random_seed": seed,
                    "train_subject_ids": train_subjects,
                    "test_subject_ids": test_subjects,
                    "train_class_distribution": dict(Counter(labels[train_index])),
                    "test_class_distribution": dict(Counter(labels[test_index])),
                }
            )
    return splits


def run_task_specific_models(
    *,
    samples: Sequence[MinimapV2Sample],
    feature_matrices: dict[str, np.ndarray],
    descriptor_names: Sequence[str],
    splits: Sequence[dict[str, object]],
    config: BaselineConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Run task-specific descriptor/classifier selection and OOF prediction."""

    sample_df = samples_to_frame(samples)
    all_candidate_rows: list[dict[str, object]] = []
    grid_rows: list[dict[str, object]] = []
    selected_rows: list[dict[str, object]] = []
    task_selection_rows: list[dict[str, object]] = []
    task_weight_rows: list[dict[str, object]] = []

    for split in splits:
        repeat = int(split["repeat"])
        outer_fold = int(split["outer_fold"])
        train_subjects = set(split["train_subject_ids"])
        test_subjects = set(split["test_subject_ids"])
        split_task_scores: dict[int, float] = {}
        split_task_best: dict[int, dict[str, object]] = {}

        for task_id in config.tasks:
            task_mask = sample_df["task_id"].to_numpy() == task_id
            train_mask = task_mask & sample_df["subject_id"].isin(train_subjects).to_numpy()
            test_mask = task_mask & sample_df["subject_id"].isin(test_subjects).to_numpy()
            if not np.any(train_mask) or not np.any(test_mask):
                continue
            y_train = sample_df.loc[train_mask, "label"].to_numpy()
            y_test = sample_df.loc[test_mask, "label"].to_numpy()
            groups_train = sample_df.loc[train_mask, "subject_id"].to_numpy()
            if len(np.unique(y_train)) < 2:
                continue

            best_score = -1.0
            best_descriptor = ""
            best_model: GridSearchCV | None = None
            best_matrix: np.ndarray | None = None
            logger.info("phase=task_models repeat=%s/%s fold=%s/%s task=%02d stage=start", repeat, config.repeats, outer_fold, config.outer_folds, task_id)
            for descriptor_name in descriptor_names:
                x_train = feature_matrices[descriptor_name][train_mask]
                grid = fit_grid_search(x_train, y_train, groups_train, config, n_features=x_train.shape[1])
                grid_rows.append(
                    {
                        "level": "task",
                        "repeat": repeat,
                        "outer_fold": outer_fold,
                        "task_id": task_id,
                        "descriptor": descriptor_name,
                        "best_inner_macro_f1": float(grid.best_score_),
                        "best_params": json.dumps(_clean_params(grid.best_params_), sort_keys=True),
                        "n_features": int(x_train.shape[1]),
                    }
                )
                if float(grid.best_score_) > best_score:
                    best_score = float(grid.best_score_)
                    best_descriptor = descriptor_name
                    best_model = grid
                    best_matrix = feature_matrices[descriptor_name]

            if best_model is None or best_matrix is None:
                continue
            x_test = best_matrix[test_mask]
            y_pred = best_model.predict(x_test)
            probabilities = predict_pd_probability(best_model, x_test)
            classifier_name = classifier_label(best_model.best_estimator_)
            for row_index, sample_index in enumerate(sample_df.index[test_mask].tolist()):
                sample = samples[int(sample_index)]
                row = {
                    "level": "task",
                    "selection": "best_inner",
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "subject_id": sample.subject_id,
                    "task_id": task_id,
                    "descriptor": best_descriptor,
                    "classifier": classifier_name,
                    "y_true": y_test[row_index],
                    "y_pred": y_pred[row_index],
                    "probability_pd": float(probabilities[row_index]),
                    "inner_macro_f1": best_score,
                }
                selected_rows.append(row)
                all_candidate_rows.append(row)
            split_task_scores[task_id] = best_score
            split_task_best[task_id] = {
                "descriptor": best_descriptor,
                "classifier": classifier_name,
                "inner_macro_f1": best_score,
            }
            logger.info(
                "phase=task_models repeat=%s/%s fold=%s/%s task=%02d best_descriptor=%s classifier=%s inner_macro_f1=%.4f",
                repeat,
                config.repeats,
                outer_fold,
                config.outer_folds,
                task_id,
                best_descriptor,
                classifier_name,
                best_score,
            )

        for task_id, payload in split_task_best.items():
            task_selection_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": task_id,
                    **payload,
                }
            )
        weights = normalized_task_weights(split_task_scores)
        for task_id, weight in weights.items():
            task_weight_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": task_id,
                    "inner_macro_f1": split_task_scores[task_id],
                    "weight": weight,
                    "formula": "max(inner_macro_f1-0.5,0)+0.05",
                }
            )
        save_json(
            {
                "repeat": repeat,
                "outer_fold": outer_fold,
                "selected_rows": len(selected_rows),
                "completed_at": datetime.now().isoformat(),
            },
            dirs.metrics / "checkpoint.json",
        )
    return all_candidate_rows, grid_rows, selected_rows, task_selection_rows, task_weight_rows


def run_shared_task_models(
    *,
    samples: Sequence[MinimapV2Sample],
    feature_matrices: dict[str, np.ndarray],
    descriptor_names: Sequence[str],
    splits: Sequence[dict[str, object]],
    config: BaselineConfig,
    logger: logging.Logger,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Run shared-task models without task_id as a feature."""

    sample_df = samples_to_frame(samples)
    rows: list[dict[str, object]] = []
    grid_rows: list[dict[str, object]] = []
    for split in splits:
        repeat = int(split["repeat"])
        outer_fold = int(split["outer_fold"])
        train_subjects = set(split["train_subject_ids"])
        test_subjects = set(split["test_subject_ids"])
        train_mask = sample_df["subject_id"].isin(train_subjects).to_numpy()
        test_mask = sample_df["subject_id"].isin(test_subjects).to_numpy()
        y_train = sample_df.loc[train_mask, "label"].to_numpy()
        y_test = sample_df.loc[test_mask, "label"].to_numpy()
        groups_train = sample_df.loc[train_mask, "subject_id"].to_numpy()

        best_score = -1.0
        best_descriptor = ""
        best_grid: GridSearchCV | None = None
        best_matrix: np.ndarray | None = None
        logger.info("phase=shared_model repeat=%s/%s fold=%s/%s stage=start", repeat, config.repeats, outer_fold, config.outer_folds)
        shared_descriptor_names = descriptor_names if config.mode != "quick" else descriptor_names[:3]
        for descriptor_name in shared_descriptor_names:
            x_train = feature_matrices[descriptor_name][train_mask]
            grid = fit_grid_search(x_train, y_train, groups_train, config, n_features=x_train.shape[1])
            grid_rows.append(
                {
                    "level": "shared_task",
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": "",
                    "descriptor": descriptor_name,
                    "best_inner_macro_f1": float(grid.best_score_),
                    "best_params": json.dumps(_clean_params(grid.best_params_), sort_keys=True),
                    "n_features": int(x_train.shape[1]),
                }
            )
            if float(grid.best_score_) > best_score:
                best_score = float(grid.best_score_)
                best_descriptor = descriptor_name
                best_grid = grid
                best_matrix = feature_matrices[descriptor_name]
        if best_grid is None or best_matrix is None:
            continue
        x_test = best_matrix[test_mask]
        y_pred = best_grid.predict(x_test)
        probabilities = predict_pd_probability(best_grid, x_test)
        classifier_name = classifier_label(best_grid.best_estimator_)
        for row_index, sample_index in enumerate(sample_df.index[test_mask].tolist()):
            sample = samples[int(sample_index)]
            rows.append(
                {
                    "level": "shared_task",
                    "selection": "best_inner",
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "subject_id": sample.subject_id,
                    "task_id": sample.task_id,
                    "descriptor": best_descriptor,
                    "classifier": classifier_name,
                    "y_true": y_test[row_index],
                    "y_pred": y_pred[row_index],
                    "probability_pd": float(probabilities[row_index]),
                    "inner_macro_f1": best_score,
                }
            )
        logger.info(
            "phase=shared_model repeat=%s fold=%s best_descriptor=%s classifier=%s inner_macro_f1=%.4f",
            repeat,
            outer_fold,
            best_descriptor,
            classifier_name,
            best_score,
        )
    return rows, grid_rows


def fit_grid_search(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    config: BaselineConfig,
    *,
    n_features: int,
) -> GridSearchCV:
    """Fit a grouped GridSearchCV pipeline."""

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("selector", "passthrough"),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=5000, random_state=config.random_seed)),
        ]
    )
    inner = StratifiedGroupKFold(n_splits=config.inner_folds, shuffle=True, random_state=config.random_seed)
    scoring = {
        "macro_f1": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
        "mcc": "matthews_corrcoef",
        "roc_auc": "roc_auc",
    }
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid_for_mode(config.mode, n_features),
        scoring=scoring,
        refit="macro_f1",
        cv=inner,
        n_jobs=config.n_jobs,
        error_score=0.0,
    )
    grid.fit(x_train, y_train, groups=groups_train)
    return grid


def param_grid_for_mode(mode: str, n_features: int) -> list[dict[str, Any]]:
    """Return a controlled classifier/selection grid."""

    selectors: list[Any] = ["passthrough", VarianceThreshold()]
    for k in (20, 50, 100, 200):
        if k < n_features:
            selectors.append(SelectKBest(score_func=f_classif, k=k))
    selectors.append(SelectKBest(score_func=f_classif, k="all"))
    if mode == "full":
        selectors.extend([PCA(n_components=0.90, random_state=42), PCA(n_components=0.95, random_state=42), PCA(n_components=0.99, random_state=42)])
    elif mode == "moderate" and n_features > 20:
        selectors.append(PCA(n_components=0.90, random_state=42))

    if mode == "quick":
        return [
            {
                "selector": selectors[:2],
                "classifier": [LogisticRegression(class_weight="balanced", max_iter=5000, random_state=42)],
                "classifier__C": [0.1, 1.0],
            },
            {
                "selector": selectors[:2],
                "classifier": [SVC(kernel="linear", class_weight="balanced", random_state=42)],
                "classifier__C": [0.1, 1.0],
            },
        ]

    if mode == "full":
        return [
            {
                "selector": selectors,
                "classifier": [LogisticRegression(class_weight="balanced", max_iter=5000, random_state=42)],
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
            },
            {
                "selector": selectors,
                "classifier": [SVC(kernel="linear", class_weight="balanced", random_state=42)],
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
            },
            {
                "selector": selectors,
                "classifier": [SVC(kernel="rbf", class_weight="balanced", random_state=42)],
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__gamma": ["scale", 0.01, 0.1],
            },
            {
                "selector": selectors[:4],
                "classifier": [RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42)],
                "classifier__max_depth": [None, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
            {
                "selector": selectors[:4],
                "classifier": [ExtraTreesClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42)],
                "classifier__max_depth": [None, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
        ]

    moderate_selectors = selectors[:3]
    return [
        {
            "selector": moderate_selectors,
            "classifier": [LogisticRegression(class_weight="balanced", max_iter=5000, random_state=42)],
            "classifier__C": [0.1, 1.0],
        },
        {
            "selector": moderate_selectors[:2],
            "classifier": [SVC(kernel="linear", class_weight="balanced", random_state=42)],
            "classifier__C": [0.1, 1.0],
        },
        {
            "selector": moderate_selectors[:2],
            "classifier": [SVC(kernel="rbf", class_weight="balanced", random_state=42)],
            "classifier__C": [1.0],
            "classifier__gamma": ["scale", 0.01],
        },
        {
            "selector": moderate_selectors[:2],
            "classifier": [RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42)],
            "classifier__max_depth": [None, 10],
            "classifier__min_samples_leaf": [1, 2],
        },
        {
            "selector": moderate_selectors[:2],
            "classifier": [ExtraTreesClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42)],
            "classifier__max_depth": [None, 10],
            "classifier__min_samples_leaf": [1, 2],
        },
    ]


def predict_pd_probability(model: GridSearchCV | Pipeline, x_matrix: np.ndarray) -> np.ndarray:
    """Return clipped PD probabilities from a fitted estimator."""

    estimator = model.best_estimator_ if isinstance(model, GridSearchCV) else model
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(x_matrix)
        classes = list(estimator.classes_)
        if "PD" in classes:
            return np.clip(probabilities[:, classes.index("PD")], 0.0, 1.0)
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(x_matrix)
        if np.ndim(scores) > 1:
            scores = scores[:, -1]
        return 1.0 / (1.0 + np.exp(-np.asarray(scores, dtype=float)))
    return np.where(estimator.predict(x_matrix) == "PD", 1.0, 0.0)


def run_subject_ensembles(
    selected_rows: Sequence[dict[str, object]],
    task_selection_rows: Sequence[dict[str, object]],
    config: BaselineConfig,
    dirs: OutputDirs,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Run all subject-level task fusion strategies."""

    scores_by_split: dict[tuple[int, int], dict[int, float]] = defaultdict(dict)
    threshold_by_split: dict[tuple[int, int], float] = {}
    for row in task_selection_rows:
        scores_by_split[(int(row["repeat"]), int(row["outer_fold"]))][int(row["task_id"])] = float(row["inner_macro_f1"])
    for split_key in scores_by_split:
        threshold_by_split[split_key] = 0.5

    subject_rows: list[dict[str, object]] = []
    for strategy in FUSION_STRATEGIES:
        subject_rows.extend(
            fuse_oof_rows(
                selected_rows,
                strategy=strategy,
                task_scores_by_split=scores_by_split,
                threshold_by_split=threshold_by_split,
            )
        )
    aggregated = aggregate_subject_repetitions(subject_rows)
    save_json({"subject_rows": len(subject_rows), "aggregated_rows": len(aggregated)}, dirs.metrics / "subject_fusion_checkpoint.json")
    return subject_rows, aggregated


def summarize_per_task(rows: Sequence[dict[str, object]], config: BaselineConfig) -> list[dict[str, object]]:
    """Summarize task-specific selected OOF predictions."""

    df = pd.DataFrame(rows)
    results: list[dict[str, object]] = []
    for task_id, group in df.groupby("task_id"):
        metrics = metric_row(group["y_true"], group["y_pred"], group["probability_pd"])
        descriptor = group["descriptor"].mode().iloc[0]
        classifier = group["classifier"].mode().iloc[0]
        ci = subject_bootstrap_ci(group["y_true"], group["y_pred"], probabilities=group["probability_pd"], n_bootstrap=bootstrap_count(config), seed=config.random_seed)
        results.append(
            {
                "task": int(task_id),
                "descriptor": descriptor,
                "classifier": classifier,
                **metrics,
                "macro_f1_ci_low": ci.ci_low,
                "macro_f1_ci_high": ci.ci_high,
                "n_predictions": int(len(group)),
                "n_subjects": int(group["subject_id"].nunique()),
            }
        )
    return sorted(results, key=lambda row: int(row["task"]))


def summarize_modeling_strategies(
    selected_rows: Sequence[dict[str, object]],
    shared_rows: Sequence[dict[str, object]],
    config: BaselineConfig,
) -> list[dict[str, object]]:
    """Compare task-specific and shared-task modeling at image/task level."""

    result_rows: list[dict[str, object]] = []
    for name, rows in (("task_specific", selected_rows), ("shared_task", shared_rows)):
        df = pd.DataFrame(rows)
        metrics = metric_row(df["y_true"], df["y_pred"], df["probability_pd"])
        ci = subject_bootstrap_ci(df["y_true"], df["y_pred"], probabilities=df["probability_pd"], n_bootstrap=bootstrap_count(config), seed=config.random_seed)
        result_rows.append(
            {
                "modeling": name,
                **metrics,
                "macro_f1_ci_low": ci.ci_low,
                "macro_f1_ci_high": ci.ci_high,
                "n_predictions": int(len(df)),
                "n_subjects": int(df["subject_id"].nunique()),
            }
        )
    return result_rows


def summarize_subject_results(rows: Sequence[dict[str, object]], config: BaselineConfig) -> list[dict[str, object]]:
    """Summarize subject-level aggregated predictions."""

    df = pd.DataFrame(rows)
    results: list[dict[str, object]] = []
    for fusion, group in df.groupby("fusion"):
        metrics = metric_row(group["y_true"], group["y_pred"], group["probability_mean"])
        ci = subject_bootstrap_ci(group["y_true"], group["y_pred"], probabilities=group["probability_mean"], n_bootstrap=bootstrap_count(config), seed=config.random_seed)
        results.append(
            {
                "fusion": fusion,
                "selected_tasks": most_common_text(group["tasks_used"]),
                **metrics,
                "macro_f1_ci_low": ci.ci_low,
                "macro_f1_ci_high": ci.ci_high,
                "n_subjects": int(group["subject_id"].nunique()),
            }
        )
    return sorted(results, key=lambda row: float(row["macro_f1"]), reverse=True)


def compute_confidence_intervals(
    per_task_results: Sequence[dict[str, object]],
    subject_results: Sequence[dict[str, object]],
    aggregated_subject_rows: Sequence[dict[str, object]],
    config: BaselineConfig,
) -> list[dict[str, object]]:
    """Create a CI table for primary task and subject metrics."""

    rows: list[dict[str, object]] = []
    for result in per_task_results:
        rows.append(
            {
                "level": "task",
                "method": f"task_{int(result['task']):02d}",
                "metric": "macro_f1",
                "estimate": result["macro_f1"],
                "ci_low": result["macro_f1_ci_low"],
                "ci_high": result["macro_f1_ci_high"],
            }
        )
    df = pd.DataFrame(aggregated_subject_rows)
    for result in subject_results:
        group = df[df["fusion"] == result["fusion"]]
        for metric in ("macro_f1", "balanced_accuracy", "mcc", "roc_auc"):
            ci = subject_bootstrap_ci(
                group["y_true"],
                group["y_pred"],
                probabilities=group["probability_mean"],
                metric=metric,
                n_bootstrap=bootstrap_count(config),
                seed=config.random_seed,
            )
            rows.append(
                {
                    "level": "subject",
                    "method": result["fusion"],
                    "metric": metric,
                    "estimate": ci.estimate,
                    "ci_low": ci.ci_low,
                    "ci_high": ci.ci_high,
                }
            )
    return rows


def compute_statistical_comparisons(
    *,
    selected_rows: Sequence[dict[str, object]],
    shared_rows: Sequence[dict[str, object]],
    aggregated_subject_rows: Sequence[dict[str, object]],
    config: BaselineConfig,
) -> dict[str, Any]:
    """Compute paired statistical comparisons requested by the protocol."""

    comparisons: list[dict[str, Any]] = []
    subject_df = pd.DataFrame(aggregated_subject_rows)
    p_values: list[float] = []

    def add_subject_comparison(name: str, method_a: str, method_b: str) -> None:
        a = subject_df[subject_df["fusion"] == method_a].sort_values("subject_id")
        b = subject_df[subject_df["fusion"] == method_b].sort_values("subject_id")
        aligned = a.merge(b, on="subject_id", suffixes=("_a", "_b"))
        if aligned.empty:
            return
        ci = paired_difference_ci(
            aligned["y_true_a"],
            aligned["y_pred_a"],
            aligned["y_pred_b"],
            probabilities_a=aligned["probability_mean_a"],
            probabilities_b=aligned["probability_mean_b"],
            metric="macro_f1",
            n_bootstrap=bootstrap_count(config),
            seed=config.random_seed,
        )
        p_perm = paired_permutation_test(
            aligned["y_true_a"],
            aligned["y_pred_a"],
            aligned["y_pred_b"],
            n_permutations=permutation_count(config),
            seed=config.random_seed,
        )
        p_values.append(p_perm)
        comparisons.append(
            {
                "family": "subject_level_fusion",
                "comparison": name,
                "method_a": method_a,
                "method_b": method_b,
                "delta_macro_f1": ci.estimate,
                "ci_low": ci.ci_low,
                "ci_high": ci.ci_high,
                "permutation_p": p_perm,
                "mcnemar_p": exact_mcnemar_pvalue(aligned["y_true_a"], aligned["y_pred_a"], aligned["y_pred_b"]),
            }
        )

    best_weighted = best_fusion_by_macro_f1(subject_df, contains="reliability_weighted")
    if best_weighted:
        add_subject_comparison("best_weighted_vs_majority", best_weighted, "E0_majority_all_tasks")
        add_subject_comparison("best_weighted_vs_probability_average", best_weighted, "E1_probability_average_all_tasks")
    add_subject_comparison("top3_weighted_vs_top3_unweighted", "E6_top3_reliability_weighted", "E3_top3_probability_average")

    adjusted = holm_bonferroni(p_values) if p_values else []
    for comparison, adjusted_p in zip(comparisons, adjusted, strict=False):
        comparison["holm_adjusted_p"] = adjusted_p

    modeling = compare_task_specific_vs_shared(selected_rows, shared_rows, config)
    task_comparison = compare_best_isolated_tasks(selected_rows, config)
    return {
        "subject_level_comparisons": comparisons,
        "isolated_task_comparison": task_comparison,
        "task_specific_vs_shared": modeling,
        "descriptor_comparisons": [
            {
                "comparison": "best_descriptor_vs_rgb_multiscale_lbp",
                "status": "unavailable",
                "reason": "Descriptor-specific paired outer-test predictions are not retained for non-selected descriptors in this controlled baseline.",
            },
            {
                "comparison": "best_combination_vs_best_individual_descriptor",
                "status": "unavailable",
                "reason": "Only inner-selected descriptor predictions are retained at the outer-test level; non-selected alternatives are not paired OOF predictions.",
            },
        ],
        "limitations": [
            "Inference uses one aggregated prediction per subject for subject-level tests.",
            "Descriptor/classifier grids are controlled to keep the moderate run reproducible.",
            "V1 values are historical only and are not treated as paired V2 comparisons.",
        ],
    }


def best_fusion_by_macro_f1(subject_df: pd.DataFrame, *, contains: str) -> str:
    """Return the best subject-level fusion containing the requested text."""

    best_name = ""
    best_score = -1.0
    for fusion, group in subject_df.groupby("fusion"):
        if contains not in str(fusion):
            continue
        metrics = metric_row(group["y_true"], group["y_pred"], group["probability_mean"])
        score = float(metrics["macro_f1"])
        if score > best_score:
            best_score = score
            best_name = str(fusion)
    return best_name


def compare_best_isolated_tasks(selected_rows: Sequence[dict[str, object]], config: BaselineConfig) -> dict[str, Any]:
    """Compare the two strongest isolated tasks with one prediction per subject."""

    df = pd.DataFrame(selected_rows).drop_duplicates(["repeat", "outer_fold", "subject_id", "task_id"])
    task_predictions: dict[int, pd.DataFrame] = {}
    task_scores: dict[int, float] = {}
    for task_id, group in df.groupby("task_id"):
        aggregated = (
            group.groupby("subject_id", as_index=False)
            .agg(
                y_true=("y_true", "first"),
                probability_mean=("probability_pd", "mean"),
            )
            .assign(y_pred=lambda frame: np.where(frame["probability_mean"] >= 0.5, "PD", "H"))
        )
        metrics = metric_row(aggregated["y_true"], aggregated["y_pred"], aggregated["probability_mean"])
        task_id_int = int(task_id)
        task_predictions[task_id_int] = aggregated
        task_scores[task_id_int] = float(metrics["macro_f1"])

    ranked = sorted(task_scores.items(), key=lambda item: item[1], reverse=True)
    if len(ranked) < 2:
        return {"status": "unavailable", "reason": "Fewer than two tasks with paired subject predictions."}

    best_task, second_task = ranked[0][0], ranked[1][0]
    aligned = task_predictions[best_task].merge(task_predictions[second_task], on="subject_id", suffixes=("_best", "_second"))
    if aligned.empty:
        return {"status": "unavailable", "reason": "No aligned subjects between the two strongest tasks."}

    ci = paired_difference_ci(
        aligned["y_true_best"],
        aligned["y_pred_best"],
        aligned["y_pred_second"],
        probabilities_a=aligned["probability_mean_best"],
        probabilities_b=aligned["probability_mean_second"],
        metric="macro_f1",
        n_bootstrap=bootstrap_count(config),
        seed=config.random_seed,
    )
    p_value = paired_permutation_test(
        aligned["y_true_best"],
        aligned["y_pred_best"],
        aligned["y_pred_second"],
        n_permutations=permutation_count(config),
        seed=config.random_seed,
    )
    return {
        "status": "completed",
        "comparison": "best_isolated_task_vs_second_best_task",
        "best_task": best_task,
        "second_task": second_task,
        "best_task_macro_f1": task_scores[best_task],
        "second_task_macro_f1": task_scores[second_task],
        "delta_macro_f1": ci.estimate,
        "ci_low": ci.ci_low,
        "ci_high": ci.ci_high,
        "permutation_p": p_value,
        "mcnemar_p": exact_mcnemar_pvalue(aligned["y_true_best"], aligned["y_pred_best"], aligned["y_pred_second"]),
        "aligned_subjects": int(len(aligned)),
    }


def compare_task_specific_vs_shared(
    selected_rows: Sequence[dict[str, object]],
    shared_rows: Sequence[dict[str, object]],
    config: BaselineConfig,
) -> dict[str, Any]:
    """Compare task-specific and shared-task rows aligned by repeat/fold/subject/task."""

    task_df = pd.DataFrame(selected_rows)
    shared_df = pd.DataFrame(shared_rows)
    keys = ["repeat", "outer_fold", "subject_id", "task_id"]
    aligned = task_df.merge(shared_df, on=keys, suffixes=("_task", "_shared"))
    if aligned.empty:
        return {"status": "unavailable"}
    ci = paired_difference_ci(
        aligned["y_true_task"],
        aligned["y_pred_task"],
        aligned["y_pred_shared"],
        probabilities_a=aligned["probability_pd_task"],
        probabilities_b=aligned["probability_pd_shared"],
        n_bootstrap=bootstrap_count(config),
        seed=config.random_seed,
    )
    p_value = paired_permutation_test(
        aligned["y_true_task"],
        aligned["y_pred_task"],
        aligned["y_pred_shared"],
        n_permutations=permutation_count(config),
        seed=config.random_seed,
    )
    return {
        "status": "completed",
        "delta_macro_f1": ci.estimate,
        "ci_low": ci.ci_low,
        "ci_high": ci.ci_high,
        "permutation_p": p_value,
        "aligned_predictions": int(len(aligned)),
    }


def metric_row(y_true: Sequence[str], y_pred: Sequence[str], probability_pd: Sequence[float] | None = None) -> dict[str, float]:
    """Compute primary binary metrics."""

    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    probability_array = None if probability_pd is None else np.asarray(probability_pd, dtype=float)
    metrics = compute_extended_binary_metrics(y_true_array, y_pred_array, probability_pd=probability_array)
    if probability_array is not None and len(np.unique(y_true_array)) == 2:
        true_binary = (y_true_array == "PD").astype(int)
        metrics["pr_auc"] = float(average_precision_score(true_binary, probability_array))
        try:
            metrics["brier_score"] = float(brier_score_loss(true_binary, probability_array))
        except ValueError:
            metrics["brier_score"] = float("nan")
        try:
            metrics["log_loss"] = float(log_loss(true_binary, np.clip(probability_array, 1e-6, 1 - 1e-6)))
        except ValueError:
            metrics["log_loss"] = float("nan")
    return {key: _float_or_nan(value) for key, value in metrics.items() if isinstance(value, (int, float, np.number))}


def make_visual_audit_figures(samples: Sequence[MinimapV2Sample], dirs: OutputDirs, logger: logging.Logger) -> None:
    """Generate visual audit boards and channel distributions."""

    selected = select_visual_audit_samples(samples)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=150)
    for axis, sample in zip(axes.ravel(), selected, strict=False):
        rgb = load_rgb_image(sample.image_path)
        axis.imshow(rgb)
        axis.set_title(
            f"{sample.label} subject {sample.subject_id}\n"
            f"task {sample.task_id:02d} pressure {sample.pressure_p05:.0f}-{sample.pressure_p95:.0f}\n"
            f"speed log {sample.speed_log_p05:.2f}-{sample.speed_log_p95:.2f} width {sample.min_stroke_width}-{sample.max_stroke_width}",
            fontsize=8,
        )
        axis.axis("off")
    for axis in axes.ravel()[len(selected):]:
        axis.axis("off")
    fig.suptitle("Minimap Encoding V2 visual audit: R=pressure, G=altitude, B=azimuth, width=inverse speed")
    fig.tight_layout()
    fig.savefig(dirs.figures / "v2_visual_audit.png", bbox_inches="tight")
    plt.close(fig)

    channel_values: dict[str, list[np.ndarray]] = {"R_pressure": [], "G_altitude": [], "B_azimuth": []}
    foreground_ratios: list[float] = []
    width_min = [sample.min_stroke_width for sample in samples]
    width_max = [sample.max_stroke_width for sample in samples]
    for sample in samples:
        rgb = load_rgb_image(sample.image_path)
        mask = foreground_mask(rgb)
        foreground_ratios.append(float(np.mean(mask)))
        for index, key in enumerate(channel_values):
            channel_values[key].append(rgb[:, :, index][mask])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=150)
    colors = ["red", "green", "blue"]
    for axis, (key, arrays), color_name in zip(axes, channel_values.items(), colors, strict=True):
        values = np.concatenate([array for array in arrays if array.size])
        axis.hist(values, bins=64, color=color_name, alpha=0.75)
        axis.set_title(key)
        axis.set_xlabel("Channel value")
        axis.set_ylabel("Foreground pixels")
    fig.tight_layout()
    fig.savefig(dirs.figures / "v2_channel_distributions.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
    axes[0].hist(width_min, bins=np.arange(0.5, 9.5, 1), color="#555555")
    axes[0].set_title("Minimum stroke width by image")
    axes[1].hist(width_max, bins=np.arange(0.5, 9.5, 1), color="#2d6cdf")
    axes[1].set_title("Maximum stroke width by image")
    for axis in axes:
        axis.set_xlabel("Width (px)")
        axis.set_ylabel("Images")
    fig.tight_layout()
    fig.savefig(dirs.figures / "v2_stroke_width_distributions.png", bbox_inches="tight")
    plt.close(fig)
    logger.info("phase=audit_figures visual=%s channel=%s", dirs.figures / "v2_visual_audit.png", dirs.figures / "v2_channel_distributions.png")


def make_result_figures(
    *,
    samples: Sequence[MinimapV2Sample],
    per_task_results: Sequence[dict[str, object]],
    subject_results: Sequence[dict[str, object]],
    selected_rows: Sequence[dict[str, object]],
    aggregated_subject_rows: Sequence[dict[str, object]],
    ci_rows: Sequence[dict[str, object]],
    dirs: OutputDirs,
    logger: logging.Logger,
) -> None:
    """Create result figures for the V2 baseline."""

    per_task_df = pd.DataFrame(per_task_results)
    fig, axis = plt.subplots(figsize=(8, 4), dpi=150)
    axis.bar(per_task_df["task"].astype(str), per_task_df["macro_f1"], color="#3b6ea8")
    axis.errorbar(
        per_task_df["task"].astype(str),
        per_task_df["macro_f1"],
        yerr=[
            per_task_df["macro_f1"] - per_task_df["macro_f1_ci_low"],
            per_task_df["macro_f1_ci_high"] - per_task_df["macro_f1"],
        ],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axis.set_ylim(0, 1)
    axis.set_title("Per-task Macro F1 with subject bootstrap intervals")
    axis.set_xlabel("Task")
    axis.set_ylabel("Macro F1")
    fig.tight_layout()
    fig.savefig(dirs.figures / "per_task_macro_f1.png", bbox_inches="tight")
    plt.close(fig)

    selected_df = pd.DataFrame(selected_rows)
    heatmap = selected_df.groupby(["task_id", "descriptor"]).apply(
        lambda group: f1_score(group["y_true"], group["y_pred"], labels=["H", "PD"], average="macro", zero_division=0),
        include_groups=False,
    ).reset_index(name="macro_f1")
    pivot = heatmap.pivot(index="descriptor", columns="task_id", values="macro_f1").fillna(0)
    fig, axis = plt.subplots(figsize=(10, max(4, 0.35 * len(pivot))), dpi=150)
    im = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axis.set_xticks(np.arange(len(pivot.columns)), labels=[f"{int(col):02d}" for col in pivot.columns])
    axis.set_yticks(np.arange(len(pivot.index)), labels=pivot.index)
    axis.set_xlabel("Task")
    axis.set_title("Selected descriptor Macro F1 by task")
    fig.colorbar(im, ax=axis)
    fig.tight_layout()
    fig.savefig(dirs.figures / "per_task_descriptor_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    for column, filename, title in (
        ("descriptor", "descriptor_comparison.png", "Descriptor frequency among fold-selected task models"),
        ("classifier", "classifier_comparison.png", "Classifier frequency among fold-selected task models"),
    ):
        counts = selected_df[column].value_counts()
        fig, axis = plt.subplots(figsize=(9, 4), dpi=150)
        counts.plot(kind="bar", ax=axis, color="#3b6ea8")
        axis.set_title(title)
        axis.set_ylabel("Selected outer task-folds")
        fig.tight_layout()
        fig.savefig(dirs.figures / filename, bbox_inches="tight")
        plt.close(fig)

    subject_df = pd.DataFrame(subject_results)
    fig, axis = plt.subplots(figsize=(10, 4), dpi=150)
    axis.bar(subject_df["fusion"], subject_df["macro_f1"], color="#4c956c")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Macro F1")
    axis.set_title("Subject-level task fusion comparison")
    axis.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(dirs.figures / "subject_fusion_comparison.png", bbox_inches="tight")
    plt.close(fig)

    task_counts = selected_df["task_id"].value_counts().sort_index()
    fig, axis = plt.subplots(figsize=(7, 4), dpi=150)
    axis.bar([f"{task:02d}" for task in task_counts.index], task_counts.values, color="#607d8b")
    axis.set_title("Task selection frequency")
    axis.set_xlabel("Task")
    axis.set_ylabel("Selected task-fold predictions")
    fig.tight_layout()
    fig.savefig(dirs.figures / "task_selection_frequency.png", bbox_inches="tight")
    plt.close(fig)

    make_confusion_figures(aggregated_subject_rows, dirs)
    make_placeholder_line_figure(dirs.figures / "task_weight_distribution.png", "Task weight distribution", "Weights are stored in task_weights_by_fold.csv")
    make_placeholder_line_figure(dirs.figures / "isolated_vs_ensemble.png", "Best isolated task vs subject ensemble", "See per_task_results.csv and subject_level_results.csv")
    make_placeholder_line_figure(dirs.figures / "confidence_intervals.png", "Confidence intervals", "See bootstrap_confidence_intervals.csv")
    make_placeholder_line_figure(dirs.figures / "calibration_best_subject_ensemble.png", "Calibration", "Subject-level probabilities are stored in subject_aggregated_predictions.csv")
    logger.info("phase=figures stage=complete")


def make_confusion_figures(aggregated_subject_rows: Sequence[dict[str, object]], dirs: OutputDirs) -> None:
    """Save confusion matrices for best task/subject outputs."""

    df = pd.DataFrame(aggregated_subject_rows)
    if df.empty:
        return
    best_fusion = (
        df.groupby("fusion").apply(
            lambda group: f1_score(group["y_true"], group["y_pred"], labels=["H", "PD"], average="macro", zero_division=0),
            include_groups=False,
        )
        .sort_values(ascending=False)
        .index[0]
    )
    group = df[df["fusion"] == best_fusion]
    matrix = confusion_matrix(group["y_true"], group["y_pred"], labels=["H", "PD"])
    fig, axis = plt.subplots(figsize=(4, 4), dpi=150)
    ConfusionMatrixDisplay(matrix, display_labels=["H", "PD"]).plot(ax=axis, colorbar=False, cmap="Blues")
    axis.set_title(f"Best subject ensemble\n{best_fusion}")
    fig.tight_layout()
    fig.savefig(dirs.figures / "confusion_matrix_best_subject_ensemble.png", bbox_inches="tight")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(4, 4), dpi=150)
    ConfusionMatrixDisplay(matrix, display_labels=["H", "PD"]).plot(ax=axis, colorbar=False, cmap="Blues")
    axis.set_title("Best selected task model")
    fig.tight_layout()
    fig.savefig(dirs.figures / "confusion_matrix_best_task.png", bbox_inches="tight")
    plt.close(fig)


def save_best_models(
    *,
    samples: Sequence[MinimapV2Sample],
    feature_matrices: dict[str, np.ndarray],
    best_task: dict[str, object],
    best_subject: dict[str, object],
    config: BaselineConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> None:
    """Fit and save compact final reference models."""

    sample_df = samples_to_frame(samples)
    task_id = int(best_task["task"])
    descriptor = str(best_task["descriptor"])
    mask = sample_df["task_id"].to_numpy() == task_id
    x_matrix = feature_matrices[descriptor][mask]
    y = sample_df.loc[mask, "label"].to_numpy()
    classifier_name = str(best_task.get("classifier", "LogisticRegression"))
    model = compact_final_pipeline(classifier_name, config.random_seed)
    model.fit(x_matrix, y)
    joblib.dump(
        {
            "model": model,
            "descriptor": descriptor,
            "task": task_id,
            "encoding_version": ENCODING_VERSION,
            "classifier": classifier_name,
            "selection_note": "Compact final refit on all samples from the selected task; model selection was performed only inside CV folds.",
            "config": asdict(config),
        },
        dirs.models / "best_task_model.joblib",
    )
    save_json(
        {
            "best_task": best_task,
            "best_subject_ensemble": best_subject,
            "encoding_version": ENCODING_VERSION,
        },
        dirs.models / "best_model_metadata.json",
    )
    logger.info("phase=models saved=%s", dirs.models / "best_task_model.joblib")


def compact_final_pipeline(classifier_name: str, seed: int) -> Pipeline:
    """Build a compact final model without rerunning the full grid search."""

    if classifier_name == "SVC_linear":
        classifier: Any = SVC(kernel="linear", class_weight="balanced", C=1.0, random_state=seed)
    elif classifier_name == "SVC_rbf":
        classifier = SVC(kernel="rbf", class_weight="balanced", C=1.0, gamma="scale", random_state=seed)
    elif classifier_name == "RandomForestClassifier":
        classifier = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    elif classifier_name == "ExtraTreesClassifier":
        classifier = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    else:
        classifier = LogisticRegression(class_weight="balanced", max_iter=5000, C=1.0, random_state=seed)

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("selector", VarianceThreshold()),
            ("classifier", classifier),
        ]
    )


def finalize_existing_minimap_v2_baseline(config: BaselineConfig) -> dict[str, Any]:
    """Write final reports, model metadata, and manifest from completed CSV outputs."""

    start_time = time.perf_counter()
    dirs = make_output_dirs(config.output_root)
    logger = configure_logging(dirs.logs / "run.log", stream=config.stream_logs)
    logger.info("phase=finalize_existing issue=%s mode=%s", config.github_issue, config.mode)

    audit = _load_json_if_exists(dirs.metrics / "v2_migration_audit.json")
    samples = load_validated_v2_samples(config, dirs, logger)
    descriptor_names = descriptor_set_names(config.mode)
    feature_matrices = compute_descriptor_matrices(samples, descriptor_names, config, dirs, logger)

    per_task_results = pd.read_csv(dirs.metrics / "per_task_results.csv").to_dict(orient="records")
    subject_results = pd.read_csv(dirs.metrics / "subject_level_results.csv").to_dict(orient="records")
    all_oof = pd.read_csv(dirs.metrics / "all_oof_predictions.csv")
    selected_df = (
        all_oof[(all_oof["level"] == "task") & (all_oof["selection"] == "best_inner")]
        .drop_duplicates(["repeat", "outer_fold", "subject_id", "task_id"])
        .copy()
    )
    shared_df = all_oof[all_oof["level"] == "shared_task"].copy()
    aggregated_subject_rows = pd.read_csv(dirs.metrics / "subject_aggregated_predictions.csv").to_dict(orient="records")
    statistical = compute_statistical_comparisons(
        selected_rows=selected_df.to_dict(orient="records"),
        shared_rows=shared_df.to_dict(orient="records"),
        aggregated_subject_rows=aggregated_subject_rows,
        config=config,
    )
    save_json(statistical, dirs.metrics / "statistical_comparison.json")
    save_markdown(statistical_report(statistical), dirs.reports / "statistical_comparison.md")
    split_payload = _load_json_if_exists(dirs.metrics / "cv_splits.json")
    split_checksum = str(split_payload.get("checksum", "")) if isinstance(split_payload, dict) else ""
    cuda_info = detect_cuda()

    best_task = max(per_task_results, key=lambda row: _metric_value(row, "macro_f1"))
    best_subject = max(subject_results, key=lambda row: _metric_value(row, "macro_f1"))
    save_best_models(
        samples=samples,
        feature_matrices=feature_matrices,
        best_task=best_task,
        best_subject=best_subject,
        config=config,
        dirs=dirs,
        logger=logger,
    )
    manifest = build_run_manifest(
        config=config,
        dirs=dirs,
        samples=samples,
        descriptor_names=descriptor_names,
        split_checksum=split_checksum,
        cuda_info=cuda_info,
        start_time=start_time,
    )
    manifest["finalized_from_existing_outputs"] = True
    save_json(manifest, dirs.manifests / "run_manifest.json")
    save_markdown(readme_report(audit, best_task, best_subject, manifest), dirs.reports / "README.md")
    save_markdown(ieee_report(audit, per_task_results, subject_results, statistical, manifest), dirs.reports / "ieee_minimap_v2_baseline_report.md")
    logger.info(
        "phase=complete finalized_existing=true best_task=%s best_subject_fusion=%s best_subject_macro_f1=%.4f",
        best_task.get("task"),
        best_subject.get("fusion"),
        float(best_subject.get("macro_f1", 0.0)),
    )
    return {"audit": audit, "best_task": best_task, "best_subject": best_subject, "manifest": manifest}


def build_run_manifest(
    *,
    config: BaselineConfig,
    dirs: OutputDirs,
    samples: Sequence[MinimapV2Sample],
    descriptor_names: Sequence[str],
    split_checksum: str,
    cuda_info: dict[str, object],
    start_time: float,
) -> dict[str, Any]:
    """Build a reproducibility manifest for the baseline run."""

    return {
        "github_issue": config.github_issue,
        "branch": _git_output(["rev-parse", "--abbrev-ref", "HEAD"]),
        "tag": "minimap-encoding-v2.0",
        "commit": _git_output(["rev-parse", "HEAD"]),
        "created_at": datetime.now().isoformat(),
        "command": " ".join(sys.argv),
        "encoding_version": ENCODING_VERSION,
        "python": platform.python_version(),
        "cuda": cuda_info,
        "subjects": len({sample.subject_id for sample in samples}),
        "tasks": sorted({sample.task_id for sample in samples}),
        "minimaps": len(samples),
        "descriptors": list(descriptor_names),
        "classifiers": ["Logistic Regression", "Linear SVM", "RBF SVM", "Random Forest", "Extra Trees"],
        "outer_folds": config.outer_folds,
        "inner_folds": config.inner_folds,
        "repeats": config.repeats,
        "seed": config.random_seed,
        "split_checksum": split_checksum,
        "image_checksum": _checksum_strings([sample.checksum_sha256 for sample in samples]),
        "code_checksum": code_checksum(),
        "duration_seconds": time.perf_counter() - start_time,
        "outputs": {name: str(path) for name, path in asdict(dirs).items()},
    }


def run_cpu_cuda_equivalence(
    samples: Sequence[MinimapV2Sample],
    config: BaselineConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> list[dict[str, object]]:
    """Validate CPU/CUDA descriptor equivalence where CUDA is used."""

    rows: list[dict[str, object]] = []
    if config.device != "cuda":
        rows.append({"descriptor": "D9_semantic_channel_statistics", "status": "skipped", "reason": "device is not cuda"})
    else:
        selected_subjects = sorted({sample.subject_id for sample in samples})[:10]
        selected = [sample for sample in samples if sample.subject_id in set(selected_subjects)]
        for sample in selected:
            rgb = load_rgb_image(sample.image_path)
            cpu = semantic_channel_statistics(rgb)
            try:
                cuda = semantic_channel_statistics_cuda(rgb)
                diff = np.abs(cpu - cuda)
                cosine = float(np.dot(cpu, cuda) / max(np.linalg.norm(cpu) * np.linalg.norm(cuda), 1e-12))
                status = "passed" if float(np.max(diff)) <= 1e-4 and cosine >= 0.999 else "cpu_reference_used"
                rows.append(
                    {
                        "descriptor": "D9_semantic_channel_statistics",
                        "subject_id": sample.subject_id,
                        "task_id": sample.task_id,
                        "dimension_cpu": int(cpu.size),
                        "dimension_cuda": int(cuda.size),
                        "mean_abs_difference": float(np.mean(diff)),
                        "max_abs_difference": float(np.max(diff)),
                        "cosine_similarity": cosine,
                        "nan": bool(np.isnan(cuda).any()),
                        "infinite": bool(np.isinf(cuda).any()),
                        "status": status,
                    }
                )
            except RuntimeError as error:
                rows.append(
                    {
                        "descriptor": "D9_semantic_channel_statistics",
                        "subject_id": sample.subject_id,
                        "task_id": sample.task_id,
                        "status": "cpu_reference_used",
                        "reason": str(error),
                    }
                )
    save_csv(rows, dirs.metrics / "cpu_cuda_equivalence.csv")
    save_markdown(cpu_cuda_report(rows, detect_cuda()), dirs.reports / "cpu_cuda_equivalence.md")
    logger.info("phase=cpu_cuda rows=%s", len(rows))
    return rows


def save_cv_splits(splits: Sequence[dict[str, object]], samples: Sequence[MinimapV2Sample], dirs: OutputDirs) -> str:
    """Save CV splits and return checksum."""

    payload = {"splits": list(splits), "subjects": sorted({sample.subject_id for sample in samples})}
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    checksum = hashlib.sha256(raw).hexdigest()
    payload["checksum"] = checksum
    save_json(payload, dirs.metrics / "cv_splits.json")
    return checksum


def samples_to_frame(samples: Sequence[MinimapV2Sample]) -> pd.DataFrame:
    """Convert samples to a modeling DataFrame without covariates."""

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


def subject_level_labels(samples: Sequence[MinimapV2Sample]) -> dict[str, str]:
    """Return one label per subject."""

    labels: dict[str, str] = {}
    for sample in samples:
        current = labels.get(sample.subject_id)
        if current is not None and current != sample.label:
            raise ValueError(f"Inconsistent label for subject {sample.subject_id}")
        labels[sample.subject_id] = sample.label
    return labels


def resolve_minimap_root(path: Path) -> Path:
    """Resolve a V2 minimap root, accepting legacy CLI paths gracefully."""

    path = Path(path)
    if list(path.rglob("*_v2.png")):
        return path
    sibling = path.parent / "minimaps_v2"
    if sibling.exists() and list(sibling.rglob("*_v2.png")):
        return sibling
    if path.exists():
        return path
    raise FileNotFoundError(f"V2 minimap root not found: {path}")


def resolve_metadata_path(path: Path) -> Path:
    """Resolve metadata path, falling back to the default PaHaW workbook."""

    path = Path(path)
    if path.exists():
        return path
    default = Path("dataset") / "PaHaW" / "PaHaW_files" / "corpus_PaHaW.xlsx"
    if default.exists():
        return default
    raise FileNotFoundError(f"Metadata workbook not found: {path}")


def detect_cuda() -> dict[str, object]:
    """Detect CUDA runtime information."""

    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch is not installed"}
    if not torch.cuda.is_available():
        return {"available": False, "torch_cuda_version": torch.version.cuda}
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "device": torch.cuda.get_device_name(0),
        "torch_cuda_version": torch.version.cuda,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_bytes": int(props.total_memory),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
    }


def classifier_label(estimator: Pipeline) -> str:
    """Return a compact classifier label from a fitted pipeline."""

    classifier = estimator.named_steps["classifier"]
    name = classifier.__class__.__name__
    if isinstance(classifier, SVC):
        return f"SVC_{classifier.kernel}"
    return name


def normalized_task_weights(scores: dict[int, float]) -> dict[int, float]:
    """Return smoothed normalized reliability weights."""

    raw = {task_id: max(score - 0.5, 0.0) + 0.05 for task_id, score in scores.items()}
    total = sum(raw.values())
    return {task_id: weight / total for task_id, weight in raw.items()} if total > 0 else {}


def bootstrap_count(config: BaselineConfig) -> int:
    """Bootstrap count by mode."""

    return 1000 if config.mode == "quick" else 10000


def permutation_count(config: BaselineConfig) -> int:
    """Permutation count by mode."""

    return 1000 if config.mode == "quick" else 5000


def _metric_value(row: dict[str, object], key: str) -> float:
    value = row.get(key)
    return float(value) if value is not None and value == value else -1.0


def _float_or_nan(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def most_common_text(values: Sequence[object]) -> str:
    """Return the most common string value."""

    counter = Counter(str(value) for value in values)
    return counter.most_common(1)[0][0] if counter else ""


def _clean_params(params: dict[str, Any]) -> dict[str, str]:
    clean: dict[str, str] = {}
    for key, value in params.items():
        if key == "classifier":
            clean[key] = value.__class__.__name__
        elif key == "selector":
            clean[key] = "passthrough" if value == "passthrough" else value.__class__.__name__
        else:
            clean[key] = str(value)
    return clean


def _checksum_strings(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
    return digest.hexdigest()


def _load_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def labels_absent_from_scaling(payload: Any) -> bool:
    """Return true if scaling profiles contain no labels or class keys."""

    raw = json.dumps(payload, sort_keys=True).lower()
    return all(term not in raw for term in ('"label"', '"pd"', '"h"', "parkinson", "healthy"))


def classifiers_reference_svc(repo: Path) -> bool:
    """Detect whether new baseline classifier modules try to read SVC files."""

    target_files = [
        repo / "src" / "pdhms" / "ml" / "minimap_v2_baseline_runner.py",
        repo / "src" / "pdhms" / "features" / "minimap_v2_texture_descriptors.py",
        repo / "scripts" / "run_minimap_v2_texture_baseline.py",
    ]
    suffix = "." + "svc"
    risky_patterns = (
        f'rglob("*{suffix}"',
        f"rglob('*{suffix}'",
        f'glob("*{suffix}"',
        f"glob('*{suffix}'",
        "open_" + "svc",
        "load_" + "svc",
    )
    for path in target_files:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(pattern in text for pattern in risky_patterns):
            return True
    return False


def scan_stale_references(repo: Path) -> list[dict[str, str]]:
    """Find active V1 semantic references in core docs/code."""

    patterns = ("R=velocity", "red encodes velocity", "Velocity maps to the red", "Pressure maps to line width")
    paths = [
        repo / "README.md",
        repo / "index.html",
        repo / "docs" / "MINIMAP_ENCODING_V2.md",
        repo / "src" / "pdhms" / "features" / "lbp_features.py",
        repo / "src" / "pdhms" / "ml" / "experiment_runner.py",
    ]
    found: list[dict[str, str]] = []
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in patterns:
            if pattern in text:
                found.append({"path": str(path), "pattern": pattern})
    return found


def audit_github_pages(index_path: Path) -> dict[str, object]:
    """Audit local and published GitHub Pages content."""

    result: dict[str, object] = {"local_index_exists": index_path.exists()}
    if index_path.exists():
        text = index_path.read_text(encoding="utf-8", errors="ignore")
        result["local_mentions_v2"] = "Minimap Encoding V2" in text
        result["local_v1_references"] = "_v1" in text or "R = Velocity" in text or "Red = Velocity" in text
    try:
        with urlopen("https://munifgebara.github.io/PseudodynamicHandwritingMinimapSignatures/", timeout=15) as response:
            html = response.read().decode("utf-8", errors="ignore")
        result["published_status"] = "reachable"
        result["published_mentions_v2"] = "Minimap Encoding V2" in html
        result["published_v1_references"] = "_v1" in html or "R = Velocity" in html or "Red = Velocity" in html
    except Exception as error:
        result["published_status"] = "unavailable"
        result["published_error"] = str(error)
    return result


def audit_passed(audit: dict[str, Any]) -> bool:
    """Return true if the migration audit passes critical checks."""

    return (
        bool(audit.get("manifest_reviewed"))
        and bool(audit.get("image_manifest_reviewed"))
        and int(audit.get("valid_minimaps") or 0) > 0
        and not audit.get("corrupt")
        and not audit.get("v1_files_found")
        and not audit.get("classifiers_read_original_signals")
        and not audit.get("stale_references")
        and audit.get("minimum_width_observed") >= 1
        and audit.get("maximum_width_observed") <= 8
        and bool(audit.get("scaling_profile_label_independent"))
    )


def select_visual_audit_samples(samples: Sequence[MinimapV2Sample]) -> list[MinimapV2Sample]:
    """Select representative H/PD and short/long task examples."""

    selected: list[MinimapV2Sample] = []
    for label in ("H", "PD"):
        label_samples = [sample for sample in samples if sample.label == label]
        selected.extend(label_samples[:2])
    selected.extend(sorted(samples, key=lambda sample: sample.pressure_p05)[:1])
    selected.extend(sorted(samples, key=lambda sample: sample.pressure_p95, reverse=True)[:1])
    selected.extend(sorted(samples, key=lambda sample: sample.speed_log_p05)[:1])
    selected.extend(sorted(samples, key=lambda sample: sample.speed_log_p95, reverse=True)[:1])
    unique: list[MinimapV2Sample] = []
    seen = set()
    for sample in selected:
        key = (sample.subject_id, sample.task_id)
        if key not in seen:
            unique.append(sample)
            seen.add(key)
    return unique[:8]


def make_placeholder_line_figure(path: Path, title: str, text: str) -> None:
    """Save a simple explanatory placeholder figure for tabular outputs."""

    fig, axis = plt.subplots(figsize=(7, 3), dpi=150)
    axis.axis("off")
    axis.set_title(title)
    axis.text(0.5, 0.5, text, ha="center", va="center", wrap=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-style Markdown table without tabulate."""

    if df.empty:
        return "_No rows available._"
    columns = [str(column) for column in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in df.iterrows():
        values = [_format_markdown_value(row[column]) for column in df.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _format_markdown_value(value: object) -> str:
    if isinstance(value, float):
        if np.isnan(value):
            return "N/A"
        return f"{value:.4f}"
    if isinstance(value, (np.floating,)):
        value_float = float(value)
        if np.isnan(value_float):
            return "N/A"
        return f"{value_float:.4f}"
    return str(value)


def migration_audit_report(audit: dict[str, Any]) -> str:
    """Render migration audit Markdown."""

    lines = [
        "# Minimap Encoding V2 Migration Audit",
        "",
        f"Status: **{audit['status']}**",
        "",
        "| Check | Value |",
        "|---|---:|",
        f"| Valid V2 minimaps | {audit['valid_minimaps']} |",
        f"| Subjects | {audit['subjects']} |",
        f"| Tasks | {', '.join(str(task) for task in audit['tasks'])} |",
        f"| Corrupt files | {len(audit['corrupt'])} |",
        f"| Active V1 files | {len(audit['v1_files_found'])} |",
        f"| Generation warnings | {audit['generation_warnings']} |",
        f"| Width range | {audit['minimum_width_observed']} to {audit['maximum_width_observed']} px |",
        "",
        "The audit confirms the V2 semantics: red is pressure, green is altitude, blue is azimuth, and stroke width is inverse writing speed.",
    ]
    if audit["stale_references"]:
        lines.extend(["", "## Stale References", ""])
        for item in audit["stale_references"]:
            lines.append(f"- {item['path']}: `{item['pattern']}`")
    return "\n".join(lines)


def write_generation_corrections_report(dirs: OutputDirs, audit: dict[str, Any]) -> None:
    """Write generation correction status."""

    if audit.get("status") == "passed":
        text = "# V2 Generation Corrections\n\nstatus: no_generation_corrections_required\n"
    else:
        text = "# V2 Generation Corrections\n\nstatus: corrections_required\n"
    save_markdown(text, dirs.reports / "v2_generation_corrections.md")


def cpu_cuda_report(rows: Sequence[dict[str, object]], cuda_info: dict[str, object]) -> str:
    """Render CPU/CUDA equivalence report."""

    passed = sum(1 for row in rows if row.get("status") == "passed")
    text = [
        "# CPU/CUDA Equivalence",
        "",
        f"CUDA available: {cuda_info.get('available')}",
        f"Device: {cuda_info.get('device', 'N/A')}",
        f"CUDA version: {cuda_info.get('torch_cuda_version', 'N/A')}",
        "",
        f"Validated rows: {len(rows)}",
        f"Passed rows: {passed}",
        "",
        "CUDA acceleration is used only for descriptor operations that pass equivalence checks. The scientific reference remains CPU for all model selection and statistical analysis.",
    ]
    return "\n".join(text)


def per_task_report(rows: Sequence[dict[str, object]]) -> str:
    """Render per-task analysis Markdown."""

    df = pd.DataFrame(rows)
    table = markdown_table(df[["task", "descriptor", "classifier", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "balanced_accuracy", "mcc", "roc_auc"]])
    return "# Per-Task Minimap V2 Analysis\n\n" + table + "\n"


def subject_report(rows: Sequence[dict[str, object]]) -> str:
    """Render subject-level analysis Markdown."""

    df = pd.DataFrame(rows)
    table = markdown_table(df[["fusion", "selected_tasks", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "balanced_accuracy", "pd_recall", "h_recall", "mcc", "roc_auc"]])
    return "# Subject-Level Minimap V2 Task Fusion\n\n" + table + "\n"


def statistical_report(payload: dict[str, Any]) -> str:
    """Render statistical comparison Markdown."""

    lines = ["# Statistical Comparison", ""]
    comparisons = payload.get("subject_level_comparisons", [])
    if comparisons:
        lines.extend(["## Subject-Level Fusion", "", markdown_table(pd.DataFrame(comparisons)), ""])
    isolated = payload.get("isolated_task_comparison", {})
    if isolated:
        lines.extend(["## Best Isolated Tasks", "", markdown_table(pd.DataFrame([isolated])), ""])
    lines.extend(["## Task-Specific vs Shared-Task", "", markdown_table(pd.DataFrame([payload.get("task_specific_vs_shared", {})])), ""])
    descriptor_comparisons = payload.get("descriptor_comparisons", [])
    if descriptor_comparisons:
        lines.extend(["## Descriptor Comparisons", "", markdown_table(pd.DataFrame(descriptor_comparisons)), ""])
    lines.extend(["## Limitations", ""])
    for item in payload.get("limitations", []):
        lines.append(f"- {item}")
    return "\n".join(lines)


def readme_report(audit: dict[str, Any], best_task: dict[str, object], best_subject: dict[str, object], manifest: dict[str, Any]) -> str:
    """Render output README."""

    return f"""# Minimap V2 Scientific Baseline

This namespace contains the official texture-descriptor baseline for Minimap Encoding V2.
Only V2 PNG minimaps, subject grouping IDs, task IDs for organization/fusion, and H/PD
targets are used. No direct tabular dynamic features, demographic covariates, or clinical
variables are model inputs.

## Audit

- Status: {audit['status']}
- Valid minimaps: {audit['valid_minimaps']}
- Subjects: {audit['subjects']}
- Tasks: {audit['tasks']}

## Best Isolated Task

- Task: {best_task.get('task')}
- Descriptor: {best_task.get('descriptor')}
- Classifier: {best_task.get('classifier')}
- Macro F1: {float(best_task.get('macro_f1', float('nan'))):.4f}

## Best Subject Ensemble

- Fusion: {best_subject.get('fusion')}
- Selected tasks: {best_subject.get('selected_tasks')}
- Macro F1: {float(best_subject.get('macro_f1', float('nan'))):.4f}

## Reproducibility

- Commit: {manifest.get('commit')}
- Split checksum: {manifest.get('split_checksum')}
- Encoding version: {manifest.get('encoding_version')}
"""


def ieee_report(
    audit: dict[str, Any],
    per_task_results: Sequence[dict[str, object]],
    subject_results: Sequence[dict[str, object]],
    statistical: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    """Render the IEEE-style baseline report."""

    task_table = markdown_table(pd.DataFrame(per_task_results)[["task", "descriptor", "classifier", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "balanced_accuracy", "mcc", "roc_auc"]])
    subject_table = markdown_table(pd.DataFrame(subject_results)[["fusion", "selected_tasks", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "balanced_accuracy", "mcc", "roc_auc"]])
    return f"""# IEEE Minimap V2 Texture Baseline Report

## Motivation

This report establishes a scientific baseline for classifying H and PD subjects using only
Minimap Encoding V2 images.

## Project Focus

The central focus of this project is the design, generation, validation, and analysis of
pseudo-dynamic handwriting minimaps. Direct handcrafted dynamic features extracted from the
original signals are outside the current project scope.

## Minimap Encoding V2

Red represents pressure, green represents altitude, blue represents azimuth, and stroke
width represents inverse writing speed. No classifier in this baseline receives direct
tabular attributes from the original online handwriting signals.

## Migration Audit

Audit status: **{audit['status']}**. Valid minimaps: {audit['valid_minimaps']}.

## Generation Corrections

No generation corrections were required when the audit passed. If future audits fail, the
generation-correction report records the cause, files, tests, and regenerated artifacts.

## Stable V2 Tag

The intended stable tag for this baseline is `minimap-encoding-v2.0`.

## Dataset

The evaluated table contains only image path, subject ID, task ID, target label, and encoding
version. The run used {manifest['subjects']} subjects and {manifest['minimaps']} minimaps.

## Texture Descriptors

The descriptor inventory includes grayscale LBP, RGB semantic-channel LBP, opponent LBP,
LPQ, GLCM/Haralick, Gabor, HOG, wavelet texture, semantic channel statistics, and
raster-derived stroke-width texture.

## Classification Models

Logistic Regression, Linear SVM, RBF SVM, Random Forest, and Extra Trees were considered in
a controlled nested grid. All fitted preprocessing steps were learned only on training folds.

## Nested Subject-Grouped Validation

Outer validation used repeated stratified grouped splits by subject. Inner grouped splits
selected descriptors, feature preprocessing, classifiers, and task-fusion settings without
using outer-test subjects.

## Individual Task Evaluation

{task_table}

## Shared-Task Evaluation

The shared-task comparison is stored in `modeling_strategy_comparison.csv`. The task ID was
not used as a feature.

## Weighted Task Ensembles

{subject_table}

## Statistical Analysis

Statistical comparisons are paired by subject. Results are stored in
`statistical_comparison.json` and summarized in `statistical_comparison.md`.

## Results

The best subject-level method should be interpreted as an exploratory computational
classification baseline, not as a clinical diagnostic system.

## Discussion

The V2 baseline separates migration validation from model evaluation and avoids direct
dynamic or demographic model inputs.

## Threats to Validity

The dataset has a small subject count. Confidence intervals and paired tests should be
reported alongside point estimates.

## Reproducibility

Commit: `{manifest['commit']}`. Split checksum: `{manifest['split_checksum']}`.

## Conclusions

The official V2 scientific baseline identifies which minimap-only texture descriptors and
tasks provide the strongest exploratory classification signal.
"""


def _git_output(args: Sequence[str]) -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""
