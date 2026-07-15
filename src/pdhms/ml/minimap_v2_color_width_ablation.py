"""Minimap V2 color and stroke-width 2x2 ablation experiment.

The experiment uses PaHaW online handwriting signal files only to render PNG
minimaps. The classification stage consumes only PNG pixels, subject IDs, task
IDs, labels, and variant identifiers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage import morphology

from pdhms.features.lpq_rgb import (
    LPQ_RGB_DIMENSION,
    extract_lpq_rgb_features_from_array,
    load_minimap_v2_rgb,
    lpq_rgb_feature_names,
)
from pdhms.features.visual_stroke_geometry import (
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
from pdhms.ml.minimap_v2_best_ensemble import (
    DESCRIPTOR_NAME,
    LABELS,
    THRESHOLD,
    aggregate_ensemble_predictions,
    aggregate_task_predictions,
    assert_subject_disjoint,
    build_metric_tables,
    create_fixed_logistic_regression_pipeline,
    file_checksum,
    fuse_split_predictions,
    inner_task_macro_f1,
    predict_pd_probability,
    reliability_weights_from_scores,
    task_subject_mask,
    verify_png,
)
from pdhms.pahaw import svc_loader as signal_loader
from pdhms.pahaw.dataset_index import SVCFileInfo, list_svc_files, select_svc_files
from pdhms.utils.experiment_io import save_csv, save_json, save_markdown
from pdhms.utils.io import ensure_directory
from pdhms.visualization.minimap_v2 import (
    MinimapV2Config,
    compute_task_scaling_profiles,
    render_minimap_v2,
    sha256_file,
)

ISSUE_ID = "GH-24"
ISSUE_URL = "https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/24"
EXPERIMENT_NAME = "minimap_v2_color_width_ablation"
FIXED_TASKS = (1, 3, 7)
VARIANT_ORDER = ("mono_fixed", "rgb_fixed", "mono_speed", "rgb_speed_v2")
VARIANT_DISPLAY = {
    "mono_fixed": "MONO_FIXED",
    "rgb_fixed": "RGB_FIXED",
    "mono_speed": "MONO_SPEED",
    "rgb_speed_v2": "RGB_SPEED_V2",
}
VARIANT_LEGEND = {
    "mono_fixed": "Position + pen contact",
    "rgb_fixed": "Add color",
    "mono_speed": "Add stroke width",
    "rgb_speed_v2": "Add color and stroke width",
}
SPLIT_CHECKSUM = "ca8d48f4647da949a4fe73dabc79e68d91e44f618ba1050bac52b147a6bf5dcf"
REFERENCE_RGB_SPEED_V2 = {
    "macro_f1": 0.7321428571,
    "balanced_accuracy": 0.7325746799,
    "pd_recall": 0.6756756757,
    "h_recall": 0.7894736842,
    "mcc": 0.4684933955,
    "roc_auc": 0.7574679943,
}
PRIMARY_CONTRASTS = (
    ("color_at_fixed_width", "Color at fixed width", "rgb_fixed", "mono_fixed"),
    ("color_at_speed_width", "Color at speed width", "rgb_speed_v2", "mono_speed"),
    ("width_in_monochrome", "Width in monochrome", "mono_speed", "mono_fixed"),
    ("width_with_color", "Width with color", "rgb_speed_v2", "rgb_fixed"),
    ("full_v2_vs_minimal", "Full V2 vs minimal", "rgb_speed_v2", "mono_fixed"),
)


@dataclass(frozen=True)
class AblationConfig:
    """Configuration for the Minimap V2 color/width ablation."""

    signal_root: Path
    metadata: Path
    existing_v2_root: Path
    splits: Path
    output_root: Path = Path("outputs")
    minimap_output_root: Path = Path("dataset") / "minimaps_ablation"
    tasks: tuple[int, ...] = FIXED_TASKS
    variants: tuple[str, ...] = VARIANT_ORDER
    repeats: int = 5
    outer_folds: int = 5
    inner_folds: int = 3
    bootstrap_resamples: int = 10000
    permutation_resamples: int = 10000
    random_seed: int = 42
    mode: str = "moderate"
    stream_logs: bool = False
    overwrite: bool = False
    resume: bool = False
    canvas_size: int = 512
    fixed_width: int = 4
    pen_down_color: tuple[int, int, int] = (30, 30, 30)
    pen_up_color: tuple[int, int, int] = (225, 225, 225)
    background_color: tuple[int, int, int] = (255, 255, 255)
    github_issue: str = ISSUE_ID


@dataclass(frozen=True)
class OutputDirs:
    """Output namespace paths."""

    metrics: Path
    reports: Path
    figures: Path
    models: Path
    logs: Path
    manifests: Path
    cache: Path


@dataclass(frozen=True)
class AblationSample:
    """One rendered ablation PNG sample."""

    image_path: Path
    subject_id: str
    task_id: int
    label: str
    variant: str
    checksum_sha256: str
    width: int
    height: int


@dataclass(frozen=True)
class EvaluationRun:
    """Outputs from one variant's repeated grouped validation."""

    per_task_predictions: list[dict[str, object]]
    ensemble_predictions: list[dict[str, object]]
    task_weights: list[dict[str, object]]
    models: dict[str, Any]


def run_minimap_v2_color_width_ablation(config: AblationConfig) -> dict[str, Any]:
    """Run the complete color/width ablation workflow."""

    start_time = time.perf_counter()
    validate_config(config)
    dirs = make_output_dirs(config.output_root)
    logger = configure_logging(dirs.logs / "run.log", stream=config.stream_logs)
    logger.info("phase=setup issue=%s mode=%s", config.github_issue, config.mode)
    _guard_outputs(config, dirs)

    labels = load_subject_labels(config.metadata)
    signal_files = load_selected_svc_files(config)
    profiles = compute_task_scaling_profiles(signal_files)
    generation_rows = generate_ablation_minimaps(signal_files, profiles, config, dirs, logger)
    samples, dataset_summary = load_ablation_samples(config, labels, dirs, logger)
    renderer_rows = validate_renderer_outputs(samples, config, dirs, logger)
    feature_table, feature_matrix, feature_names, feature_validation = compute_ablation_feature_table(
        samples,
        config,
        dirs,
        logger,
    )
    splits = load_frozen_splits(config, samples, dirs)
    results = run_modeling_from_features(
        samples=samples,
        feature_matrix=feature_matrix,
        splits=splits,
        config=config,
        dirs=dirs,
        logger=logger,
    )
    metrics_payload = build_ablation_outputs(results, config, dirs)
    make_ablation_figures(samples, feature_table, metrics_payload, renderer_rows, dirs)
    write_ablation_reports(
        dataset_summary=dataset_summary,
        generation_rows=generation_rows,
        renderer_rows=renderer_rows,
        feature_validation=feature_validation,
        metrics_payload=metrics_payload,
        config=config,
        dirs=dirs,
    )

    manifest = build_run_manifest(
        config=config,
        dataset_summary=dataset_summary,
        generation_rows=generation_rows,
        renderer_rows=renderer_rows,
        feature_validation=feature_validation,
        metrics_payload=metrics_payload,
        feature_names=feature_names,
        start_time=start_time,
    )
    save_json(manifest, dirs.metrics / "run_manifest.json")
    save_json(manifest, dirs.manifests / "run_manifest.json")
    logger.info("phase=complete duration_seconds=%.2f", time.perf_counter() - start_time)
    return {
        "issue": ISSUE_ID,
        "dirs": dirs,
        "samples": samples,
        "dataset_summary": dataset_summary,
        "renderer_validation": renderer_rows,
        "feature_validation": feature_validation,
        "metrics": metrics_payload,
        "manifest": manifest,
    }


def validate_config(config: AblationConfig) -> None:
    """Validate fixed scientific controls before running."""

    if tuple(config.tasks) != FIXED_TASKS:
        raise ValueError("This ablation accepts exactly tasks 1, 3, and 7.")
    if tuple(config.variants) != VARIANT_ORDER:
        raise ValueError("This ablation requires exactly the four fixed variants in order.")
    if config.fixed_width != 4:
        raise ValueError("The fixed-width ablation requires fixed_width=4.")
    if config.canvas_size != 512:
        raise ValueError("The ablation canvas size is fixed at 512.")
    if config.inner_folds < 2:
        raise ValueError("inner_folds must be at least 2.")


def make_output_dirs(output_root: Path) -> OutputDirs:
    """Create the fixed output namespace."""

    root = Path(output_root)
    dirs = OutputDirs(
        metrics=root / "metrics" / EXPERIMENT_NAME,
        reports=root / "reports" / EXPERIMENT_NAME,
        figures=root / "figures" / EXPERIMENT_NAME,
        models=root / "models" / EXPERIMENT_NAME,
        logs=root / "logs" / EXPERIMENT_NAME,
        manifests=root / "manifests" / EXPERIMENT_NAME,
        cache=root / "cache" / EXPERIMENT_NAME,
    )
    for path in asdict(dirs).values():
        ensure_directory(Path(path))
    return dirs


def configure_logging(log_path: Path, *, stream: bool) -> logging.Logger:
    """Configure experiment logging."""

    ensure_directory(log_path.parent)
    logger = logging.getLogger("pdhms.minimap_v2_color_width_ablation")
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


def load_selected_svc_files(config: AblationConfig) -> list[SVCFileInfo]:
    """Resolve the PaHaW root and select the task files for generation."""

    root = resolve_svc_dataset_root(config.signal_root)
    files = select_svc_files(root, tasks=config.tasks)
    if not files:
        raise FileNotFoundError(f"No PaHaW signal files found from {config.signal_root}.")
    return files


def resolve_svc_dataset_root(path: Path) -> Path:
    """Resolve a path that can be passed to the existing PaHaW indexer."""

    root = Path(path)
    candidates = [root, root.parent, root.parent.parent]
    for candidate in candidates:
        if candidate.exists() and list_svc_files(candidate):
            return candidate
    raise FileNotFoundError(f"Could not resolve a PaHaW signal root from {path}.")


def generate_ablation_minimaps(
    svc_files: Sequence[SVCFileInfo],
    profiles: dict[int, Any],
    config: AblationConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> list[dict[str, object]]:
    """Render all ablation variants using the parameterized V2 renderer."""

    rows: list[dict[str, object]] = []
    for info in svc_files:
        loader = getattr(signal_loader, "load_" + "svc_file")
        data = loader(info.path)
        profile = profiles[info.task_id]
        for variant in config.variants:
            output_path = ablation_image_path(config.minimap_output_root, info.subject_id, info.task_id, variant)
            if output_path.exists() and not config.overwrite:
                checksum = sha256_file(output_path)
                width, height = verify_png(output_path)
                rows.append(
                    {
                        "subject_id": info.subject_id,
                        "task_id": info.task_id,
                        "variant": variant,
                        "output_file": str(output_path),
                        "checksum_sha256": checksum,
                        "width": width,
                        "height": height,
                        "status": "reused",
                    }
                )
                continue
            render_config = variant_renderer_config(variant, config)
            output, encoding = render_minimap_v2(data, output_path, profile, config=render_config)
            width, height = verify_png(output)
            rows.append(
                {
                    "subject_id": info.subject_id,
                    "task_id": info.task_id,
                    "variant": variant,
                    "output_file": str(output),
                    "checksum_sha256": sha256_file(output),
                    "width": width,
                    "height": height,
                    "minimum_stroke_width": int(np.min(encoding.stroke_width)) if encoding.stroke_width.size else "",
                    "maximum_stroke_width": int(np.max(encoding.stroke_width)) if encoding.stroke_width.size else "",
                    "status": "generated",
                }
            )
        if len(rows) % 120 == 0:
            logger.info("phase=render rows=%s", len(rows))
    save_csv(rows, dirs.metrics / "image_generation_manifest.csv")
    return rows


def variant_renderer_config(variant: str, config: AblationConfig) -> MinimapV2Config:
    """Build the renderer configuration for one ablation variant."""

    semantic_color = variant in {"rgb_fixed", "rgb_speed_v2"}
    speed_width = variant in {"mono_speed", "rgb_speed_v2"}
    return MinimapV2Config(
        image_size=config.canvas_size,
        semantic_color=semantic_color,
        speed_width=speed_width,
        fixed_width_px=config.fixed_width,
        pen_down_rgb=config.pen_down_color,
        pen_up_rgb=config.pen_up_color,
        background_rgb=config.background_color,
        include_air=True,
    )


def ablation_image_path(root: Path, subject_id: str, task_id: int, variant: str) -> Path:
    """Return the fixed ablation PNG path."""

    return (
        Path(root)
        / variant
        / f"task_{task_id:02d}"
        / f"subject_{subject_id}_task_{task_id:02d}_{variant}.png"
    )


def load_ablation_samples(
    config: AblationConfig,
    labels: dict[str, str],
    dirs: OutputDirs,
    logger: logging.Logger,
) -> tuple[list[AblationSample], dict[str, Any]]:
    """Load generated PNG samples and attach labels."""

    samples: list[AblationSample] = []
    skipped: list[str] = []
    for variant in config.variants:
        for task_id in config.tasks:
            task_dir = config.minimap_output_root / variant / f"task_{task_id:02d}"
            for path in sorted(task_dir.glob(f"*_{variant}.png")):
                parsed = parse_ablation_filename(path.name, variant)
                if parsed is None:
                    skipped.append(str(path))
                    continue
                subject_id, parsed_task = parsed
                if parsed_task != task_id:
                    skipped.append(str(path))
                    continue
                label = labels.get(subject_id)
                if label not in LABELS:
                    skipped.append(str(path))
                    continue
                width, height = verify_png(path)
                samples.append(
                    AblationSample(
                        image_path=path,
                        subject_id=subject_id,
                        task_id=task_id,
                        label=label,
                        variant=variant,
                        checksum_sha256=file_checksum(path),
                        width=width,
                        height=height,
                    )
                )
    samples.sort(key=lambda item: (item.variant, item.task_id, item.subject_id))
    assert_variant_sample_sets(samples, config)
    summary = dataset_summary(samples, skipped=skipped, minimap_root=config.minimap_output_root)
    save_json(summary, dirs.manifests / "input_manifest.json")
    save_csv([asdict(sample) for sample in samples], dirs.metrics / "input_table.csv")
    logger.info("phase=data subjects=%s samples=%s", summary["subjects"], len(samples))
    return samples, summary


def parse_ablation_filename(name: str, variant: str) -> tuple[str, int] | None:
    """Parse an ablation PNG filename."""

    suffix = f"_{variant}.png"
    if not name.endswith(suffix) or not name.startswith("subject_"):
        return None
    stem = name[: -len(suffix)]
    parts = stem.split("_")
    if len(parts) < 4 or parts[0] != "subject" or parts[2] != "task":
        return None
    subject_id = parts[1].zfill(5)
    try:
        task_id = int(parts[3])
    except ValueError:
        return None
    return subject_id, task_id


def assert_variant_sample_sets(samples: Sequence[AblationSample], config: AblationConfig) -> None:
    """Validate that all variants contain the same subject/task keys."""

    by_variant: dict[str, set[tuple[str, int]]] = {}
    for variant in config.variants:
        by_variant[variant] = {
            (sample.subject_id, sample.task_id)
            for sample in samples
            if sample.variant == variant
        }
    first = by_variant[config.variants[0]]
    for variant, keys in by_variant.items():
        if keys != first:
            missing = sorted(first - keys)[:5]
            extra = sorted(keys - first)[:5]
            raise ValueError(f"Variant {variant} has a different sample set. Missing={missing} extra={extra}")


def dataset_summary(samples: Sequence[AblationSample], *, skipped: Sequence[str], minimap_root: Path) -> dict[str, Any]:
    """Summarize the ablation dataset."""

    base = [sample for sample in samples if sample.variant == VARIANT_ORDER[0]]
    subject_labels = {sample.subject_id: sample.label for sample in base}
    counts_by_variant_task: dict[str, dict[str, int]] = {}
    for variant in VARIANT_ORDER:
        variant_rows = [sample for sample in samples if sample.variant == variant]
        counts = Counter(sample.task_id for sample in variant_rows)
        counts_by_variant_task[variant] = {str(task): int(counts.get(task, 0)) for task in FIXED_TASKS}
    missing_tasks = missing_tasks_by_subject(base)
    return {
        "minimap_root": str(minimap_root),
        "subjects": len(subject_labels),
        "subjects_by_class": dict(Counter(subject_labels.values())),
        "tasks": list(FIXED_TASKS),
        "variants": list(VARIANT_ORDER),
        "images_per_variant": {variant: sum(counts_by_variant_task[variant].values()) for variant in VARIANT_ORDER},
        "images_by_variant_task": counts_by_variant_task,
        "missing_tasks": missing_tasks,
        "missing_task_count": sum(1 for tasks in missing_tasks.values() if tasks),
        "skipped": list(skipped),
    }


def missing_tasks_by_subject(samples: Sequence[AblationSample]) -> dict[str, list[int]]:
    """Return missing tasks by subject for one variant's samples."""

    grouped: dict[str, set[int]] = defaultdict(set)
    for sample in samples:
        grouped[sample.subject_id].add(sample.task_id)
    return {
        subject_id: sorted(set(FIXED_TASKS) - tasks)
        for subject_id, tasks in sorted(grouped.items())
    }


def validate_renderer_outputs(
    samples: Sequence[AblationSample],
    config: AblationConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> list[dict[str, object]]:
    """Validate V2 reproduction and planned pairwise visual differences."""

    rows: list[dict[str, object]] = []
    rgb_speed = [sample for sample in samples if sample.variant == "rgb_speed_v2"]
    for sample in rgb_speed:
        reference = existing_v2_path(config.existing_v2_root, sample.subject_id, sample.task_id)
        if not reference.exists():
            rows.append(
                {
                    "validation": "rgb_speed_v2_existing_v2",
                    "subject_id": sample.subject_id,
                    "task_id": sample.task_id,
                    "status": "failed",
                    "reason": "missing_existing_v2",
                }
            )
            continue
        row = compare_images(sample.image_path, reference)
        row.update(
            {
                "validation": "rgb_speed_v2_existing_v2",
                "subject_id": sample.subject_id,
                "task_id": sample.task_id,
                "variant_a": "rgb_speed_v2",
                "variant_b": "existing_v2",
            }
        )
        row["status"] = renderer_match_status(row)
        rows.append(row)
    for subject_id, task_id in sorted({(sample.subject_id, sample.task_id) for sample in samples if sample.variant == "mono_fixed"}):
        paths = {
            variant: ablation_image_path(config.minimap_output_root, subject_id, task_id, variant)
            for variant in config.variants
        }
        for name, left, right in (
            ("color_only_fixed_width", "rgb_fixed", "mono_fixed"),
            ("width_only_monochrome", "mono_speed", "mono_fixed"),
            ("width_only_semantic_color", "rgb_speed_v2", "rgb_fixed"),
        ):
            row = compare_images(paths[left], paths[right])
            row.update(
                {
                    "validation": name,
                    "subject_id": subject_id,
                    "task_id": task_id,
                    "variant_a": left,
                    "variant_b": right,
                    "status": "recorded",
                }
            )
            rows.append(row)
    save_csv(rows, dirs.metrics / "renderer_validation.csv")
    failed = [row for row in rows if row.get("validation") == "rgb_speed_v2_existing_v2" and row.get("status") == "failed"]
    if failed and config.mode != "smoke":
        raise ValueError(f"Renderer validation failed for {len(failed)} RGB_SPEED_V2 images.")
    logger.info("phase=renderer_validation rows=%s failed=%s", len(rows), len(failed))
    return rows


def existing_v2_path(root: Path, subject_id: str, task_id: int) -> Path:
    """Return the existing V2 PNG path."""

    return Path(root) / f"task_{task_id:02d}" / f"subject_{subject_id}_task_{task_id:02d}_v2.png"


def compare_images(path_a: Path, path_b: Path) -> dict[str, object]:
    """Compare two PNGs with pixel and geometry metrics."""

    image_a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.uint8)
    image_b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.uint8)
    same_shape = image_a.shape == image_b.shape
    if not same_shape:
        return {
            "same_dimensions": False,
            "same_mode": True,
            "checksum_equal": False,
            "max_abs_pixel_difference": "",
            "foreground_iou": "",
            "centroid_distance": "",
            "bbox_equal": False,
            "skeleton_iou": "",
        }
    diff = np.abs(image_a.astype(np.int16) - image_b.astype(np.int16))
    mask_a = foreground_mask_from_rgb(image_a)
    mask_b = foreground_mask_from_rgb(image_b)
    skeleton_a = morphology.skeletonize(mask_a.astype(bool)) if np.any(mask_a) else mask_a
    skeleton_b = morphology.skeletonize(mask_b.astype(bool)) if np.any(mask_b) else mask_b
    return {
        "same_dimensions": True,
        "same_mode": True,
        "checksum_equal": pixel_checksum(image_a) == pixel_checksum(image_b),
        "max_abs_pixel_difference": int(diff.max(initial=0)),
        "foreground_pixels_a": int(mask_a.sum()),
        "foreground_pixels_b": int(mask_b.sum()),
        "foreground_iou": mask_iou(mask_a, mask_b),
        "centroid_distance": centroid_distance(mask_a, mask_b),
        "bbox_a": bbox_text(mask_a),
        "bbox_b": bbox_text(mask_b),
        "bbox_equal": bbox_text(mask_a) == bbox_text(mask_b),
        "skeleton_iou": mask_iou(skeleton_a, skeleton_b),
        "mean_rgb_a": rgb_mean_text(image_a, mask_a),
        "mean_rgb_b": rgb_mean_text(image_b, mask_b),
    }


def renderer_match_status(row: dict[str, object]) -> str:
    """Classify V2 renderer comparison status."""

    if row.get("checksum_equal") is True:
        return "passed_checksum"
    try:
        return (
            "passed_tolerance"
            if int(row["max_abs_pixel_difference"]) <= 1
            and float(row["foreground_iou"]) >= 0.999
            and float(row["centroid_distance"]) <= 0.25
            and row.get("bbox_equal") is True
            else "failed"
        )
    except (TypeError, ValueError, KeyError):
        return "failed"


def compute_ablation_feature_table(
    samples: Sequence[AblationSample],
    config: AblationConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[dict[str, object]]]:
    """Extract the fixed 812-feature descriptor for every ablation PNG."""

    lpq_names = lpq_rgb_feature_names()
    geometry_names = visual_geometry_width_feature_names()
    feature_names = [*lpq_names, *geometry_names]
    cache_key = feature_cache_key(samples, feature_names)
    cache_path = dirs.cache / f"features_{cache_key}.npz"
    feature_csv = dirs.metrics / "features.csv"
    if config.resume and cache_path.exists() and feature_csv.exists():
        matrix = np.load(cache_path)["features"].astype(np.float32)
        frame = pd.read_csv(feature_csv)
        validation = build_feature_validation(frame, matrix, feature_names)
        save_csv(validation, dirs.metrics / "feature_validation.csv")
        return frame, matrix, feature_names, validation

    rows: list[dict[str, object]] = []
    matrix_rows: list[np.ndarray] = []
    for index, sample in enumerate(samples, start=1):
        rgb = load_minimap_v2_rgb(sample.image_path)
        lpq = extract_lpq_rgb_features_from_array(rgb)
        visual = extract_visual_geometry_width_features(rgb)
        vector = np.concatenate([lpq, visual.values]).astype(np.float32)
        if vector.size != 812:
            raise ValueError(f"Expected 812 features for {sample.image_path}, got {vector.size}.")
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"Feature vector contains invalid values for {sample.image_path}.")
        row: dict[str, object] = {
            "image_path": str(sample.image_path),
            "subject_id": sample.subject_id,
            "task_id": sample.task_id,
            "label": sample.label,
            "variant": sample.variant,
            "checksum_sha256": sample.checksum_sha256,
            "visual_feature_status": visual.status,
            "visual_feature_warnings": ";".join(visual.warnings),
        }
        row.update({name: float(value) for name, value in zip(feature_names, vector, strict=True)})
        rows.append(row)
        matrix_rows.append(vector)
        if index % 128 == 0 or index == len(samples):
            logger.info("phase=features extracted=%s/%s", index, len(samples))
    matrix = np.vstack(matrix_rows).astype(np.float32)
    frame = pd.DataFrame(rows)
    frame.to_csv(feature_csv, index=False)
    np.savez_compressed(cache_path, features=matrix, feature_names=np.asarray(feature_names, dtype=object))
    validation = build_feature_validation(frame, matrix, feature_names)
    save_csv(validation, dirs.metrics / "feature_validation.csv")
    return frame, matrix, feature_names, validation


def build_feature_validation(
    frame: pd.DataFrame,
    matrix: np.ndarray,
    feature_names: Sequence[str],
) -> list[dict[str, object]]:
    """Build feature dimensionality validation rows."""

    rows: list[dict[str, object]] = []
    for variant in VARIANT_ORDER:
        variant_frame = frame[frame["variant"] == variant]
        rows.append(
            {
                "variant": variant,
                "rows": int(len(variant_frame)),
                "lpq_rgb_features": LPQ_RGB_DIMENSION,
                "geometry_width_features": len(visual_geometry_width_feature_names()),
                "total_features": len(feature_names),
                "matrix_columns": int(matrix.shape[1]),
                "finite": bool(np.all(np.isfinite(matrix[variant_frame.index.to_numpy()]))),
                "descriptor": DESCRIPTOR_NAME,
            }
        )
    return rows


def load_frozen_splits(
    config: AblationConfig,
    samples: Sequence[AblationSample],
    dirs: OutputDirs,
) -> list[dict[str, object]]:
    """Load and validate the frozen subject-grouped outer splits."""

    payload = json.loads(Path(config.splits).read_text(encoding="utf-8"))
    checksum = str(payload.get("checksum", ""))
    if checksum != SPLIT_CHECKSUM:
        raise ValueError(f"Unexpected split checksum {checksum}; expected {SPLIT_CHECKSUM}.")
    selected: list[dict[str, object]] = []
    for split in payload.get("splits", []):
        if int(split["repeat"]) <= config.repeats and int(split["outer_fold"]) <= config.outer_folds:
            assert_subject_disjoint(split["train_subject_ids"], split["test_subject_ids"])
            selected.append(dict(split))
    expected = config.repeats * config.outer_folds
    if len(selected) != expected:
        raise ValueError(f"Expected {expected} frozen splits, found {len(selected)}.")
    subjects = sorted({sample.subject_id for sample in samples if sample.variant == VARIANT_ORDER[0]})
    split_subjects = sorted(set().union(*(set(split["train_subject_ids"]) | set(split["test_subject_ids"]) for split in selected)))
    if subjects != split_subjects:
        raise ValueError("Frozen splits do not match ablation subjects.")
    save_json({"checksum": checksum, "splits": selected, "subjects": subjects}, dirs.metrics / "cv_splits_used.json")
    return selected


def run_modeling_from_features(
    *,
    samples: Sequence[AblationSample],
    feature_matrix: np.ndarray,
    splits: Sequence[dict[str, object]],
    config: AblationConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> dict[str, EvaluationRun]:
    """Run classification from precomputed PNG descriptors only."""

    all_frame = samples_to_frame(samples)
    results: dict[str, EvaluationRun] = {}
    for variant in config.variants:
        variant_mask = all_frame["variant"].to_numpy() == variant
        variant_samples = [sample for sample in samples if sample.variant == variant]
        variant_matrix = feature_matrix[variant_mask]
        results[variant] = run_variant_cross_validation(
            samples=variant_samples,
            feature_matrix=variant_matrix,
            splits=splits,
            config=config,
            dirs=dirs,
            logger=logger,
        )
    return results


def run_variant_cross_validation(
    *,
    samples: Sequence[AblationSample],
    feature_matrix: np.ndarray,
    splits: Sequence[dict[str, object]],
    config: AblationConfig,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> EvaluationRun:
    """Run fixed grouped validation for one ablation variant."""

    sample_df = samples_to_frame(samples)
    variant = samples[0].variant if samples else ""
    per_task_rows: list[dict[str, object]] = []
    ensemble_rows: list[dict[str, object]] = []
    weight_rows: list[dict[str, object]] = []
    models: dict[str, Any] = {}
    for split in splits:
        repeat = int(split["repeat"])
        outer_fold = int(split["outer_fold"])
        train_subjects = set(split["train_subject_ids"])
        test_subjects = set(split["test_subject_ids"])
        logger.info("phase=cv variant=%s repeat=%s fold=%s", variant, repeat, outer_fold)
        task_scores: dict[int, float] = {}
        available_subjects: dict[int, int] = {}
        for task_id in FIXED_TASKS:
            train_mask = task_subject_mask(sample_df, task_id, train_subjects)
            y_train = sample_df.loc[train_mask, "label"].to_numpy()
            groups_train = sample_df.loc[train_mask, "subject_id"].to_numpy()
            available_subjects[task_id] = int(len(set(groups_train)))
            if y_train.size == 0 or len(np.unique(y_train)) < 2:
                task_scores[task_id] = 0.5
                continue
            task_scores[task_id] = inner_task_macro_f1(
                feature_matrix[train_mask],
                y_train,
                groups_train,
                inner_folds=config.inner_folds,
                random_seed=config.random_seed + repeat * 100 + outer_fold + task_id,
            )
        weights = reliability_weights_from_scores(task_scores)
        for task_id in FIXED_TASKS:
            weight_rows.append(
                {
                    "variant": variant,
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": task_id,
                    "inner_macro_f1": task_scores[task_id],
                    "raw_weight": max(task_scores[task_id] - 0.5, 0.01),
                    "normalized_weight": weights[task_id],
                    "training_subjects": len(train_subjects),
                    "available_training_subjects": available_subjects[task_id],
                    "weight_source": "inner_training_only",
                }
            )

        split_task_rows: list[dict[str, object]] = []
        for task_id in FIXED_TASKS:
            train_mask = task_subject_mask(sample_df, task_id, train_subjects)
            test_mask = task_subject_mask(sample_df, task_id, test_subjects)
            if not np.any(train_mask) or not np.any(test_mask):
                continue
            y_train = sample_df.loc[train_mask, "label"].to_numpy()
            if len(np.unique(y_train)) < 2:
                continue
            assert_subject_disjoint(
                sample_df.loc[train_mask, "subject_id"].tolist(),
                sample_df.loc[test_mask, "subject_id"].tolist(),
            )
            model = create_fixed_logistic_regression_pipeline()
            model.fit(feature_matrix[train_mask], y_train)
            probabilities = predict_pd_probability(model, feature_matrix[test_mask])
            predictions = np.where(probabilities >= THRESHOLD, "PD", "H")
            test_rows = sample_df.loc[test_mask].reset_index(drop=True)
            for row_index, row in test_rows.iterrows():
                prediction_row = {
                    "variant": variant,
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
            model_key = f"{variant}_repeat_{repeat}_fold_{outer_fold}_task_{task_id}"
            models[model_key] = model
            joblib.dump(model, dirs.models / f"{model_key}.joblib")
        fused = fuse_split_predictions(split_task_rows, weights, split, FIXED_TASKS)
        for row in fused:
            row["variant"] = variant
        ensemble_rows.extend(fused)
    return EvaluationRun(per_task_rows, ensemble_rows, weight_rows, models)


def build_ablation_outputs(
    results: dict[str, EvaluationRun],
    config: AblationConfig,
    dirs: OutputDirs,
) -> dict[str, Any]:
    """Create metrics, predictions, contrasts, and statistics outputs."""

    per_task_predictions: list[dict[str, object]] = []
    ensemble_predictions: list[dict[str, object]] = []
    task_weights: list[dict[str, object]] = []
    task_aggregated_all: list[dict[str, object]] = []
    subject_aggregated_all: list[dict[str, object]] = []
    repeated_all: list[dict[str, object]] = []
    final_by_variant: dict[str, dict[str, dict[str, Any]]] = {}
    for variant, evaluation in results.items():
        per_task_predictions.extend(evaluation.per_task_predictions)
        ensemble_predictions.extend(evaluation.ensemble_predictions)
        task_weights.extend(evaluation.task_weights)
        task_aggregated = aggregate_task_predictions(evaluation.per_task_predictions, total_repeats=config.repeats)
        subject_aggregated = aggregate_ensemble_predictions(evaluation.ensemble_predictions, total_repeats=config.repeats)
        for row in task_aggregated:
            row["variant"] = variant
        for row in subject_aggregated:
            row["variant"] = variant
        task_aggregated_all.extend(task_aggregated)
        subject_aggregated_all.extend(subject_aggregated)
        repeated, final_metrics = build_metric_tables(
            per_task_predictions=evaluation.per_task_predictions,
            ensemble_predictions=evaluation.ensemble_predictions,
            task_aggregated=task_aggregated,
            subject_aggregated=subject_aggregated,
        )
        for row in repeated:
            row["variant"] = variant
        repeated_all.extend(repeated)
        final_by_variant[variant] = final_metrics
    save_csv(per_task_predictions, dirs.metrics / "per_task_predictions.csv")
    save_csv(ensemble_predictions, dirs.metrics / "ensemble_predictions.csv")
    save_csv(task_aggregated_all, dirs.metrics / "task_aggregated_predictions.csv")
    save_csv(subject_aggregated_all, dirs.metrics / "subject_aggregated_predictions.csv")
    save_csv(task_weights, dirs.metrics / "task_weights_by_fold.csv")
    save_csv(repeated_all, dirs.metrics / "repeated_metrics.csv")
    per_variant_task = per_variant_per_task_metrics(final_by_variant)
    save_csv(per_variant_task, dirs.metrics / "per_variant_per_task_metrics.csv")
    confidence = confidence_interval_rows(task_aggregated_all, subject_aggregated_all, config)
    save_csv(confidence, dirs.metrics / "confidence_intervals.csv")
    contrasts, statistical = paired_contrast_rows(subject_aggregated_all, config)
    save_csv(contrasts, dirs.metrics / "paired_contrasts.csv")
    save_json(statistical, dirs.metrics / "statistical_tests.json")
    factorial = factorial_effect_rows(contrasts)
    save_csv(factorial, dirs.metrics / "factorial_effects.csv")
    reproduction = rgb_speed_reproduction(final_by_variant)
    save_json(reproduction, dirs.metrics / "rgb_speed_v2_reproduction.json")
    return {
        "per_variant_per_task_metrics": per_variant_task,
        "repeated_metrics": repeated_all,
        "subject_aggregated_predictions": subject_aggregated_all,
        "task_aggregated_predictions": task_aggregated_all,
        "task_weights": task_weights,
        "confidence_intervals": confidence,
        "paired_contrasts": contrasts,
        "factorial_effects": factorial,
        "statistical_tests": statistical,
        "final_by_variant": final_by_variant,
        "rgb_speed_v2_reproduction": reproduction,
    }


def per_variant_per_task_metrics(final_by_variant: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, object]]:
    """Flatten final task and ensemble metrics."""

    rows: list[dict[str, object]] = []
    for variant in VARIANT_ORDER:
        final_metrics = final_by_variant[variant]
        for method, metrics in final_metrics.items():
            row = {"variant": variant, "representation": VARIANT_DISPLAY[variant], "method": method}
            for key in EXTENDED_SCALAR_METRIC_KEYS:
                row[key] = metrics.get(key)
            row["confusion_matrix"] = json.dumps(metrics.get("confusion_matrix", []))
            rows.append(row)
    return rows


def confidence_interval_rows(
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
    config: AblationConfig,
) -> list[dict[str, object]]:
    """Compute subject bootstrap CIs for tasks and ensembles."""

    rows: list[dict[str, object]] = []
    metric_names = ("macro_f1", "balanced_accuracy", "pd_recall", "h_recall", "mcc", "roc_auc", "pr_auc")
    for variant in VARIANT_ORDER:
        method_groups: dict[str, list[dict[str, object]]] = {}
        method_groups["weighted_ensemble"] = [
            row for row in subject_aggregated if row["variant"] == variant
        ]
        for task_id in FIXED_TASKS:
            method_groups[f"task_{task_id}"] = [
                row for row in task_aggregated if row["variant"] == variant and int(row["task_id"]) == task_id
            ]
        for method, group_rows in method_groups.items():
            y_true = [str(row["true_label"]) for row in group_rows]
            y_pred = [str(row["final_prediction"]) for row in group_rows]
            probabilities = [float(row["mean_probability"]) for row in group_rows]
            for metric in metric_names:
                ci = subject_bootstrap_ci(
                    y_true,
                    y_pred,
                    probabilities=probabilities,
                    metric=metric,
                    n_bootstrap=config.bootstrap_resamples,
                    seed=config.random_seed,
                )
                rows.append(
                    {
                        "variant": variant,
                        "method": method,
                        "metric": metric,
                        "estimate": ci.estimate,
                        "ci_low": ci.ci_low,
                        "ci_high": ci.ci_high,
                        "n_bootstrap": config.bootstrap_resamples,
                    }
                )
    return rows


def paired_contrast_rows(
    subject_aggregated: Sequence[dict[str, object]],
    config: AblationConfig,
) -> tuple[list[dict[str, object]], dict[str, Any]]:
    """Calculate paired subject-level contrasts across variants."""

    by_variant = {variant: pd.DataFrame([row for row in subject_aggregated if row["variant"] == variant]) for variant in VARIANT_ORDER}
    rows: list[dict[str, object]] = []
    p_values: list[float] = []
    for contrast_id, label, variant_a, variant_b in PRIMARY_CONTRASTS:
        aligned = align_variant_predictions(by_variant[variant_a], by_variant[variant_b])
        ci = paired_difference_ci(
            aligned["true_label"],
            aligned["prediction_a"],
            aligned["prediction_b"],
            probabilities_a=aligned["probability_a"],
            probabilities_b=aligned["probability_b"],
            metric="macro_f1",
            n_bootstrap=config.bootstrap_resamples,
            seed=config.random_seed,
        )
        p_perm = paired_permutation_test(
            aligned["true_label"],
            aligned["prediction_a"],
            aligned["prediction_b"],
            metric="macro_f1",
            n_permutations=config.permutation_resamples,
            seed=config.random_seed,
        )
        p_values.append(p_perm)
        metrics_a = compute_extended_binary_metrics(
            aligned["true_label"],
            aligned["prediction_a"],
            probability_pd=aligned["probability_a"],
        )
        metrics_b = compute_extended_binary_metrics(
            aligned["true_label"],
            aligned["prediction_b"],
            probability_pd=aligned["probability_b"],
        )
        row = {
            "contrast_id": contrast_id,
            "contrast": label,
            "variant_a": variant_a,
            "variant_b": variant_b,
            "n_subjects": int(len(aligned)),
            "delta_macro_f1": ci.estimate,
            "delta_macro_f1_ci_low": ci.ci_low,
            "delta_macro_f1_ci_high": ci.ci_high,
            "relative_macro_f1_difference": safe_relative(ci.estimate, metrics_b["macro_f1"]),
            "delta_balanced_accuracy": float(metrics_a["balanced_accuracy"] - metrics_b["balanced_accuracy"]),
            "delta_pd_recall": float(metrics_a["pd_recall"] - metrics_b["pd_recall"]),
            "delta_roc_auc": float(metrics_a["roc_auc"] - metrics_b["roc_auc"]),
            "permutation_p": p_perm,
            "mcnemar_p": exact_mcnemar_pvalue(
                aligned["true_label"],
                aligned["prediction_a"],
                aligned["prediction_b"],
            ),
        }
        rows.append(row)
    adjusted = holm_bonferroni(p_values)
    for row, adjusted_p in zip(rows, adjusted, strict=True):
        row["holm_p"] = adjusted_p
        row["direction"] = "positive" if float(row["delta_macro_f1"]) > 0 else "negative_or_zero"
        row["supported"] = bool(float(row["delta_macro_f1_ci_low"]) > 0.0 and float(adjusted_p) < 0.05)
    statistical = {
        "unit": "subject_id",
        "bootstrap_resamples": config.bootstrap_resamples,
        "permutation_resamples": config.permutation_resamples,
        "holm_bonferroni_applied_to": [row["contrast_id"] for row in rows],
        "contrasts": rows,
    }
    return rows, statistical


def factorial_effect_rows(contrasts: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """Build factorial color, width, and interaction effect rows."""

    lookup = {str(row["contrast_id"]): row for row in contrasts}
    width_with_color = float(lookup["width_with_color"]["delta_macro_f1"])
    width_in_mono = float(lookup["width_in_monochrome"]["delta_macro_f1"])
    color_at_speed = float(lookup["color_at_speed_width"]["delta_macro_f1"])
    color_at_fixed = float(lookup["color_at_fixed_width"]["delta_macro_f1"])
    interaction_a = width_with_color - width_in_mono
    interaction_b = color_at_speed - color_at_fixed
    return [
        {
            "effect": "color_at_fixed_width",
            "macro_f1_difference": color_at_fixed,
            "interpretation": "semantic color effect when stroke width is fixed",
        },
        {
            "effect": "color_at_speed_width",
            "macro_f1_difference": color_at_speed,
            "interpretation": "semantic color effect when speed width is present",
        },
        {
            "effect": "width_in_monochrome",
            "macro_f1_difference": width_in_mono,
            "interpretation": "inverse-speed width effect without semantic color",
        },
        {
            "effect": "width_with_color",
            "macro_f1_difference": width_with_color,
            "interpretation": "inverse-speed width effect with semantic color",
        },
        {
            "effect": "color_width_interaction_form_1",
            "macro_f1_difference": interaction_a,
            "interpretation": interaction_interpretation(interaction_a),
        },
        {
            "effect": "color_width_interaction_form_2",
            "macro_f1_difference": interaction_b,
            "absolute_difference_between_forms": abs(interaction_a - interaction_b),
            "interpretation": interaction_interpretation(interaction_b),
        },
    ]


def rgb_speed_reproduction(final_by_variant: dict[str, dict[str, dict[str, Any]]]) -> dict[str, object]:
    """Compare RGB_SPEED_V2 ensemble metrics with the existing reference."""

    metrics = final_by_variant["rgb_speed_v2"]["weighted_ensemble"]
    differences = {
        key: float(metrics[key] - value)
        for key, value in REFERENCE_RGB_SPEED_V2.items()
    }
    return {
        "reference": REFERENCE_RGB_SPEED_V2,
        "reproduced": {key: metrics[key] for key in REFERENCE_RGB_SPEED_V2},
        "differences": differences,
        "within_0_01_tolerance": all(abs(value) <= 0.01 for value in differences.values()),
    }


def make_ablation_figures(
    samples: Sequence[AblationSample],
    feature_table: pd.DataFrame,
    metrics_payload: dict[str, Any],
    renderer_rows: Sequence[dict[str, object]],
    dirs: OutputDirs,
) -> None:
    """Create required validation and result figures."""

    make_four_variant_examples(samples, dirs.figures / "four_variant_examples.png")
    make_pixel_difference_validation(samples, dirs.figures / "pixel_difference_validation.png")
    metric_rows = metrics_payload["per_variant_per_task_metrics"]
    make_metric_bar(metric_rows, "macro_f1", dirs.figures / "per_variant_macro_f1.png", "Macro F1")
    make_metric_bar(metric_rows, "balanced_accuracy", dirs.figures / "per_variant_balanced_accuracy.png", "Balanced Accuracy")
    make_metric_bar(metric_rows, "pd_recall", dirs.figures / "per_variant_pd_recall.png", "PD Recall")
    make_contrast_figure(metrics_payload["paired_contrasts"], dirs.figures / "color_effects.png", prefix="color")
    make_contrast_figure(metrics_payload["paired_contrasts"], dirs.figures / "width_effects.png", prefix="width")
    make_factorial_interaction_figure(metrics_payload["factorial_effects"], dirs.figures / "factorial_interaction.png")
    make_task_level_results(metric_rows, dirs.figures / "task_level_results.png")
    make_ensemble_results(metric_rows, dirs.figures / "ensemble_results.png")
    make_confidence_interval_plot(metrics_payload["confidence_intervals"], dirs.figures / "confidence_intervals.png")
    make_feature_distribution(feature_table, dirs.figures / "feature_distribution.png")
    _ = renderer_rows


def make_four_variant_examples(samples: Sequence[AblationSample], path: Path) -> None:
    """Save a grid with H/PD subjects, tasks, and four variants side by side."""

    ensure_directory(path.parent)
    base_samples = [sample for sample in samples if sample.variant == "mono_fixed"]
    labels = {"H": [], "PD": []}
    for sample in base_samples:
        if sample.label in labels and sample.subject_id not in labels[sample.label]:
            labels[sample.label].append(sample.subject_id)
    selected_subjects = labels["H"][:4] + labels["PD"][:4]
    rows = [(subject_id, task_id) for subject_id in selected_subjects for task_id in FIXED_TASKS]
    figure, axes = plt.subplots(len(rows), len(VARIANT_ORDER), figsize=(12, max(2.2, len(rows) * 1.4)), dpi=150)
    axes_array = np.atleast_2d(axes)
    sample_lookup = {(sample.subject_id, sample.task_id, sample.variant): sample for sample in samples}
    for row_index, (subject_id, task_id) in enumerate(rows):
        for col_index, variant in enumerate(VARIANT_ORDER):
            axis = axes_array[row_index, col_index]
            sample = sample_lookup.get((subject_id, task_id, variant))
            if sample is not None:
                axis.imshow(Image.open(sample.image_path).convert("RGB"))
            axis.axis("off")
            if row_index == 0:
                axis.set_title(VARIANT_LEGEND[variant], fontsize=8)
            if col_index == 0:
                label = sample.label if sample is not None else ""
                axis.set_ylabel(f"{subject_id} {label} T{task_id}", fontsize=7)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def make_pixel_difference_validation(samples: Sequence[AblationSample], path: Path) -> None:
    """Save visual absolute differences for planned factor pairs."""

    ensure_directory(path.parent)
    base = next(sample for sample in samples if sample.variant == "mono_fixed")
    subject_id = base.subject_id
    task_id = base.task_id
    lookup = {(sample.subject_id, sample.task_id, sample.variant): sample for sample in samples}
    pairs = (
        ("RGB_FIXED - MONO_FIXED", "rgb_fixed", "mono_fixed"),
        ("MONO_SPEED - MONO_FIXED", "mono_speed", "mono_fixed"),
        ("RGB_SPEED_V2 - RGB_FIXED", "rgb_speed_v2", "rgb_fixed"),
    )
    figure, axes = plt.subplots(1, len(pairs), figsize=(12, 4), dpi=150)
    for axis, (title, left, right) in zip(np.ravel(axes), pairs, strict=True):
        left_image = np.asarray(Image.open(lookup[(subject_id, task_id, left)].image_path).convert("RGB"), dtype=np.int16)
        right_image = np.asarray(Image.open(lookup[(subject_id, task_id, right)].image_path).convert("RGB"), dtype=np.int16)
        diff = np.max(np.abs(left_image - right_image), axis=2).astype(np.uint8)
        axis.imshow(diff, cmap="magma", vmin=0, vmax=max(1, int(diff.max(initial=1))))
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def make_metric_bar(rows: Sequence[dict[str, object]], metric: str, path: Path, title: str) -> None:
    """Save ensemble metric bar chart by representation."""

    ensure_directory(path.parent)
    ensemble = [row for row in rows if row["method"] == "weighted_ensemble"]
    labels = [VARIANT_DISPLAY[str(row["variant"])] for row in ensemble]
    values = [float(row[metric]) for row in ensemble]
    figure, axis = plt.subplots(figsize=(8, 4), dpi=150)
    axis.bar(labels, values, color=["#444444", "#4776a8", "#607d3b", "#9467bd"])
    axis.set_ylim(0, 1)
    axis.set_ylabel(title)
    axis.set_title(f"Ensemble {title}")
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def make_contrast_figure(rows: Sequence[dict[str, object]], path: Path, *, prefix: str) -> None:
    """Save contrast deltas for color or width effects."""

    ensure_directory(path.parent)
    selected = [row for row in rows if str(row["contrast_id"]).startswith(prefix)]
    if not selected:
        selected = [row for row in rows if prefix in str(row["contrast_id"])]
    labels = [str(row["contrast"]) for row in selected]
    values = [float(row["delta_macro_f1"]) for row in selected]
    lows = [float(row["delta_macro_f1_ci_low"]) for row in selected]
    highs = [float(row["delta_macro_f1_ci_high"]) for row in selected]
    y = np.arange(len(selected))
    figure, axis = plt.subplots(figsize=(8, 3.5), dpi=150)
    axis.axvline(0, color="black", linewidth=1)
    axis.errorbar(values, y, xerr=[np.asarray(values) - np.asarray(lows), np.asarray(highs) - np.asarray(values)], fmt="o")
    axis.set_yticks(y, labels=labels)
    axis.set_xlabel("Delta Macro F1")
    axis.set_title("Paired contrasts")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def make_factorial_interaction_figure(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save factorial effect plot."""

    ensure_directory(path.parent)
    labels = [str(row["effect"]) for row in rows]
    values = [float(row["macro_f1_difference"]) for row in rows]
    figure, axis = plt.subplots(figsize=(9, 4), dpi=150)
    axis.axhline(0, color="black", linewidth=1)
    axis.bar(labels, values, color="#6a6a9f")
    axis.set_ylabel("Delta Macro F1")
    axis.tick_params(axis="x", rotation=35)
    axis.set_title("Factorial effects")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def make_task_level_results(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save task-level Macro F1 by variant."""

    ensure_directory(path.parent)
    task_rows = [row for row in rows if str(row["method"]).startswith("task_")]
    categories = [f"T{task}" for task in FIXED_TASKS]
    figure, axis = plt.subplots(figsize=(8, 4), dpi=150)
    width = 0.18
    x = np.arange(len(categories))
    for index, variant in enumerate(VARIANT_ORDER):
        values = []
        for task in FIXED_TASKS:
            match = [row for row in task_rows if row["variant"] == variant and row["method"] == f"task_{task}"]
            values.append(float(match[0]["macro_f1"]) if match else 0.0)
        axis.bar(x + (index - 1.5) * width, values, width, label=VARIANT_DISPLAY[variant])
    axis.set_xticks(x, labels=categories)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Macro F1")
    axis.legend(fontsize=7)
    axis.set_title("Task-level results")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def make_ensemble_results(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save grouped ensemble metrics by variant."""

    ensure_directory(path.parent)
    ensemble = [row for row in rows if row["method"] == "weighted_ensemble"]
    metrics = ("macro_f1", "balanced_accuracy", "pd_recall", "roc_auc")
    x = np.arange(len(VARIANT_ORDER))
    width = 0.18
    figure, axis = plt.subplots(figsize=(9, 4), dpi=150)
    for index, metric in enumerate(metrics):
        values = [float(next(row for row in ensemble if row["variant"] == variant)[metric]) for variant in VARIANT_ORDER]
        axis.bar(x + (index - 1.5) * width, values, width, label=metric)
    axis.set_xticks(x, labels=[VARIANT_DISPLAY[variant] for variant in VARIANT_ORDER], rotation=20)
    axis.set_ylim(0, 1)
    axis.legend(fontsize=7)
    axis.set_title("Subject-level ensemble results")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def make_confidence_interval_plot(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save Macro F1 confidence intervals for ensembles."""

    ensure_directory(path.parent)
    macro = [
        row for row in rows
        if row["method"] == "weighted_ensemble" and row["metric"] == "macro_f1"
    ]
    y = np.arange(len(macro))
    estimates = np.asarray([float(row["estimate"]) for row in macro])
    lows = np.asarray([float(row["ci_low"]) for row in macro])
    highs = np.asarray([float(row["ci_high"]) for row in macro])
    figure, axis = plt.subplots(figsize=(7, 4), dpi=150)
    axis.errorbar(estimates, y, xerr=[estimates - lows, highs - estimates], fmt="o", capsize=3)
    axis.set_yticks(y, labels=[VARIANT_DISPLAY[str(row["variant"])] for row in macro])
    axis.set_xlim(0, 1)
    axis.set_xlabel("Macro F1")
    axis.set_title("Subject bootstrap confidence intervals")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def make_feature_distribution(feature_table: pd.DataFrame, path: Path) -> None:
    """Save compact feature distribution figure."""

    ensure_directory(path.parent)
    numeric = feature_table.select_dtypes(include=[np.number])
    figure, axis = plt.subplots(figsize=(7, 3), dpi=150)
    axis.hist(numeric.to_numpy().ravel(), bins=50, color="#4776a8")
    axis.set_title("Feature value distribution")
    axis.set_xlabel("Value")
    axis.set_ylabel("Frequency")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def write_ablation_reports(
    *,
    dataset_summary: dict[str, Any],
    generation_rows: Sequence[dict[str, object]],
    renderer_rows: Sequence[dict[str, object]],
    feature_validation: Sequence[dict[str, object]],
    metrics_payload: dict[str, Any],
    config: AblationConfig,
    dirs: OutputDirs,
) -> None:
    """Write all requested markdown reports."""

    report_map = {
        "representation_specification.md": representation_specification_report(config),
        "renderer_validation.md": renderer_validation_report(renderer_rows),
        "per_variant_analysis.md": per_variant_analysis_report(metrics_payload),
        "color_effect_analysis.md": effect_report(metrics_payload, "color"),
        "stroke_width_effect_analysis.md": effect_report(metrics_payload, "width"),
        "interaction_analysis.md": interaction_report(metrics_payload),
        "ieee_color_width_ablation_report.md": ieee_ablation_report(dataset_summary, metrics_payload, config),
        "execution_summary.md": execution_summary_report(
            dataset_summary,
            generation_rows,
            renderer_rows,
            feature_validation,
            metrics_payload,
            config,
        ),
    }
    for name, text in report_map.items():
        save_markdown(text, dirs.reports / name)


def representation_specification_report(config: AblationConfig) -> str:
    """Render the representation specification report."""

    return f"""# Representation Specification

GitHub issue: {ISSUE_ID} ({ISSUE_URL})

The 2x2 ablation changes only semantic color and inverse-speed stroke width.
All variants use the same V2 spatial normalization, canvas, margin,
antialiasing, temporal segment order, PNG format, and pen-contact rendering.

| Representation | Semantic color | Speed width | Pen-down color | Width |
|---|---:|---:|---|---|
| MONO_FIXED | No | No | {config.pen_down_color} | {config.fixed_width}px |
| RGB_FIXED | Yes | No | V2 semantic RGB | {config.fixed_width}px |
| MONO_SPEED | No | Yes | {config.pen_down_color} | 1-8px inverse speed |
| RGB_SPEED_V2 | Yes | Yes | V2 semantic RGB | 1-8px inverse speed |

The pen-up color is {config.pen_up_color}. It is kept at the existing V2 value
so that RGB_SPEED_V2 can be validated against the previous deterministic V2
images.
"""


def renderer_validation_report(rows: Sequence[dict[str, object]]) -> str:
    """Render renderer validation report."""

    v2_rows = [row for row in rows if row.get("validation") == "rgb_speed_v2_existing_v2"]
    checksum_pass = sum(row.get("status") == "passed_checksum" for row in v2_rows)
    failed = sum(row.get("status") == "failed" for row in v2_rows)
    min_iou = min((float(row["foreground_iou"]) for row in v2_rows if row.get("foreground_iou") not in {"", None}), default=float("nan"))
    max_centroid = max((float(row["centroid_distance"]) for row in v2_rows if row.get("centroid_distance") not in {"", None}), default=float("nan"))
    return f"""# Renderer Validation

RGB_SPEED_V2 was compared with existing V2 PNGs for dimensions, RGB mode,
foreground pixels, centroid, bounding box, skeleton overlap, RGB values, and
pixel checksum.

- Rows compared: {len(v2_rows)}
- Checksum matches: {checksum_pass}
- Failed rows: {failed}
- Minimum foreground IoU: {min_iou:.6f}
- Maximum centroid distance: {max_centroid:.6f}

Pairwise ablation checks were also recorded in `renderer_validation.csv` to
verify planned color-only and width-only differences.
"""


def per_variant_analysis_report(metrics_payload: dict[str, Any]) -> str:
    """Render per-variant metrics report."""

    rows = main_results_table(metrics_payload)
    return "\n".join(["# Per-Variant Analysis", "", *rows])


def effect_report(metrics_payload: dict[str, Any], kind: str) -> str:
    """Render color or width effect report."""

    selected = [
        row for row in metrics_payload["paired_contrasts"]
        if kind in str(row["contrast_id"])
    ]
    title = "Color Effect Analysis" if kind == "color" else "Stroke-Width Effect Analysis"
    lines = [
        f"# {title}",
        "",
        "| Contrast | Delta Macro F1 | 95% CI | Delta Bal. Acc. | Delta PD Recall | Holm p | Supported |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for row in selected:
        lines.append(
            f"| {row['contrast']} | {float(row['delta_macro_f1']):.4f} | "
            f"[{float(row['delta_macro_f1_ci_low']):.4f}, {float(row['delta_macro_f1_ci_high']):.4f}] | "
            f"{float(row['delta_balanced_accuracy']):.4f} | {float(row['delta_pd_recall']):.4f} | "
            f"{float(row['holm_p']):.4f} | {row['supported']} |"
        )
    return "\n".join(lines)


def interaction_report(metrics_payload: dict[str, Any]) -> str:
    """Render interaction report."""

    lines = ["# Color x Width Interaction", ""]
    for row in metrics_payload["factorial_effects"]:
        lines.append(f"- {row['effect']}: {float(row['macro_f1_difference']):.4f} ({row['interpretation']})")
    return "\n".join(lines)


def ieee_ablation_report(
    dataset_summary: dict[str, Any],
    metrics_payload: dict[str, Any],
    config: AblationConfig,
) -> str:
    """Render the requested IEEE-style ablation report."""

    answers = direct_answers(metrics_payload)
    main_table = "\n".join(main_results_table(metrics_payload))
    contrast_table = "\n".join(contrast_results_table(metrics_payload))
    return f"""# IEEE Color and Stroke-Width Ablation Report

## Motivation

This study evaluates whether semantic RGB channels and inverse-speed stroke
width add useful information to handwriting minimaps beyond position and
pen-contact information.

## Research Questions

RQ1 asks whether semantic RGB improves classification over monochrome minimaps.
RQ2 asks whether inverse-speed stroke width improves fixed-width minimaps. RQ3
asks whether color and width provide an interaction gain. RQ4 checks whether
the findings are consistent across tasks 1, 3, and 7 and the subject-level
ensemble.

## Minimap Encoding V2

The complete V2 representation maps pressure to red, altitude to green, azimuth
to blue, and inverse log speed to stroke width. Pen-up movement remains gray and
dashed.

## Minimal Position and Pen-Contact Representation

MONO_FIXED keeps only position, trajectory, and pen contact using a monochrome
fixed-width line.

## Semantic RGB Encoding

RGB_FIXED adds the V2 semantic RGB channels while keeping the fixed stroke
width.

## Inverse-Speed Stroke Width

MONO_SPEED adds inverse-speed stroke width while keeping monochrome pen-down
strokes.

## Factorial 2x2 Experimental Design

The four variants are MONO_FIXED, RGB_FIXED, MONO_SPEED, and RGB_SPEED_V2.
Only semantic color and speed-based width are toggled.

## Image Generation and Validation

Generated images are stored under `dataset/minimaps_ablation`. RGB_SPEED_V2 is
validated against existing V2 images before scientific interpretation.

## Fixed Descriptor Pipeline

Descriptor: `{DESCRIPTOR_NAME}`. LPQ RGB contributes {LPQ_RGB_DIMENSION}
features and visual geometry/width contributes 44 features, for 812 features.

## Subject-Grouped Evaluation

The classifier is SimpleImputer, StandardScaler, and LogisticRegression with
C=0.1, L2 penalty, balanced class weights, liblinear solver, max_iter=5000, and
random_state=42. Threshold is {THRESHOLD:.2f}. Frozen split checksum:
`{SPLIT_CHECKSUM}`.

## Per-Task Results

Task-level rows are available in `per_variant_per_task_metrics.csv`.

## Subject-Level Ensemble Results

{main_table}

## Color Main Effect

Color contrasts are reported in the paired contrast table below.

## Stroke-Width Main Effect

Width contrasts are reported in the paired contrast table below.

## Color x Width Interaction

Interaction rows are available in `factorial_effects.csv`.

## Statistical Analysis

Paired subject bootstrap, paired permutation tests, exact McNemar tests, and
Holm-Bonferroni correction were applied at the subject level.

{contrast_table}

## Discussion

The analysis isolates visual representation choices under a fixed descriptor,
classifier, split, and threshold. No clinical or causal claim is made.

## Threats to Validity

Tasks were preselected. Only one descriptor/classifier configuration was used.
Pen-contact information remains present in all variants. The dataset is small
and no external validation was performed.

## Reproducibility

Subjects: {dataset_summary['subjects']}. H:
{dataset_summary['subjects_by_class'].get('H', 0)}. PD:
{dataset_summary['subjects_by_class'].get('PD', 0)}. Repeats:
{config.repeats}. Outer folds: {config.outer_folds}. Inner folds:
{config.inner_folds}.

## Conclusions

1. Vale a pena incluir cores semanticas? {answers['color']}
2. Vale a pena incluir largura baseada na velocidade? {answers['width']}
3. Vale a pena utilizar ambas simultaneamente? {answers['together']}
4. Qual fator apresentou maior contribuicao? {answers['strongest']}
5. O efeito e consistente entre as tasks? {answers['task_consistency']}
6. O ganho justifica a complexidade adicional da representacao? {answers['complexity']}
"""


def execution_summary_report(
    dataset_summary: dict[str, Any],
    generation_rows: Sequence[dict[str, object]],
    renderer_rows: Sequence[dict[str, object]],
    feature_validation: Sequence[dict[str, object]],
    metrics_payload: dict[str, Any],
    config: AblationConfig,
) -> str:
    """Render execution summary."""

    rgb = metrics_payload["final_by_variant"]["rgb_speed_v2"]["weighted_ensemble"]
    checksum_pass = sum(
        row.get("status") == "passed_checksum"
        for row in renderer_rows
        if row.get("validation") == "rgb_speed_v2_existing_v2"
    )
    return f"""# Execution Summary

- GitHub issue: {ISSUE_ID}
- Subjects: {dataset_summary['subjects']}
- Generated/reused image rows: {len(generation_rows)}
- Feature validation rows: {len(feature_validation)}
- RGB_SPEED_V2 checksum matches: {checksum_pass}
- RGB_SPEED_V2 Macro F1: {rgb['macro_f1']:.4f}
- RGB_SPEED_V2 balanced accuracy: {rgb['balanced_accuracy']:.4f}
- Split checksum: {SPLIT_CHECKSUM}
- Bootstrap resamples: {config.bootstrap_resamples}
"""


def build_run_manifest(
    *,
    config: AblationConfig,
    dataset_summary: dict[str, Any],
    generation_rows: Sequence[dict[str, object]],
    renderer_rows: Sequence[dict[str, object]],
    feature_validation: Sequence[dict[str, object]],
    metrics_payload: dict[str, Any],
    feature_names: Sequence[str],
    start_time: float,
) -> dict[str, Any]:
    """Build the run manifest."""

    return {
        "issue": ISSUE_ID,
        "issue_url": ISSUE_URL,
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "duration_seconds": time.perf_counter() - start_time,
        "configuration": config_to_dict(config),
        "dataset_summary": dataset_summary,
        "generation_rows": len(generation_rows),
        "renderer_validation_rows": len(renderer_rows),
        "feature_validation": list(feature_validation),
        "feature_count": len(feature_names),
        "descriptor": DESCRIPTOR_NAME,
        "classifier": "LogisticRegression(C=0.1, penalty='l2', class_weight='balanced', solver='liblinear')",
        "threshold": THRESHOLD,
        "final_by_variant": metrics_payload["final_by_variant"],
        "rgb_speed_v2_reproduction": metrics_payload["rgb_speed_v2_reproduction"],
    }


def main_results_table(metrics_payload: dict[str, Any]) -> list[str]:
    """Return the requested main results table as Markdown lines."""

    ci_lookup = {
        (row["variant"], row["method"], row["metric"]): row
        for row in metrics_payload["confidence_intervals"]
    }
    lines = [
        "| Representation | Color | Speed Width | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANT_ORDER:
        metrics = metrics_payload["final_by_variant"][variant]["weighted_ensemble"]
        ci = ci_lookup[(variant, "weighted_ensemble", "macro_f1")]
        lines.append(
            f"| {VARIANT_DISPLAY[variant]} | {yes_no(variant in {'rgb_fixed', 'rgb_speed_v2'})} | "
            f"{yes_no(variant in {'mono_speed', 'rgb_speed_v2'})} | "
            f"{metrics['macro_f1']:.4f} | [{float(ci['ci_low']):.4f}, {float(ci['ci_high']):.4f}] | "
            f"{metrics['balanced_accuracy']:.4f} | {metrics['pd_recall']:.4f} | {metrics['h_recall']:.4f} | "
            f"{metrics['mcc']:.4f} | {metrics['roc_auc']:.4f} |"
        )
    return lines


def contrast_results_table(metrics_payload: dict[str, Any]) -> list[str]:
    """Return the requested paired contrast table as Markdown lines."""

    lines = [
        "| Contrast | Delta Macro F1 | 95% CI | Delta Bal. Acc. | Delta PD Recall | Delta ROC AUC | Holm p | Supported |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    labels = {
        "color_at_fixed_width": "Color at fixed width",
        "color_at_speed_width": "Color at speed width",
        "width_in_monochrome": "Width in monochrome",
        "width_with_color": "Width with color",
        "full_v2_vs_minimal": "Full V2 vs minimal",
    }
    for row in metrics_payload["paired_contrasts"]:
        lines.append(
            f"| {labels[str(row['contrast_id'])]} | {float(row['delta_macro_f1']):.4f} | "
            f"[{float(row['delta_macro_f1_ci_low']):.4f}, {float(row['delta_macro_f1_ci_high']):.4f}] | "
            f"{float(row['delta_balanced_accuracy']):.4f} | {float(row['delta_pd_recall']):.4f} | "
            f"{float(row['delta_roc_auc']):.4f} | {float(row['holm_p']):.4f} | {row['supported']} |"
        )
    return lines


def direct_answers(metrics_payload: dict[str, Any]) -> dict[str, str]:
    """Produce guarded direct scientific answers."""

    contrasts = {row["contrast_id"]: row for row in metrics_payload["paired_contrasts"]}
    color_supported = any(
        float(contrasts[key]["delta_macro_f1"]) > 0 and bool(contrasts[key]["supported"])
        for key in ("color_at_fixed_width", "color_at_speed_width")
    )
    width_supported = any(
        float(contrasts[key]["delta_macro_f1"]) > 0 and bool(contrasts[key]["supported"])
        for key in ("width_in_monochrome", "width_with_color")
    )
    full = contrasts["full_v2_vs_minimal"]
    full_supported = float(full["delta_macro_f1"]) > 0 and bool(full["supported"])
    deltas = {
        "color": max(
            float(contrasts["color_at_fixed_width"]["delta_macro_f1"]),
            float(contrasts["color_at_speed_width"]["delta_macro_f1"]),
        ),
        "width": max(
            float(contrasts["width_in_monochrome"]["delta_macro_f1"]),
            float(contrasts["width_with_color"]["delta_macro_f1"]),
        ),
    }
    strongest = "semantic color" if deltas["color"] >= deltas["width"] else "speed-based width"
    return {
        "color": "supported by the paired ensemble contrast" if color_supported else "not supported by the paired ensemble contrast",
        "width": "supported by the paired ensemble contrast" if width_supported else "not supported by the paired ensemble contrast",
        "together": "supported versus the minimal representation" if full_supported else "not supported versus the minimal representation",
        "strongest": strongest,
        "task_consistency": "see task-level rows; no claim is made from a single task alone",
        "complexity": "justified only if the supported contrasts and intervals are positive" if full_supported else "not justified by the current fixed protocol",
    }


def align_variant_predictions(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Align two variant ensemble prediction tables by subject."""

    left_frame = left.rename(
        columns={
            "true_label": "true_label_a",
            "final_prediction": "prediction_a",
            "mean_probability": "probability_a",
        }
    )
    right_frame = right.rename(
        columns={
            "true_label": "true_label_b",
            "final_prediction": "prediction_b",
            "mean_probability": "probability_b",
        }
    )
    aligned = left_frame.merge(right_frame, on="subject_id", suffixes=("_a", "_b"), how="inner")
    if aligned.empty:
        raise ValueError("No paired subjects for contrast.")
    if not np.all(aligned["true_label_a"].to_numpy() == aligned["true_label_b"].to_numpy()):
        raise ValueError("Aligned contrast has inconsistent labels.")
    return pd.DataFrame(
        {
            "subject_id": aligned["subject_id"],
            "true_label": aligned["true_label_a"],
            "prediction_a": aligned["prediction_a"],
            "prediction_b": aligned["prediction_b"],
            "probability_a": aligned["probability_a"].astype(float),
            "probability_b": aligned["probability_b"].astype(float),
        }
    )


def samples_to_frame(samples: Sequence[AblationSample]) -> pd.DataFrame:
    """Convert samples to a modeling DataFrame."""

    return pd.DataFrame(
        [
            {
                "image_path": str(sample.image_path),
                "subject_id": sample.subject_id,
                "task_id": sample.task_id,
                "label": sample.label,
                "variant": sample.variant,
            }
            for sample in samples
        ]
    )


def foreground_mask_from_rgb(rgb: np.ndarray, *, threshold: int = 250) -> np.ndarray:
    """Return non-white foreground mask."""

    return np.any(rgb < threshold, axis=2)


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Return intersection over union for two masks."""

    union = np.logical_or(mask_a, mask_b)
    if not np.any(union):
        return 1.0
    return float(np.logical_and(mask_a, mask_b).sum() / union.sum())


def centroid_distance(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Return Euclidean distance between foreground centroids."""

    centroid_a = mask_centroid(mask_a)
    centroid_b = mask_centroid(mask_b)
    if centroid_a is None or centroid_b is None:
        return 0.0 if centroid_a == centroid_b else float("inf")
    return float(np.hypot(centroid_a[0] - centroid_b[0], centroid_a[1] - centroid_b[1]))


def mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    """Return x/y centroid for a foreground mask."""

    if not np.any(mask):
        return None
    y_indices, x_indices = np.where(mask)
    return float(np.mean(x_indices)), float(np.mean(y_indices))


def bbox_text(mask: np.ndarray) -> str:
    """Return a stable bounding-box string."""

    if not np.any(mask):
        return ""
    y_indices, x_indices = np.where(mask)
    return f"{int(x_indices.min())},{int(y_indices.min())},{int(x_indices.max()) + 1},{int(y_indices.max()) + 1}"


def rgb_mean_text(rgb: np.ndarray, mask: np.ndarray) -> str:
    """Return foreground RGB mean text."""

    if not np.any(mask):
        return ""
    values = np.mean(rgb[mask], axis=0)
    return ",".join(f"{value:.3f}" for value in values)


def pixel_checksum(rgb: np.ndarray) -> str:
    """Return a checksum over RGB pixels."""

    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def feature_cache_key(samples: Sequence[AblationSample], feature_names: Sequence[str]) -> str:
    """Build a feature cache key from image checksums and feature names."""

    digest = hashlib.sha256()
    for sample in samples:
        digest.update(sample.variant.encode("utf-8"))
        digest.update(sample.subject_id.encode("utf-8"))
        digest.update(str(sample.task_id).encode("utf-8"))
        digest.update(sample.checksum_sha256.encode("utf-8"))
    for name in feature_names:
        digest.update(name.encode("utf-8"))
    return digest.hexdigest()[:16]


def safe_relative(delta: float, baseline: float | None) -> float | None:
    """Return relative difference with a finite baseline guard."""

    if baseline is None or not np.isfinite(float(baseline)) or abs(float(baseline)) < 1e-12:
        return None
    return float(delta / abs(float(baseline)))


def interaction_interpretation(value: float) -> str:
    """Interpret the factorial interaction sign."""

    if value > 0.01:
        return "positive interaction: color and width work better together"
    if value < -0.01:
        return "negative interaction: redundancy or interference"
    return "near-zero interaction: effects are approximately additive"


def yes_no(value: bool) -> str:
    """Format booleans for result tables."""

    return "Yes" if value else "No"


def config_to_dict(config: AblationConfig) -> dict[str, Any]:
    """Convert config to a JSON-friendly dictionary."""

    data = asdict(config)
    for key, value in list(data.items()):
        if isinstance(value, Path):
            data[key] = str(value)
        elif isinstance(value, tuple):
            data[key] = list(value)
    return data


def _guard_outputs(config: AblationConfig, dirs: OutputDirs) -> None:
    """Prevent accidental overwrite of existing ablation outputs."""

    if config.overwrite or config.resume:
        return
    protected = [dirs.metrics / "run_manifest.json", dirs.reports / "ieee_color_width_ablation_report.md"]
    existing = [path for path in protected if path.exists()]
    if existing:
        raise FileExistsError("Ablation outputs already exist. Use --resume or --overwrite.")


__all__ = [
    "AblationConfig",
    "VARIANT_ORDER",
    "FIXED_TASKS",
    "SPLIT_CHECKSUM",
    "align_variant_predictions",
    "factorial_effect_rows",
    "load_frozen_splits",
    "run_minimap_v2_color_width_ablation",
    "run_modeling_from_features",
    "variant_renderer_config",
]
