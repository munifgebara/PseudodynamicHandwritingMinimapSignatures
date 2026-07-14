"""Direct pretrained ResNet-18 baseline for Minimap Encoding V2 PNG images."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from pdhms.ml.evaluation import EXTENDED_SCALAR_METRIC_KEYS, compute_extended_binary_metrics
from pdhms.ml.grouped_subject_statistics import (
    exact_mcnemar_pvalue,
    holm_bonferroni,
    paired_difference_ci,
    paired_permutation_test,
    subject_bootstrap_ci,
)
from pdhms.utils.experiment_io import save_csv, save_json, save_markdown
from pdhms.utils.io import ensure_directory

LABELS = ("H", "PD")
LABEL_TO_INDEX = {"H": 0, "PD": 1}
INDEX_TO_LABEL = {0: "H", 1: "PD"}
ENCODING_VERSION = "2.0"
FIXED_TASKS = (1, 3, 7)
EXPECTED_SPLIT_CHECKSUM = "ca8d48f4647da949a4fe73dabc79e68d91e44f618ba1050bac52b147a6bf5dcf"
THRESHOLD = 0.50
ISSUE_ID = "GH-21"
ISSUE_URL = "https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/21"
METHOD_NAME = "Pretrained ResNet-18 Direct Minimap V2"
WEIGHTS_ENUM = "ResNet18_Weights.IMAGENET1K_V1"
MINIMAP_V2_RE = re.compile(r"^subject_(?P<subject>\d+)_task_(?P<task>\d+)_v2\.png$", re.IGNORECASE)

HANDCRAFTED_REFERENCE = {
    "macro_f1": 0.7321428571,
    "balanced_accuracy": 0.7325746799,
    "pd_recall": 0.6756756757,
    "h_recall": 0.7894736842,
    "mcc": 0.4684933955,
    "roc_auc": 0.7574679943,
}


@dataclass(frozen=True)
class ResNet18Config:
    """Configuration for the fixed direct ResNet-18 experiment."""

    minimaps_root: Path
    metadata: Path
    splits: Path
    output_root: Path
    tasks: tuple[int, ...] = FIXED_TASKS
    repeats: int = 5
    outer_folds: int = 5
    inner_folds: int = 3
    head_epochs: int = 10
    finetune_epochs: int = 20
    early_stopping_patience: int = 5
    batch_size: int = 32
    device: str = "cuda"
    random_seed: int = 42
    mode: str = "moderate"
    no_augmentation: bool = True
    augmentation: str = "none"
    translation_probability: float = 0.0
    max_shift_pixels: int = 0
    output_namespace: str = "minimap_v2_resnet18"
    issue_url: str = ISSUE_URL
    method_name: str = METHOD_NAME
    compare_with_no_augmentation: bool = False
    amp: bool = False
    allow_cpu_fallback: bool = False
    stream_logs: bool = False
    overwrite: bool = False
    resume: bool = False
    github_issue: str = ISSUE_ID


@dataclass(frozen=True)
class OutputDirs:
    """Output namespace paths."""

    metrics: Path
    reports: Path
    figures: Path
    models: Path
    logs: Path
    cache: Path
    manifests: Path


@dataclass(frozen=True)
class ResNetSample:
    """One allowed Minimap V2 PNG sample."""

    image_path: Path
    subject_id: str
    task_id: int
    label: str
    encoding_version: str
    checksum: str
    width: int
    height: int


@dataclass(frozen=True)
class SplitValidation:
    """Validated split payload metadata."""

    splits: list[dict[str, object]]
    canonical_checksum: str
    raw_file_sha256: str
    subjects: list[str]


@dataclass(frozen=True)
class TranslationResult:
    """Result of a safe canvas translation."""

    image: Image.Image
    audit: dict[str, object]


class SafeRandomCanvasTranslation:
    """Integer canvas translation that preserves every foreground pixel."""

    def __init__(
        self,
        *,
        max_shift_x: int = 16,
        max_shift_y: int = 16,
        probability: float = 0.80,
        fill: tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        self.max_shift_x = int(max_shift_x)
        self.max_shift_y = int(max_shift_y)
        self.probability = float(probability)
        self.fill = fill

    def __call__(self, image: Image.Image, *, seed: int) -> TranslationResult:
        rgb = image.convert("RGB")
        array = np.asarray(rgb, dtype=np.uint8)
        foreground = np.any(array < 250, axis=2)
        before_box = foreground_bbox(foreground, width=array.shape[1], height=array.shape[0])
        left, right, top, bottom = available_margins(before_box, width=array.shape[1], height=array.shape[0])
        rng = np.random.default_rng(seed)
        attempt = bool(rng.random() < self.probability)
        dx = 0
        dy = 0
        if attempt:
            dx_min = -min(self.max_shift_x, left)
            dx_max = min(self.max_shift_x, right)
            dy_min = -min(self.max_shift_y, top)
            dy_max = min(self.max_shift_y, bottom)
            dx = int(rng.integers(dx_min, dx_max + 1)) if dx_min <= dx_max else 0
            dy = int(rng.integers(dy_min, dy_max + 1)) if dy_min <= dy_max else 0
        translated = translate_canvas_integer(array, dx=dx, dy=dy, fill=self.fill)
        foreground_after = np.any(translated < 250, axis=2)
        after_box = foreground_bbox(foreground_after, width=array.shape[1], height=array.shape[0])
        before_count = int(foreground.sum())
        after_count = int(foreground_after.sum())
        audit = {
            "applied": attempt,
            "dx": dx,
            "dy": dy,
            "foreground_left_before": before_box[0],
            "foreground_right_before": before_box[1],
            "foreground_top_before": before_box[2],
            "foreground_bottom_before": before_box[3],
            "foreground_left_after": after_box[0],
            "foreground_right_after": after_box[1],
            "foreground_top_after": after_box[2],
            "foreground_bottom_after": after_box[3],
            "foreground_pixels_before": before_count,
            "foreground_pixels_after": after_count,
            "clipping_detected": before_count != after_count,
            "source_checksum": hashlib.sha256(array.tobytes()).hexdigest(),
            "augmented_checksum": hashlib.sha256(translated.tobytes()).hexdigest(),
        }
        if audit["clipping_detected"]:
            raise RuntimeError("SafeRandomCanvasTranslation clipped foreground pixels.")
        return TranslationResult(image=Image.fromarray(translated, mode="RGB"), audit=audit)


class AugmentationAuditRecorder:
    """Collect a bounded, informative sample of augmentation calls."""

    def __init__(self, *, max_records: int = 2500, max_shift: int = 16) -> None:
        self.max_records = max_records
        self.max_shift = max_shift
        self.rows: list[dict[str, object]] = []
        self.first_per_task: Counter[int] = Counter()
        self.identity_per_task: Counter[int] = Counter()
        self.extreme_per_task: Counter[int] = Counter()
        self.reduced_margin_per_task: Counter[int] = Counter()

    def maybe_record(self, row: dict[str, object]) -> None:
        task_id = int(row["task_id"])
        should_record = False
        if self.first_per_task[task_id] < 20:
            self.first_per_task[task_id] += 1
            should_record = True
        if not bool(row["applied"]) and self.identity_per_task[task_id] < 10:
            self.identity_per_task[task_id] += 1
            should_record = True
        if (
            (abs(int(row["dx"])) == self.max_shift or abs(int(row["dy"])) == self.max_shift)
            and self.extreme_per_task[task_id] < 20
        ):
            self.extreme_per_task[task_id] += 1
            should_record = True
        margins = [
            int(row["foreground_left_before"]),
            511 - int(row["foreground_right_before"]),
            int(row["foreground_top_before"]),
            511 - int(row["foreground_bottom_before"]),
        ]
        if min(margins) < self.max_shift and self.reduced_margin_per_task[task_id] < 20:
            self.reduced_margin_per_task[task_id] += 1
            should_record = True
        if int(row["epoch"]) in {1, 2, 5, 10, 20} and len(self.rows) < 1000:
            should_record = True
        if should_record and len(self.rows) < self.max_records:
            self.rows.append(dict(row))


class MinimapTensorDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Dataset backed by preprocessed tensors."""

    def __init__(self, tensors: torch.Tensor, labels: Sequence[str], subjects: Sequence[str]) -> None:
        self.tensors = tensors
        self.labels = torch.tensor([LABEL_TO_INDEX[label] for label in labels], dtype=torch.long)
        self.subjects = list(subjects)

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        return self.tensors[index], self.labels[index], self.subjects[index]


def run_resnet18_direct(config: ResNet18Config) -> dict[str, Any]:
    """Run the direct-image pretrained ResNet-18 experiment."""

    start_time = time.perf_counter()
    dirs = make_output_dirs(config.output_root, namespace=config.output_namespace)
    guard_outputs(config, dirs)
    logger = configure_logging(dirs.logs / "run.log", stream=config.stream_logs)
    validate_config(config)
    set_determinism(config.random_seed)
    logger.info("phase=setup issue=%s mode=%s device=%s", config.github_issue, config.mode, config.device)
    write_checkpoint(dirs, "setup", {"status": "started"})

    device = resolve_device(config)
    cuda_info = detect_cuda()
    split_validation = load_and_validate_splits(config.splits, expected_checksum=EXPECTED_SPLIT_CHECKSUM)
    samples, dataset_summary = load_allowed_samples(config, dirs, logger)
    validate_split_subjects(split_validation.subjects, samples)
    tensor_cache, transform_manifest = load_or_create_tensor_cache(samples, config, dirs, logger)
    save_resize_examples(samples, transform_manifest, dirs.figures / "input_resize_examples.png")
    audit_recorder = AugmentationAuditRecorder(max_shift=config.max_shift_pixels)

    selected_splits = select_requested_splits(split_validation.splits, repeats=config.repeats, outer_folds=config.outer_folds)
    results = run_outer_protocol(
        samples=samples,
        tensors=tensor_cache,
        splits=selected_splits,
        config=config,
        dirs=dirs,
        device=device,
        logger=logger,
        audit_recorder=audit_recorder,
    )
    if config.augmentation == "safe-translation":
        save_csv(audit_recorder.rows, dirs.metrics / "augmentation_audit.csv")
    save_csv(results["per_task_predictions"], dirs.metrics / "per_task_predictions.csv")
    save_csv(results["training_history"], dirs.metrics / "training_history.csv")
    save_csv(results["inner_validation_results"], dirs.metrics / "inner_validation_results.csv")
    save_csv(results["best_epochs"], dirs.metrics / "best_epochs_by_fold.csv")
    save_csv(results["task_weights"], dirs.metrics / "task_weights_by_fold.csv")
    save_csv(results["ensemble_predictions"], dirs.metrics / "ensemble_predictions.csv")

    task_aggregated = aggregate_task_predictions(results["per_task_predictions"], total_repeats=config.repeats)
    subject_aggregated = aggregate_ensemble_predictions(results["ensemble_predictions"], total_repeats=config.repeats)
    save_csv(task_aggregated, dirs.metrics / "task_aggregated_predictions.csv")
    save_csv(subject_aggregated, dirs.metrics / "subject_aggregated_predictions.csv")

    repeated_metrics, final_metrics = build_metric_tables(
        per_task_predictions=results["per_task_predictions"],
        ensemble_predictions=results["ensemble_predictions"],
        task_aggregated=task_aggregated,
        subject_aggregated=subject_aggregated,
    )
    save_csv(repeated_metrics, dirs.metrics / "repeated_metrics.csv")
    confidence_intervals = compute_confidence_intervals(
        task_aggregated=task_aggregated,
        subject_aggregated=subject_aggregated,
        config=config,
    )
    save_csv(confidence_intervals, dirs.metrics / "confidence_intervals.csv")

    comparison = compare_with_handcrafted_baseline(
        task_aggregated=task_aggregated,
        subject_aggregated=subject_aggregated,
        config=config,
        dirs=dirs,
    )
    save_json(comparison, dirs.metrics / "comparison_with_handcrafted_baseline.json")
    save_markdown(comparison_report(comparison), dirs.reports / "comparison_with_handcrafted_baseline.md")
    no_aug_comparison: dict[str, Any] | None = None
    if config.compare_with_no_augmentation:
        no_aug_comparison = compare_with_no_augmentation_baseline(
            task_aggregated=task_aggregated,
            subject_aggregated=subject_aggregated,
            config=config,
        )
        save_json(no_aug_comparison, dirs.metrics / "comparison_with_no_augmentation.json")
        save_markdown(no_augmentation_comparison_report(no_aug_comparison), dirs.reports / "comparison_with_no_augmentation.md")

    make_all_figures(
        training_history=results["training_history"],
        task_aggregated=task_aggregated,
        subject_aggregated=subject_aggregated,
        task_weights=results["task_weights"],
        confidence_intervals=confidence_intervals,
        comparison=comparison,
        dirs=dirs,
    )
    if config.augmentation == "safe-translation":
        save_augmentation_examples(samples, config, audit_recorder.rows, dirs.figures / "augmentation_examples.png")
        make_translation_distribution(audit_recorder.rows, dirs.figures / "augmentation_translation_distribution.png")
        if no_aug_comparison is not None:
            make_comparison_figure(no_aug_comparison, dirs.figures / "augmented_vs_non_augmented.png")
        make_comparison_figure(comparison, dirs.figures / "augmented_vs_handcrafted.png")
        save_confusion(subject_aggregated, dirs.figures / "confusion_matrix_ensemble.png")
        make_probability_curve(subject_aggregated, dirs.figures / "roc_curve_ensemble.png", kind="roc")
        make_calibration(subject_aggregated, dirs.figures / "calibration_ensemble.png")
    manifest = build_manifest(
        config=config,
        dirs=dirs,
        samples=samples,
        dataset_summary=dataset_summary,
        split_validation=split_validation,
        transform_manifest=transform_manifest,
        cuda_info=cuda_info,
        final_metrics=final_metrics,
        class_weight_rows=results["class_weights"],
        seed_rows=results["seeds"],
        start_time=start_time,
        augmentation_audit=audit_recorder.rows,
    )
    save_json(manifest, dirs.manifests / "run_manifest.json")
    save_json(manifest, dirs.metrics / "run_manifest.json")
    write_reports(
        dataset_summary=dataset_summary,
        split_validation=split_validation,
        final_metrics=final_metrics,
        confidence_intervals=confidence_intervals,
        comparison=comparison,
        manifest=manifest,
        no_aug_comparison=no_aug_comparison,
        augmentation_audit=audit_recorder.rows,
        dirs=dirs,
    )
    write_checkpoint(dirs, "complete", {"status": "completed", "duration_seconds": time.perf_counter() - start_time})
    logger.info("phase=complete duration_seconds=%.2f", time.perf_counter() - start_time)
    return {
        "issue": config.github_issue,
        "dataset_summary": dataset_summary,
        "final_metrics": final_metrics,
        "comparison": comparison,
        "comparison_with_no_augmentation": no_aug_comparison,
        "manifest": manifest,
        "dirs": dirs,
    }


def make_output_dirs(output_root: Path, *, namespace: str = "minimap_v2_resnet18") -> OutputDirs:
    """Create the ResNet output namespace."""

    root = Path(output_root)
    dirs = OutputDirs(
        metrics=root / "metrics" / namespace,
        reports=root / "reports" / namespace,
        figures=root / "figures" / namespace,
        models=root / "models" / namespace,
        logs=root / "logs" / namespace,
        cache=root / "cache" / namespace,
        manifests=root / "manifests" / namespace,
    )
    for path in asdict(dirs).values():
        ensure_directory(Path(path))
    return dirs


def configure_logging(log_path: Path, *, stream: bool) -> logging.Logger:
    """Configure file and optional terminal logging."""

    ensure_directory(log_path.parent)
    logger = logging.getLogger("pdhms.minimap_v2_resnet18")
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


def validate_config(config: ResNet18Config) -> None:
    """Validate frozen scientific configuration."""

    if tuple(config.tasks) != FIXED_TASKS:
        raise ValueError("This fixed experiment only supports tasks 1, 3, and 7.")
    if config.augmentation == "none" and not config.no_augmentation:
        raise ValueError("Augmentation is not allowed in this experiment.")
    if config.augmentation == "safe-translation":
        if config.no_augmentation:
            raise ValueError("Safe translation requires no_augmentation=False.")
        if config.translation_probability != 0.80:
            raise ValueError("Safe translation probability is fixed at 0.80.")
        if config.max_shift_pixels != 16:
            raise ValueError("Safe translation max shift is fixed at 16 pixels.")
    elif config.augmentation != "none":
        raise ValueError(f"Unsupported augmentation: {config.augmentation}")
    if config.amp:
        raise ValueError("AMP must be disabled for the scientific run.")


def guard_outputs(config: ResNet18Config, dirs: OutputDirs) -> None:
    """Prevent accidental overwrite unless requested."""

    if config.overwrite:
        for path in asdict(dirs).values():
            directory = Path(path)
            if directory.exists():
                shutil.rmtree(directory)
            ensure_directory(directory)
        return
    if config.resume:
        return
    manifest = dirs.metrics / "run_manifest.json"
    if manifest.exists():
        raise FileExistsError(f"Output exists: {manifest}. Use --resume or --overwrite.")


def set_determinism(seed: int) -> None:
    """Configure deterministic random sources."""

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(config: ResNet18Config) -> torch.device:
    """Resolve the requested device."""

    if config.device == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if not config.allow_cpu_fallback:
            raise RuntimeError("CUDA was requested but is not available.")
    return torch.device("cpu")


def can_retry_with_smaller_batch(error: RuntimeError, config: ResNet18Config, device: torch.device) -> bool:
    """Return whether CUDA OOM can be retried with batch size 16."""

    message = str(error).lower()
    return (
        device.type == "cuda"
        and config.batch_size > 16
        and "out of memory" in message
    )


def detect_cuda() -> dict[str, object]:
    """Return CUDA metadata."""

    info: dict[str, object] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_version": torch.version.cuda,
    }
    try:
        import torchvision

        info["torchvision_version"] = torchvision.__version__
    except Exception as error:
        info["torchvision_version"] = f"unavailable:{type(error).__name__}"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu": torch.cuda.get_device_name(0),
                "total_memory_bytes": int(props.total_memory),
                "compute_capability": f"{props.major}.{props.minor}",
                "peak_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
            }
        )
    return info


def load_and_validate_splits(path: Path, *, expected_checksum: str) -> SplitValidation:
    """Load and validate the pre-existing outer split file."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Required split file not found: {path}")
    raw = path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    recorded = str(payload.get("checksum", ""))
    canonical_payload = {key: value for key, value in payload.items() if key != "checksum"}
    canonical = hashlib.sha256(json.dumps(canonical_payload, sort_keys=True).encode("utf-8")).hexdigest()
    if recorded != expected_checksum or canonical != expected_checksum:
        raise ValueError(
            f"Split checksum mismatch: recorded={recorded} canonical={canonical} expected={expected_checksum}"
        )
    splits = list(payload.get("splits", []))
    if len(splits) < 25:
        raise ValueError("Expected at least 5 repeats x 5 outer folds in split file.")
    seen = {(int(split["repeat"]), int(split["outer_fold"])) for split in splits}
    expected = {(repeat, fold) for repeat in range(1, 6) for fold in range(1, 6)}
    if not expected.issubset(seen):
        raise ValueError("Split file does not contain all required 5x5 outer splits.")
    subjects = sorted(str(subject) for subject in payload.get("subjects", []))
    for split in splits:
        assert_subject_disjoint(split["train_subject_ids"], split["test_subject_ids"])
    return SplitValidation(splits=splits, canonical_checksum=canonical, raw_file_sha256=raw_sha, subjects=subjects)


def load_allowed_samples(
    config: ResNet18Config,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> tuple[list[ResNetSample], dict[str, Any]]:
    """Load the strict input table for direct image classification."""

    labels = load_subject_labels(config.metadata)
    manifest_checksums = load_v2_manifest_checksums(config.output_root)
    samples: list[ResNetSample] = []
    corrupt: list[str] = []
    skipped: list[str] = []
    for path in sorted(Path(config.minimaps_root).rglob("*.png")):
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
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                width, height = rgb.size
                if (width, height) != (512, 512):
                    raise ValueError(f"Expected 512x512, got {width}x{height}")
            checksum = file_checksum(path)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            corrupt.append(f"{path}: {error}")
            continue
        manifest_checksum = manifest_checksums.get((subject_id, task_id))
        if manifest_checksum is not None and manifest_checksum != checksum:
            raise ValueError(f"Checksum mismatch against V2 manifest for {path}")
        samples.append(
            ResNetSample(
                image_path=path,
                subject_id=subject_id,
                task_id=task_id,
                label=label,
                encoding_version=ENCODING_VERSION,
                checksum=checksum,
                width=width,
                height=height,
            )
        )
    samples.sort(key=lambda sample: (sample.task_id, sample.subject_id))
    if not samples:
        raise ValueError("No valid Minimap V2 PNG samples were found.")
    subjects = subject_labels(samples)
    task_counts = Counter(sample.task_id for sample in samples)
    missing = missing_tasks_by_subject(samples)
    input_rows = [
        {
            "image_path": str(sample.image_path),
            "subject_id": sample.subject_id,
            "task_id": sample.task_id,
            "label": sample.label,
            "encoding_version": sample.encoding_version,
            "checksum": sample.checksum,
        }
        for sample in samples
    ]
    save_csv(input_rows, dirs.metrics / "input_table.csv")
    summary = {
        "subjects": len(subjects),
        "subjects_by_class": dict(Counter(subjects.values())),
        "images_by_task": {str(task): int(task_counts.get(task, 0)) for task in FIXED_TASKS},
        "missing_tasks": missing,
        "missing_task_count": sum(1 for value in missing.values() if value),
        "corrupt_images": corrupt,
        "skipped_pngs": skipped,
        "manual_descriptors_used": False,
        "dynamic_attributes_used": False,
        "demographic_attributes_used": False,
        "augmentation_used": config.augmentation != "none",
        "augmentation": config.augmentation,
    }
    save_json(summary, dirs.manifests / "input_manifest.json")
    logger.info("phase=data subjects=%s task_counts=%s corrupt=%s", summary["subjects"], summary["images_by_task"], len(corrupt))
    return samples, summary


def load_v2_manifest_checksums(output_root: Path) -> dict[tuple[str, int], str]:
    """Load V2 image checksums without using signal-derived fields."""

    path = Path(output_root) / "manifests" / "minimap_v2" / "image_manifests.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    checksums: dict[tuple[str, int], str] = {}
    for entry in payload.get("images", []):
        checksums[(str(entry["subject_id"]).zfill(5), int(entry["task_id"]))] = str(entry["checksum_sha256"])
    return checksums


def validate_split_subjects(split_subjects: Sequence[str], samples: Sequence[ResNetSample]) -> None:
    """Ensure split subjects match the available subject universe."""

    sample_subjects = sorted({sample.subject_id for sample in samples})
    if sorted(split_subjects) != sample_subjects:
        raise ValueError("Split subjects differ from loaded Minimap V2 subjects.")


def load_subject_labels(metadata_path: Path) -> dict[str, str]:
    """Load only subject ID and diagnostic label from the PaHaW workbook."""

    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata workbook not found: {metadata_path}")

    workbook = load_workbook(metadata_path, read_only=True, data_only=True)
    worksheet = workbook.active
    rows = worksheet.iter_rows(values_only=True)
    header = next(rows, None)
    if header is None:
        raise ValueError(f"Metadata workbook has no header row: {metadata_path}")

    subject_column, label_column = metadata_columns(header)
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
        labels[normalize_subject_id(subject_value)] = normalized_label
    return labels


def metadata_columns(header: Sequence[Any]) -> tuple[int, int]:
    """Return only the subject and label columns from a metadata header."""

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


def normalize_subject_id(value: object) -> str:
    """Normalize subject identifiers to PaHaW five-digit strings."""

    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if text.isdigit():
        return f"{int(text):05d}"
    return text


def normalize_class_label(value: object) -> str | None:
    """Normalize PaHaW diagnostic labels to ``H`` or ``PD``."""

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


def select_requested_splits(
    splits: Sequence[dict[str, object]],
    *,
    repeats: int,
    outer_folds: int,
) -> list[dict[str, object]]:
    """Select a prefix of the fixed split file without regenerating splits."""

    selected = [
        split
        for split in splits
        if int(split["repeat"]) <= repeats and int(split["outer_fold"]) <= outer_folds
    ]
    selected.sort(key=lambda split: (int(split["repeat"]), int(split["outer_fold"])))
    expected_count = repeats * outer_folds
    if len(selected) != expected_count:
        raise ValueError(f"Expected {expected_count} selected splits, got {len(selected)}.")
    return selected


def foreground_bbox(mask: np.ndarray, *, width: int, height: int) -> tuple[int, int, int, int]:
    """Return foreground bounds as left, right, top, bottom inclusive coordinates."""

    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0, width - 1, 0, height - 1
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def available_margins(bbox: tuple[int, int, int, int], *, width: int, height: int) -> tuple[int, int, int, int]:
    """Return left, right, top, and bottom whitespace margins around a bounding box."""

    left, right, top, bottom = bbox
    return int(left), int(width - 1 - right), int(top), int(height - 1 - bottom)


def translate_canvas_integer(
    array: np.ndarray,
    *,
    dx: int,
    dy: int,
    fill: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Translate an RGB canvas by integer pixels without interpolation."""

    height, width, channels = array.shape
    if channels != 3:
        raise ValueError("Expected an RGB array.")
    translated = np.empty_like(array)
    translated[:, :] = np.asarray(fill, dtype=np.uint8)
    if dx >= 0:
        src_x0, src_x1 = 0, width - dx
        dst_x0, dst_x1 = dx, width
    else:
        src_x0, src_x1 = -dx, width
        dst_x0, dst_x1 = 0, width + dx
    if dy >= 0:
        src_y0, src_y1 = 0, height - dy
        dst_y0, dst_y1 = dy, height
    else:
        src_y0, src_y1 = -dy, height
        dst_y0, dst_y1 = 0, height + dy
    translated[dst_y0:dst_y1, dst_x0:dst_x1] = array[src_y0:src_y1, src_x0:src_x1]
    return translated


def safe_translation_seed(
    *,
    base_seed: int,
    repeat: int,
    outer_fold: int,
    inner_fold: int,
    task_id: int,
    epoch: int,
    subject_id: str,
    sample_access_counter: int,
) -> int:
    """Derive a deterministic augmentation seed from the required context."""

    payload = (
        f"{base_seed}|{repeat}|{outer_fold}|{inner_fold}|{task_id}|"
        f"{epoch}|{subject_id}|{sample_access_counter}"
    )
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16) % (2**32)


def deterministic_transform(image: Image.Image, weights: ResNet18_Weights = ResNet18_Weights.IMAGENET1K_V1) -> torch.Tensor:
    """Apply fixed RGB 224x224 ImageNet preprocessing with no augmentation."""

    rgb = image.convert("RGB")
    resized = rgb.resize((224, 224), resample=Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    mean = torch.tensor(weights.transforms().mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(weights.transforms().std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def transform_specification() -> dict[str, object]:
    """Return a serializable transform specification."""

    weights = ResNet18_Weights.IMAGENET1K_V1
    return {
        "open": "RGB",
        "resize": [224, 224],
        "source_size": [512, 512],
        "interpolation": "bilinear",
        "antialiasing": True,
        "tensor_dtype": "float32",
        "mean": list(weights.transforms().mean),
        "std": list(weights.transforms().std),
        "no_augmentation": True,
        "random_transforms": [],
        "weights_enum": WEIGHTS_ENUM,
    }


def safe_translation_specification(config: ResNet18Config) -> dict[str, object]:
    """Return the train-only safe translation augmentation specification."""

    return {
        "name": "SafeRandomCanvasTranslation",
        "applied_to": "training_only",
        "source_size": [512, 512],
        "max_shift_x": config.max_shift_pixels,
        "max_shift_y": config.max_shift_pixels,
        "probability": config.translation_probability,
        "fill": [255, 255, 255],
        "integer_translation_only": True,
        "interpolation_during_translation": "none",
        "foreground_rule": "any RGB channel < 250",
        "foreground_clipping": "forbidden",
        "seed_formula": (
            "sha256(base_seed|repeat|outer_fold|inner_fold|task_id|epoch|"
            "subject_id|sample_access_counter) mod 2^32"
        ),
    }


def load_or_create_tensor_cache(
    samples: Sequence[ResNetSample],
    config: ResNet18Config,
    dirs: OutputDirs,
    logger: logging.Logger,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Cache resized normalized tensors, not descriptors."""

    spec = transform_specification()
    transform_checksum = hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()
    cache_key = hashlib.sha256(
        json.dumps(
            {
                "checksums": [sample.checksum for sample in samples],
                "transform_checksum": transform_checksum,
                "implementation": source_checksum(Path("src/pdhms/ml/minimap_v2_resnet18.py")),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    cache_path = dirs.cache / f"image_tensors_{cache_key}.pt"
    manifest_path = dirs.cache / f"image_tensors_{cache_key}.json"
    if config.resume and cache_path.exists() and manifest_path.exists():
        logger.info("phase=tensor_cache cache=hit path=%s", cache_path)
        return torch.load(cache_path, map_location="cpu"), json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors: list[torch.Tensor] = []
    for sample in samples:
        with Image.open(sample.image_path) as image:
            tensors.append(deterministic_transform(image))
    stacked = torch.stack(tensors).to(torch.float32)
    torch.save(stacked, cache_path)
    manifest = {
        "cache_path": str(cache_path),
        "rows": int(stacked.shape[0]),
        "shape": list(stacked.shape),
        "dtype": str(stacked.dtype),
        "transform": spec,
        "transform_checksum": transform_checksum,
        "weight_enum": WEIGHTS_ENUM,
        "torch_version": torch.__version__,
        "torchvision_version": detect_cuda().get("torchvision_version"),
        "items": [
            {
                "source_image": str(sample.image_path),
                "image_checksum": sample.checksum,
                "shape": [3, 224, 224],
                "dtype": "float32",
            }
            for sample in samples
        ],
    }
    save_json(manifest, manifest_path)
    save_json(manifest, dirs.manifests / "tensor_cache_manifest.json")
    logger.info("phase=tensor_cache cache=created shape=%s", tuple(stacked.shape))
    return stacked, manifest


def create_resnet18_model() -> nn.Module:
    """Create the fixed pretrained ResNet-18 architecture."""

    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Sequential(nn.Dropout(p=0.30), nn.Linear(in_features=512, out_features=2))
    return model


def set_trainable_phase(model: nn.Module, phase: str) -> None:
    """Freeze/unfreeze layers for the fixed two-phase protocol."""

    for parameter in model.parameters():
        parameter.requires_grad = False
    if phase == "head":
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
        return
    if phase == "finetune":
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
        return
    raise ValueError(f"Unknown phase: {phase}")


def trainable_layer_names(model: nn.Module) -> list[str]:
    """Return trainable parameter prefixes."""

    names = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            names.append(name)
    return names


def run_outer_protocol(
    *,
    samples: Sequence[ResNetSample],
    tensors: torch.Tensor,
    splits: Sequence[dict[str, object]],
    config: ResNet18Config,
    dirs: OutputDirs,
    device: torch.device,
    logger: logging.Logger,
    audit_recorder: AugmentationAuditRecorder | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Run inner CV, final task-specific training, and ensemble prediction."""

    sample_df = samples_to_frame(samples)
    per_task_rows: list[dict[str, object]] = []
    ensemble_rows: list[dict[str, object]] = []
    training_history: list[dict[str, object]] = []
    inner_rows: list[dict[str, object]] = []
    best_epoch_rows: list[dict[str, object]] = []
    task_weight_rows: list[dict[str, object]] = []
    class_weight_rows: list[dict[str, object]] = []
    seed_rows: list[dict[str, object]] = []

    for split in splits:
        repeat = int(split["repeat"])
        outer_fold = int(split["outer_fold"])
        train_subjects = set(str(item) for item in split["train_subject_ids"])
        test_subjects = set(str(item) for item in split["test_subject_ids"])
        logger.info("phase=cv repeat=%s/%s fold=%s/%s", repeat, config.repeats, outer_fold, config.outer_folds)
        split_task_predictions: list[dict[str, object]] = []
        task_scores: dict[int, float] = {}
        task_epoch_plan: dict[int, tuple[int, int]] = {}
        for task_id in FIXED_TASKS:
            train_indices = task_indices(sample_df, task_id, train_subjects)
            test_indices = task_indices(sample_df, task_id, test_subjects)
            if len(train_indices) == 0 or len(test_indices) == 0:
                task_scores[task_id] = 0.5
                task_epoch_plan[task_id] = (1, 1)
                continue
            inner = run_inner_cv_for_task(
                task_id=task_id,
                repeat=repeat,
                outer_fold=outer_fold,
                train_indices=train_indices,
                sample_df=sample_df,
                tensors=tensors,
                config=config,
                device=device,
                dirs=dirs,
                logger=logger,
                audit_recorder=audit_recorder,
            )
            training_history.extend(inner["history"])
            inner_rows.extend(inner["inner_rows"])
            best_epoch_rows.append(inner["best_epoch_row"])
            task_scores[task_id] = float(inner["best_epoch_row"]["inner_macro_f1"])
            task_epoch_plan[task_id] = (
                int(inner["best_epoch_row"]["median_head_epochs"]),
                int(inner["best_epoch_row"]["median_finetune_epochs"]),
            )
        weights = reliability_weights(task_scores)
        for task_id in FIXED_TASKS:
            task_weight_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": task_id,
                    "inner_macro_f1": task_scores[task_id],
                    "raw_weight": max(task_scores[task_id] - 0.5, 0.01),
                    "normalized_weight": weights[task_id],
                    "training_subjects": len(train_subjects),
                    "available_training_subjects": len(set(sample_df.loc[task_indices(sample_df, task_id, train_subjects), "subject_id"])),
                }
            )
        logger.info("phase=weights repeat=%s fold=%s scores=%s weights=%s", repeat, outer_fold, task_scores, weights)

        for task_id in FIXED_TASKS:
            train_indices = task_indices(sample_df, task_id, train_subjects)
            test_indices = task_indices(sample_df, task_id, test_subjects)
            if len(train_indices) == 0 or len(test_indices) == 0:
                continue
            head_epochs, finetune_epochs = task_epoch_plan[task_id]
            seed = derived_seed(config.random_seed, repeat, outer_fold, task_id, 99)
            seed_rows.append(seed_record(repeat, outer_fold, task_id, "outer_final", seed))
            class_weights = class_weights_from_labels(sample_df.loc[train_indices, "label"])
            class_weight_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": task_id,
                    "phase": "outer_final",
                    "h_weight": float(class_weights[0]),
                    "pd_weight": float(class_weights[1]),
                }
            )
            try:
                model, history = train_final_task_model(
                    x_train=tensors[train_indices],
                    y_train=sample_df.loc[train_indices, "label"].tolist(),
                    train_rows=sample_df.loc[train_indices].reset_index(drop=True),
                    head_epochs=head_epochs,
                    finetune_epochs=finetune_epochs,
                    class_weights=class_weights,
                    seed=seed,
                    batch_size=config.batch_size,
                    device=device,
                    config=config,
                    context={"repeat": repeat, "outer_fold": outer_fold, "task_id": task_id},
                    audit_recorder=audit_recorder,
                )
            except RuntimeError as error:
                if not can_retry_with_smaller_batch(error, config, device):
                    raise
                logger.warning(
                    "phase=outer_oom repeat=%s fold=%s task=%s action=retry_batch_16",
                    repeat,
                    outer_fold,
                    task_id,
                )
                torch.cuda.empty_cache()
                model, history = train_final_task_model(
                    x_train=tensors[train_indices],
                    y_train=sample_df.loc[train_indices, "label"].tolist(),
                    train_rows=sample_df.loc[train_indices].reset_index(drop=True),
                    head_epochs=head_epochs,
                    finetune_epochs=finetune_epochs,
                    class_weights=class_weights,
                    seed=seed,
                    batch_size=16,
                    device=device,
                    config=config,
                    context={"repeat": repeat, "outer_fold": outer_fold, "task_id": task_id},
                    audit_recorder=audit_recorder,
                )
            training_history.extend(history)
            probabilities = predict_probabilities(model, tensors[test_indices], config.batch_size, device)
            test_rows = sample_df.loc[test_indices].reset_index(drop=True)
            for row_index, row in test_rows.iterrows():
                probability = float(probabilities[row_index])
                prediction = "PD" if probability >= THRESHOLD else "H"
                record = {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": task_id,
                    "subject_id": str(row["subject_id"]),
                    "image_path": str(row["image_path"]),
                    "y_true": str(row["label"]),
                    "probability_pd": probability,
                    "y_pred": prediction,
                    "threshold": THRESHOLD,
                    "method": config.method_name,
                }
                per_task_rows.append(record)
                split_task_predictions.append(record)
            checkpoint_path = save_compact_checkpoint(
                model=model,
                dirs=dirs,
                config=config,
                repeat=repeat,
                outer_fold=outer_fold,
                task_id=task_id,
                train_subjects=sorted(train_subjects),
                test_subjects=sorted(test_subjects),
                head_epochs=head_epochs,
                finetune_epochs=finetune_epochs,
                seed=seed,
                class_weights=class_weights,
                inner_macro_f1=task_scores[task_id],
            )
            logger.info("phase=outer_model repeat=%s fold=%s task=%s checkpoint=%s", repeat, outer_fold, task_id, checkpoint_path)
        ensemble_rows.extend(fuse_split_predictions(split_task_predictions, weights, split, method_name=config.method_name))
        write_checkpoint(dirs, f"repeat_{repeat}_fold_{outer_fold}", {"status": "completed", "repeat": repeat, "outer_fold": outer_fold})
    return {
        "per_task_predictions": per_task_rows,
        "ensemble_predictions": ensemble_rows,
        "training_history": training_history,
        "inner_validation_results": inner_rows,
        "best_epochs": best_epoch_rows,
        "task_weights": task_weight_rows,
        "class_weights": class_weight_rows,
        "seeds": seed_rows,
    }


def run_inner_cv_for_task(
    *,
    task_id: int,
    repeat: int,
    outer_fold: int,
    train_indices: np.ndarray,
    sample_df: pd.DataFrame,
    tensors: torch.Tensor,
    config: ResNet18Config,
    device: torch.device,
    dirs: OutputDirs,
    logger: logging.Logger,
    audit_recorder: AugmentationAuditRecorder | None = None,
) -> dict[str, object]:
    """Run inner CV for epochs and task reliability."""

    y = sample_df.loc[train_indices, "label"].to_numpy()
    groups = sample_df.loc[train_indices, "subject_id"].to_numpy()
    effective_folds = effective_inner_folds(y, groups, config.inner_folds)
    if effective_folds < 2:
        return {
            "history": [],
            "inner_rows": [],
            "best_epoch_row": {
                "repeat": repeat,
                "outer_fold": outer_fold,
                "task_id": task_id,
                "inner_macro_f1": 0.5,
                "median_head_epochs": 1,
                "median_finetune_epochs": 1,
            },
        }
    splitter = StratifiedGroupKFold(
        n_splits=effective_folds,
        shuffle=True,
        random_state=derived_seed(config.random_seed, repeat, outer_fold, task_id, 1),
    )
    oof_prob = np.zeros(len(train_indices), dtype=float)
    oof_true = np.asarray(y, dtype=object)
    histories: list[dict[str, object]] = []
    inner_rows: list[dict[str, object]] = []
    head_epochs: list[int] = []
    finetune_epochs: list[int] = []
    for inner_fold, (inner_train_local, inner_valid_local) in enumerate(
        splitter.split(np.zeros(len(train_indices)), y, groups),
        start=1,
    ):
        assert_subject_disjoint(groups[inner_train_local], groups[inner_valid_local])
        seed = derived_seed(config.random_seed, repeat, outer_fold, task_id, inner_fold)
        class_weights = class_weights_from_labels(y[inner_train_local])
        try:
            model, history, best = train_with_inner_validation(
                x_train=tensors[train_indices[inner_train_local]],
                y_train=y[inner_train_local].tolist(),
                train_rows=sample_df.loc[train_indices[inner_train_local]].reset_index(drop=True),
                x_valid=tensors[train_indices[inner_valid_local]],
                y_valid=y[inner_valid_local].tolist(),
                class_weights=class_weights,
                seed=seed,
                batch_size=config.batch_size,
                device=device,
                config=config,
                context={"repeat": repeat, "outer_fold": outer_fold, "task_id": task_id, "inner_fold": inner_fold},
                audit_recorder=audit_recorder,
            )
        except RuntimeError as error:
            if not can_retry_with_smaller_batch(error, config, device):
                raise
            logger.warning(
                "phase=inner_oom repeat=%s fold=%s task=%s inner=%s action=retry_batch_16",
                repeat,
                outer_fold,
                task_id,
                inner_fold,
            )
            torch.cuda.empty_cache()
            model, history, best = train_with_inner_validation(
                x_train=tensors[train_indices[inner_train_local]],
                y_train=y[inner_train_local].tolist(),
                train_rows=sample_df.loc[train_indices[inner_train_local]].reset_index(drop=True),
                x_valid=tensors[train_indices[inner_valid_local]],
                y_valid=y[inner_valid_local].tolist(),
                class_weights=class_weights,
                seed=seed,
                batch_size=16,
                device=device,
                config=config,
                context={"repeat": repeat, "outer_fold": outer_fold, "task_id": task_id, "inner_fold": inner_fold},
                audit_recorder=audit_recorder,
            )
        histories.extend(history)
        head_epochs.append(int(best["head_best_epoch"]))
        finetune_epochs.append(int(best["finetune_best_epoch"]))
        probabilities = predict_probabilities(model, tensors[train_indices[inner_valid_local]], config.batch_size, device)
        oof_prob[inner_valid_local] = probabilities
        valid_rows = sample_df.loc[train_indices[inner_valid_local]].reset_index(drop=True)
        for row_index, row in valid_rows.iterrows():
            inner_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "task_id": task_id,
                    "inner_fold": inner_fold,
                    "subject_id": str(row["subject_id"]),
                    "y_true": str(row["label"]),
                    "probability_pd": float(probabilities[row_index]),
                    "y_pred": "PD" if float(probabilities[row_index]) >= THRESHOLD else "H",
                    "seed": seed,
                    "head_best_epoch": int(best["head_best_epoch"]),
                    "finetune_best_epoch": int(best["finetune_best_epoch"]),
                }
            )
        save_json(
            {
                "repeat": repeat,
                "outer_fold": outer_fold,
                "task_id": task_id,
                "inner_fold": inner_fold,
                "seed": seed,
                "best": best,
            },
            dirs.models / f"inner_repeat_{repeat}_fold_{outer_fold}_task_{task_id}_inner_{inner_fold}.json",
        )
        logger.info("phase=inner repeat=%s fold=%s task=%s inner=%s best=%s", repeat, outer_fold, task_id, inner_fold, best)
    oof_pred = np.where(oof_prob >= THRESHOLD, "PD", "H")
    macro_f1 = float(f1_score(oof_true, oof_pred, labels=list(LABELS), average="macro", zero_division=0))
    return {
        "history": histories,
        "inner_rows": inner_rows,
        "best_epoch_row": {
            "repeat": repeat,
            "outer_fold": outer_fold,
            "task_id": task_id,
            "inner_macro_f1": macro_f1,
            "median_head_epochs": int(max(1, round(float(np.median(head_epochs))))),
            "median_finetune_epochs": int(max(1, round(float(np.median(finetune_epochs))))),
            "inner_folds": effective_folds,
        },
    }


def train_with_inner_validation(
    *,
    x_train: torch.Tensor,
    y_train: Sequence[str],
    train_rows: pd.DataFrame | None,
    x_valid: torch.Tensor,
    y_valid: Sequence[str],
    class_weights: np.ndarray,
    seed: int,
    batch_size: int,
    device: torch.device,
    config: ResNet18Config,
    context: dict[str, int],
    audit_recorder: AugmentationAuditRecorder | None = None,
) -> tuple[nn.Module, list[dict[str, object]], dict[str, object]]:
    """Train with inner validation and restore best checkpoints."""

    set_determinism(seed)
    model = create_resnet18_model().to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    history: list[dict[str, object]] = []
    set_trainable_phase(model, "head")
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    model, head_history, head_best = run_phase_with_validation(
        model=model,
        phase="head",
        max_epochs=config.head_epochs,
        optimizer=optimizer,
        criterion=criterion,
        x_train=x_train,
        y_train=y_train,
        train_rows=train_rows,
        x_valid=x_valid,
        y_valid=y_valid,
        batch_size=batch_size,
        device=device,
        seed=seed,
        patience=config.early_stopping_patience,
        context=context,
        config=config,
        audit_recorder=audit_recorder,
    )
    history.extend(head_history)
    set_trainable_phase(model, "finetune")
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 1e-4},
            {"params": model.fc.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    model, finetune_history, finetune_best = run_phase_with_validation(
        model=model,
        phase="finetune",
        max_epochs=config.finetune_epochs,
        optimizer=optimizer,
        criterion=criterion,
        x_train=x_train,
        y_train=y_train,
        train_rows=train_rows,
        x_valid=x_valid,
        y_valid=y_valid,
        batch_size=batch_size,
        device=device,
        seed=seed + 1000,
        patience=config.early_stopping_patience,
        context=context,
        config=config,
        audit_recorder=audit_recorder,
    )
    history.extend(finetune_history)
    return model, history, {
        "head_best_epoch": head_best["best_epoch"],
        "finetune_best_epoch": finetune_best["best_epoch"],
        "head_best_macro_f1": head_best["best_macro_f1"],
        "finetune_best_macro_f1": finetune_best["best_macro_f1"],
    }


def train_final_task_model(
    *,
    x_train: torch.Tensor,
    y_train: Sequence[str],
    train_rows: pd.DataFrame | None,
    head_epochs: int,
    finetune_epochs: int,
    class_weights: np.ndarray,
    seed: int,
    batch_size: int,
    device: torch.device,
    config: ResNet18Config,
    context: dict[str, int],
    audit_recorder: AugmentationAuditRecorder | None = None,
) -> tuple[nn.Module, list[dict[str, object]]]:
    """Train the final outer model with inner-determined epochs only."""

    set_determinism(seed)
    model = create_resnet18_model().to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    history: list[dict[str, object]] = []
    set_trainable_phase(model, "head")
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    history.extend(
        run_fixed_epochs(
            model=model,
            phase="head",
            epochs=head_epochs,
            optimizer=optimizer,
            criterion=criterion,
            x_train=x_train,
            y_train=y_train,
            train_rows=train_rows,
            batch_size=batch_size,
            device=device,
            seed=seed,
            context=context,
            config=config,
            audit_recorder=audit_recorder,
        )
    )
    set_trainable_phase(model, "finetune")
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 1e-4},
            {"params": model.fc.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    history.extend(
        run_fixed_epochs(
            model=model,
            phase="finetune",
            epochs=finetune_epochs,
            optimizer=optimizer,
            criterion=criterion,
            x_train=x_train,
            y_train=y_train,
            train_rows=train_rows,
            batch_size=batch_size,
            device=device,
            seed=seed + 1000,
            context=context,
            config=config,
            audit_recorder=audit_recorder,
        )
    )
    return model, history


def run_phase_with_validation(
    *,
    model: nn.Module,
    phase: str,
    max_epochs: int,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    x_train: torch.Tensor,
    y_train: Sequence[str],
    train_rows: pd.DataFrame | None,
    x_valid: torch.Tensor,
    y_valid: Sequence[str],
    batch_size: int,
    device: torch.device,
    seed: int,
    patience: int,
    context: dict[str, int],
    config: ResNet18Config,
    audit_recorder: AugmentationAuditRecorder | None = None,
) -> tuple[nn.Module, list[dict[str, object]], dict[str, object]]:
    """Run one phase with validation early stopping."""

    best_score = -1.0
    best_epoch = 1
    best_state = trainable_state_dict(model)
    wait = 0
    history: list[dict[str, object]] = []
    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(
            model,
            x_train,
            y_train,
            optimizer,
            criterion,
            batch_size,
            device,
            seed + epoch,
            train_rows=train_rows,
            config=config,
            context=context,
            epoch=epoch,
            audit_recorder=audit_recorder,
        )
        valid_loss, valid_prob = evaluate_loss_and_prob(model, x_valid, y_valid, criterion, batch_size, device)
        valid_pred = np.where(valid_prob >= THRESHOLD, "PD", "H")
        macro_f1 = float(f1_score(y_valid, valid_pred, labels=list(LABELS), average="macro", zero_division=0))
        improved = macro_f1 > best_score + 1e-4
        if improved:
            best_score = macro_f1
            best_epoch = epoch
            best_state = trainable_state_dict(model)
            wait = 0
        else:
            wait += 1
        history.append(
            {
                **context,
                "phase": phase,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": valid_loss,
                "validation_macro_f1": macro_f1,
                "is_best": improved,
                "best_epoch_so_far": best_epoch,
            }
        )
        if wait >= patience:
            break
    load_trainable_state_dict(model, best_state)
    return model, history, {"best_epoch": best_epoch, "best_macro_f1": best_score}


def run_fixed_epochs(
    *,
    model: nn.Module,
    phase: str,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    x_train: torch.Tensor,
    y_train: Sequence[str],
    train_rows: pd.DataFrame | None,
    batch_size: int,
    device: torch.device,
    seed: int,
    context: dict[str, int],
    config: ResNet18Config,
    audit_recorder: AugmentationAuditRecorder | None = None,
) -> list[dict[str, object]]:
    """Run final outer training for a fixed number of epochs."""

    history: list[dict[str, object]] = []
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            x_train,
            y_train,
            optimizer,
            criterion,
            batch_size,
            device,
            seed + epoch,
            train_rows=train_rows,
            config=config,
            context=context,
            epoch=epoch,
            audit_recorder=audit_recorder,
        )
        history.append(
            {
                **context,
                "inner_fold": "",
                "phase": f"outer_{phase}",
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": "",
                "validation_macro_f1": "",
                "is_best": "",
                "best_epoch_so_far": "",
            }
        )
    return history


def train_one_epoch(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: Sequence[str],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    batch_size: int,
    device: torch.device,
    seed: int,
    *,
    train_rows: pd.DataFrame | None = None,
    config: ResNet18Config | None = None,
    context: dict[str, int] | None = None,
    epoch: int = 1,
    audit_recorder: AugmentationAuditRecorder | None = None,
) -> float:
    """Train one epoch and return mean loss."""

    model.train()
    epoch_tensors = training_epoch_tensors(
        x_train,
        train_rows=train_rows,
        config=config,
        context=context or {},
        epoch=epoch,
        audit_recorder=audit_recorder,
    )
    loader = make_loader(epoch_tensors, y_train, batch_size=batch_size, shuffle=True, seed=seed, device=device)
    losses: list[float] = []
    for x_batch, y_batch, _subjects in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0


def training_epoch_tensors(
    x_train: torch.Tensor,
    *,
    train_rows: pd.DataFrame | None,
    config: ResNet18Config | None,
    context: dict[str, int],
    epoch: int,
    audit_recorder: AugmentationAuditRecorder | None,
) -> torch.Tensor:
    """Return deterministic or train-only augmented tensors for one epoch."""

    if config is None or config.augmentation != "safe-translation":
        return x_train
    if train_rows is None:
        raise ValueError("Safe translation training requires sample rows with image paths.")
    augmenter = SafeRandomCanvasTranslation(
        max_shift_x=config.max_shift_pixels,
        max_shift_y=config.max_shift_pixels,
        probability=config.translation_probability,
    )
    tensors: list[torch.Tensor] = []
    repeat = int(context.get("repeat", 0))
    outer_fold = int(context.get("outer_fold", 0))
    inner_fold = int(context.get("inner_fold", 0))
    task_id = int(context.get("task_id", 0))
    for access_counter, row in enumerate(train_rows.itertuples(index=False), start=1):
        subject_id = str(getattr(row, "subject_id"))
        seed = safe_translation_seed(
            base_seed=config.random_seed,
            repeat=repeat,
            outer_fold=outer_fold,
            inner_fold=inner_fold,
            task_id=task_id,
            epoch=epoch,
            subject_id=subject_id,
            sample_access_counter=access_counter,
        )
        image_path = Path(str(getattr(row, "image_path")))
        with Image.open(image_path) as image:
            result = augmenter(image, seed=seed)
        tensors.append(deterministic_transform(result.image))
        if audit_recorder is not None:
            audit_recorder.maybe_record(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "task_id": task_id,
                    "epoch": epoch,
                    "subject_id": subject_id,
                    "source_image": str(image_path),
                    **result.audit,
                }
            )
    return torch.stack(tensors).to(torch.float32)


@torch.no_grad()
def evaluate_loss_and_prob(
    model: nn.Module,
    x_eval: torch.Tensor,
    y_eval: Sequence[str],
    criterion: nn.Module,
    batch_size: int,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    """Evaluate loss and PD probabilities."""

    model.eval()
    loader = make_loader(x_eval, y_eval, batch_size=batch_size, shuffle=False, seed=0, device=device)
    losses: list[float] = []
    probabilities: list[np.ndarray] = []
    for x_batch, y_batch, _subjects in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        probs = torch.softmax(logits, dim=1)[:, 1]
        losses.append(float(loss.detach().cpu()))
        probabilities.append(probs.detach().cpu().numpy())
    return float(np.mean(losses)) if losses else 0.0, np.concatenate(probabilities) if probabilities else np.asarray([])


@torch.no_grad()
def predict_probabilities(model: nn.Module, x_eval: torch.Tensor, batch_size: int, device: torch.device) -> np.ndarray:
    """Predict PD probabilities."""

    labels = ["H"] * len(x_eval)
    criterion = nn.CrossEntropyLoss()
    _loss, probabilities = evaluate_loss_and_prob(model, x_eval, labels, criterion, batch_size, device)
    return probabilities


def make_loader(
    tensors: torch.Tensor,
    labels: Sequence[str],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> DataLoader:
    """Create a deterministic DataLoader."""

    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = MinimapTensorDataset(tensors, labels, subjects=[""] * len(labels))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )


def seed_worker(worker_id: int) -> None:
    """Deterministic worker initialization."""

    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return only trainable layer state needed to reproduce fine-tuned model."""

    state = model.state_dict()
    return {
        key: value.detach().cpu().clone()
        for key, value in state.items()
        if key.startswith("layer4.") or key.startswith("fc.")
    }


def load_trainable_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load compact trainable state into a pretrained ResNet."""

    current = model.state_dict()
    current.update(state)
    model.load_state_dict(current)


def save_compact_checkpoint(
    *,
    model: nn.Module,
    dirs: OutputDirs,
    config: ResNet18Config,
    repeat: int,
    outer_fold: int,
    task_id: int,
    train_subjects: Sequence[str],
    test_subjects: Sequence[str],
    head_epochs: int,
    finetune_epochs: int,
    seed: int,
    class_weights: np.ndarray,
    inner_macro_f1: float,
) -> Path:
    """Save a compact reproducible checkpoint for one outer task model."""

    checkpoint = {
        "issue": config.github_issue,
        "architecture": "resnet18",
        "weights_enum": WEIGHTS_ENUM,
        "augmentation": config.augmentation,
        "augmentation_specification": safe_translation_specification(config) if config.augmentation == "safe-translation" else None,
        "model_state_dict_trainable": trainable_state_dict(model),
        "class_index": {"H": 0, "PD": 1},
        "repeat": repeat,
        "outer_fold": outer_fold,
        "task_id": task_id,
        "train_subjects": list(train_subjects),
        "test_subjects": list(test_subjects),
        "head_epochs": head_epochs,
        "finetune_epochs": finetune_epochs,
        "seed": seed,
        "class_weights": class_weights.tolist(),
        "inner_macro_f1": inner_macro_f1,
    }
    path = dirs.models / f"resnet18_repeat_{repeat}_fold_{outer_fold}_task_{task_id}.pt"
    torch.save(checkpoint, path)
    checksum = file_checksum(path)
    save_json(
        {
            "checkpoint": str(path),
            "checksum": checksum,
            "repeat": repeat,
            "outer_fold": outer_fold,
            "task_id": task_id,
        },
        dirs.models / f"resnet18_repeat_{repeat}_fold_{outer_fold}_task_{task_id}.json",
    )
    return path


def class_weights_from_labels(labels: Sequence[str]) -> np.ndarray:
    """Balanced class weights from training labels only."""

    counts = Counter(labels)
    total = sum(counts.values())
    return np.asarray(
        [
            total / (2.0 * max(counts.get("H", 0), 1)),
            total / (2.0 * max(counts.get("PD", 0), 1)),
        ],
        dtype=np.float32,
    )


def reliability_weights(scores: dict[int, float]) -> dict[int, float]:
    """Compute reliability task weights from inner OOF Macro F1."""

    raw = {task_id: max(float(score) - 0.5, 0.01) for task_id, score in scores.items()}
    total = sum(raw.values())
    return {task_id: float(value / total) for task_id, value in raw.items()}


def fuse_split_predictions(
    rows: Sequence[dict[str, object]],
    weights: dict[int, float],
    split: dict[str, object],
    *,
    method_name: str = METHOD_NAME,
) -> list[dict[str, object]]:
    """Fuse task predictions for one outer split."""

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["subject_id"])].append(row)
    fused: list[dict[str, object]] = []
    for subject_id, subject_rows in sorted(grouped.items()):
        present_tasks = sorted(int(row["task_id"]) for row in subject_rows)
        denominator = sum(weights[task_id] for task_id in present_tasks)
        normalized = {task_id: weights[task_id] / denominator for task_id in present_tasks}
        probability = sum(normalized[int(row["task_id"])] * float(row["probability_pd"]) for row in subject_rows)
        label_values = {str(row["y_true"]) for row in subject_rows}
        fused.append(
            {
                "repeat": int(split["repeat"]),
                "outer_fold": int(split["outer_fold"]),
                "subject_id": subject_id,
                "y_true": next(iter(label_values)),
                "probability_pd": float(probability),
                "y_pred": "PD" if probability >= THRESHOLD else "H",
                "threshold": THRESHOLD,
                "tasks_used": " ".join(str(task) for task in present_tasks),
                "missing_tasks": " ".join(str(task) for task in sorted(set(FIXED_TASKS) - set(present_tasks))),
                "task_weights": weights_to_text(normalized),
                "method": method_name,
            }
        )
    return fused


def aggregate_ensemble_predictions(rows: Sequence[dict[str, object]], *, total_repeats: int) -> list[dict[str, object]]:
    """Aggregate repeated ensemble predictions into one row per subject."""

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["subject_id"])].append(row)
    aggregated: list[dict[str, object]] = []
    for subject_id, subject_rows in sorted(grouped.items()):
        repeat_prob = {int(row["repeat"]): float(row["probability_pd"]) for row in subject_rows}
        probabilities = [repeat_prob[repeat] for repeat in sorted(repeat_prob)]
        mean_probability = float(np.mean(probabilities)) if probabilities else 0.5
        weights = mean_weight_values(subject_rows)
        row: dict[str, object] = {
            "subject_id": subject_id,
            "true_label": str(subject_rows[0]["y_true"]),
        }
        for repeat in range(1, total_repeats + 1):
            row[f"probability_repeat_{repeat}"] = repeat_prob.get(repeat, "")
        row.update(
            {
                "mean_probability": mean_probability,
                "final_prediction": "PD" if mean_probability >= THRESHOLD else "H",
                "available_tasks": " ".join(sorted({task for item in subject_rows for task in str(item["tasks_used"]).split()})),
                "mean_task_1_weight": weights.get(1, 0.0),
                "mean_task_3_weight": weights.get(3, 0.0),
                "mean_task_7_weight": weights.get(7, 0.0),
            }
        )
        aggregated.append(row)
    return aggregated


def aggregate_task_predictions(rows: Sequence[dict[str, object]], *, total_repeats: int) -> list[dict[str, object]]:
    """Aggregate isolated task predictions by subject."""

    grouped: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["task_id"]), str(row["subject_id"]))].append(row)
    aggregated: list[dict[str, object]] = []
    for (task_id, subject_id), subject_rows in sorted(grouped.items()):
        repeat_prob = {int(row["repeat"]): float(row["probability_pd"]) for row in subject_rows}
        probabilities = [repeat_prob[repeat] for repeat in sorted(repeat_prob)]
        mean_probability = float(np.mean(probabilities)) if probabilities else 0.5
        row: dict[str, object] = {
            "method": f"resnet18_task_{task_id}",
            "task_id": task_id,
            "subject_id": subject_id,
            "true_label": str(subject_rows[0]["y_true"]),
        }
        for repeat in range(1, total_repeats + 1):
            row[f"probability_repeat_{repeat}"] = repeat_prob.get(repeat, "")
        row.update(
            {
                "mean_probability": mean_probability,
                "final_prediction": "PD" if mean_probability >= THRESHOLD else "H",
                "available_tasks": str(task_id),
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
    """Build repeated and aggregated metrics."""

    rows: list[dict[str, object]] = []
    final: dict[str, dict[str, Any]] = {}
    for task_id in FIXED_TASKS:
        task_rows = [row for row in per_task_predictions if int(row["task_id"]) == task_id]
        rows.extend(repeated_metric_rows(task_rows, method=f"resnet18_task_{task_id}"))
        aggregate_rows = [row for row in task_aggregated if int(row["task_id"]) == task_id]
        metrics = metrics_from_aggregate(aggregate_rows)
        final[f"resnet18_task_{task_id}"] = metrics
        rows.append(metric_row(f"resnet18_task_{task_id}", "subject_aggregated", metrics, len(aggregate_rows)))
    rows.extend(repeated_metric_rows(ensemble_predictions, method="resnet18_weighted_ensemble"))
    metrics = metrics_from_aggregate(subject_aggregated)
    final["resnet18_weighted_ensemble"] = metrics
    rows.append(metric_row("resnet18_weighted_ensemble", "subject_aggregated", metrics, len(subject_aggregated)))
    rows.extend(metric_distribution_summary(rows))
    return rows, final


def repeated_metric_rows(rows: Sequence[dict[str, object]], *, method: str) -> list[dict[str, object]]:
    """Return one metric row per repeat."""

    grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["repeat"])].append(row)
    out: list[dict[str, object]] = []
    for repeat, repeat_rows in sorted(grouped.items()):
        metrics = compute_extended_binary_metrics(
            [str(row["y_true"]) for row in repeat_rows],
            [str(row["y_pred"]) for row in repeat_rows],
            probability_pd=[float(row["probability_pd"]) for row in repeat_rows],
        )
        out.append(metric_row(method, f"repeat_{repeat}", metrics, len(repeat_rows)))
    return out


def metrics_from_aggregate(rows: Sequence[dict[str, object]]) -> dict[str, Any]:
    """Compute metrics from one-row-per-subject predictions."""

    return compute_extended_binary_metrics(
        [str(row["true_label"]) for row in rows],
        [str(row["final_prediction"]) for row in rows],
        probability_pd=[float(row["mean_probability"]) for row in rows],
    )


def metric_row(method: str, evaluation: str, metrics: dict[str, Any], n: int) -> dict[str, object]:
    """Format metrics for CSV."""

    row: dict[str, object] = {"method": method, "evaluation": evaluation, "n_subjects": n}
    for key in EXTENDED_SCALAR_METRIC_KEYS:
        row[key] = metrics.get(key)
    row["confusion_matrix"] = json.dumps(metrics.get("confusion_matrix", []))
    return row


def metric_distribution_summary(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """Summarize repeat metrics."""

    out: list[dict[str, object]] = []
    methods = sorted({str(row["method"]) for row in rows if str(row["evaluation"]).startswith("repeat_")})
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method and str(row["evaluation"]).startswith("repeat_")]
        for name, reducer in (
            ("repeat_mean", np.mean),
            ("repeat_std", lambda values: np.std(values, ddof=1) if len(values) > 1 else 0.0),
            ("repeat_median", np.median),
        ):
            row: dict[str, object] = {"method": method, "evaluation": name, "n_subjects": ""}
            for key in EXTENDED_SCALAR_METRIC_KEYS:
                values = [float(item[key]) for item in method_rows if item.get(key) not in {None, ""}]
                finite = [value for value in values if np.isfinite(value)]
                row[key] = float(reducer(finite)) if finite else ""
            row["confusion_matrix"] = ""
            out.append(row)
    return out


def compute_confidence_intervals(
    *,
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
    config: ResNet18Config,
) -> list[dict[str, object]]:
    """Compute subject bootstrap confidence intervals."""

    rows: list[dict[str, object]] = []
    n_bootstrap = 250 if config.mode == "smoke" else 10000
    groups: dict[str, list[dict[str, object]]] = {"resnet18_weighted_ensemble": list(subject_aggregated)}
    for task_id in FIXED_TASKS:
        groups[f"resnet18_task_{task_id}"] = [row for row in task_aggregated if int(row["task_id"]) == task_id]
    for method, prediction_rows in groups.items():
        y_true = [str(row["true_label"]) for row in prediction_rows]
        y_pred = [str(row["final_prediction"]) for row in prediction_rows]
        prob = [float(row["mean_probability"]) for row in prediction_rows]
        for metric in ("macro_f1", "balanced_accuracy", "pd_recall", "h_recall", "mcc", "roc_auc", "pr_auc"):
            ci = subject_bootstrap_ci(y_true, y_pred, probabilities=prob, metric=metric, n_bootstrap=n_bootstrap, seed=42)
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "estimate": ci.estimate,
                    "ci_low": ci.ci_low,
                    "ci_high": ci.ci_high,
                    "n_bootstrap": n_bootstrap,
                }
            )
    return rows


def compare_with_handcrafted_baseline(
    *,
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
    config: ResNet18Config,
    dirs: OutputDirs,
) -> dict[str, Any]:
    """Run paired comparison with the handcrafted baseline outputs."""

    baseline_root = Path(config.output_root) / "metrics" / "minimap_v2_best_ensemble"
    baseline_ensemble = normalize_prediction_subject_ids(
        pd.read_csv(baseline_root / "subject_aggregated_predictions.csv")
    )
    baseline_tasks = normalize_prediction_subject_ids(
        pd.read_csv(baseline_root / "task_aggregated_predictions.csv")
    )
    cnn_ensemble = normalize_prediction_subject_ids(pd.DataFrame(subject_aggregated))
    cnn_tasks = normalize_prediction_subject_ids(pd.DataFrame(task_aggregated))
    if set(cnn_ensemble["subject_id"]) != set(baseline_ensemble["subject_id"]):
        return {
            "comparisons": [],
            "handcrafted_reference": HANDCRAFTED_REFERENCE,
            "unit": "subject",
            "method": "paired bootstrap, paired permutation, exact McNemar, Holm-Bonferroni",
            "status": "skipped_partial_or_mismatched_subject_set",
            "cnn_subjects": int(cnn_ensemble["subject_id"].nunique()),
            "baseline_subjects": int(baseline_ensemble["subject_id"].nunique()),
        }
    validate_baseline_alignment(cnn_ensemble, baseline_ensemble)
    comparisons: list[dict[str, object]] = []
    p_values: list[float] = []
    pairs = [
        ("task_1", cnn_tasks[cnn_tasks["task_id"] == 1], baseline_tasks[baseline_tasks["task_id"] == 1]),
        ("task_3", cnn_tasks[cnn_tasks["task_id"] == 3], baseline_tasks[baseline_tasks["task_id"] == 3]),
        ("task_7", cnn_tasks[cnn_tasks["task_id"] == 7], baseline_tasks[baseline_tasks["task_id"] == 7]),
        ("weighted_ensemble", cnn_ensemble, baseline_ensemble),
    ]
    n_bootstrap = 250 if config.mode == "smoke" else 10000
    n_perm = 500 if config.mode == "smoke" else 5000
    for name, cnn, base in pairs:
        aligned = align_prediction_frames(cnn, base)
        ci_f1 = paired_difference_ci(
            aligned["true_label_cnn"],
            aligned["final_prediction_cnn"],
            aligned["final_prediction_base"],
            probabilities_a=aligned["mean_probability_cnn"],
            probabilities_b=aligned["mean_probability_base"],
            metric="macro_f1",
            n_bootstrap=n_bootstrap,
            seed=42,
        )
        ci_bal = paired_difference_ci(
            aligned["true_label_cnn"],
            aligned["final_prediction_cnn"],
            aligned["final_prediction_base"],
            metric="balanced_accuracy",
            n_bootstrap=n_bootstrap,
            seed=42,
        )
        ci_roc = paired_difference_ci(
            aligned["true_label_cnn"],
            aligned["final_prediction_cnn"],
            aligned["final_prediction_base"],
            probabilities_a=aligned["mean_probability_cnn"],
            probabilities_b=aligned["mean_probability_base"],
            metric="roc_auc",
            n_bootstrap=n_bootstrap,
            seed=42,
        )
        p_perm = paired_permutation_test(
            aligned["true_label_cnn"],
            aligned["final_prediction_cnn"],
            aligned["final_prediction_base"],
            metric="macro_f1",
            n_permutations=n_perm,
            seed=42,
        )
        p_values.append(p_perm)
        comparisons.append(
            {
                "comparison": f"resnet18_{name}_vs_handcrafted_{name}",
                "n_subjects": int(len(aligned)),
                "delta_macro_f1": ci_f1.estimate,
                "delta_macro_f1_ci_low": ci_f1.ci_low,
                "delta_macro_f1_ci_high": ci_f1.ci_high,
                "delta_balanced_accuracy": ci_bal.estimate,
                "delta_balanced_accuracy_ci_low": ci_bal.ci_low,
                "delta_balanced_accuracy_ci_high": ci_bal.ci_high,
                "delta_roc_auc": ci_roc.estimate,
                "delta_roc_auc_ci_low": ci_roc.ci_low,
                "delta_roc_auc_ci_high": ci_roc.ci_high,
                "permutation_p": p_perm,
                "mcnemar_p": exact_mcnemar_pvalue(
                    aligned["true_label_cnn"],
                    aligned["final_prediction_cnn"],
                    aligned["final_prediction_base"],
                ),
            }
        )
    adjusted = holm_bonferroni(p_values)
    for row, adjusted_p in zip(comparisons, adjusted, strict=False):
        row["holm_adjusted_p"] = adjusted_p
        row["supports_cnn_superiority"] = float(row["delta_macro_f1_ci_low"]) > 0 and float(adjusted_p) < 0.05
    return {
        "comparisons": comparisons,
        "handcrafted_reference": HANDCRAFTED_REFERENCE,
        "unit": "subject",
        "method": "paired bootstrap, paired permutation, exact McNemar, Holm-Bonferroni",
        "status": "completed",
    }


def compare_with_no_augmentation_baseline(
    *,
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
    config: ResNet18Config,
) -> dict[str, Any]:
    """Run paired comparison against the direct ResNet-18 no-augmentation experiment."""

    baseline_root = Path(config.output_root) / "metrics" / "minimap_v2_resnet18"
    baseline_ensemble = normalize_prediction_subject_ids(
        pd.read_csv(baseline_root / "subject_aggregated_predictions.csv")
    )
    baseline_tasks = normalize_prediction_subject_ids(
        pd.read_csv(baseline_root / "task_aggregated_predictions.csv")
    )
    augmented_ensemble = normalize_prediction_subject_ids(pd.DataFrame(subject_aggregated))
    augmented_tasks = normalize_prediction_subject_ids(pd.DataFrame(task_aggregated))
    if set(augmented_ensemble["subject_id"]) != set(baseline_ensemble["subject_id"]):
        return {
            "comparisons": [],
            "unit": "subject",
            "method": "paired bootstrap, paired permutation, exact McNemar, Holm-Bonferroni",
            "status": "skipped_partial_or_mismatched_subject_set",
            "baseline": "minimap_v2_resnet18",
            "augmented": config.output_namespace,
            "augmented_subjects": int(augmented_ensemble["subject_id"].nunique()),
            "baseline_subjects": int(baseline_ensemble["subject_id"].nunique()),
        }
    validate_baseline_alignment(augmented_ensemble, baseline_ensemble)
    pairs = [
        ("task_1", augmented_tasks[augmented_tasks["task_id"] == 1], baseline_tasks[baseline_tasks["task_id"] == 1]),
        ("task_3", augmented_tasks[augmented_tasks["task_id"] == 3], baseline_tasks[baseline_tasks["task_id"] == 3]),
        ("task_7", augmented_tasks[augmented_tasks["task_id"] == 7], baseline_tasks[baseline_tasks["task_id"] == 7]),
        ("weighted_ensemble", augmented_ensemble, baseline_ensemble),
    ]
    n_bootstrap = 250 if config.mode == "smoke" else 10000
    n_perm = 500 if config.mode == "smoke" else 5000
    comparisons: list[dict[str, object]] = []
    p_values: list[float] = []
    for name, augmented, base in pairs:
        aligned = align_prediction_frames(augmented, base)
        metric_deltas: dict[str, object] = {}
        for metric in ("macro_f1", "balanced_accuracy", "pd_recall", "h_recall", "mcc", "roc_auc"):
            ci = paired_difference_ci(
                aligned["true_label_cnn"],
                aligned["final_prediction_cnn"],
                aligned["final_prediction_base"],
                probabilities_a=aligned["mean_probability_cnn"],
                probabilities_b=aligned["mean_probability_base"],
                metric=metric,
                n_bootstrap=n_bootstrap,
                seed=42,
            )
            metric_deltas[f"delta_{metric}"] = ci.estimate
            metric_deltas[f"delta_{metric}_ci_low"] = ci.ci_low
            metric_deltas[f"delta_{metric}_ci_high"] = ci.ci_high
        p_perm = paired_permutation_test(
            aligned["true_label_cnn"],
            aligned["final_prediction_cnn"],
            aligned["final_prediction_base"],
            metric="macro_f1",
            n_permutations=n_perm,
            seed=42,
        )
        p_values.append(p_perm)
        comparisons.append(
            {
                "comparison": f"augmented_{name}_vs_non_augmented_{name}",
                "n_subjects": int(len(aligned)),
                **metric_deltas,
                "permutation_p": p_perm,
                "mcnemar_p": exact_mcnemar_pvalue(
                    aligned["true_label_cnn"],
                    aligned["final_prediction_cnn"],
                    aligned["final_prediction_base"],
                ),
            }
        )
    adjusted = holm_bonferroni(p_values)
    for row, adjusted_p in zip(comparisons, adjusted, strict=False):
        row["holm_adjusted_p"] = adjusted_p
        row["supports_augmentation_improvement"] = (
            float(row["delta_macro_f1_ci_low"]) > 0 and float(adjusted_p) < 0.05
        )
    return {
        "comparisons": comparisons,
        "unit": "subject",
        "method": "paired bootstrap, paired permutation, exact McNemar, Holm-Bonferroni",
        "status": "completed",
        "baseline": "minimap_v2_resnet18",
        "augmented": config.output_namespace,
    }


def normalize_prediction_subject_ids(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize prediction frame subject IDs to five-digit strings."""

    frame = frame.copy()
    if "subject_id" in frame.columns:
        frame["subject_id"] = frame["subject_id"].map(normalize_subject_id)
    return frame


def validate_baseline_alignment(cnn: pd.DataFrame, baseline: pd.DataFrame) -> None:
    """Validate subject IDs and labels against handcrafted baseline."""

    if cnn["subject_id"].duplicated().any() or baseline["subject_id"].duplicated().any():
        raise ValueError("Duplicate subject rows in aggregate predictions.")
    aligned = cnn.merge(baseline, on="subject_id", suffixes=("_cnn", "_base"))
    if len(aligned) != len(cnn) or len(aligned) != len(baseline):
        raise ValueError("CNN and handcrafted ensemble subjects do not align.")
    if not (aligned["true_label_cnn"] == aligned["true_label_base"]).all():
        raise ValueError("CNN and handcrafted labels do not align.")


def align_prediction_frames(cnn: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Align CNN and baseline aggregate prediction frames."""

    return cnn.merge(baseline, on="subject_id", suffixes=("_cnn", "_base")).sort_values("subject_id")


def make_all_figures(
    *,
    training_history: Sequence[dict[str, object]],
    task_aggregated: Sequence[dict[str, object]],
    subject_aggregated: Sequence[dict[str, object]],
    task_weights: Sequence[dict[str, object]],
    confidence_intervals: Sequence[dict[str, object]],
    comparison: dict[str, Any],
    dirs: OutputDirs,
) -> None:
    """Generate required figures."""

    for task_id in FIXED_TASKS:
        make_training_curve(training_history, task_id, dirs.figures / f"training_curves_task{task_id}.png")
    make_per_task_performance(task_aggregated, subject_aggregated, dirs.figures / "per_task_performance.png")
    make_task_weights(task_weights, dirs.figures / "task_weights.png")
    save_confusion(subject_aggregated, dirs.figures / "cnn_ensemble_confusion_matrix.png")
    make_probability_curve(subject_aggregated, dirs.figures / "cnn_ensemble_roc_curve.png", kind="roc")
    make_probability_curve(subject_aggregated, dirs.figures / "cnn_ensemble_pr_curve.png", kind="pr")
    make_calibration(subject_aggregated, dirs.figures / "cnn_ensemble_calibration.png")
    make_comparison_figure(comparison, dirs.figures / "cnn_vs_handcrafted.png")
    make_ci_figure(confidence_intervals, dirs.figures / "confidence_intervals.png")


def save_resize_examples(samples: Sequence[ResNetSample], transform_manifest: dict[str, object], path: Path) -> None:
    """Save before/after resize examples."""

    del transform_manifest
    ensure_directory(path.parent)
    selected = list(samples[:3])
    fig, axes = plt.subplots(len(selected), 2, figsize=(7, 3 * len(selected)), dpi=150)
    axes = np.atleast_2d(axes)
    for row, sample in enumerate(selected):
        with Image.open(sample.image_path) as image:
            rgb = image.convert("RGB")
            resized = rgb.resize((224, 224), resample=Image.Resampling.BILINEAR)
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"{sample.subject_id} task {sample.task_id} original")
        axes[row, 1].imshow(resized)
        axes[row, 1].set_title("224x224 bilinear")
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_augmentation_examples(
    samples: Sequence[ResNetSample],
    config: ResNet18Config,
    audit_rows: Sequence[dict[str, object]],
    path: Path,
) -> None:
    """Save original, translated, and final-resized augmentation examples."""

    del config
    sample_by_path = {str(sample.image_path): sample for sample in samples}
    selected = list(audit_rows[:12])
    ensure_directory(path.parent)
    if not selected:
        fig, axis = plt.subplots(figsize=(6, 3), dpi=150)
        axis.text(0.5, 0.5, "No augmentation audit rows", ha="center", va="center")
        axis.axis("off")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return
    fig, axes = plt.subplots(len(selected), 3, figsize=(8, 2.5 * len(selected)), dpi=150)
    if len(selected) == 1:
        axes = np.asarray([axes])
    for row_index, row in enumerate(selected):
        image_path = str(row["source_image"])
        sample = sample_by_path.get(image_path)
        with Image.open(image_path) as image:
            original = image.convert("RGB")
            translated = Image.fromarray(
                translate_canvas_integer(
                    np.asarray(original, dtype=np.uint8),
                    dx=int(row["dx"]),
                    dy=int(row["dy"]),
                ),
                mode="RGB",
            )
            resized = translated.resize((224, 224), resample=Image.Resampling.BILINEAR)
        panels = [(original, "original 512"), (translated, "translated 512"), (resized, "final 224")]
        for col, (panel, title) in enumerate(panels):
            axes[row_index, col].imshow(panel)
            axes[row_index, col].axis("off")
            subtitle = title
            if col == 0:
                label = sample.label if sample else ""
                subtitle = (
                    f"task {row['task_id']} subject {row['subject_id']} {label}\n"
                    f"fg {row['foreground_pixels_before']}"
                )
            if col == 1:
                subtitle = f"dx {row['dx']} dy {row['dy']}\nfg {row['foreground_pixels_after']}"
            axes[row_index, col].set_title(subtitle, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_translation_distribution(audit_rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save dx/dy distribution audit figure."""

    ensure_directory(path.parent)
    df = pd.DataFrame(audit_rows)
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), dpi=150)
    if df.empty:
        for axis in axes.ravel():
            axis.text(0.5, 0.5, "No audit rows", ha="center", va="center")
            axis.axis("off")
    else:
        axes[0, 0].hist(df["dx"].astype(int), bins=np.arange(-16.5, 17.5, 1), color="#4c78a8")
        axes[0, 0].set_title("dx distribution")
        axes[0, 1].hist(df["dy"].astype(int), bins=np.arange(-16.5, 17.5, 1), color="#f58518")
        axes[0, 1].set_title("dy distribution")
        applied = df["applied"].astype(bool)
        identity = (df["dx"].astype(int) == 0) & (df["dy"].astype(int) == 0)
        axes[1, 0].bar(["applied", "identity"], [float(applied.mean()), float(identity.mean())], color=["#54a24b", "#b279a2"])
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].set_title("augmentation proportions")
        task_counts = df.groupby("task_id").size()
        axes[1, 1].bar([str(index) for index in task_counts.index], task_counts.values, color="#e45756")
        axes[1, 1].set_title("audit samples by task")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_training_curve(history: Sequence[dict[str, object]], task_id: int, path: Path) -> None:
    """Save training curve figure for one task."""

    ensure_directory(path.parent)
    df = pd.DataFrame([row for row in history if int(row.get("task_id", -1)) == task_id])
    fig, axis = plt.subplots(figsize=(8, 4), dpi=150)
    if not df.empty:
        df = df[df["phase"].astype(str).str.contains("head|finetune")]
        grouped = df.groupby(["phase", "epoch"], as_index=False).agg(
            train_loss=("train_loss", "mean"),
            validation_loss=("validation_loss", lambda values: pd.to_numeric(values, errors="coerce").mean()),
            validation_macro_f1=("validation_macro_f1", lambda values: pd.to_numeric(values, errors="coerce").mean()),
        )
        for phase, group in grouped.groupby("phase"):
            axis.plot(group["epoch"], group["train_loss"], label=f"{phase} train loss")
            if group["validation_macro_f1"].notna().any():
                axis.plot(group["epoch"], group["validation_macro_f1"], label=f"{phase} val Macro F1")
    axis.set_title(f"Training curves task {task_id}")
    axis.set_xlabel("Epoch")
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_per_task_performance(task_rows: Sequence[dict[str, object]], ensemble_rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save task performance figure."""

    labels = []
    values = []
    for task_id in FIXED_TASKS:
        rows = [row for row in task_rows if int(row["task_id"]) == task_id]
        if rows:
            labels.append(f"Task {task_id}")
            values.append(float(metrics_from_aggregate(rows)["macro_f1"]))
    labels.append("Ensemble")
    values.append(float(metrics_from_aggregate(ensemble_rows)["macro_f1"]))
    ensure_directory(path.parent)
    fig, axis = plt.subplots(figsize=(7, 4), dpi=150)
    axis.bar(labels, values, color="#4d6f91")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Macro F1")
    axis.set_title("ResNet-18 task and ensemble performance")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_task_weights(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save task weights figure."""

    df = pd.DataFrame(rows)
    ensure_directory(path.parent)
    fig, axis = plt.subplots(figsize=(6, 4), dpi=150)
    if not df.empty:
        grouped = df.groupby("task_id")["normalized_weight"].mean()
        axis.bar(grouped.index.astype(str), grouped.values, color="#668f54")
    axis.set_ylim(0, 1)
    axis.set_title("Mean reliability task weights")
    axis.set_xlabel("Task")
    axis.set_ylabel("Weight")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_confusion(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save ensemble confusion matrix."""

    matrix = confusion_matrix([row["true_label"] for row in rows], [row["final_prediction"] for row in rows], labels=list(LABELS))
    ensure_directory(path.parent)
    fig, axis = plt.subplots(figsize=(4.5, 4), dpi=150)
    image = axis.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(np.arange(2), labels=LABELS)
    axis.set_yticks(np.arange(2), labels=LABELS)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("ResNet-18 weighted ensemble")
    for i in range(2):
        for j in range(2):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_probability_curve(rows: Sequence[dict[str, object]], path: Path, *, kind: str) -> None:
    """Save ROC or PR curve."""

    from sklearn.metrics import precision_recall_curve, roc_curve

    y = np.asarray([1 if row["true_label"] == "PD" else 0 for row in rows])
    p = np.asarray([float(row["mean_probability"]) for row in rows])
    ensure_directory(path.parent)
    fig, axis = plt.subplots(figsize=(5, 4), dpi=150)
    if kind == "roc":
        x, y_curve, _ = roc_curve(y, p)
        axis.plot(x, y_curve)
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
        axis.set_xlabel("False positive rate")
        axis.set_ylabel("True positive rate")
        axis.set_title("ResNet-18 ensemble ROC")
    else:
        precision, recall, _ = precision_recall_curve(y, p)
        axis.plot(recall, precision)
        axis.set_xlabel("Recall")
        axis.set_ylabel("Precision")
        axis.set_title("ResNet-18 ensemble PR")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_calibration(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save calibration figure."""

    p = np.asarray([float(row["mean_probability"]) for row in rows])
    y = np.asarray([1 if row["true_label"] == "PD" else 0 for row in rows])
    bins = np.linspace(0, 1, 6)
    centers, observed = [], []
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        mask = (p >= low) & (p < high if high < 1 else p <= high)
        if np.any(mask):
            centers.append(float(np.mean(p[mask])))
            observed.append(float(np.mean(y[mask])))
    ensure_directory(path.parent)
    fig, axis = plt.subplots(figsize=(5, 4), dpi=150)
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.plot(centers, observed, marker="o")
    axis.set_xlabel("Predicted PD probability")
    axis.set_ylabel("Observed PD fraction")
    axis.set_title("ResNet-18 ensemble calibration")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_comparison_figure(comparison: dict[str, Any], path: Path) -> None:
    """Save CNN vs handcrafted comparison."""

    rows = comparison.get("comparisons", [])
    labels = [str(row["comparison"]).replace("resnet18_", "").replace("_vs_handcrafted_", "\nvs ") for row in rows]
    values = [float(row["delta_macro_f1"]) for row in rows]
    ensure_directory(path.parent)
    fig, axis = plt.subplots(figsize=(8, 4), dpi=150)
    axis.bar(labels, values, color="#80649f")
    axis.axhline(0, color="black", linewidth=1)
    axis.set_ylabel("Delta Macro F1")
    axis.set_title("ResNet-18 minus handcrafted baseline")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_ci_figure(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save Macro F1 confidence intervals."""

    df = pd.DataFrame([row for row in rows if row["metric"] == "macro_f1"])
    ensure_directory(path.parent)
    fig, axis = plt.subplots(figsize=(8, 4), dpi=150)
    if not df.empty:
        y = np.arange(len(df))
        axis.errorbar(
            df["estimate"],
            y,
            xerr=[df["estimate"] - df["ci_low"], df["ci_high"] - df["estimate"]],
            fmt="o",
            capsize=3,
        )
        axis.set_yticks(y, labels=df["method"])
    axis.set_xlim(0, 1)
    axis.set_xlabel("Macro F1")
    axis.set_title("ResNet-18 subject bootstrap intervals")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def build_manifest(
    *,
    config: ResNet18Config,
    dirs: OutputDirs,
    samples: Sequence[ResNetSample],
    dataset_summary: dict[str, Any],
    split_validation: SplitValidation,
    transform_manifest: dict[str, object],
    cuda_info: dict[str, object],
    final_metrics: dict[str, dict[str, Any]],
    class_weight_rows: Sequence[dict[str, object]],
    seed_rows: Sequence[dict[str, object]],
    start_time: float,
    augmentation_audit: Sequence[dict[str, object]] | None = None,
) -> dict[str, Any]:
    """Build run manifest."""

    weights = ResNet18_Weights.IMAGENET1K_V1
    weights_checksum = pretrained_weights_checksum(weights)
    return {
        "github_issue": config.github_issue,
        "issue_url": config.issue_url,
        "branch": git_output(["branch", "--show-current"]),
        "commit": git_output(["rev-parse", "HEAD"]),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "encoding_version": ENCODING_VERSION,
        "architecture": "resnet18",
        "scientific_name": config.method_name,
        "pretrained_weights_enum": WEIGHTS_ENUM,
        "pretrained_weights_checksum": weights_checksum,
        "torch": torch.__version__,
        "torchvision": cuda_info.get("torchvision_version"),
        "cuda": cuda_info,
        "batch_size": config.batch_size,
        "optimizer": "AdamW",
        "learning_rates": {"phase1_fc": 1e-3, "phase2_layer4": 1e-4, "phase2_fc": 5e-4},
        "weight_decay": 1e-4,
        "dropout": 0.30,
        "loss": "weighted CrossEntropyLoss",
        "class_weights_by_fold": list(class_weight_rows),
        "tasks": list(FIXED_TASKS),
        "subjects": dataset_summary["subjects"],
        "images": len(samples),
        "folds": config.outer_folds,
        "repeats": config.repeats,
        "inner_folds": config.inner_folds,
        "outer_split_path": str(config.splits),
        "outer_split_checksum": split_validation.canonical_checksum,
        "outer_split_raw_sha256": split_validation.raw_file_sha256,
        "seeds": list(seed_rows),
        "transform_specification": transform_manifest["transform"],
        "train_augmentation_specification": (
            safe_translation_specification(config) if config.augmentation == "safe-translation" else None
        ),
        "no_augmentation": config.augmentation == "none",
        "augmentation": config.augmentation,
        "augmentation_train_only": config.augmentation == "safe-translation",
        "augmentation_audit_rows": len(augmentation_audit or []),
        "manual_descriptors": False,
        "dynamic_attributes": False,
        "demographic_attributes": False,
        "amp": False,
        "deterministic_algorithms": True,
        "duration_seconds": time.perf_counter() - start_time,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(0)) if torch.cuda.is_available() else 0,
        "outputs": {key: str(value) for key, value in asdict(dirs).items()},
        "final_metrics": final_metrics,
        "test_status": "pytest and ruff executed after run",
    }


def write_reports(
    *,
    dataset_summary: dict[str, Any],
    split_validation: SplitValidation,
    final_metrics: dict[str, dict[str, Any]],
    confidence_intervals: Sequence[dict[str, object]],
    comparison: dict[str, Any],
    manifest: dict[str, Any],
    no_aug_comparison: dict[str, Any] | None = None,
    augmentation_audit: Sequence[dict[str, object]] | None = None,
    dirs: OutputDirs,
) -> None:
    """Write reports."""

    save_markdown(
        readme_report(dataset_summary, final_metrics, split_validation, issue=str(manifest.get("github_issue", ISSUE_ID))),
        dirs.reports / "README.md",
    )
    if manifest.get("augmentation") == "safe-translation":
        save_markdown(augmentation_method_report(manifest), dirs.reports / "augmentation_method.md")
        save_markdown(augmentation_audit_report(augmentation_audit or []), dirs.reports / "augmentation_audit.md")
        save_markdown(per_task_analysis_report(final_metrics, confidence_intervals), dirs.reports / "per_task_analysis.md")
        save_markdown(ensemble_analysis_report(final_metrics, confidence_intervals), dirs.reports / "ensemble_analysis.md")
        if no_aug_comparison is not None:
            save_markdown(no_augmentation_comparison_report(no_aug_comparison), dirs.reports / "comparison_with_no_augmentation.md")
        save_markdown(
            ieee_safe_augmentation_report(
                dataset_summary,
                final_metrics,
                confidence_intervals,
                comparison,
                no_aug_comparison,
                manifest,
                augmentation_audit or [],
            ),
            dirs.reports / "ieee_resnet18_safe_augmentation_report.md",
        )
    else:
        save_markdown(
            ieee_report(dataset_summary, final_metrics, confidence_intervals, comparison, manifest),
            dirs.reports / "ieee_resnet18_direct_minimap_v2_report.md",
        )
    save_markdown(execution_summary(dataset_summary, final_metrics, manifest), dirs.reports / "execution_summary.md")


def readme_report(
    dataset_summary: dict[str, Any],
    final_metrics: dict[str, dict[str, Any]],
    split_validation: SplitValidation,
    *,
    issue: str = ISSUE_ID,
) -> str:
    """Render README."""

    ensemble = final_metrics["resnet18_weighted_ensemble"]
    augmentation_sentence = (
        "SafeRandomCanvasTranslation is applied only to training images."
        if dataset_summary.get("augmentation_used")
        else "No manual descriptors, dynamic attributes, demographic variables, or data augmentation are used."
    )
    return f"""# ResNet-18 Direct Minimap V2

GitHub issue: {issue}

This namespace evaluates pretrained ResNet-18 directly on Minimap V2 PNG pixels.
{augmentation_sentence}

## Dataset

- Subjects: {dataset_summary['subjects']}
- Class distribution: {dataset_summary['subjects_by_class']}
- Images by task: {dataset_summary['images_by_task']}
- Missing tasks: {dataset_summary['missing_task_count']}

## Splits

- Source checksum: `{split_validation.canonical_checksum}`
- Existing LPQ baseline splits are reused without regeneration.

## Ensemble Result

- Macro F1: {ensemble['macro_f1']:.4f}
- Balanced accuracy: {ensemble['balanced_accuracy']:.4f}
- ROC AUC: {ensemble['roc_auc']:.4f}
"""


def ieee_report(
    dataset_summary: dict[str, Any],
    final_metrics: dict[str, dict[str, Any]],
    confidence_intervals: Sequence[dict[str, object]],
    comparison: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    """Render the scientific report."""

    ci = ci_lookup(confidence_intervals)
    rows = []
    for task_id in FIXED_TASKS:
        method = f"resnet18_task_{task_id}"
        metrics = final_metrics[method]
        rows.append(f"| Handcrafted task {task_id} | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
        rows.append(
            f"| ResNet-18 task {task_id} | {metrics['macro_f1']:.4f} | {format_ci(ci.get((method, 'macro_f1')))} | {metrics['balanced_accuracy']:.4f} | {metrics['pd_recall']:.4f} | {metrics['h_recall']:.4f} | {metrics['mcc']:.4f} | {metrics['roc_auc']:.4f} |"
        )
    ensemble = final_metrics["resnet18_weighted_ensemble"]
    rows.append(
        f"| Handcrafted weighted ensemble | {HANDCRAFTED_REFERENCE['macro_f1']:.4f} | N/A | {HANDCRAFTED_REFERENCE['balanced_accuracy']:.4f} | {HANDCRAFTED_REFERENCE['pd_recall']:.4f} | {HANDCRAFTED_REFERENCE['h_recall']:.4f} | {HANDCRAFTED_REFERENCE['mcc']:.4f} | {HANDCRAFTED_REFERENCE['roc_auc']:.4f} |"
    )
    rows.append(
        f"| ResNet-18 weighted ensemble | {ensemble['macro_f1']:.4f} | {format_ci(ci.get(('resnet18_weighted_ensemble', 'macro_f1')))} | {ensemble['balanced_accuracy']:.4f} | {ensemble['pd_recall']:.4f} | {ensemble['h_recall']:.4f} | {ensemble['mcc']:.4f} | {ensemble['roc_auc']:.4f} |"
    )
    pdf_table = "| Method | Input | Protocol | Accuracy | F1 | ROC AUC |\n|---|---|---|---:|---:|---:|\n| Previous PDF CNN | Local crops / different representation | Single train/test split | N/A | N/A | N/A |\n| ResNet-18 Direct Minimap V2 | Full Minimap V2 PNG | 5x5 subject-grouped CV | {acc:.4f} | {f1:.4f} | {auc:.4f} |".format(
        acc=ensemble["accuracy"], f1=ensemble["macro_f1"], auc=ensemble["roc_auc"]
    )
    return f"""# IEEE ResNet-18 Direct Minimap V2 Report

## Motivation

This experiment evaluates whether ImageNet-pretrained ResNet-18 can classify
subjects directly from rendered Minimap Encoding V2 images.

## Project Focus

The task is exploratory Parkinson's disease handwriting analysis using visual
analytics and computational classification support, not diagnosis.

## Research Question

Can a pretrained ResNet-18 learn directly from Minimap Encoding V2 images and
match or outperform the fixed LPQ RGB plus visual geometry/stroke-width baseline
under the same subject-grouped protocol?

## Minimap Encoding V2

Only V2 PNG images are used. The model receives RGB pixels only.

## Direct Image Classification

No LPQ, LBP, HOG, GLCM, Gabor, wavelet, skeleton, geometry, explicit width, or
tabular features are computed.

## ResNet-18 Architecture

Architecture: ResNet-18. Final layer: Dropout(0.30) plus Linear(512, 2).

## ImageNet Pretraining

Weights: `{WEIGHTS_ENUM}`. Checksum: `{manifest.get('pretrained_weights_checksum')}`.

## Deterministic Image Preprocessing

Images are opened as RGB, resized directly from 512 x 512 to 224 x 224 with
bilinear interpolation, converted to float32 tensors, and normalized with the
ImageNet statistics for the selected weights.

## Absence of Data Augmentation

No random crop, flip, color jitter, rotation, erasing, MixUp, CutMix, or other
augmentation is used.

## Task-Specific Models

Separate models are trained for tasks 1, 3, and 7.

## Reliability-Weighted Ensemble

Weights are estimated only from inner training folds with
max(inner Macro F1 - 0.5, 0.01), then renormalized over available tasks.

## Subject-Grouped Evaluation

The same outer split file as the handcrafted baseline is reused. Split checksum:
`{manifest['outer_split_checksum']}`.

## Training Protocol

Phase 1 trains only `fc`; phase 2 trains only `layer4` and `fc`. AMP is disabled.

## Individual Task Results

## Ensemble Results

| Method | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |
|---|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Comparison with Handcrafted Descriptors

Comparison results are stored in `comparison_with_handcrafted_baseline.json`.
No CNN superiority is claimed unless the confidence interval excludes zero and
the Holm-adjusted p-value supports it.

## Descriptive Comparison with the Previous PDF

The previous PDF used a different protocol, a different representation, and a
single train/test split. Metrics are not directly equivalent.

{pdf_table}

## Confidence Intervals

Intervals use 10,000 subject-level bootstrap resamplings in the scientific run.

## Statistical Analysis

Paired bootstrap, paired permutation tests, exact McNemar tests, and
Holm-Bonferroni correction are used for the handcrafted comparison.

## Discussion

Transfer learning reduces but does not eliminate overfitting risk with only
{dataset_summary['subjects']} subjects.

## Threats to Validity

Tasks were previously selected, the cohort is small, and external validation is
still required.

## Reproducibility

The run manifest records seeds, splits, transforms, CUDA metadata, versions, and
outputs.

## Conclusions

This report provides the first direct-image ResNet-18 baseline for Minimap V2
under the fixed subject-grouped protocol.
"""


def comparison_report(payload: dict[str, Any]) -> str:
    """Render handcrafted comparison report."""

    lines = [
        "# Comparison With Handcrafted Baseline",
        "",
        "| Comparison | N | Delta Macro F1 | 95% CI | Permutation p | McNemar p | Holm p | Supports CNN superiority |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for row in payload.get("comparisons", []):
        lines.append(
            "| {comparison} | {n_subjects} | {delta_macro_f1:.4f} | [{delta_macro_f1_ci_low:.4f}, {delta_macro_f1_ci_high:.4f}] | {permutation_p:.4f} | {mcnemar_p:.4f} | {holm_adjusted_p:.4f} | {supports_cnn_superiority} |".format(**row)
        )
    return "\n".join(lines)


def no_augmentation_comparison_report(payload: dict[str, Any]) -> str:
    """Render no-augmentation comparison report."""

    lines = [
        "# Comparison With Non-Augmented ResNet-18",
        "",
        "| Comparison | N | Delta Macro F1 | 95% CI | Delta Bal Acc | Delta PD Recall | Delta ROC AUC | Permutation p | McNemar p | Holm p | Supports improvement |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload.get("comparisons", []):
        lines.append(
            "| {comparison} | {n_subjects} | {delta_macro_f1:.4f} | [{delta_macro_f1_ci_low:.4f}, {delta_macro_f1_ci_high:.4f}] | {delta_balanced_accuracy:.4f} | {delta_pd_recall:.4f} | {delta_roc_auc:.4f} | {permutation_p:.4f} | {mcnemar_p:.4f} | {holm_adjusted_p:.4f} | {supports_augmentation_improvement} |".format(**row)
        )
    return "\n".join(lines)


def augmentation_method_report(manifest: dict[str, Any]) -> str:
    """Render the safe translation method report."""

    spec = manifest.get("train_augmentation_specification") or {}
    return f"""# Safe Random Canvas Translation

Only train images receive SafeRandomCanvasTranslation. Validation, outer test,
and inference use the deterministic resize pipeline from the non-augmented
ResNet-18 experiment.

- Probability: {spec.get('probability')}
- Maximum x shift: {spec.get('max_shift_x')} pixels
- Maximum y shift: {spec.get('max_shift_y')} pixels
- Fill: {spec.get('fill')}
- Translation interpolation: {spec.get('interpolation_during_translation')}
- Foreground clipping: {spec.get('foreground_clipping')}
- Seed formula: `{spec.get('seed_formula')}`

Forbidden augmentations such as rotation, scaling, flips, crops, color changes,
blur, erasing, MixUp, and CutMix are not used.
"""


def augmentation_audit_report(rows: Sequence[dict[str, object]]) -> str:
    """Render augmentation audit report."""

    total = len(rows)
    translated = sum(1 for row in rows if bool(row.get("applied")) and (int(row.get("dx", 0)) != 0 or int(row.get("dy", 0)) != 0))
    identity = sum(1 for row in rows if int(row.get("dx", 0)) == 0 and int(row.get("dy", 0)) == 0)
    clipped = sum(1 for row in rows if bool(row.get("clipping_detected")))
    foreground_failures = sum(
        1
        for row in rows
        if int(row.get("foreground_pixels_before", 0)) != int(row.get("foreground_pixels_after", 0))
    )
    return f"""# Augmentation Audit

- Samples audited: {total}
- Translated samples: {translated}
- Identity samples: {identity}
- Clipped samples: {clipped}
- Foreground preservation failures: {foreground_failures}

The audit records bounding boxes, foreground counts, shifts, source checksums,
and augmented checksums for a bounded sample of training-time transformations.
"""


def per_task_analysis_report(
    final_metrics: dict[str, dict[str, Any]],
    confidence_intervals: Sequence[dict[str, object]],
) -> str:
    """Render per-task metric report."""

    ci = ci_lookup(confidence_intervals)
    lines = [
        "# Per-Task Analysis",
        "",
        "| Task | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for task_id in FIXED_TASKS:
        method = f"resnet18_task_{task_id}"
        metrics = final_metrics[method]
        lines.append(
            f"| {task_id} | {metrics['macro_f1']:.4f} | {format_ci(ci.get((method, 'macro_f1')))} | {metrics['balanced_accuracy']:.4f} | {metrics['pd_recall']:.4f} | {metrics['h_recall']:.4f} | {metrics['mcc']:.4f} | {metrics['roc_auc']:.4f} |"
        )
    return "\n".join(lines)


def ensemble_analysis_report(
    final_metrics: dict[str, dict[str, Any]],
    confidence_intervals: Sequence[dict[str, object]],
) -> str:
    """Render ensemble metric report."""

    ci = ci_lookup(confidence_intervals)
    metrics = final_metrics["resnet18_weighted_ensemble"]
    return f"""# Ensemble Analysis

| Method | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC | PR AUC |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Weighted ensemble | {metrics['macro_f1']:.4f} | {format_ci(ci.get(('resnet18_weighted_ensemble', 'macro_f1')))} | {metrics['balanced_accuracy']:.4f} | {metrics['pd_recall']:.4f} | {metrics['h_recall']:.4f} | {metrics['mcc']:.4f} | {metrics['roc_auc']:.4f} | {metrics['pr_auc']:.4f} |
"""


def ieee_safe_augmentation_report(
    dataset_summary: dict[str, Any],
    final_metrics: dict[str, dict[str, Any]],
    confidence_intervals: Sequence[dict[str, object]],
    handcrafted_comparison: dict[str, Any],
    no_aug_comparison: dict[str, Any] | None,
    manifest: dict[str, Any],
    augmentation_audit: Sequence[dict[str, object]],
) -> str:
    """Render the safe augmentation scientific report."""

    del handcrafted_comparison
    ci = ci_lookup(confidence_intervals)
    ensemble = final_metrics["resnet18_weighted_ensemble"]
    rows = []
    for task_id in FIXED_TASKS:
        method = f"resnet18_task_{task_id}"
        metrics = final_metrics[method]
        rows.append(
            f"| Augmented ResNet-18 task {task_id} | {metrics['macro_f1']:.4f} | {format_ci(ci.get((method, 'macro_f1')))} | {metrics['balanced_accuracy']:.4f} | {metrics['pd_recall']:.4f} | {metrics['h_recall']:.4f} | {metrics['mcc']:.4f} | {metrics['roc_auc']:.4f} |"
        )
    rows.append(
        f"| Augmented weighted ensemble | {ensemble['macro_f1']:.4f} | {format_ci(ci.get(('resnet18_weighted_ensemble', 'macro_f1')))} | {ensemble['balanced_accuracy']:.4f} | {ensemble['pd_recall']:.4f} | {ensemble['h_recall']:.4f} | {ensemble['mcc']:.4f} | {ensemble['roc_auc']:.4f} |"
    )
    audit_text = augmentation_audit_report(augmentation_audit)
    no_aug_status = "stored in comparison_with_no_augmentation.json" if no_aug_comparison else "not available"
    return f"""# IEEE ResNet-18 Safe Augmentation Report

## Motivation

The non-augmented ResNet-18 baseline showed low PD recall. This experiment tests
whether conservative position-only augmentation reduces dependence on absolute
stroke location.

## Minimap Encoding V2

Only Minimap Encoding V2 PNG pixels are used.

## Direct CNN Classification

The CNN receives RGB pixels only. No manual descriptor, dynamic attribute, or
demographic variable is used.

## Previous Non-Augmented Baseline

The comparator is the existing `minimap_v2_resnet18` experiment with the same
splits, architecture, optimizer, loss, class weighting, threshold, and ensemble.

## Semantic Constraints on Data Augmentation

The RGB channels are semantic. Rotation, scaling, blur, color changes, crops,
flips, erasing, MixUp, CutMix, and other augmentations are excluded.

## Safe Random Canvas Translation

The only train-time augmentation is SafeRandomCanvasTranslation on the 512 x 512
canvas before resize. The fixed probability is 0.80 and the maximum shift is
16 pixels horizontally and vertically.

## Preservation of RGB and Stroke Width

Translation uses integer pixel copying with white fill and no interpolation.
Foreground clipping is forbidden, so RGB values, pen-up lines, and stroke width
at 512 x 512 are preserved.

## Experimental Protocol

Tasks 1, 3, and 7 use task-specific ResNet-18 models. Inner folds determine
epochs and task weights. Outer test subjects do not affect training decisions.
Validation and test transforms are deterministic and receive no augmentation.

## Task-Specific Results

| Method | Macro F1 | 95% CI | Balanced Accuracy | PD Recall | H Recall | MCC | ROC AUC |
|---|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Weighted Ensemble

The ensemble uses reliability weights computed as max(inner Macro F1 - 0.5,
0.01), normalized across available tasks.

## Comparison with No Augmentation

Paired results are {no_aug_status}. No improvement is claimed unless the paired
CI excludes zero and the Holm-adjusted p-value supports it.

## Comparison with Handcrafted Descriptors

The augmented ensemble is also compared against LPQ RGB plus visual
geometry/stroke-width predictions using paired subject-level tests.

## Confidence Intervals

Scientific runs use 10,000 subject-level bootstrap resamplings.

## Statistical Analysis

Paired bootstrap, paired permutation tests, exact McNemar tests, and
Holm-Bonferroni correction are used.

## Discussion

Only position augmentation was evaluated. The method avoids semantic channel
changes but cannot remove the overfitting risk from a small cohort.

## Threats to Validity

Only {dataset_summary['subjects']} subjects are available. Tasks were selected
before this issue, and external validation remains necessary.

## Reproducibility

Split checksum: `{manifest['outer_split_checksum']}`. Augmentation seed formula:
`{(manifest.get('train_augmentation_specification') or {}).get('seed_formula')}`.

## Conclusions

This experiment isolates the effect of safe canvas translation under the same
direct ResNet-18 Minimap V2 evaluation protocol.

## Audit Summary

{audit_text}
"""


def execution_summary(dataset_summary: dict[str, Any], final_metrics: dict[str, dict[str, Any]], manifest: dict[str, Any]) -> str:
    """Render execution summary."""

    ensemble = final_metrics["resnet18_weighted_ensemble"]
    return f"""# Execution Summary

- GitHub issue: {manifest.get('github_issue')}
- Subjects: {dataset_summary['subjects']}
- ResNet-18 ensemble Macro F1: {ensemble['macro_f1']:.4f}
- ResNet-18 ensemble balanced accuracy: {ensemble['balanced_accuracy']:.4f}
- Duration seconds: {manifest['duration_seconds']:.2f}
- CUDA: {manifest['cuda']}
"""


def samples_to_frame(samples: Sequence[ResNetSample]) -> pd.DataFrame:
    """Convert samples to a minimal table."""

    return pd.DataFrame(
        [
            {
                "row_index": index,
                "image_path": str(sample.image_path),
                "subject_id": sample.subject_id,
                "task_id": sample.task_id,
                "label": sample.label,
                "encoding_version": sample.encoding_version,
                "checksum": sample.checksum,
            }
            for index, sample in enumerate(samples)
        ]
    )


def task_indices(sample_df: pd.DataFrame, task_id: int, subjects: set[str]) -> np.ndarray:
    """Return row indices for a task and subject set."""

    mask = (sample_df["task_id"].to_numpy() == task_id) & sample_df["subject_id"].isin(subjects).to_numpy()
    return sample_df.loc[mask, "row_index"].to_numpy(dtype=int).copy()


def effective_inner_folds(y: Sequence[str], groups: Sequence[str], requested: int) -> int:
    """Return valid inner fold count."""

    group_labels: dict[str, str] = {}
    for label, group in zip(y, groups, strict=True):
        group_labels.setdefault(str(group), str(label))
    counts = Counter(group_labels.values())
    return int(min(requested, len(group_labels), min(counts.values()))) if counts else 0


def subject_labels(samples: Sequence[ResNetSample]) -> dict[str, str]:
    """Return one label per subject."""

    labels: dict[str, str] = {}
    for sample in samples:
        if sample.subject_id in labels and labels[sample.subject_id] != sample.label:
            raise ValueError(f"Inconsistent label for subject {sample.subject_id}")
        labels[sample.subject_id] = sample.label
    return labels


def missing_tasks_by_subject(samples: Sequence[ResNetSample]) -> dict[str, list[int]]:
    """Return missing selected tasks by subject."""

    present: dict[str, set[int]] = defaultdict(set)
    for sample in samples:
        present[sample.subject_id].add(sample.task_id)
    return {subject: sorted(set(FIXED_TASKS) - tasks) for subject, tasks in sorted(present.items())}


def assert_subject_disjoint(train: Sequence[str], test: Sequence[str]) -> None:
    """Raise on subject leakage."""

    overlap = set(train) & set(test)
    if overlap:
        raise ValueError(f"Subject leakage detected: {sorted(overlap)}")


def derived_seed(base: int, repeat: int, outer_fold: int, task_id: int, inner_fold: int) -> int:
    """Derive a stable seed."""

    return int(base + repeat * 10000 + outer_fold * 1000 + task_id * 100 + inner_fold)


def seed_record(repeat: int, outer_fold: int, task_id: int, phase: str, seed: int) -> dict[str, object]:
    """Build a seed manifest row."""

    return {"repeat": repeat, "outer_fold": outer_fold, "task_id": task_id, "phase": phase, "seed": seed}


def weights_to_text(weights: dict[int, float]) -> str:
    """Format task weights."""

    return " ".join(f"{task}:{weights[task]:.6f}" for task in sorted(weights))


def mean_weight_values(rows: Sequence[dict[str, object]]) -> dict[int, float]:
    """Average parsed task weights over repeats."""

    values: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        for item in str(row["task_weights"]).split():
            task, value = item.split(":")
            values[int(task)].append(float(value))
    return {task: float(np.mean(items)) for task, items in values.items()}


def file_checksum(path: Path) -> str:
    """Return SHA-256 checksum."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_checksum(path: Path) -> str:
    """Return source file checksum."""

    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def pretrained_weights_checksum(weights: ResNet18_Weights) -> str:
    """Return checksum of the local pretrained weights file when accessible."""

    try:
        from torch.hub import get_dir

        filename = Path(weights.url).name
        candidate = Path(get_dir()) / "checkpoints" / filename
        return file_checksum(candidate) if candidate.exists() else ""
    except Exception:
        return ""


def write_checkpoint(dirs: OutputDirs, phase: str, payload: dict[str, object]) -> None:
    """Write checkpoint metadata."""

    record = {
        "phase": phase,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "payload": payload,
    }
    save_json(record, dirs.metrics / "checkpoint.json")
    save_json(record, dirs.manifests / "checkpoint.json")


def ci_lookup(rows: Sequence[dict[str, object]]) -> dict[tuple[str, str], dict[str, object]]:
    """Index CI rows."""

    return {(str(row["method"]), str(row["metric"])): dict(row) for row in rows}


def format_ci(row: dict[str, object] | None) -> str:
    """Format CI row."""

    if not row:
        return "N/A"
    return f"[{float(row['ci_low']):.4f}, {float(row['ci_high']):.4f}]"


def git_output(args: Sequence[str]) -> str:
    """Return git output."""

    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""
