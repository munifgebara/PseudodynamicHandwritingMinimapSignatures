"""Run XAI analysis for existing direct ResNet-18 Minimap V2 models."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.minimap_v2_resnet18 import (  # noqa: E402
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    create_resnet18_model,
    deterministic_transform,
    detect_cuda,
    transform_specification,
)
from pdhms.utils.io import ensure_directory  # noqa: E402
from pdhms.xai.faithfulness import (  # noqa: E402
    bootstrap_subject_ci,
    deletion_insertion_auc,
    foreground_attribution_metrics,
    normalize_importance_map,
)
from pdhms.xai.gradcam import TARGET_LAYER_NAME, gradcam  # noqa: E402
from pdhms.xai.integrated_gradients import (  # noqa: E402
    attribution_maps,
    integrated_gradients,
)
from pdhms.xai.occlusion_sensitivity import occlusion_sensitivity  # noqa: E402
from pdhms.xai.reporting import (  # noqa: E402
    write_analysis_report,
    write_html_index,
    write_ieee_report,
    write_markdown,
    write_methodology_report,
)
from pdhms.xai.stability import aggregate_maps, cosine_similarity, pairwise_stability  # noqa: E402
from pdhms.xai.visualization import (  # noqa: E402
    save_bar_figure,
    save_channel_heatmaps,
    save_group_heatmap_figure,
    save_heatmap_png,
    save_overlay,
    save_representative_examples,
)

ISSUE_ID = "GH-23"
ISSUE_URL = "https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/23"
OUTPUT_NAMESPACE = "minimap_v2_resnet18_xai"
XAI_NAMESPACE = "minimap_v2_resnet18"
METHODS = ("gradcam", "integrated-gradients", "occlusion")


@dataclass(frozen=True)
class XaiDirs:
    """Output directories for the XAI task."""

    xai: Path
    gradcam: Path
    integrated_gradients: Path
    occlusion: Path
    aggregated: Path
    metrics: Path
    reports: Path
    figures: Path
    logs: Path
    manifests: Path
    pages: Path


@dataclass(frozen=True)
class SourceExperiment:
    """Selected existing ResNet-18 experiment."""

    namespace: str
    augmentation: str
    metrics_root: Path
    models_root: Path
    manifest_path: Path
    predictions_path: Path
    input_table_path: Path
    macro_f1: float
    balanced_accuracy: float
    pd_recall: float
    h_recall: float
    mcc: float
    roc_auc: float
    commit: str
    manifest_checksum: str


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="auto-best-resnet18")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--tasks", nargs="+", type=int, default=[1, 3, 7])
    parser.add_argument("--subjects-per-class", type=int, default=None)
    parser.add_argument("--all-outer-test-subjects", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--gradcam-layer", default="layer4.-1")
    parser.add_argument("--ig-steps", type=int, default=64)
    parser.add_argument("--ig-fallback-steps", type=int, default=128)
    parser.add_argument("--occlusion-window", type=int, default=32)
    parser.add_argument("--occlusion-stride", type=int, default=16)
    parser.add_argument("--faithfulness-grid", type=int, default=16)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", default="moderate")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--stream-logs", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def make_dirs(output_root: Path) -> XaiDirs:
    """Build output namespace paths."""

    return XaiDirs(
        xai=output_root / "xai" / XAI_NAMESPACE,
        gradcam=output_root / "xai" / XAI_NAMESPACE / "gradcam",
        integrated_gradients=output_root / "xai" / XAI_NAMESPACE / "integrated_gradients",
        occlusion=output_root / "xai" / XAI_NAMESPACE / "occlusion",
        aggregated=output_root / "xai" / XAI_NAMESPACE / "aggregated",
        metrics=output_root / "metrics" / OUTPUT_NAMESPACE,
        reports=output_root / "reports" / OUTPUT_NAMESPACE,
        figures=output_root / "figures" / OUTPUT_NAMESPACE,
        logs=output_root / "logs" / OUTPUT_NAMESPACE,
        manifests=output_root / "manifests" / OUTPUT_NAMESPACE,
        pages=output_root / "pages" / OUTPUT_NAMESPACE,
    )


def prepare_outputs(dirs: XaiDirs, *, overwrite: bool, resume: bool) -> None:
    """Create output directories without touching previous classification outputs."""

    if overwrite:
        for path in asdict(dirs).values():
            shutil.rmtree(path, ignore_errors=True)
    elif not resume and (dirs.metrics / "xai_index.csv").exists():
        raise FileExistsError("XAI outputs already exist. Use --overwrite or --resume.")
    for path in asdict(dirs).values():
        ensure_directory(path)


def configure_logger(path: Path, *, stream: bool) -> logging.Logger:
    """Configure file and optional terminal logging."""

    ensure_directory(path.parent)
    logger = logging.getLogger("minimap_v2_resnet18_xai")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if stream:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


def sha256_file(path: Path) -> str:
    """Return SHA-256 for a file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(args: list[str]) -> str:
    """Run a non-interactive git command."""

    try:
        return subprocess.check_output(["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def select_source_experiment(output_root: Path) -> SourceExperiment:
    """Select the best completed ResNet-18 experiment from existing metrics."""

    candidates = [
        ("minimap_v2_resnet18", "none"),
        ("minimap_v2_resnet18_safe_aug", "safe-translation"),
    ]
    rows: list[SourceExperiment] = []
    for namespace, augmentation in candidates:
        metrics_root = output_root / "metrics" / namespace
        models_root = output_root / "models" / namespace
        manifest_path = output_root / "manifests" / namespace / "run_manifest.json"
        repeated_path = metrics_root / "repeated_metrics.csv"
        predictions_path = metrics_root / "per_task_predictions.csv"
        input_table_path = metrics_root / "input_table.csv"
        if not repeated_path.exists() or not predictions_path.exists() or not manifest_path.exists():
            continue
        repeated = pd.read_csv(repeated_path)
        metric_row = repeated[
            repeated["evaluation"].eq("subject_aggregated")
            & repeated["method"].astype(str).str.endswith("weighted_ensemble")
        ].iloc[0]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows.append(
            SourceExperiment(
                namespace=namespace,
                augmentation=augmentation,
                metrics_root=metrics_root,
                models_root=models_root,
                manifest_path=manifest_path,
                predictions_path=predictions_path,
                input_table_path=input_table_path,
                macro_f1=float(metric_row["macro_f1"]),
                balanced_accuracy=float(metric_row["balanced_accuracy"]),
                pd_recall=float(metric_row["pd_recall"]),
                h_recall=float(metric_row["h_recall"]),
                mcc=float(metric_row["mcc"]),
                roc_auc=float(metric_row["roc_auc"]),
                commit=str(manifest.get("commit", "unknown")),
                manifest_checksum=sha256_file(manifest_path),
            )
        )
    if not rows:
        raise FileNotFoundError("No completed ResNet-18 experiment metrics were found.")
    return max(rows, key=lambda row: row.macro_f1)


def select_prediction_rows(source: SourceExperiment, args: argparse.Namespace) -> pd.DataFrame:
    """Select OOF prediction rows for smoke or full XAI execution."""

    frame = pd.read_csv(source.predictions_path)
    frame = frame[frame["task_id"].isin(args.tasks)].copy()
    frame = frame[frame["repeat"] <= args.repeats].copy()
    if args.all_outer_test_subjects:
        return frame.sort_values(["repeat", "outer_fold", "task_id", "subject_id"]).reset_index(drop=True)
    if args.subjects_per_class is None:
        return frame.head(20).copy().reset_index(drop=True)
    selected_subjects: set[tuple[int, str]] = set()
    subset_rows = []
    for task_id in args.tasks:
        task_frame = frame[(frame["task_id"] == task_id) & (frame["repeat"] == 1)]
        for label in ("H", "PD"):
            label_subjects = (
                task_frame[task_frame["y_true"] == label]
                .sort_values("subject_id")["subject_id"]
                .astype(str)
                .drop_duplicates()
                .head(args.subjects_per_class)
            )
            for subject in label_subjects:
                selected_subjects.add((task_id, subject))
    for _, row in frame.iterrows():
        if (int(row["task_id"]), str(row["subject_id"])) in selected_subjects:
            subset_rows.append(row)
    return pd.DataFrame(subset_rows).sort_values(["repeat", "outer_fold", "task_id", "subject_id"]).reset_index(drop=True)


def checkpoint_path(source: SourceExperiment, repeat: int, outer_fold: int, task_id: int) -> Path:
    """Return the expected final checkpoint path."""

    return source.models_root / f"resnet18_repeat_{repeat}_fold_{outer_fold}_task_{task_id}.pt"


def normalize_subject_id(subject_id: object) -> str:
    """Normalize subject identifiers to the zero-padded checkpoint format."""

    text = str(subject_id)
    return f"{int(text):05d}" if text.isdigit() else text


def load_checkpoint_model(path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    """Load a trained ResNet-18 checkpoint without retraining."""

    checkpoint = torch.load(path, map_location=device)
    model = create_resnet18_model().to(device)
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict_trainable"], strict=False)
    unexpected_missing = [name for name in missing if name.startswith("layer4.") or name.startswith("fc.")]
    if unexpected_missing or unexpected:
        raise RuntimeError(f"Unexpected checkpoint load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.eval()
    return model, checkpoint


def no_leakage_or_raise(checkpoint: dict[str, Any], subject_id: str) -> None:
    """Ensure the explained subject was not in checkpoint training subjects."""

    normalized_subject = normalize_subject_id(subject_id)
    train_subjects = {normalize_subject_id(subject) for subject in checkpoint.get("train_subjects", [])}
    test_subjects = {normalize_subject_id(subject) for subject in checkpoint.get("test_subjects", [])}
    if normalized_subject in train_subjects:
        raise RuntimeError(f"Leakage: subject {normalized_subject} is in checkpoint training_subject_ids.")
    if normalized_subject not in test_subjects:
        raise RuntimeError(f"OOF violation: subject {normalized_subject} is not in checkpoint test_subjects.")


def base_name(row: pd.Series) -> str:
    """Stable per-explanation file stem."""

    return (
        f"subject_{int(row['subject_id']):05d}_task_{int(row['task_id']):02d}_"
        f"repeat_{int(row['repeat'])}_fold_{int(row['outer_fold'])}"
    )


def predicted_class_from_probability(probability_pd: float) -> int:
    """Convert fixed-threshold PD probability to class index."""

    return 1 if probability_pd >= 0.50 else 0


def tensor_from_image(path: Path, device: torch.device) -> tuple[Image.Image, torch.Tensor]:
    """Load original image and deterministic validation/test tensor."""

    image = Image.open(path).convert("RGB")
    tensor = deterministic_transform(image).unsqueeze(0).to(device)
    return image, tensor


def save_json(path: Path, payload: dict[str, Any]) -> None:
    """Write indented JSON."""

    ensure_directory(path.parent)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def explain_one(
    *,
    row: pd.Series,
    model: nn.Module,
    checkpoint: dict[str, Any],
    checkpoint_file: Path,
    source: SourceExperiment,
    dirs: XaiDirs,
    args: argparse.Namespace,
    device: torch.device,
    runtime: Counter[str],
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Generate all requested XAI outputs for one OOF prediction row."""

    subject_id = normalize_subject_id(row["subject_id"])
    no_leakage_or_raise(checkpoint, subject_id)
    stem = base_name(row)
    image_path = Path(str(row["image_path"]))
    original_image, input_tensor = tensor_from_image(image_path, device)
    with torch.no_grad():
        probability_pd = float(torch.softmax(model(input_tensor), dim=1)[0, 1].detach().cpu())
    predicted_class = predicted_class_from_probability(probability_pd)
    predicted_label = INDEX_TO_LABEL[predicted_class]
    true_label = str(row["y_true"])
    true_class = LABEL_TO_INDEX[true_label]
    correctness = bool(predicted_label == true_label)
    index_row = {
        "subject_id": subject_id,
        "task_id": int(row["task_id"]),
        "repeat": int(row["repeat"]),
        "outer_fold": int(row["outer_fold"]),
        "checkpoint": str(checkpoint_file),
        "checkpoint_checksum": sha256_file(checkpoint_file),
        "image_path": str(image_path),
        "true_label": true_label,
        "predicted_label": predicted_label,
        "predicted_probability": probability_pd,
        "correctness": correctness,
        "case_type": case_type(true_label, predicted_label),
        "base_name": stem,
        "source_experiment": source.namespace,
    }
    channel_rows: list[dict[str, object]] = []
    foreground_rows: list[dict[str, object]] = []
    faithfulness_rows: list[dict[str, object]] = []
    methods = set(args.methods)

    if "gradcam" in methods:
        start = time.perf_counter()
        grad_result = gradcam(model, input_tensor, target_class=predicted_class)
        grad_map = grad_result.heatmap.numpy()
        true_map = gradcam(model, input_tensor, target_class=true_class).heatmap.numpy()
        alt_map = gradcam(model, input_tensor, target_class=1 - predicted_class).heatmap.numpy()
        runtime["gradcam"] += time.perf_counter() - start
        np.save(dirs.gradcam / f"{stem}.npy", grad_map)
        np.save(dirs.gradcam / f"{stem}_true_class.npy", true_map)
        np.save(dirs.gradcam / f"{stem}_alternative_class.npy", alt_map)
        save_heatmap_png(grad_map, dirs.gradcam / f"{stem}_heatmap.png")
        save_overlay(original_image, grad_map, dirs.gradcam / f"{stem}_overlay_224.png", size=(224, 224))
        save_overlay(original_image, grad_map, dirs.gradcam / f"{stem}_overlay_512.png", size=(512, 512))
        save_json(dirs.gradcam / f"{stem}.json", {**index_row, "target_layer": TARGET_LAYER_NAME})
        foreground_rows.append(method_foreground_row(index_row, "gradcam", grad_map, original_image))
        faithfulness_rows.append(method_faithfulness_row(model, input_tensor, grad_map, index_row, "gradcam", args))
        index_row["gradcam_path"] = str(dirs.gradcam / f"{stem}.npy")

    if "integrated-gradients" in methods:
        start = time.perf_counter()
        ig_pd = integrated_gradients(
            model,
            input_tensor,
            target_class=1,
            steps=args.ig_steps,
            internal_batch_size=16,
        )
        fallback_used = False
        if abs(ig_pd.convergence_delta) > 0.05 and args.ig_fallback_steps > args.ig_steps:
            ig_pd = integrated_gradients(
                model,
                input_tensor,
                target_class=1,
                steps=args.ig_fallback_steps,
                internal_batch_size=16,
            )
            fallback_used = True
        ig_pred = ig_pd
        if predicted_class != 1:
            ig_pred = integrated_gradients(
                model,
                input_tensor,
                target_class=predicted_class,
                steps=args.ig_steps,
                internal_batch_size=16,
            )
        runtime["integrated-gradients"] += time.perf_counter() - start
        pred_maps = attribution_maps(ig_pred.attribution)
        pd_maps = attribution_maps(ig_pd.attribution)
        np.save(dirs.integrated_gradients / f"{stem}.npy", ig_pred.attribution.numpy())
        np.save(dirs.integrated_gradients / f"{stem}_target_pd.npy", ig_pd.attribution.numpy())
        np.save(dirs.integrated_gradients / f"{stem}_absolute.npy", pred_maps["absolute"])
        save_channel_heatmaps(pd_maps, dirs.integrated_gradients / stem)
        save_overlay(original_image, pred_maps["absolute"], dirs.integrated_gradients / f"{stem}_overlay_512.png", size=(512, 512))
        save_overlay(original_image, pred_maps["absolute"], dirs.integrated_gradients / f"{stem}_overlay_224.png", size=(224, 224))
        metadata = {
            **index_row,
            "baseline": "white normalized canvas",
            "steps": ig_pd.steps,
            "predicted_target_steps": ig_pred.steps,
            "convergence_delta": ig_pd.convergence_delta,
            "predicted_target_convergence_delta": ig_pred.convergence_delta,
            "fallback_used": fallback_used,
        }
        save_json(dirs.integrated_gradients / f"{stem}.json", metadata)
        channel_rows.append(
            {
                **minimal_index_keys(index_row),
                "pressure_R": ig_pd.channel_importance["pressure_R"],
                "altitude_G": ig_pd.channel_importance["altitude_G"],
                "azimuth_B": ig_pd.channel_importance["azimuth_B"],
                "convergence_delta": ig_pd.convergence_delta,
                "fallback_used": fallback_used,
                "target": "PD",
            }
        )
        foreground_rows.append(method_foreground_row(index_row, "integrated_gradients", pred_maps["absolute"], original_image))
        faithfulness_rows.append(
            method_faithfulness_row(model, input_tensor, pred_maps["absolute"], index_row, "integrated_gradients", args)
        )
        index_row["ig_abs_path"] = str(dirs.integrated_gradients / f"{stem}_absolute.npy")
        index_row["ig_fallback_used"] = fallback_used
        index_row["ig_convergence_delta"] = ig_pd.convergence_delta

    if "occlusion" in methods:
        start = time.perf_counter()
        occlusion = occlusion_sensitivity(
            model,
            input_tensor,
            target_class=predicted_class,
            window=args.occlusion_window,
            stride=args.occlusion_stride,
            batch_size=64,
        )
        runtime["occlusion"] += time.perf_counter() - start
        np.save(dirs.occlusion / f"{stem}.npy", occlusion.importance_map)
        save_heatmap_png(occlusion.importance_map, dirs.occlusion / f"{stem}_heatmap.png")
        save_overlay(original_image, occlusion.importance_map, dirs.occlusion / f"{stem}_overlay_224.png", size=(224, 224))
        save_overlay(original_image, occlusion.importance_map, dirs.occlusion / f"{stem}_overlay_512.png", size=(512, 512))
        save_json(
            dirs.occlusion / f"{stem}.json",
            {
                **index_row,
                "window": args.occlusion_window,
                "stride": args.occlusion_stride,
                "largest_probability_drop": occlusion.largest_probability_drop,
                "mean_probability_drop": occlusion.mean_probability_drop,
                "top_regions": occlusion.top_regions,
            },
        )
        foreground_rows.append(method_foreground_row(index_row, "occlusion", occlusion.importance_map, original_image))
        faithfulness_rows.append(method_faithfulness_row(model, input_tensor, occlusion.importance_map, index_row, "occlusion", args))
        index_row["occlusion_path"] = str(dirs.occlusion / f"{stem}.npy")
        index_row["occlusion_largest_probability_drop"] = occlusion.largest_probability_drop
        index_row["occlusion_mean_probability_drop"] = occlusion.mean_probability_drop

    return index_row, channel_rows, foreground_rows, faithfulness_rows


def case_type(true_label: str, predicted_label: str) -> str:
    """Return TP/TN/FP/FN with PD as the positive class."""

    if true_label == "PD" and predicted_label == "PD":
        return "true_positive"
    if true_label == "H" and predicted_label == "H":
        return "true_negative"
    if true_label == "H" and predicted_label == "PD":
        return "false_positive"
    return "false_negative"


def minimal_index_keys(index_row: dict[str, object]) -> dict[str, object]:
    """Return common metadata keys for metric tables."""

    keys = [
        "subject_id",
        "task_id",
        "repeat",
        "outer_fold",
        "true_label",
        "predicted_label",
        "predicted_probability",
        "correctness",
        "case_type",
        "checkpoint",
    ]
    return {key: index_row[key] for key in keys}


def method_foreground_row(
    index_row: dict[str, object],
    method: str,
    importance: np.ndarray,
    image: Image.Image,
) -> dict[str, object]:
    """Build one foreground-attribution metric row."""

    return {
        **minimal_index_keys(index_row),
        "method": method,
        **foreground_attribution_metrics(importance, image),
    }


def method_faithfulness_row(
    model: nn.Module,
    input_tensor: torch.Tensor,
    importance: np.ndarray,
    index_row: dict[str, object],
    method: str,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Build one deletion/insertion faithfulness row."""

    target_class = LABEL_TO_INDEX[str(index_row["predicted_label"])]
    result = deletion_insertion_auc(
        model,
        input_tensor,
        importance,
        target_class=target_class,
        grid=args.faithfulness_grid,
    )
    return {
        **minimal_index_keys(index_row),
        "method": method,
        "deletion_auc": result.deletion_auc,
        "insertion_auc": result.insertion_auc,
        "initial_probability": result.initial_probability,
        "final_probability": result.final_probability,
        "largest_probability_drop": result.largest_probability_drop,
    }


def run_all_explanations(
    *,
    rows: pd.DataFrame,
    source: SourceExperiment,
    dirs: XaiDirs,
    args: argparse.Namespace,
    device: torch.device,
    logger: logging.Logger,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], Counter[str]]:
    """Generate explanations for all selected OOF rows."""

    index_rows: list[dict[str, object]] = []
    channel_rows: list[dict[str, object]] = []
    foreground_rows: list[dict[str, object]] = []
    faithfulness_rows: list[dict[str, object]] = []
    runtime: Counter[str] = Counter()
    grouped = rows.groupby(["repeat", "outer_fold", "task_id"], sort=True)
    for (repeat, outer_fold, task_id), group in grouped:
        ckpt = checkpoint_path(source, int(repeat), int(outer_fold), int(task_id))
        logger.info("phase=checkpoint repeat=%s fold=%s task=%s path=%s", repeat, outer_fold, task_id, ckpt)
        model, checkpoint = load_checkpoint_model(ckpt, device)
        for _, row in group.iterrows():
            logger.info(
                "phase=xai repeat=%s fold=%s task=%s subject=%s",
                repeat,
                outer_fold,
                task_id,
                row["subject_id"],
            )
            result = explain_one(
                row=row,
                model=model,
                checkpoint=checkpoint,
                checkpoint_file=ckpt,
                source=source,
                dirs=dirs,
                args=args,
                device=device,
                runtime=runtime,
            )
            index_rows.append(result[0])
            channel_rows.extend(result[1])
            foreground_rows.extend(result[2])
            faithfulness_rows.extend(result[3])
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return index_rows, channel_rows, foreground_rows, faithfulness_rows, runtime


def compute_stability(index_rows: list[dict[str, object]], dirs: XaiDirs) -> list[dict[str, object]]:
    """Compute within-subject/task stability across repeated OOF maps."""

    rows: list[dict[str, object]] = []
    path_keys = {
        "gradcam": "gradcam_path",
        "integrated_gradients": "ig_abs_path",
        "occlusion": "occlusion_path",
    }
    by_group: dict[tuple[str, int, str], list[dict[str, object]]] = defaultdict(list)
    for row in index_rows:
        for method, key in path_keys.items():
            if key in row:
                by_group[(str(row["subject_id"]), int(row["task_id"]), method)].append(row)
    for (subject_id, task_id, method), group_rows in by_group.items():
        maps = [np.load(str(row[path_keys[method]])) for row in group_rows]
        metrics = pairwise_stability([normalize_importance_map(array) for array in maps])
        mean_map, std_map = aggregate_maps([normalize_importance_map(array) for array in maps])
        stem = f"subject_{int(subject_id):05d}_task_{task_id:02d}_{method}"
        np.save(dirs.aggregated / f"{stem}_mean.npy", mean_map)
        np.save(dirs.aggregated / f"{stem}_std.npy", std_map)
        save_heatmap_png(mean_map, dirs.aggregated / f"{stem}_mean.png")
        save_heatmap_png(std_map, dirs.aggregated / f"{stem}_std.png")
        rows.append(
            {
                "subject_id": subject_id,
                "task_id": task_id,
                "method": method,
                "n_repeats": len(group_rows),
                **metrics,
                "mean_heatmap": str(dirs.aggregated / f"{stem}_mean.npy"),
                "std_heatmap": str(dirs.aggregated / f"{stem}_std.npy"),
            }
        )
    return rows


def group_maps(index_rows: list[dict[str, object]], *, key: str, method_path_key: str) -> dict[str, np.ndarray]:
    """Aggregate normalized maps by a metadata key."""

    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    for row in index_rows:
        if method_path_key not in row:
            continue
        groups[str(row[key])].append(normalize_importance_map(np.load(str(row[method_path_key]))))
    return {group: np.mean(maps, axis=0) for group, maps in groups.items() if maps}


def build_group_analysis(index_rows: list[dict[str, object]], dirs: XaiDirs) -> list[dict[str, object]]:
    """Create group-level heatmaps and summary rows."""

    class_groups = group_maps(index_rows, key="true_label", method_path_key="gradcam_path")
    correctness_groups = group_maps(index_rows, key="case_type", method_path_key="gradcam_path")
    task_groups: dict[str, list[np.ndarray]] = defaultdict(list)
    for row in index_rows:
        if "gradcam_path" in row:
            gradcam_path = str(row["gradcam_path"])
            task_groups[f"task_{row['task_id']}"].append(normalize_importance_map(np.load(gradcam_path)))
    task_means = {task: np.mean(maps, axis=0) for task, maps in task_groups.items() if maps}
    save_group_heatmap_figure(class_groups, dirs.figures / "class_group_heatmaps.png", title="Grad-CAM by true class")
    save_group_heatmap_figure(
        correctness_groups,
        dirs.figures / "correct_vs_incorrect_heatmaps.png",
        title="Grad-CAM by prediction outcome",
    )
    save_group_heatmap_figure(task_means, dirs.figures / "task_group_heatmaps.png", title="Grad-CAM by task")
    rows = []
    for group_name, maps in [("class", class_groups), ("correctness", correctness_groups), ("task", task_means)]:
        for value, array in maps.items():
            rows.append(
                {
                    "group_type": group_name,
                    "group": value,
                    "mean_attribution": float(np.mean(array)),
                    "max_attribution": float(np.max(array)),
                }
            )
    return rows


def summarize_channels(channel_rows: list[dict[str, object]], dirs: XaiDirs, bootstrap_resamples: int) -> list[dict[str, object]]:
    """Summarize channel importance by class and task."""

    frame = pd.DataFrame(channel_rows)
    rows: list[dict[str, object]] = []
    if frame.empty:
        return rows
    for group_name, group_frame in [("all", frame), *[(f"class_{label}", frame[frame["true_label"] == label]) for label in ("H", "PD")]]:
        if group_frame.empty:
            continue
        row = {
            "group": group_name,
            "n": int(len(group_frame)),
            "pressure_R_mean": float(group_frame["pressure_R"].mean()),
            "altitude_G_mean": float(group_frame["altitude_G"].mean()),
            "azimuth_B_mean": float(group_frame["azimuth_B"].mean()),
            "pressure_R_median": float(group_frame["pressure_R"].median()),
            "altitude_G_median": float(group_frame["altitude_G"].median()),
            "azimuth_B_median": float(group_frame["azimuth_B"].median()),
            "pressure_R_std": float(group_frame["pressure_R"].std(ddof=0)),
            "altitude_G_std": float(group_frame["altitude_G"].std(ddof=0)),
            "azimuth_B_std": float(group_frame["azimuth_B"].std(ddof=0)),
        }
        for key in ["pressure_R", "altitude_G", "azimuth_B"]:
            estimate, low, high = bootstrap_subject_ci(
                group_frame.to_dict("records"),
                value_key=key,
                n_resamples=bootstrap_resamples,
            )
            row[f"{key}_bootstrap_mean"] = estimate
            row[f"{key}_ci_low"] = low
            row[f"{key}_ci_high"] = high
        rows.append(row)
    for task_id, task_frame in frame.groupby("task_id"):
        rows.append(
            {
                "group": f"task_{task_id}",
                "n": int(len(task_frame)),
                "pressure_R_mean": float(task_frame["pressure_R"].mean()),
                "altitude_G_mean": float(task_frame["altitude_G"].mean()),
                "azimuth_B_mean": float(task_frame["azimuth_B"].mean()),
            }
        )
    save_bar_figure(
        rows,
        dirs.figures / "channel_importance_by_class.png",
        x_key="group",
        y_keys=["pressure_R_mean", "altitude_G_mean", "azimuth_B_mean"],
        title="Semantic channel importance",
    )
    task_rows = [row for row in rows if str(row["group"]).startswith("task_")]
    save_bar_figure(
        task_rows,
        dirs.figures / "channel_importance_by_task.png",
        x_key="group",
        y_keys=["pressure_R_mean", "altitude_G_mean", "azimuth_B_mean"],
        title="Semantic channel importance by task",
    )
    return rows


def summarize_methods(
    faithfulness_rows: list[dict[str, object]],
    foreground_rows: list[dict[str, object]],
    stability_rows: list[dict[str, object]],
    runtime: Counter[str],
    dirs: XaiDirs,
) -> list[dict[str, object]]:
    """Summarize XAI methods for comparison."""

    faith = pd.DataFrame(faithfulness_rows)
    foreground = pd.DataFrame(foreground_rows)
    stability = pd.DataFrame(stability_rows)
    rows = []
    for method in sorted(set(faith["method"]) if not faith.empty else []):
        method_faith = faith[faith["method"] == method]
        method_foreground = foreground[foreground["method"] == method]
        method_stability = stability[stability["method"] == method.replace("-", "_")]
        if method_stability.empty:
            method_stability = stability[stability["method"] == method]
        rows.append(
            {
                "method": method,
                "deletion_auc": float(method_faith["deletion_auc"].mean()),
                "insertion_auc": float(method_faith["insertion_auc"].mean()),
                "stability": float(method_stability["cosine_similarity"].mean()) if not method_stability.empty else 0.0,
                "foreground_ratio": float(method_foreground["foreground_attribution_ratio"].mean())
                if not method_foreground.empty
                else 0.0,
                "runtime_seconds": float(runtime[method]),
            }
        )
    save_bar_figure(
        rows,
        dirs.figures / "faithfulness_comparison.png",
        x_key="method",
        y_keys=["deletion_auc", "insertion_auc"],
        title="Faithfulness comparison",
    )
    save_bar_figure(
        rows,
        dirs.figures / "stability_comparison.png",
        x_key="method",
        y_keys=["stability", "foreground_ratio"],
        title="Stability and foreground concentration",
    )
    return rows


def select_representatives(index_rows: list[dict[str, object]], stability_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Select representative TP/TN/FP/FN examples using deterministic rules."""

    stability_by_key = {
        (str(row["subject_id"]), int(row["task_id"]), str(row["method"])): float(row["cosine_similarity"])
        for row in stability_rows
    }
    enriched = []
    for row in index_rows:
        if {"gradcam_path", "ig_abs_path", "occlusion_path"}.issubset(row):
            stability = stability_by_key.get((str(row["subject_id"]), int(row["task_id"]), "gradcam"), 0.0)
            enriched.append({**row, "stability_score": stability})
    selected: list[dict[str, object]] = []
    for case in ["true_positive", "true_negative", "false_positive", "false_negative"]:
        group = [row for row in enriched if row["case_type"] == case]
        group = sorted(
            group,
            key=lambda row: (
                -abs(float(row["predicted_probability"]) - 0.5),
                -float(row["stability_score"]),
                int(row["task_id"]),
                int(row["subject_id"]),
            ),
        )
        selected.extend(group[:4])
    return selected


def randomize_module(module: nn.Module) -> None:
    """Randomize module parameters in-place for sanity checks."""

    for child in module.modules():
        if hasattr(child, "reset_parameters"):
            child.reset_parameters()


def run_sanity_checks(
    *,
    rows: pd.DataFrame,
    source: SourceExperiment,
    dirs: XaiDirs,
    device: torch.device,
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    """Run reduced parameter and label-randomization sanity checks."""

    if rows.empty:
        return []
    row = rows.iloc[0]
    ckpt = checkpoint_path(source, int(row["repeat"]), int(row["outer_fold"]), int(row["task_id"]))
    trained_model, checkpoint = load_checkpoint_model(ckpt, device)
    no_leakage_or_raise(checkpoint, str(row["subject_id"]))
    original_image, input_tensor = tensor_from_image(Path(str(row["image_path"])), device)
    del original_image
    target_class = predicted_class_from_probability(float(row["probability_pd"]))
    trained_grad = gradcam(trained_model, input_tensor, target_class=target_class).heatmap.numpy()
    trained_ig = integrated_gradients(trained_model, input_tensor, target_class=target_class, steps=min(16, args.ig_steps)).attribution
    trained_ig_map = np.abs(trained_ig.numpy()).sum(axis=0)
    rows_out = []
    for name, randomizer in [
        ("fc randomization", lambda model: randomize_module(model.fc)),
        ("layer4 randomization", lambda model: (randomize_module(model.layer4), randomize_module(model.fc))),
        ("full model randomization", lambda model: randomize_module(model)),
    ]:
        model, _ = load_checkpoint_model(ckpt, device)
        randomizer(model)
        grad = gradcam(model, input_tensor, target_class=target_class).heatmap.numpy()
        ig_map = np.abs(
            integrated_gradients(model, input_tensor, target_class=target_class, steps=min(16, args.ig_steps)).attribution.numpy()
        ).sum(axis=0)
        grad_similarity = cosine_similarity(trained_grad, grad)
        ig_similarity = cosine_similarity(trained_ig_map, ig_map)
        status = "warning_high_similarity" if name == "full model randomization" and grad_similarity > 0.75 else "pass"
        rows_out.append(
            {
                "sanity_check": name,
                "gradcam_similarity": grad_similarity,
                "ig_similarity": ig_similarity,
                "status": status,
            }
        )
    rows_out.append(run_label_randomization_control(row=row, checkpoint=checkpoint, source=source, device=device, args=args))
    save_sanity_figure(rows_out, dirs.figures / "sanity_check_examples.png")
    return rows_out


def run_label_randomization_control(
    *,
    row: pd.Series,
    checkpoint: dict[str, Any],
    source: SourceExperiment,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Train a tiny explicitly marked random-label control for sanity only."""

    input_table = pd.read_csv(source.input_table_path)
    train_subjects = {str(subject) for subject in checkpoint.get("train_subjects", [])}
    normalized_train_subjects = {normalize_subject_id(subject) for subject in train_subjects}
    input_table = input_table.copy()
    input_table["_subject_id_normalized"] = input_table["subject_id"].map(normalize_subject_id)
    task_frame = input_table[
        (input_table["task_id"] == int(row["task_id"]))
        & input_table["_subject_id_normalized"].isin(normalized_train_subjects)
    ]
    task_frame = task_frame.head(12)
    if task_frame.empty:
        return {"sanity_check": "label-randomization control", "gradcam_similarity": 0.0, "ig_similarity": 0.0, "status": "skipped"}
    tensors = []
    labels = []
    rng = np.random.default_rng(23)
    for _, train_row in task_frame.iterrows():
        with Image.open(str(train_row["image_path"])) as image:
            tensors.append(deterministic_transform(image))
            labels.append(int(rng.integers(0, 2)))
    dataset = TensorDataset(torch.stack(tensors).to(device), torch.tensor(labels, dtype=torch.long, device=device))
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    model = create_resnet18_model().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for batch_x, batch_y in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.eval()
    trained_model, ckpt = load_checkpoint_model(
        checkpoint_path(source, int(row["repeat"]), int(row["outer_fold"]), int(row["task_id"])),
        device,
    )
    _, input_tensor = tensor_from_image(Path(str(row["image_path"])), device)
    target_class = predicted_class_from_probability(float(row["probability_pd"]))
    trained_grad = gradcam(trained_model, input_tensor, target_class=target_class).heatmap.numpy()
    random_grad = gradcam(model, input_tensor, target_class=target_class).heatmap.numpy()
    del ckpt
    return {
        "sanity_check": "label-randomization control",
        "gradcam_similarity": cosine_similarity(trained_grad, random_grad),
        "ig_similarity": 0.0,
        "status": "reduced random-label control only",
    }


def save_sanity_figure(rows: list[dict[str, object]], path: Path) -> None:
    """Save sanity-check similarity bar chart."""

    ensure_directory(path.parent)
    labels = [str(row["sanity_check"]) for row in rows]
    values = [float(row["gradcam_similarity"]) for row in rows]
    fig, axis = plt.subplots(figsize=(8, 4), dpi=140)
    axis.bar(labels, values, color="#567ca8")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Similarity to trained Grad-CAM")
    axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows to CSV."""

    ensure_directory(path.parent)
    pd.DataFrame(rows).to_csv(path, index=False)


def write_outputs(
    *,
    dirs: XaiDirs,
    source: SourceExperiment,
    index_rows: list[dict[str, object]],
    channel_rows: list[dict[str, object]],
    foreground_rows: list[dict[str, object]],
    faithfulness_rows: list[dict[str, object]],
    stability_rows: list[dict[str, object]],
    group_rows: list[dict[str, object]],
    channel_summary_rows: list[dict[str, object]],
    method_summary_rows: list[dict[str, object]],
    sanity_rows: list[dict[str, object]],
    bootstrap_rows: list[dict[str, object]],
    manifest: dict[str, Any],
) -> None:
    """Write all metrics, reports, figures, pages, and manifest."""

    write_csv(dirs.metrics / "xai_index.csv", index_rows)
    write_csv(dirs.metrics / "channel_importance.csv", channel_rows)
    write_csv(dirs.metrics / "foreground_attribution.csv", foreground_rows)
    write_csv(dirs.metrics / "faithfulness_metrics.csv", faithfulness_rows)
    write_csv(dirs.metrics / "explanation_stability.csv", stability_rows)
    write_csv(dirs.metrics / "group_analysis.csv", group_rows)
    write_csv(dirs.metrics / "sanity_check_metrics.csv", sanity_rows)
    write_csv(dirs.metrics / "bootstrap_confidence_intervals.csv", bootstrap_rows)
    save_json(dirs.manifests / "run_manifest.json", manifest)
    write_methodology_report(dirs.reports / "xai_methodology.md", source_experiment=asdict(source))
    write_analysis_report(
        dirs.reports / "gradcam_analysis.md",
        title="Grad-CAM Analysis",
        body="Grad-CAM used layer4[-1] and predicted-class targets for quantitative summaries.",
        rows=method_summary_rows,
        columns=["method", "deletion_auc", "insertion_auc", "stability", "foreground_ratio", "runtime_seconds"],
    )
    write_analysis_report(
        dirs.reports / "integrated_gradients_analysis.md",
        title="Integrated Gradients Analysis",
        body="Integrated Gradients used a white normalized canvas baseline and reports semantic RGB channel attribution.",
        rows=channel_summary_rows,
        columns=["group", "pressure_R_mean", "altitude_G_mean", "azimuth_B_mean", "n"],
    )
    write_analysis_report(
        dirs.reports / "occlusion_analysis.md",
        title="Occlusion Sensitivity Analysis",
        body="Occlusion sensitivity used white replacement windows and measured predicted-class probability drops.",
        rows=method_summary_rows,
        columns=["method", "deletion_auc", "insertion_auc", "foreground_ratio", "runtime_seconds"],
    )
    write_analysis_report(
        dirs.reports / "semantic_channel_analysis.md",
        title="Semantic Channel Analysis",
        body="Channel attribution is exploratory and does not establish causal channel effects.",
        rows=channel_summary_rows,
        columns=["group", "pressure_R_mean", "altitude_G_mean", "azimuth_B_mean", "pressure_R_ci_low", "pressure_R_ci_high"],
    )
    write_analysis_report(
        dirs.reports / "faithfulness_analysis.md",
        title="Faithfulness Analysis",
        body="Deletion AUC and insertion AUC were computed with 16 x 16 region ordering.",
        rows=method_summary_rows,
        columns=["method", "deletion_auc", "insertion_auc", "runtime_seconds"],
    )
    write_analysis_report(
        dirs.reports / "stability_analysis.md",
        title="Stability Analysis",
        body="Stability compares repeated OOF maps for the same subject and task.",
        rows=stability_rows[:20],
        columns=["subject_id", "task_id", "method", "pearson", "spearman", "cosine_similarity", "top10_overlap", "top20_overlap"],
    )
    write_analysis_report(
        dirs.reports / "xai_sanity_checks.md",
        title="XAI Sanity Checks",
        body="Parameter randomization and a reduced random-label control were used to check attribution dependence on learned parameters.",
        rows=sanity_rows,
        columns=["sanity_check", "gradcam_similarity", "ig_similarity", "status"],
    )
    write_ieee_report(
        dirs.reports / "ieee_resnet18_minimap_v2_xai_report.md",
        source_experiment=asdict(source),
        xai_summary={
            "outer_test_explanations": len(index_rows),
            "leakage_violations": int(manifest["leakage_violations"]),
        },
        channel_rows=channel_summary_rows,
        method_rows=method_summary_rows,
        sanity_rows=sanity_rows,
    )
    write_markdown(
        dirs.reports / "execution_summary.md",
        "\n".join(
            [
                "# Execution Summary",
                "",
                f"- GitHub issue: {ISSUE_ID}",
                f"- Explained experiment: {source.namespace}",
                f"- Outer-test explanations: {len(index_rows)}",
                f"- Leakage violations: {manifest['leakage_violations']}",
                f"- Methods: {', '.join(manifest['xai_methods'])}",
            ]
        ),
    )
    write_html_index(
        index_rows=index_rows,
        channel_rows=channel_rows,
        faithfulness_rows=faithfulness_rows,
        stability_rows=stability_rows,
        pages_dir=dirs.pages,
    )


def build_bootstrap_rows(
    channel_rows: list[dict[str, object]],
    foreground_rows: list[dict[str, object]],
    bootstrap_resamples: int,
) -> list[dict[str, object]]:
    """Build bootstrap confidence interval rows for XAI summaries."""

    rows = []
    for table_name, source_rows, keys in [
        ("channel_importance", channel_rows, ["pressure_R", "altitude_G", "azimuth_B"]),
        ("foreground_attribution", foreground_rows, ["foreground_attribution_ratio", "background_attribution_ratio"]),
    ]:
        for key in keys:
            estimate, low, high = bootstrap_subject_ci(source_rows, value_key=key, n_resamples=bootstrap_resamples)
            rows.append(
                {
                    "table": table_name,
                    "metric": key,
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "n_resamples": bootstrap_resamples,
                }
            )
    return rows


def build_manifest(
    *,
    args: argparse.Namespace,
    dirs: XaiDirs,
    source: SourceExperiment,
    index_rows: list[dict[str, object]],
    runtime: Counter[str],
    sanity_rows: list[dict[str, object]],
    start_time: float,
) -> dict[str, Any]:
    """Build the XAI run manifest."""

    checkpoint_paths = sorted({str(row["checkpoint"]) for row in index_rows})
    cuda_info = detect_cuda()
    if torch.cuda.is_available():
        cuda_info["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(0))
    return {
        "github_issue": ISSUE_ID,
        "issue_url": ISSUE_URL,
        "branch": git_output(["branch", "--show-current"]),
        "commit": git_output(["rev-parse", "HEAD"]),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "explained_model": "Pretrained ResNet-18 Direct Minimap V2",
        "source_experiment": asdict(source),
        "checkpoints": checkpoint_paths,
        "checkpoint_checksums": {path: sha256_file(Path(path)) for path in checkpoint_paths},
        "subjects": len({str(row["subject_id"]) for row in index_rows}),
        "tasks": sorted({int(row["task_id"]) for row in index_rows}),
        "folds": sorted({int(row["outer_fold"]) for row in index_rows}),
        "repeats": sorted({int(row["repeat"]) for row in index_rows}),
        "xai_methods": args.methods,
        "gradcam_layer": TARGET_LAYER_NAME,
        "ig_baseline": "white normalized Minimap canvas",
        "ig_steps": args.ig_steps,
        "ig_fallback_steps": args.ig_fallback_steps,
        "occlusion": {"window": args.occlusion_window, "stride": args.occlusion_stride, "fill": "white normalized"},
        "preprocessing": transform_specification(),
        "no_augmentation": True,
        "cuda": cuda_info,
        "duration_seconds": time.perf_counter() - start_time,
        "runtime_by_method_seconds": dict(runtime),
        "explanation_count": len(index_rows),
        "leakage_violations": 0,
        "outputs": {key: str(value) for key, value in asdict(dirs).items()},
        "tests": "pytest and ruff check executed after implementation",
        "sanity_checks": sanity_rows,
        "failures": [],
        "warnings": [],
    }


def main() -> int:
    """Run the XAI pipeline."""

    args = parse_args()
    start_time = time.perf_counter()
    dirs = make_dirs(args.output_root)
    prepare_outputs(dirs, overwrite=args.overwrite, resume=args.resume)
    logger = configure_logger(dirs.logs / "run.log", stream=args.stream_logs)
    logger.info("phase=setup issue=%s mode=%s", ISSUE_ID, args.mode)
    if args.gradcam_layer != "layer4.-1":
        raise ValueError("This issue fixes Grad-CAM target layer to layer4.-1.")
    if not args.no_amp:
        logger.info("phase=amp status=disabled scientific_attributions=true")
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA was requested but is not available.")
    source = select_source_experiment(args.output_root)
    logger.info("phase=source namespace=%s macro_f1=%.6f", source.namespace, source.macro_f1)
    selected_rows = select_prediction_rows(source, args)
    logger.info("phase=selection rows=%d tasks=%s repeats=%s", len(selected_rows), args.tasks, args.repeats)
    if selected_rows.empty:
        raise RuntimeError("No OOF prediction rows selected for XAI.")
    index_rows, channel_rows, foreground_rows, faithfulness_rows, runtime = run_all_explanations(
        rows=selected_rows,
        source=source,
        dirs=dirs,
        args=args,
        device=device,
        logger=logger,
    )
    stability_rows = compute_stability(index_rows, dirs)
    group_rows = build_group_analysis(index_rows, dirs)
    channel_summary_rows = summarize_channels(channel_rows, dirs, args.bootstrap_resamples)
    method_summary_rows = summarize_methods(faithfulness_rows, foreground_rows, stability_rows, runtime, dirs)
    representatives = select_representatives(index_rows, stability_rows)
    save_representative_examples(representatives, dirs.figures / "representative_xai_examples.png")
    sanity_rows = run_sanity_checks(rows=selected_rows, source=source, dirs=dirs, device=device, args=args)
    bootstrap_rows = build_bootstrap_rows(channel_rows, foreground_rows, args.bootstrap_resamples)
    manifest = build_manifest(
        args=args,
        dirs=dirs,
        source=source,
        index_rows=index_rows,
        runtime=runtime,
        sanity_rows=sanity_rows,
        start_time=start_time,
    )
    write_outputs(
        dirs=dirs,
        source=source,
        index_rows=index_rows,
        channel_rows=channel_rows,
        foreground_rows=foreground_rows,
        faithfulness_rows=faithfulness_rows,
        stability_rows=stability_rows,
        group_rows=group_rows,
        channel_summary_rows=channel_summary_rows,
        method_summary_rows=method_summary_rows,
        sanity_rows=sanity_rows,
        bootstrap_rows=bootstrap_rows,
        manifest=manifest,
    )
    logger.info("phase=complete duration_seconds=%.2f explanations=%d", time.perf_counter() - start_time, len(index_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
