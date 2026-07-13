"""Generate Minimap Encoding V2 PNG images from PaHaW `.svc` files."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.pahaw.dataset_index import SVCFileInfo, select_svc_files  # noqa: E402
from pdhms.pahaw.svc_loader import load_svc_file  # noqa: E402
from pdhms.visualization.minimap_v2 import (  # noqa: E402
    MinimapV2Config,
    build_image_manifest,
    compute_task_scaling_profiles,
    load_scaling_profiles,
    profile_cpu_cuda_equivalence,
    render_minimap_v2,
    save_scaling_profiles,
    v2_minimap_filename,
)  # noqa: E402

LOGGER = logging.getLogger("pdhms.generate_minimaps_v2")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(description="Generate Minimap Encoding V2 PNGs.")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/PaHaW"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/minimaps_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument("--tasks", nargs="*", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--allow-cpu-fallback", action="store_true", default=True)
    parser.add_argument("--no-allow-cpu-fallback", dest="allow_cpu_fallback", action="store_false")
    parser.add_argument("--validate-cpu-gpu-equivalence", action="store_true")
    parser.add_argument("--scaling-profile", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stream-logs", action="store_true")
    return parser


def main() -> int:
    """CLI entry point."""

    args = build_parser().parse_args()
    configure_logging(args.output_root, stream=args.stream_logs)
    set_deterministic_seed(args.seed)
    return generate_minimaps(args)


def generate_minimaps(args: argparse.Namespace) -> int:
    """Generate V2 minimaps and manifests from parsed CLI arguments."""

    start = time.perf_counter()
    config = MinimapV2Config(image_size=args.image_size)
    files = select_svc_files(
        args.dataset_root,
        subjects=args.subjects,
        tasks=args.tasks,
        limit=args.limit,
)
    if not files:
        raise SystemExit("No PaHaW `.svc` files matched the provided filters.")

    LOGGER.info("selected_svc_files=%s device=%s batch_size=%s", len(files), args.device, args.batch_size)
    manifest_root = args.output_root / "manifests" / "minimap_v2"
    metrics_root = args.output_root / "metrics" / "minimap_v2"
    report_root = args.output_root / "reports" / "minimap_v2"
    manifest_root.mkdir(parents=True, exist_ok=True)
    metrics_root.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)

    if args.scaling_profile:
        LOGGER.info("loading_scaling_profile=%s", args.scaling_profile)
        profiles = load_scaling_profiles(args.scaling_profile)
    else:
        LOGGER.info("computing_task_scaling_profiles")
        profiles = compute_task_scaling_profiles(files, device=args.device)
    scaling_path = manifest_root / "task_scaling_profiles.json"
    save_scaling_profiles(profiles, scaling_path)
    LOGGER.info("saved_scaling_profiles=%s", scaling_path)

    image_manifests: list[dict[str, object]] = []
    generated = 0
    skipped = 0
    failed: list[dict[str, str]] = []
    for index, info in enumerate(files, start=1):
        output_path = _output_path(args.output_dir, info)
        LOGGER.info(
            "stage=render index=%s/%s subject=%s task=%02d output=%s",
            index,
            len(files),
            info.subject_id,
            info.task_id,
            output_path,
        )
        if output_path.exists() and not args.overwrite and args.resume:
            skipped += 1
            continue
        try:
            data = load_svc_file(info.path)
            render_start = time.perf_counter()
            saved_path, encoding = render_minimap_v2(
                data,
                output_path,
                profiles[info.task_id],
                config=config,
                device=args.device,
                allow_cpu_fallback=args.allow_cpu_fallback,
            )
            duration = time.perf_counter() - render_start
            image_manifests.append(
                build_image_manifest(
                    info=info,
                    source_file=info.path,
                    output_file=saved_path,
                    data=data,
                    profile=profiles[info.task_id],
                    encoding=encoding,
                    image_size=(config.image_size, config.image_size),
                    duration_seconds=duration,
                )
            )
            generated += 1
            LOGGER.info(
                "generated=%s subject=%s task=%02d width_min=%s width_max=%s warnings=%s elapsed=%.3fs",
                saved_path,
                info.subject_id,
                info.task_id,
                image_manifests[-1]["minimum_stroke_width"],
                image_manifests[-1]["maximum_stroke_width"],
                image_manifests[-1]["warning_count"],
                duration,
            )
        except Exception as exc:  # pragma: no cover - defensive batch handling
            LOGGER.exception("failed subject=%s task=%02d path=%s", info.subject_id, info.task_id, info.path)
            failed.append({"path": str(info.path), "error": str(exc)})

    manifest_payload = {
        "encoding_version": "2.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": args.device,
        "image_size": args.image_size,
        "selected_files": len(files),
        "generated": generated,
        "skipped": skipped,
        "failed": failed,
        "images": image_manifests,
    }
    image_manifest_path = manifest_root / "image_manifests.json"
    image_manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    LOGGER.info("saved_image_manifest=%s", image_manifest_path)

    if args.validate_cpu_gpu_equivalence:
        rows = profile_cpu_cuda_equivalence(files, profiles, config=config)
        equivalence_csv = metrics_root / "cpu_cuda_equivalence.csv"
        _write_dict_csv(equivalence_csv, rows)
        equivalence_md = report_root / "cpu_cuda_equivalence.md"
        equivalence_md.write_text(_equivalence_report(rows), encoding="utf-8")
        LOGGER.info("saved_cpu_cuda_equivalence=%s", equivalence_csv)

    duration = time.perf_counter() - start
    LOGGER.info("done generated=%s skipped=%s failed=%s duration=%.2fs", generated, skipped, len(failed), duration)
    if failed:
        return 1
    return 0


def configure_logging(output_root: Path, *, stream: bool) -> None:
    """Configure terminal and file logging."""

    log_dir = output_root / "logs" / "minimap_v2"
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(log_dir / "rebuild.log", encoding="utf-8")]
    if stream:
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=handlers,
        force=True,
    )


def set_deterministic_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and torch when installed."""

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        LOGGER.debug("Torch deterministic seed setup skipped.", exc_info=True)


def _output_path(output_dir: Path, info: SVCFileInfo) -> Path:
    return Path(output_dir) / info.task_dir_name / v2_minimap_filename(info)


def _write_dict_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    import csv

    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _equivalence_report(rows: list[dict[str, object]]) -> str:
    passed = sum(1 for row in rows if row.get("status") == "passed")
    total = len(rows)
    lines = [
        "# CPU/CUDA Equivalence",
        "",
        "Minimap Encoding V2 uses CUDA for vectorized segment encoding when available and keeps rasterization on CPU for deterministic rendering.",
        "",
        f"Validated rows: {total}",
        f"Passed rows: {passed}",
        "",
        "| Subject | Task | Status | RGB max diff | Speed max diff | Width match |",
        "|---|---:|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.get('subject_id', 'N/A')} | {row.get('task_id', 'N/A')} | {row.get('status')} | "
            f"{row.get('rgb_max_abs_diff', 'N/A')} | {row.get('normalized_speed_max_abs_diff', 'N/A')} | {row.get('width_match', 'N/A')} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
