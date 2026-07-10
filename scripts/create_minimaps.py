"""Create V1 minimap PNG images from PaHaW `.svc` files."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.config import DEFAULT_IMAGE_SIZE, DEFAULT_NORMALIZATION
from pdhms.pahaw.dataset_index import SVCFileInfo, select_svc_files
from pdhms.pahaw.svc_loader import load_svc_file
from pdhms.preprocessing.normalization import (
    NormalizationStats,
    combine_normalization_stats,
    compute_normalization_stats,
)
from pdhms.utils.logging import configure_logging
from pdhms.visualization.minimap_renderer import MinimapRenderConfig, render_minimap


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Generate V1 PaHaW minimap PNG images from `.svc` files."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/PaHaW"),
        help="Path to the PaHaW dataset root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/minimaps"),
        help="Directory where minimap PNG files will be written.",
    )
    parser.add_argument(
        "--subjects",
        nargs="*",
        help="Optional subject IDs, for example: 00001 00002.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        type=int,
        help="Optional task IDs, for example: 1 2 3 4.",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        help="Optional maximum number of files to render after filtering.",
    )
    parser.add_argument(
        "--image-size",
        type=_positive_int,
        default=DEFAULT_IMAGE_SIZE,
        help=f"Output image size in pixels. Default: {DEFAULT_IMAGE_SIZE}.",
    )
    parser.add_argument(
        "--normalization",
        choices=("per_file", "global"),
        default=DEFAULT_NORMALIZATION,
        help=f"Normalization mode. Default: {DEFAULT_NORMALIZATION}.",
    )
    parser.add_argument(
        "--include-air",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render pen-in-air segments as dashed light gray lines.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing minimap files.",
    )
    return parser


def create_minimaps(args: argparse.Namespace) -> int:
    """Create minimap images from CLI arguments."""

    files = select_svc_files(
        args.dataset_root,
        subjects=args.subjects,
        tasks=args.tasks,
        limit=args.limit,
    )
    if not files:
        raise SystemExit("No PaHaW `.svc` files matched the provided filters.")

    print(f"Selected {len(files)} PaHaW `.svc` file(s).")

    global_stats = None
    if args.normalization == "global":
        print("Computing global normalization stats for selected files.")
        global_stats = _compute_global_stats(files)

    config = MinimapRenderConfig(
        image_size=args.image_size,
        include_air=args.include_air,
    )

    generated_count = 0
    skipped_count = 0
    for info in files:
        output_path = _output_path(args.output_dir, info)
        if output_path.exists() and not args.overwrite:
            skipped_count += 1
            print(f"Skipped existing: {output_path}")
            continue

        data = load_svc_file(info.path)
        render_minimap(
            data,
            output_path,
            normalization_stats=global_stats,
            config=config,
        )
        generated_count += 1
        print(f"Generated: {output_path}")

    print(f"Done. Generated {generated_count}; skipped {skipped_count}.")
    return 0


def _compute_global_stats(files: list[SVCFileInfo]) -> NormalizationStats:
    stats = [compute_normalization_stats(load_svc_file(info.path)) for info in files]
    return combine_normalization_stats(stats)


def _output_path(output_dir: Path, info: SVCFileInfo) -> Path:
    return Path(output_dir) / info.task_dir_name / info.minimap_filename


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


def main() -> int:
    """CLI entry point."""

    configure_logging(logging.INFO)
    parser = build_parser()
    args = parser.parse_args()
    return create_minimaps(args)


if __name__ == "__main__":
    raise SystemExit(main())
