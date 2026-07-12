"""Run the V1 minimap encoding-loss audit."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.config import DEFAULT_IMAGE_SIZE
from pdhms.visualization.minimap_encoding_loss import (
    EncodingLossAuditConfig,
    run_minimap_encoding_loss_audit,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Compute exact V1 minimap encoding loss and save metrics, reports, "
            "and figures under outputs/*/minimap_encoding_loss/."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/PaHaW"),
        help="Path to the PaHaW dataset root.",
    )
    parser.add_argument(
        "--minimaps-root",
        type=Path,
        default=Path("dataset/minimaps"),
        help="Path to existing minimap PNG files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs"),
        help="Root directory for metrics, reports, and figures.",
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
        help="Optional maximum number of selected SVC/minimap pairs.",
    )
    parser.add_argument(
        "--normalization",
        choices=("per_file", "global"),
        default="per_file",
        help="Normalization mode assumed for the minimaps. Default: per_file.",
    )
    parser.add_argument(
        "--image-size",
        type=_positive_int,
        default=DEFAULT_IMAGE_SIZE,
        help=(
            "Fallback image size when a minimap is missing. Existing PNG size is "
            "used when available."
        ),
    )
    parser.add_argument(
        "--sample-radius",
        type=_non_negative_int,
        default=2,
        help="Local pixel radius used for PNG read-back sampling.",
    )
    parser.add_argument(
        "--segment-sample-limit",
        type=_non_negative_int,
        default=100_000,
        help="Maximum segment-level rows saved to the sample CSV.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing minimap encoding-loss outputs.",
    )
    return parser


def main() -> int:
    """CLI entry point."""

    parser = build_parser()
    args = parser.parse_args()
    config = EncodingLossAuditConfig(
        dataset_root=args.dataset_root,
        minimaps_root=args.minimaps_root,
        output_root=args.output_root,
        tasks=tuple(args.tasks) if args.tasks else None,
        subjects=tuple(args.subjects) if args.subjects else None,
        limit=args.limit,
        normalization=args.normalization,
        image_size=args.image_size,
        sample_radius=args.sample_radius,
        segment_sample_limit=args.segment_sample_limit,
        overwrite=args.overwrite,
    )
    summary = run_minimap_encoding_loss_audit(config)

    print("Minimap encoding-loss audit completed.")
    print(f"Files analyzed: {summary['n_files']}")
    print(f"Subjects analyzed: {summary['n_subjects']}")
    print(f"Surface segments: {summary['total_surface_segments']}")
    print("Channel exact MAE:")
    for row in summary["channel_summary"]:
        print(f"  {row['channel']}: {row['exact_mae']:.8f}")
    print("Outputs:")
    for group, paths in summary["generated_outputs"].items():
        for name, path in paths.items():
            print(f"  {group}.{name}: {path}")
    return 0


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be positive.")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Value must be non-negative.")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
