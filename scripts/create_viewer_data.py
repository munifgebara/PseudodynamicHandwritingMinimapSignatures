"""Create multilevel JSON files for the animated PaHaW viewer."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.utils.logging import configure_logging  # noqa: E402
from pdhms.visualization.viewer_exporter import export_viewer_data  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Generate multilevel PaHaW JSON data for the HTML viewer."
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
        default=Path("dataset/viewer_data"),
        help="Directory where viewer JSON files will be written.",
    )
    parser.add_argument(
        "--subjects",
        nargs="*",
        help="Optional subject IDs, for example: 00053 00066.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        type=int,
        help="Optional task IDs, for example: 1 2 3 4 5 6 7 8.",
    )
    parser.add_argument(
        "--limit-subjects",
        type=_positive_int,
        help="Optional maximum number of subjects to export after filtering.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing viewer JSON files.",
    )
    return parser


def main() -> int:
    """CLI entry point."""

    configure_logging(logging.INFO)
    args = build_parser().parse_args()
    result = export_viewer_data(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        subjects=args.subjects,
        tasks=args.tasks,
        limit_subjects=args.limit_subjects,
        overwrite=args.overwrite,
    )
    print(f"Exported index: {result.index_path}")
    print(f"Exported subjects: {result.subjects_count}")
    print(f"Exported task IDs: {result.tasks}")
    return 0


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
