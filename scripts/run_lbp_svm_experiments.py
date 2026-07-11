"""Run LBP + SVM experiments over generated PaHaW minimap PNGs."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.experiment_runner import ExperimentRunConfig, run_lbp_svm_experiments
from pdhms.utils.logging import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Run exploratory LBP + SVM experiments over minimap PNG files."
    )
    parser.add_argument(
        "--minimaps-root",
        type=Path,
        default=Path("dataset/minimaps"),
        help="Root directory containing task_* minimap folders.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("dataset/PaHaW/PaHaW_files/corpus_PaHaW.xlsx"),
        help="PaHaW metadata workbook with subject labels.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        type=_positive_int,
        default=[1, 2, 3, 4, 5, 6, 7, 8],
        help="Task IDs to include.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs"),
        help="Root output directory.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["all"],
        help="Experiments to run: all, grayscale, rgb, spatial, multiscale, opponent, joint.",
    )
    parser.add_argument(
        "--svm-kernel",
        choices=("linear", "rbf", "both"),
        default="both",
        help="SVM kernel to run.",
    )
    parser.add_argument(
        "--folds",
        type=_positive_int,
        default=5,
        help="Requested number of subject-level cross-validation folds.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for splitters and SVM probability estimates.",
    )
    parser.add_argument(
        "--image-size",
        type=_positive_int,
        default=256,
        help="Square image size used before feature extraction.",
    )
    parser.add_argument(
        "--grid-size",
        type=_positive_int,
        default=4,
        help="Grid size for the spatial RGB LBP experiment.",
    )
    parser.add_argument(
        "--crop-content",
        action="store_true",
        help="Crop white borders around handwriting before feature extraction.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run E1, E2, and E3 with a linear SVM only.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite generated LBP + SVM outputs.",
    )
    return parser


def main() -> int:
    """CLI entry point."""

    configure_logging(logging.INFO)
    args = build_parser().parse_args()
    kernels = ("linear", "rbf") if args.svm_kernel == "both" else (args.svm_kernel,)
    config = ExperimentRunConfig(
        issue_id="GH-8",
        issue_url="https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/8",
        minimaps_root=args.minimaps_root,
        metadata_path=args.metadata,
        tasks=tuple(args.tasks),
        output_root=args.output_root,
        experiments=tuple(args.experiments),
        svm_kernels=kernels,
        folds=args.folds,
        random_seed=args.random_seed,
        image_size=args.image_size,
        grid_size=args.grid_size,
        crop_content=args.crop_content,
        quick=args.quick,
        overwrite=args.overwrite,
    )

    print("LBP + SVM experiment configuration:")
    print(f"  GitHub issue: {config.issue_id}")
    print(f"  Minimap root: {config.minimaps_root}")
    print(f"  Metadata: {config.metadata_path}")
    print(f"  Tasks: {' '.join(str(task) for task in config.tasks)}")
    print(f"  Experiments: {' '.join(config.experiments)}")
    print(f"  SVM kernels: {' '.join(config.svm_kernels)}")
    print(f"  Folds: {config.folds}")
    print(f"  Image size: {config.image_size}")
    print(f"  Grid size: {config.grid_size}")
    print(f"  Crop content: {config.crop_content}")
    print(f"  Quick mode: {config.quick}")

    result = run_lbp_svm_experiments(config)

    print("\nRanking by Macro F1:")
    for index, row in enumerate(result.ranking[:10], start=1):
        print(
            f"{index:02d}. {row['experiment_id']} | level={row['level']} | "
            f"ensemble={row['ensemble_strategy']} | kernel={row['svm_kernel']} | "
            f"macro_f1={float(row.get('macro_f1_mean') or 0.0):.4f} | "
            f"accuracy={float(row.get('accuracy_mean') or 0.0):.4f}"
        )

    print("\nGenerated core outputs:")
    for key in (
        "experiment_summary_json",
        "experiment_summary_csv",
        "subject_level_ensemble_summary_json",
        "ieee_report",
    ):
        path = result.generated_outputs.get(key)
        if path is not None:
            print(f"  {key}: {path}")

    return 0


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
