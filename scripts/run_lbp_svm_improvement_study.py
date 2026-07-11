"""Run the V2 LBP shallow-learning improvement study."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.improvement_runner import (
    GH8_SUBJECT_BASELINE_MACRO_F1,
    ImprovementStudyConfig,
    run_improvement_study,
)
from pdhms.utils.experiment_logging import configure_experiment_file_logging
from pdhms.utils.logging import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Build the V2 command-line parser."""

    parser = argparse.ArgumentParser(
        description="Run V2 task-specific LBP shallow-learning experiments."
    )
    parser.add_argument("--minimaps-root", type=Path, default=Path("dataset/minimaps"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("dataset/PaHaW/PaHaW_files/corpus_PaHaW.xlsx"),
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/PaHaW"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--tasks", nargs="*", type=_positive_int, default=None)
    parser.add_argument("--descriptors", nargs="*", default=None)
    parser.add_argument("--classifiers", nargs="*", default=None)
    parser.add_argument("--outer-folds", type=_positive_int, default=5)
    parser.add_argument("--inner-folds", type=_positive_int, default=3)
    parser.add_argument("--repeats", type=_positive_int, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--grid-sizes", nargs="*", type=_positive_int, default=None)
    parser.add_argument("--feature-selection", nargs="*", default=None)
    parser.add_argument("--hist-normalization", nargs="*", default=None)
    parser.add_argument("--foreground-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--task-specific", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ensemble-strategies", nargs="*", default=None)
    parser.add_argument("--top-k-values", nargs="*", type=_positive_int, default=None)
    parser.add_argument("--calibration", nargs="*", default=None)
    parser.add_argument("--stacking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--encoding-fidelity",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    """CLI entry point."""

    configure_logging(logging.INFO)
    args = build_parser().parse_args()
    config = _config_from_args(args)
    configure_experiment_file_logging(
        config.output_root / "reports" / "lbp_svm_v2" / "run.log"
    )

    print("LBP + shallow learning V2 configuration:")
    print(f"  GitHub issue: {config.issue_id}")
    print(f"  Mode: {config.mode}")
    print(f"  Tasks: {' '.join(str(task) for task in config.tasks)}")
    print(f"  Descriptors: {' '.join(config.descriptors)}")
    print(f"  Classifiers: {' '.join(config.classifiers)}")
    print(f"  Outer folds: {config.outer_folds}")
    print(f"  Inner folds: {config.inner_folds}")
    print(f"  Repeats: {config.repeats}")
    print(f"  Output namespace: {config.output_root / 'metrics' / 'lbp_svm_v2'}")

    result = run_improvement_study(config)

    best_task = result.best_task_result or {}
    best_subject = result.best_subject_result or {}
    subject_macro_f1 = float(best_subject.get("macro_f1") or 0.0)
    ci_low = best_subject.get("macro_f1_ci95_low")
    ci_high = best_subject.get("macro_f1_ci95_high")
    diff = subject_macro_f1 - GH8_SUBJECT_BASELINE_MACRO_F1

    print("\nV2 final summary:")
    print(f"  Best task: {best_task.get('task')}")
    print(f"  Best descriptor: {best_subject.get('descriptor') or best_task.get('descriptor')}")
    print(f"  Best classifier: {best_subject.get('classifier') or best_task.get('classifier')}")
    print(f"  Best ensemble: {best_subject.get('ensemble')}")
    print(f"  Best subject-level Macro F1: {subject_macro_f1:.4f}")
    print(f"  95% CI: [{ci_low}, {ci_high}]")
    print(f"  Difference vs GH-8 baseline 0.5502: {diff:.4f}")
    print(
        "  Statistical test: "
        f"{result.statistical_comparison.get('permutation_p_value', 'not available')}"
    )

    return 0


def _config_from_args(args: argparse.Namespace) -> ImprovementStudyConfig:
    mode = args.mode
    quick = mode == "quick"
    tasks = tuple(args.tasks or ((2, 3, 4) if quick else (1, 2, 3, 4, 5, 6, 7, 8)))
    descriptors = tuple(
        args.descriptors
        or (
            ("rgb_channel", "rgb_multiscale")
            if quick
            else (
                "rgb_channel",
                "rgb_multiscale",
                "opponent_semantic",
                "spatial_rgb",
                "foreground_rgb",
            )
        )
    )
    classifiers = tuple(
        args.classifiers
        or (
            ("linear_svm", "rbf_svm", "logistic_regression")
            if quick
            else (
                "linear_svm",
                "rbf_svm",
                "logistic_regression",
                "random_forest",
                "extra_trees",
            )
        )
    )
    repeats = args.repeats if args.repeats is not None else (1 if quick else 10)
    feature_selection = tuple(
        args.feature_selection
        or (("none",) if quick else ("none", "variance", "select_k_best", "pca"))
    )
    hist_normalization = tuple(
        args.hist_normalization or (("l1", "hellinger") if quick else ("l1", "l2", "hellinger"))
    )
    grid_sizes = tuple(args.grid_sizes or ((1, 2) if quick else (1, 2, 4)))
    ensemble_strategies = tuple(
        args.ensemble_strategies
        or (
            ("majority", "probability_average")
            if quick
            else (
                "majority",
                "probability_average",
                "reliability_weighted_probability",
                "top_k_probability",
            )
        )
    )
    top_k_values = tuple(args.top_k_values or ((1, 2, 3) if quick else (1, 2, 3, 4, 8)))
    calibration = tuple(args.calibration or (("sigmoid",) if quick else ("sigmoid", "isotonic")))
    stacking = args.stacking if args.stacking is not None else not quick
    encoding_fidelity = args.encoding_fidelity if args.encoding_fidelity is not None else True

    return ImprovementStudyConfig(
        issue_id="GH-9",
        issue_url="https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/9",
        minimaps_root=args.minimaps_root,
        metadata_path=args.metadata,
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        tasks=tasks,
        descriptors=descriptors,
        classifiers=classifiers,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        repeats=repeats,
        random_seed=args.random_seed,
        grid_sizes=grid_sizes,
        feature_selection=feature_selection,
        hist_normalization=hist_normalization,
        foreground_mask=args.foreground_mask,
        task_specific=args.task_specific,
        ensemble_strategies=ensemble_strategies,
        top_k_values=top_k_values,
        calibration=calibration,
        stacking=stacking,
        encoding_fidelity=encoding_fidelity,
        mode=mode,
        n_jobs=args.n_jobs,
        overwrite=args.overwrite,
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
