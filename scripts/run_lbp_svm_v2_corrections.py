"""Run corrected V2 LBP/SVM evaluation, audits, and reports."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.correction_runner import CorrectionRunConfig, run_corrections
from pdhms.utils.experiment_logging import configure_experiment_file_logging
from pdhms.utils.logging import configure_logging

ISSUE_ID = "GH-10"
ISSUE_URL = "https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/10"


def build_parser() -> argparse.ArgumentParser:
    """Build the corrected V2 command-line parser."""

    parser = argparse.ArgumentParser(
        description="Run corrected V2 LBP evaluation, ablation, and PaHaW integrity audits."
    )
    parser.add_argument("--minimaps-root", type=Path, default=Path("dataset/minimaps"))
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/PaHaW"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("dataset/PaHaW/PaHaW_files/corpus_PaHaW.xlsx"),
    )
    parser.add_argument("--gh8-metrics", type=Path, default=Path("outputs/metrics/lbp_svm"))
    parser.add_argument("--gh9-metrics", type=Path, default=Path("outputs/metrics/lbp_svm_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--tasks", nargs="+", type=_positive_int, default=[1, 2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--outer-folds", type=_positive_int, default=5)
    parser.add_argument("--inner-folds", type=_positive_int, default=3)
    parser.add_argument("--repeats", type=_positive_int, default=1)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--run-baselines", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-controlled-ablation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-foreground-validation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-svc-audit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-sensitivity-analysis", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-statistical-comparison", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--foreground-include-air", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--foreground-empty-policy",
        choices=("fallback_full", "skip", "error"),
        default="fallback_full",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    """CLI entry point."""

    configure_logging(logging.INFO)
    args = build_parser().parse_args()
    config = _config_from_args(args)
    configure_experiment_file_logging(
        config.output_root / "reports" / "lbp_svm_v2_corrected" / "run.log"
    )

    command = "python " + " ".join(sys.argv)
    print("Corrected LBP/SVM V2 configuration:", flush=True)
    print(f"  GitHub issue: {config.issue_id} {config.issue_url}", flush=True)
    print(f"  Mode: {config.mode}", flush=True)
    print(f"  Tasks: {' '.join(str(task) for task in config.tasks)}", flush=True)
    print(f"  Outer folds: {config.outer_folds}", flush=True)
    print(f"  Inner folds: {config.inner_folds}", flush=True)
    print(f"  Repeats: {config.repeats}", flush=True)
    print(f"  Output namespace: {config.output_root / 'metrics' / 'lbp_svm_v2_corrected'}", flush=True)

    result = run_corrections(config, command=command)
    task = result.best_task or {}
    subject = result.best_subject or {}
    subject_stats = result.statistical_comparison.get("paired_subject_level_comparison", {})
    sensitivity = result.sensitivity
    print("\nCorrected run summary:", flush=True)
    print(f"  SVC audited files: {result.svc_summary.get('total_files')}", flush=True)
    print(f"  SVC inconsistent files: {result.svc_summary.get('inconsistent_files')}", flush=True)
    print(f"  Foreground mask status: {result.foreground_summary.get('status')}", flush=True)
    print(f"  Best task-level: {task.get('experiment_id', 'N/A')} Macro F1={task.get('macro_f1', 'N/A')}", flush=True)
    print(f"  Best subject-level: {subject.get('experiment_id', 'N/A')} Macro F1={subject.get('macro_f1', 'N/A')}", flush=True)
    print(f"  Paired subject p-value: {subject_stats.get('permutation_p_value', 'N/A')}", flush=True)
    print(f"  Sensitivity rows: {len(sensitivity)}", flush=True)
    print(f"  Outputs: {result.output_dirs['metrics']}", flush=True)
    print(f"  Duration seconds: {result.duration_seconds:.1f}", flush=True)
    return 0


def _config_from_args(args: argparse.Namespace) -> CorrectionRunConfig:
    repeats = args.repeats
    if args.mode == "full" and repeats == 1:
        repeats = 10
    return CorrectionRunConfig(
        issue_id=ISSUE_ID,
        issue_url=ISSUE_URL,
        minimaps_root=args.minimaps_root,
        dataset_root=args.dataset_root,
        metadata_path=args.metadata,
        gh8_metrics=args.gh8_metrics,
        gh9_metrics=args.gh9_metrics,
        output_root=args.output_root,
        tasks=tuple(args.tasks),
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        repeats=repeats,
        random_seed=args.random_seed,
        mode=args.mode,
        n_jobs=args.n_jobs,
        run_baselines=args.run_baselines,
        run_controlled_ablation=args.run_controlled_ablation,
        run_foreground_validation=args.run_foreground_validation,
        run_svc_audit=args.run_svc_audit,
        run_sensitivity_analysis=args.run_sensitivity_analysis,
        run_statistical_comparison=args.run_statistical_comparison,
        overwrite=args.overwrite,
        foreground_include_air=args.foreground_include_air,
        foreground_empty_policy=args.foreground_empty_policy,
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
