"""Run direct dynamic-feature and minimap multimodal fusion experiments."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.dynamic_minimap_fusion_runner import (
    FusionStudyConfig,
    run_dynamic_minimap_fusion_study,
)
from pdhms.utils.live_logging import configure_live_logging

ISSUE_ID = "GH-11"
ISSUE_URL = "https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/11"


def build_parser() -> argparse.ArgumentParser:
    """Build the dynamic/minimap fusion CLI parser."""

    parser = argparse.ArgumentParser(
        description="Run direct PaHaW dynamic-feature baselines and minimap fusion experiments."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/PaHaW"))
    parser.add_argument("--minimaps-root", type=Path, default=Path("dataset/minimaps"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("dataset/PaHaW/PaHaW_files/corpus_PaHaW.xlsx"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--tasks", nargs="+", type=_positive_int, default=[1, 2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--outer-folds", type=_positive_int, default=5)
    parser.add_argument("--inner-folds", type=_positive_int, default=3)
    parser.add_argument("--repeats", type=_positive_int, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--mode", choices=("quick", "moderate", "full"), default="moderate")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--stream-logs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> int:
    """CLI entry point."""

    args = build_parser().parse_args()
    config = _config_from_args(args)
    log_path = config.output_root / "logs" / "dynamic_minimap_fusion" / "run.log"
    configure_live_logging(log_path, stream_logs=config.stream_logs, level=logging.INFO)
    command = "python -u " + " ".join(sys.argv)

    print("Dynamic/minimap fusion configuration:", flush=True)
    print(f"  GitHub issue: {config.issue_id} {config.issue_url}", flush=True)
    print(f"  Mode: {config.mode}", flush=True)
    print(f"  Tasks: {' '.join(str(task) for task in config.tasks)}", flush=True)
    print(f"  Outer folds: {config.outer_folds}", flush=True)
    print(f"  Inner folds: {config.inner_folds}", flush=True)
    print(f"  Repeats: {config.repeats}", flush=True)
    print(f"  Resume: {config.resume}", flush=True)
    print(f"  Log file: {log_path}", flush=True)

    result = run_dynamic_minimap_fusion_study(config, command=command)
    print("\nDynamic/minimap fusion summary:", flush=True)
    print(f"  Completed folds: {result.completed_folds}/{result.total_folds}", flush=True)
    print(f"  Best dynamic-only: {_fmt_result(result.best_dynamic)}", flush=True)
    print(f"  Best minimap-only: {_fmt_result(result.best_minimap)}", flush=True)
    print(f"  Best fusion: {_fmt_result(result.best_fusion)}", flush=True)
    print(f"  Start time: {result.start_time}", flush=True)
    print(f"  End time: {result.end_time}", flush=True)
    print(f"  Duration seconds: {result.duration_seconds:.1f}", flush=True)
    print(f"  Outputs: {result.output_dirs['metrics']}", flush=True)
    print(f"  Log file: {result.log_file}", flush=True)
    return 0


def _config_from_args(args: argparse.Namespace) -> FusionStudyConfig:
    repeats = args.repeats
    if repeats is None:
        repeats = {"quick": 1, "moderate": 5, "full": 10}[args.mode]
    tasks = tuple(args.tasks)
    if args.mode == "quick" and args.tasks == [1, 2, 3, 4, 5, 6, 7, 8]:
        tasks = (2, 3, 4)
    return FusionStudyConfig(
        issue_id=ISSUE_ID,
        issue_url=ISSUE_URL,
        dataset_root=args.dataset_root,
        minimaps_root=args.minimaps_root,
        metadata_path=args.metadata,
        output_root=args.output_root,
        tasks=tasks,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        repeats=repeats,
        random_seed=args.random_seed,
        mode=args.mode,
        n_jobs=args.n_jobs,
        stream_logs=args.stream_logs,
        overwrite=args.overwrite,
        resume=args.resume,
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Value must be positive.")
    return parsed


def _fmt_result(row: dict[str, object] | None) -> str:
    if not row:
        return "N/A"
    return (
        f"{row.get('representation')} / {row.get('classifier')} / "
        f"{row.get('task_fusion')} Macro F1={row.get('macro_f1')}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
