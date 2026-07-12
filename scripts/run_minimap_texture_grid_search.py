"""Run minimap texture descriptor grid-search experiments."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.minimap_texture_search import (  # noqa: E402
    MinimapTextureSearchConfig,
    run_minimap_texture_search,
)
from pdhms.utils.search_logging import configure_search_logging  # noqa: E402

ISSUE_ID = "GH-14"
ISSUE_URL = "https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/14"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Run nested grouped minimap texture descriptor grid search."
    )
    parser.add_argument("--minimaps-root", type=Path, default=Path("dataset/minimaps"))
    parser.add_argument("--metadata", type=Path, default=Path("dataset/PaHaW/PaHaW_files/corpus_PaHaW.xlsx"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--tasks", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--mode", choices=("quick", "moderate", "full"), default="moderate")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Optional descriptor-extraction device. CUDA currently accelerates Gabor blocks when PyTorch CUDA is available.",
    )
    parser.add_argument("--stream-logs", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    """CLI entry point."""

    warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\.feature_selection")
    warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"sklearn\.feature_selection")
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.svm")
    parser = build_parser()
    args = parser.parse_args()
    log_path = args.output_root / "logs" / "minimap_texture_search" / "run.log"
    logger = configure_search_logging(log_path, stream_logs=args.stream_logs)
    command = " ".join(sys.argv)
    start_time = datetime.now().astimezone().isoformat(timespec="seconds")
    logger.info("command=%s", command)
    logger.info("start_time=%s", start_time)

    config = MinimapTextureSearchConfig(
        issue_id=ISSUE_ID,
        issue_url=ISSUE_URL,
        minimaps_root=args.minimaps_root,
        metadata_path=args.metadata,
        output_root=args.output_root,
        tasks=tuple(args.tasks),
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        repeats=args.repeats,
        random_seed=args.random_seed,
        mode=args.mode,
        n_jobs=args.n_jobs,
        device=args.device,
        stream_logs=args.stream_logs,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    result = run_minimap_texture_search(config, command=command)

    print("Minimap texture search completed.")
    print(f"GitHub issue: {result.issue_id} {result.issue_url}")
    print(f"Start: {result.start_time}")
    print(f"End: {result.end_time}")
    print(f"Duration seconds: {result.duration_seconds:.1f}")
    print(f"Completed folds: {result.completed_folds}/{result.total_folds}")
    print(f"Log file: {result.log_file}")
    if result.best_texture_only:
        print(f"Best texture-only Macro F1: {result.best_texture_only.get('macro_f1')}")
    if result.age_sex_only:
        print(f"Age-sex-only Macro F1: {result.age_sex_only.get('macro_f1')}")
    if result.best_texture_age_sex:
        print(f"Best texture-age-sex Macro F1: {result.best_texture_age_sex.get('macro_f1')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
