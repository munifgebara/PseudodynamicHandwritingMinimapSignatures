"""Run the official Minimap Encoding V2 texture baseline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.minimap_v2_baseline_runner import (  # noqa: E402
    BaselineConfig,
    finalize_existing_minimap_v2_baseline,
    run_minimap_v2_baseline,
)  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimaps-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("dataset") / "PaHaW" / "PaHaW_files" / "corpus_PaHaW.xlsx",
)
    parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mode", choices=["quick", "moderate", "full"], default="quick")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--stream-logs", action="store_true")
    parser.add_argument("--validate-cpu-gpu-equivalence", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--finalize-existing",
        action="store_true",
        help="Finalize reports, manifest, and compact model from existing completed CSV outputs.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the baseline."""

    args = parse_args()
    config = BaselineConfig(
        minimaps_root=args.minimaps_root,
        output_root=args.output_root,
        metadata=args.metadata,
        tasks=tuple(args.tasks),
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        repeats=args.repeats,
        random_seed=args.random_seed,
        mode=args.mode,
        device=args.device,
        batch_size=args.batch_size,
        stream_logs=args.stream_logs,
        validate_cpu_gpu_equivalence=args.validate_cpu_gpu_equivalence,
        overwrite=args.overwrite,
        resume=args.resume,
        n_jobs=args.n_jobs,
    )
    result = finalize_existing_minimap_v2_baseline(config) if args.finalize_existing else run_minimap_v2_baseline(config)
    best_task = result["best_task"]
    best_subject = result["best_subject"]
    print("\nMinimap V2 baseline completed")
    print(f"Best isolated task: task {best_task['task']} | {best_task['descriptor']} | {best_task['classifier']} | Macro F1={best_task['macro_f1']:.4f}")
    print(f"Best subject ensemble: {best_subject['fusion']} | Macro F1={best_subject['macro_f1']:.4f}")
    print("Outputs: outputs/metrics/minimap_v2_baseline and outputs/reports/minimap_v2_baseline")


if __name__ == "__main__":
    main()
