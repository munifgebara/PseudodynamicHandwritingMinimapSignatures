"""Run the fixed LPQ-RGB visual stroke-width Minimap V2 ensemble."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.minimap_v2_best_ensemble import (  # noqa: E402
    FIXED_TASKS,
    BestEnsembleConfig,
    run_minimap_v2_best_ensemble,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimaps-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("dataset") / "PaHaW" / "PaHaW_files" / "corpus_PaHaW.xlsx",
    )
    parser.add_argument("--tasks", type=int, nargs="+", default=list(FIXED_TASKS))
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mode", choices=["quick", "moderate", "full"], default="moderate")
    parser.add_argument("--stream-logs", action="store_true")
    parser.add_argument("--validate-cpu-gpu-equivalence", action="store_true")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run the experiment."""

    args = parse_args()
    config = BestEnsembleConfig(
        minimaps_root=args.minimaps_root,
        output_root=args.output_root,
        metadata=args.metadata,
        tasks=tuple(args.tasks),
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        repeats=args.repeats,
        random_seed=args.random_seed,
        device=args.device,
        batch_size=args.batch_size,
        mode=args.mode,
        stream_logs=args.stream_logs,
        validate_cpu_gpu_equivalence=args.validate_cpu_gpu_equivalence,
        allow_cpu_fallback=args.allow_cpu_fallback,
        overwrite=args.overwrite,
        resume=args.resume,
    )
    result = run_minimap_v2_best_ensemble(config)
    ensemble = result["final_metrics"]["weighted_ensemble"]
    print("\nMinimap V2 best ensemble completed")
    print(f"GitHub issue: {result['issue']}")
    print(f"Subjects: {result['dataset_summary']['subjects']}")
    print(f"Weighted ensemble Macro F1: {ensemble['macro_f1']:.4f}")
    print(f"Weighted ensemble Balanced Accuracy: {ensemble['balanced_accuracy']:.4f}")
    print("Outputs: outputs/metrics/minimap_v2_best_ensemble")


if __name__ == "__main__":
    main()
