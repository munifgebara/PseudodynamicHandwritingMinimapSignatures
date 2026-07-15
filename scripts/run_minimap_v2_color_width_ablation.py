"""Run the Minimap V2 color and stroke-width 2x2 ablation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.minimap_v2_color_width_ablation import (  # noqa: E402
    FIXED_TASKS,
    VARIANT_ORDER,
    AblationConfig,
    run_minimap_v2_color_width_ablation,
)


def parse_bool(value: str) -> bool:
    """Parse true/false CLI values."""

    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected true or false, got {value!r}.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svc-root", dest="signal_root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--existing-v2-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--minimap-output-root", type=Path, default=Path("dataset") / "minimaps_ablation")
    parser.add_argument("--tasks", type=int, nargs="+", default=list(FIXED_TASKS))
    parser.add_argument("--variants", choices=list(VARIANT_ORDER), nargs="+", default=list(VARIANT_ORDER))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--bootstrap-resamples", type=int, default=500)
    parser.add_argument("--permutation-resamples", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--mode", choices=["smoke", "quick", "moderate", "full"], default="moderate")
    parser.add_argument("--stream-logs", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--semantic-color", type=parse_bool, default=True)
    parser.add_argument("--speed-width", type=parse_bool, default=True)
    parser.add_argument("--fixed-width", type=int, default=4)
    parser.add_argument("--pen-down-color", type=int, nargs=3, default=(30, 30, 30))
    parser.add_argument("--pen-up-color", type=int, nargs=3, default=(225, 225, 225))
    parser.add_argument("--canvas-size", type=int, default=512)
    parser.add_argument("--background-color", type=int, nargs=3, default=(255, 255, 255))
    return parser.parse_args()


def main() -> None:
    """Run the experiment."""

    args = parse_args()
    permutation_resamples = (
        args.bootstrap_resamples
        if args.permutation_resamples is None
        else args.permutation_resamples
    )
    _ = (args.semantic_color, args.speed_width)
    config = AblationConfig(
        signal_root=args.signal_root,
        metadata=args.metadata,
        existing_v2_root=args.existing_v2_root,
        splits=args.splits,
        output_root=args.output_root,
        minimap_output_root=args.minimap_output_root,
        tasks=tuple(args.tasks),
        variants=tuple(args.variants),
        repeats=args.repeats,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        bootstrap_resamples=args.bootstrap_resamples,
        permutation_resamples=permutation_resamples,
        random_seed=args.random_seed,
        mode=args.mode,
        stream_logs=args.stream_logs,
        overwrite=args.overwrite,
        resume=args.resume,
        canvas_size=args.canvas_size,
        fixed_width=args.fixed_width,
        pen_down_color=tuple(args.pen_down_color),
        pen_up_color=tuple(args.pen_up_color),
        background_color=tuple(args.background_color),
    )
    result = run_minimap_v2_color_width_ablation(config)
    metrics = result["metrics"]["final_by_variant"]["rgb_speed_v2"]["weighted_ensemble"]
    print("\nMinimap V2 color/width ablation completed")
    print(f"GitHub issue: {result['issue']}")
    print(f"Subjects: {result['dataset_summary']['subjects']}")
    print(f"RGB_SPEED_V2 Macro F1: {metrics['macro_f1']:.4f}")
    print(f"RGB_SPEED_V2 Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print("Outputs: outputs/metrics/minimap_v2_color_width_ablation")


if __name__ == "__main__":
    main()
