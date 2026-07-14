"""Run safe translation augmentation for direct ResNet-18 Minimap V2 classification."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.ml.minimap_v2_resnet18 import (  # noqa: E402
    FIXED_TASKS,
    ResNet18Config,
    run_resnet18_direct,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimaps-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--tasks", type=int, nargs="+", default=list(FIXED_TASKS))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--augmentation", choices=["safe-translation"], default="safe-translation")
    parser.add_argument("--translation-probability", type=float, default=0.80)
    parser.add_argument("--max-shift-pixels", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--mode", choices=["smoke", "moderate", "full"], default="moderate")
    parser.add_argument("--amp", dest="amp", action="store_true")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=False)
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--stream-logs", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run the safe augmentation experiment."""

    args = parse_args()
    config = ResNet18Config(
        minimaps_root=args.minimaps_root,
        metadata=args.metadata,
        splits=args.splits,
        output_root=args.output_root,
        tasks=tuple(args.tasks),
        repeats=args.repeats,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        early_stopping_patience=args.early_stopping_patience,
        batch_size=args.batch_size,
        device=args.device,
        random_seed=args.random_seed,
        mode=args.mode,
        no_augmentation=False,
        augmentation=args.augmentation,
        translation_probability=args.translation_probability,
        max_shift_pixels=args.max_shift_pixels,
        output_namespace="minimap_v2_resnet18_safe_aug",
        github_issue="GH-22",
        issue_url="https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/22",
        method_name="Pretrained ResNet-18 Direct Minimap V2 with Safe Canvas Translation",
        compare_with_no_augmentation=True,
        amp=args.amp,
        allow_cpu_fallback=args.allow_cpu_fallback,
        stream_logs=args.stream_logs,
        overwrite=args.overwrite,
        resume=args.resume,
    )
    result = run_resnet18_direct(config)
    ensemble = result["final_metrics"]["resnet18_weighted_ensemble"]
    print("\nResNet-18 Safe Augmentation Minimap V2 completed")
    print(f"GitHub issue: {result['issue']}")
    print(f"Subjects: {result['dataset_summary']['subjects']}")
    print(f"Weighted ensemble Macro F1: {ensemble['macro_f1']:.4f}")
    print(f"Weighted ensemble Balanced Accuracy: {ensemble['balanced_accuracy']:.4f}")
    print("Outputs: outputs/metrics/minimap_v2_resnet18_safe_aug")


if __name__ == "__main__":
    main()
