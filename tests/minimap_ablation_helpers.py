from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from pdhms.ml.minimap_v2_color_width_ablation import (
    FIXED_TASKS,
    VARIANT_ORDER,
    AblationConfig,
    AblationSample,
    variant_renderer_config,
)
from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_v2 import (
    RobustRange,
    TaskScalingProfile,
    encode_segments_v2,
    render_minimap_v2_image,
)


def synthetic_svc_data() -> SVCData:
    points = np.asarray(
        [
            [20, 20, 0, 1, 100, 100, 100],
            [20, 220, 15, 1, 200, 300, 700],
            [120, 260, 260, 1, 800, 700, 900],
            [180, 280, 310, 0, 300, 400, 200],
            [180, 60, 380, 0, 500, 600, 500],
            [230, 60, 430, 1, 700, 800, 600],
            [250, 250, 760, 1, 900, 900, 1000],
        ],
        dtype=np.float64,
    )
    return SVCData(path=Path("synthetic.svc"), points=points)


def synthetic_profile() -> TaskScalingProfile:
    return TaskScalingProfile(
        task_id=1,
        speed_log=RobustRange(0.0, 4.0),
        pressure=RobustRange(0.0, 1000.0),
        altitude=RobustRange(0.0, 1000.0),
        azimuth=RobustRange(0.0, 1000.0),
        file_count=1,
        segment_count=6,
        pen_down_pressure_count=5,
        corrected_speed_segments=0,
        device_used="cpu",
    )


def tiny_ablation_config(tmp_path: Path | None = None) -> AblationConfig:
    root = Path(".") if tmp_path is None else tmp_path
    return AblationConfig(
        signal_root=root,
        metadata=root / "metadata.xlsx",
        existing_v2_root=root / "minimaps_v2",
        splits=root / "cv_splits.json",
        output_root=root / "outputs",
        minimap_output_root=root / "minimaps_ablation",
        repeats=1,
        outer_folds=1,
        inner_folds=2,
        bootstrap_resamples=50,
        permutation_resamples=50,
        mode="smoke",
    )


def render_variant_array(variant: str) -> np.ndarray:
    config = variant_renderer_config(variant, tiny_ablation_config())
    image, _ = render_minimap_v2_image(
        synthetic_svc_data(),
        synthetic_profile(),
        config=config,
    )
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def variant_widths(variant: str) -> np.ndarray:
    config = variant_renderer_config(variant, tiny_ablation_config())
    encoding = encode_segments_v2(synthetic_svc_data(), synthetic_profile(), config=config)
    return encoding.stroke_width


def foreground(rgb: np.ndarray) -> np.ndarray:
    return np.any(rgb < 250, axis=2)


def synthetic_modeling_samples() -> tuple[list[AblationSample], np.ndarray, list[dict[str, object]]]:
    subjects = [("00001", "H"), ("00002", "PD"), ("00003", "H"), ("00004", "PD")]
    samples: list[AblationSample] = []
    rows: list[np.ndarray] = []
    for variant_index, variant in enumerate(VARIANT_ORDER):
        for task_id in FIXED_TASKS:
            for subject_index, (subject_id, label) in enumerate(subjects):
                samples.append(
                    AblationSample(
                        image_path=Path(f"{variant}_{subject_id}_{task_id}.png"),
                        subject_id=subject_id,
                        task_id=task_id,
                        label=label,
                        variant=variant,
                        checksum_sha256=f"checksum-{variant}-{subject_id}-{task_id}",
                        width=512,
                        height=512,
                    )
                )
                value = float((label == "PD") + variant_index * 0.01 + task_id * 0.001)
                vector = np.full(812, value, dtype=np.float32)
                vector[subject_index] = value + subject_index * 0.1
                rows.append(vector)
    splits = [
        {
            "repeat": 1,
            "outer_fold": 1,
            "random_seed": 42,
            "splitter": "StratifiedGroupKFold",
            "train_subject_ids": ["00001", "00002"],
            "test_subject_ids": ["00003", "00004"],
            "train_class_distribution": {"H": 1, "PD": 1},
            "test_class_distribution": {"H": 1, "PD": 1},
        }
    ]
    return samples, np.vstack(rows), splits


def write_split_file(path: Path, subjects: list[str]) -> None:
    payload = {
        "checksum": "ca8d48f4647da949a4fe73dabc79e68d91e44f618ba1050bac52b147a6bf5dcf",
        "splits": [
            {
                "repeat": 1,
                "outer_fold": 1,
                "random_seed": 42,
                "splitter": "StratifiedGroupKFold",
                "train_subject_ids": subjects[:2],
                "test_subject_ids": subjects[2:],
                "train_class_distribution": {"H": 1, "PD": 1},
                "test_class_distribution": {"H": 1, "PD": 1},
            }
        ],
        "subjects": subjects,
    }
    path.write_text(__import__("json").dumps(payload), encoding="utf-8")


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path)
