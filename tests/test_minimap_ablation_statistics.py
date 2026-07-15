from __future__ import annotations

import pdhms.ml.minimap_v2_color_width_ablation as ablation
from minimap_ablation_helpers import tiny_ablation_config


def test_paired_contrasts_are_subject_aligned_and_holm_corrected(tmp_path) -> None:
    rows = []
    labels = {"00001": "H", "00002": "PD", "00003": "H", "00004": "PD"}
    probabilities = {
        "mono_fixed": [0.2, 0.6, 0.8, 0.4],
        "rgb_fixed": [0.1, 0.8, 0.7, 0.6],
        "mono_speed": [0.3, 0.7, 0.6, 0.5],
        "rgb_speed_v2": [0.1, 0.9, 0.4, 0.8],
    }
    for variant, values in probabilities.items():
        for subject_id, probability in zip(labels, values, strict=True):
            rows.append(
                {
                    "variant": variant,
                    "subject_id": subject_id,
                    "true_label": labels[subject_id],
                    "mean_probability": probability,
                    "final_prediction": "PD" if probability >= 0.5 else "H",
                }
            )
    config = tiny_ablation_config(tmp_path)

    contrasts, stats = ablation.paired_contrast_rows(rows, config)

    assert len(contrasts) == 5
    assert all("holm_p" in row for row in contrasts)
    assert stats["unit"] == "subject_id"
    assert stats["holm_bonferroni_applied_to"] == [row["contrast_id"] for row in contrasts]
