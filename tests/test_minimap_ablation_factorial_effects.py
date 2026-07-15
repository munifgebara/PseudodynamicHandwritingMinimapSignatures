from __future__ import annotations

from pdhms.ml.minimap_v2_color_width_ablation import factorial_effect_rows


def test_factorial_interaction_equivalent_forms_match() -> None:
    contrasts = [
        {"contrast_id": "color_at_fixed_width", "delta_macro_f1": 0.04},
        {"contrast_id": "color_at_speed_width", "delta_macro_f1": 0.07},
        {"contrast_id": "width_in_monochrome", "delta_macro_f1": 0.02},
        {"contrast_id": "width_with_color", "delta_macro_f1": 0.05},
        {"contrast_id": "full_v2_vs_minimal", "delta_macro_f1": 0.09},
    ]

    rows = factorial_effect_rows(contrasts)
    form_1 = next(row for row in rows if row["effect"] == "color_width_interaction_form_1")
    form_2 = next(row for row in rows if row["effect"] == "color_width_interaction_form_2")

    assert abs(float(form_1["macro_f1_difference"]) - float(form_2["macro_f1_difference"])) < 1e-12
    assert form_2["absolute_difference_between_forms"] < 1e-12
