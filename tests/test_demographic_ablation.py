from pdhms.ml.minimap_texture_search import _demographic_ablation_rows


def test_demographic_ablation_keeps_missing_scenarios_unavailable() -> None:
    rows = [
        {"scenario": "texture_only", "macro_f1": 0.6, "status": "completed"},
        {"scenario": "texture_age_sex", "macro_f1": 0.7, "status": "completed"},
    ]

    ablation = _demographic_ablation_rows(rows)

    by_scenario = {row["scenario"]: row for row in ablation}
    assert by_scenario["age_sex_only"]["status"] == "unavailable"
    assert by_scenario["texture_only"]["macro_f1"] == 0.6
