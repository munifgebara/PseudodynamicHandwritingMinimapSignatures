import pytest

from pdhms.ml.controlled_ablation import (
    assert_single_level,
    fusion_ablation_specs,
    modeling_ablation_specs,
    task_descriptor_ablation_specs,
)


def test_controlled_ablation_specs_keep_levels_separate() -> None:
    assert {spec.level for spec in task_descriptor_ablation_specs()} == {"task"}
    assert {spec.level for spec in modeling_ablation_specs()} == {"task"}
    assert {spec.level for spec in fusion_ablation_specs()} == {"subject"}


def test_mixed_ablation_levels_are_rejected() -> None:
    rows = [
        {"experiment_id": "T0", "level": "task"},
        {"experiment_id": "S0", "level": "subject"},
    ]

    with pytest.raises(ValueError):
        assert_single_level(rows, "task")
