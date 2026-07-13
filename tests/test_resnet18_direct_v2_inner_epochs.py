from __future__ import annotations

import inspect

from pdhms.ml import minimap_v2_resnet18 as module


def test_inner_cv_uses_grouped_splits_for_epoch_selection() -> None:
    source = inspect.getsource(module.run_inner_cv_for_task)
    assert "StratifiedGroupKFold" in source
    assert "best_epoch_row" in source
    assert "inner_macro_f1" in source


def test_outer_final_training_uses_fixed_inner_epoch_plan_without_validation() -> None:
    source = inspect.getsource(module.train_final_task_model)
    assert "run_fixed_epochs" in source
    assert "x_valid" not in source
    assert "y_valid" not in source
