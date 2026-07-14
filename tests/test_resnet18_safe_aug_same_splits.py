from __future__ import annotations

from pathlib import Path

from pdhms.ml.minimap_v2_resnet18 import EXPECTED_SPLIT_CHECKSUM, load_and_validate_splits


def test_safe_aug_reuses_exact_outer_splits() -> None:
    validation = load_and_validate_splits(
        Path("outputs/metrics/minimap_v2_best_ensemble/cv_splits.json"),
        expected_checksum=EXPECTED_SPLIT_CHECKSUM,
    )

    assert validation.canonical_checksum == EXPECTED_SPLIT_CHECKSUM
    assert len(validation.splits) == 25
    assert len(validation.subjects) == 75


def test_safe_aug_outer_splits_have_no_group_leakage() -> None:
    validation = load_and_validate_splits(
        Path("outputs/metrics/minimap_v2_best_ensemble/cv_splits.json"),
        expected_checksum=EXPECTED_SPLIT_CHECKSUM,
    )

    for split in validation.splits:
        assert set(split["train_subject_ids"]).isdisjoint(set(split["test_subject_ids"]))
