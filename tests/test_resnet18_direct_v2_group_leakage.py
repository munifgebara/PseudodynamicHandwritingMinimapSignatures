from __future__ import annotations

from pathlib import Path

from pdhms.ml.minimap_v2_resnet18 import EXPECTED_SPLIT_CHECKSUM, assert_subject_disjoint, load_and_validate_splits


def test_no_subject_appears_in_train_and_test_for_outer_splits() -> None:
    validation = load_and_validate_splits(
        Path("outputs/metrics/minimap_v2_best_ensemble/cv_splits.json"),
        expected_checksum=EXPECTED_SPLIT_CHECKSUM,
    )
    for split in validation.splits:
        assert_subject_disjoint(split["train_subject_ids"], split["test_subject_ids"])
