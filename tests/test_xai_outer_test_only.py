"""OOF-only checks for ResNet-18 XAI."""

import pytest

from scripts.run_minimap_v2_resnet18_xai import no_leakage_or_raise


def test_outer_test_subject_passes() -> None:
    checkpoint = {"train_subjects": ["1", "2"], "test_subjects": ["3"]}

    no_leakage_or_raise(checkpoint, "3")


def test_non_outer_test_subject_fails() -> None:
    checkpoint = {"train_subjects": ["1", "2"], "test_subjects": ["3"]}

    with pytest.raises(RuntimeError, match="OOF violation"):
        no_leakage_or_raise(checkpoint, "4")

