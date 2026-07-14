"""Subject leakage checks for XAI checkpoints."""

import pytest

from scripts.run_minimap_v2_resnet18_xai import no_leakage_or_raise


def test_training_subject_cannot_be_explained() -> None:
    checkpoint = {"train_subjects": ["17"], "test_subjects": ["18"]}

    with pytest.raises(RuntimeError, match="Leakage"):
        no_leakage_or_raise(checkpoint, "17")

