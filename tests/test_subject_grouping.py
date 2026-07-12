import numpy as np

from pdhms.ml.nested_group_cv import repeated_stratified_group_splits


def test_outer_splits_keep_subjects_disjoint() -> None:
    y = np.array(["H", "H", "PD", "PD", "H", "PD"])
    groups = np.array(["s1", "s2", "s3", "s4", "s5", "s6"])

    splits = repeated_stratified_group_splits(y, groups, n_splits=3, repeats=2, random_seed=7)

    assert len(splits) == 6
    for split in splits:
        assert set(groups[split.train_indices]).isdisjoint(set(groups[split.test_indices]))
