import numpy as np

from pdhms.ml.nested_group_cv import inner_group_splits


def test_inner_group_splits_keep_subjects_disjoint() -> None:
    y = np.array(["H", "H", "PD", "PD", "H", "PD"])
    groups = np.array(["s1", "s2", "s3", "s4", "s5", "s6"])

    for train, valid in inner_group_splits(y, groups, n_splits=3, random_seed=42):
        assert set(groups[train]).isdisjoint(set(groups[valid]))
