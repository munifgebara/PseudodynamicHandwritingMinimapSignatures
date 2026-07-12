from pdhms.ml.nested_group_cv import repeated_stratified_group_splits


def test_modalities_can_reuse_exact_same_shared_splits() -> None:
    subjects = [f"{index:05d}" for index in range(12)]
    labels = ["H", "PD"] * 6

    dynamic_splits = repeated_stratified_group_splits(labels, subjects, n_splits=3, repeats=2, random_seed=42)
    minimap_splits = repeated_stratified_group_splits(labels, subjects, n_splits=3, repeats=2, random_seed=42)

    assert [split.test_indices.tolist() for split in dynamic_splits] == [
        split.test_indices.tolist() for split in minimap_splits
    ]
    for split in dynamic_splits:
        train_subjects = {subjects[index] for index in split.train_indices}
        test_subjects = {subjects[index] for index in split.test_indices}
        assert train_subjects.isdisjoint(test_subjects)
