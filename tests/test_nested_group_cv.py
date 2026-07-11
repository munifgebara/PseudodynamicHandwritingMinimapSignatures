from pdhms.ml.nested_group_cv import repeated_stratified_group_splits


def test_grouped_outer_splits_have_no_subject_overlap() -> None:
    subjects = [f"{index:05d}" for index in range(12)]
    labels = ["H", "PD"] * 6

    splits = repeated_stratified_group_splits(
        labels,
        subjects,
        n_splits=3,
        repeats=2,
        random_seed=42,
    )

    assert len(splits) == 6
    for split in splits:
        train_subjects = {subjects[index] for index in split.train_indices}
        test_subjects = {subjects[index] for index in split.test_indices}
        assert train_subjects.isdisjoint(test_subjects)


def test_repeated_splits_are_reusable_across_methods() -> None:
    subjects = [f"{index:05d}" for index in range(10)]
    labels = ["H", "PD"] * 5

    first = repeated_stratified_group_splits(labels, subjects, n_splits=2, repeats=1, random_seed=7)
    second = repeated_stratified_group_splits(labels, subjects, n_splits=2, repeats=1, random_seed=7)

    assert [split.test_indices.tolist() for split in first] == [
        split.test_indices.tolist() for split in second
    ]
