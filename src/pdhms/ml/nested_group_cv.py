"""Repeated nested subject-grouped cross-validation helpers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.model_selection import GroupKFold

try:  # scikit-learn >= 1.1
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover
    StratifiedGroupKFold = None  # type: ignore[assignment]


@dataclass(frozen=True)
class GroupedSplit:
    """A subject-grouped train/test split."""

    repeat: int
    fold: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    random_seed: int
    splitter: str

    def to_record(
        self,
        *,
        subject_ids: Sequence[str],
        labels: Sequence[str],
    ) -> dict[str, object]:
        """Return a JSON-serializable split record."""

        train_subjects = sorted({subject_ids[index] for index in self.train_indices})
        test_subjects = sorted({subject_ids[index] for index in self.test_indices})
        return {
            "repeat": self.repeat,
            "outer_fold": self.fold,
            "train_subject_ids": train_subjects,
            "test_subject_ids": test_subjects,
            "random_seed": self.random_seed,
            "splitter": self.splitter,
            "train_class_distribution": dict(
                Counter(labels[index] for index in self.train_indices)
            ),
            "test_class_distribution": dict(
                Counter(labels[index] for index in self.test_indices)
            ),
        }


def repeated_stratified_group_splits(
    y: Sequence[str],
    groups: Sequence[str],
    *,
    n_splits: int,
    repeats: int,
    random_seed: int,
) -> list[GroupedSplit]:
    """Create repeated outer splits shared across all methods."""

    y_array = np.asarray(y)
    group_array = np.asarray(groups)
    effective_splits = effective_group_fold_count(y_array, group_array, n_splits)
    if effective_splits < 2:
        raise ValueError("At least two grouped folds are required.")

    splits: list[GroupedSplit] = []
    for repeat in range(repeats):
        seed = random_seed + repeat
        splitter, splitter_name = _group_splitter(
            n_splits=effective_splits,
            random_seed=seed,
            shuffle=True,
        )
        for fold, (train_indices, test_indices) in enumerate(
            splitter.split(np.zeros(len(y_array)), y_array, group_array),
            start=1,
        ):
            _assert_group_disjoint(group_array[train_indices], group_array[test_indices])
            splits.append(
                GroupedSplit(
                    repeat=repeat + 1,
                    fold=fold,
                    train_indices=np.asarray(train_indices, dtype=int),
                    test_indices=np.asarray(test_indices, dtype=int),
                    random_seed=seed,
                    splitter=splitter_name,
                )
            )
    return splits


def inner_group_splits(
    y: Sequence[str],
    groups: Sequence[str],
    *,
    n_splits: int,
    random_seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create grouped inner splits within an outer training fold."""

    y_array = np.asarray(y)
    group_array = np.asarray(groups)
    effective_splits = effective_group_fold_count(y_array, group_array, n_splits)
    if effective_splits < 2:
        return []
    splitter, _ = _group_splitter(
        n_splits=effective_splits,
        random_seed=random_seed,
        shuffle=True,
    )
    splits = []
    for train_indices, validation_indices in splitter.split(
        np.zeros(len(y_array)),
        y_array,
        group_array,
    ):
        _assert_group_disjoint(
            group_array[train_indices],
            group_array[validation_indices],
        )
        splits.append(
            (np.asarray(train_indices, dtype=int), np.asarray(validation_indices, dtype=int))
        )
    return splits


def effective_group_fold_count(
    y: Sequence[str],
    groups: Sequence[str],
    requested_splits: int,
) -> int:
    """Return the maximum valid grouped fold count preserving class groups."""

    group_labels: dict[str, str] = {}
    for label, group in zip(y, groups):
        group_labels.setdefault(str(group), str(label))
    class_counts = Counter(group_labels.values())
    if not group_labels or not class_counts:
        return 0
    return int(min(requested_splits, len(group_labels), min(class_counts.values())))


def _group_splitter(*, n_splits: int, random_seed: int, shuffle: bool):
    if StratifiedGroupKFold is not None:
        return (
            StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=shuffle,
                random_state=random_seed if shuffle else None,
            ),
            "StratifiedGroupKFold",
        )
    return GroupKFold(n_splits=n_splits), "GroupKFold"


def _assert_group_disjoint(train_groups: Sequence[str], test_groups: Sequence[str]) -> None:
    overlap = set(train_groups).intersection(set(test_groups))
    if overlap:
        raise ValueError(f"Grouped split leakage detected for subjects: {sorted(overlap)}")
