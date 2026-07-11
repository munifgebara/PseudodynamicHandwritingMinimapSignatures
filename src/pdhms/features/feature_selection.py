"""Feature reduction steps used inside sklearn pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif

FeatureReductionKind = Literal["none", "variance", "select_k_best", "pca"]


@dataclass(frozen=True)
class FeatureReductionConfig:
    """Feature reduction configuration fitted only on training folds."""

    kind: FeatureReductionKind = "none"
    k: int | str = "all"
    pca_variance: float = 0.95

    @property
    def label(self) -> str:
        """Return a compact label for reports."""

        if self.kind == "select_k_best":
            return f"select_k_best_{self.k}"
        if self.kind == "pca":
            return f"pca_{self.pca_variance:.2f}"
        return self.kind


def build_feature_reduction_step(config: FeatureReductionConfig):
    """Build a sklearn transformer or ``None`` for no reduction."""

    if config.kind == "none":
        return None
    if config.kind == "variance":
        return VarianceThreshold()
    if config.kind == "select_k_best":
        return SelectKBest(score_func=f_classif, k=config.k)
    if config.kind == "pca":
        return PCA(n_components=config.pca_variance, svd_solver="full")
    raise ValueError(f"Unsupported feature reduction kind: {config.kind}")


def final_feature_count(model, original_count: int) -> int:
    """Return the final number of features after a fitted reduction step."""

    if hasattr(model, "named_steps") and "feature_reduction" in model.named_steps:
        reducer = model.named_steps["feature_reduction"]
        if hasattr(reducer, "get_support"):
            return int(sum(reducer.get_support()))
        if hasattr(reducer, "n_components_"):
            return int(reducer.n_components_)
    return int(original_count)
