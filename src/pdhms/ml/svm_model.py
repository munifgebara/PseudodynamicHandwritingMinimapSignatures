"""SVM model construction for minimap classification experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SVMKernel = Literal["linear", "rbf"]
VALID_SVM_KERNELS: tuple[SVMKernel, ...] = ("linear", "rbf")


@dataclass(frozen=True)
class SVMModelConfig:
    """Configuration for an SVM experiment model."""

    kernel: SVMKernel = "linear"
    class_weight: str | dict[str, float] | None = "balanced"
    probability: bool = True
    random_seed: int = 42
    c_value: float = 1.0
    gamma: str | float = "scale"


def create_svm_pipeline(config: SVMModelConfig) -> Pipeline:
    """Create a StandardScaler + SVC pipeline for LBP features."""

    if config.kernel not in VALID_SVM_KERNELS:
        raise ValueError(f"Unsupported SVM kernel: {config.kernel}")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel=config.kernel,
                    C=config.c_value,
                    gamma=config.gamma,
                    class_weight=config.class_weight,
                    probability=config.probability,
                    random_state=config.random_seed,
                ),
            ),
        ]
    )


def create_default_svm_pipeline(
    *,
    kernel: SVMKernel = "linear",
    probability: bool = True,
    random_seed: int = 42,
) -> Pipeline:
    """Create the default balanced SVM pipeline used by CLI experiments."""

    return create_svm_pipeline(
        SVMModelConfig(
            kernel=kernel,
            probability=probability,
            random_seed=random_seed,
        )
    )
