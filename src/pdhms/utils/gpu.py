"""Optional GPU backend detection for experiment pipelines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import subprocess
from typing import Any


@dataclass(frozen=True)
class ComputeDevice:
    """Resolved compute device for optional acceleration."""

    requested: str
    selected: str
    backend: str
    cuda_available: bool
    gpu_name: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)


def detect_nvidia_gpu_name() -> str | None:
    """Return the first NVIDIA GPU name reported by nvidia-smi, if available."""

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            check=False,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return names[0] if names else None


def resolve_compute_device(policy: str = "auto") -> ComputeDevice:
    """Resolve a device policy to a concrete optional compute backend.

    The project still relies on scikit-learn for classical model selection,
    so GPU acceleration is currently limited to descriptor extraction paths
    that explicitly implement a CUDA backend.
    """

    normalized = policy.lower().strip()
    if normalized not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device policy: {policy}")
    gpu_name = detect_nvidia_gpu_name()
    if normalized == "cpu":
        return ComputeDevice(
            requested=policy,
            selected="cpu",
            backend="numpy",
            cuda_available=False,
            gpu_name=gpu_name,
            reason="CPU was explicitly requested.",
        )

    try:
        import torch  # type: ignore[import-not-found]

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            name = str(torch.cuda.get_device_name(0))
            return ComputeDevice(
                requested=policy,
                selected="cuda",
                backend="torch",
                cuda_available=True,
                gpu_name=name,
                reason="PyTorch CUDA backend is available.",
            )
    except Exception as exc:  # pragma: no cover - depends on optional local installs
        if normalized == "cuda":
            raise RuntimeError(
                "CUDA was requested, but PyTorch with CUDA is not available. "
                "Install a CUDA-enabled PyTorch build or use --device auto/--device cpu."
            ) from exc
        return ComputeDevice(
            requested=policy,
            selected="cpu",
            backend="numpy",
            cuda_available=False,
            gpu_name=gpu_name,
            reason=f"NVIDIA GPU detected but PyTorch CUDA backend is unavailable: {type(exc).__name__}.",
        )

    if normalized == "cuda":
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() returned False. "
            "Install a CUDA-enabled PyTorch build or use --device auto/--device cpu."
        )
    return ComputeDevice(
        requested=policy,
        selected="cpu",
        backend="numpy",
        cuda_available=False,
        gpu_name=gpu_name,
        reason="No CUDA backend is available for Python descriptor extraction.",
    )
