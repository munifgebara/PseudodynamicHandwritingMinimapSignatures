"""Tests for optional GPU acceleration hooks."""

from __future__ import annotations

import numpy as np
from pathlib import Path

from pdhms.features.texture_descriptors import extract_descriptor_block
from pdhms.ml.minimap_texture_search import MinimapTextureSearchConfig
from pdhms.utils.gpu import ComputeDevice, resolve_compute_device


def test_resolve_compute_device_cpu_policy() -> None:
    device = resolve_compute_device("cpu")

    assert isinstance(device, ComputeDevice)
    assert device.selected == "cpu"
    assert device.backend == "numpy"


def test_texture_search_config_accepts_device_policy() -> None:
    config = MinimapTextureSearchConfig(
        issue_id="GH-test",
        issue_url="https://example.test/issues/1",
        minimaps_root=Path("dataset/minimaps"),
        metadata_path=Path("metadata.xlsx"),
        output_root=Path("outputs"),
        tasks=(2,),
        device="auto",
    )

    assert config.device == "auto"


def test_gabor_descriptor_cpu_fallback_is_finite() -> None:
    image = np.full((32, 32, 3), 255, dtype=np.uint8)
    image[8:24, 14:18, 0] = 120

    result = extract_descriptor_block(image, "gabor_grayscale", device="cpu")

    assert result.status == "completed"
    assert result.values.size > 0
    assert np.all(np.isfinite(result.values))
    assert "numpy_cpu" in result.note
