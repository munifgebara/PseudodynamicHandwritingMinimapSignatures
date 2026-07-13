from __future__ import annotations

import numpy as np

from pdhms.features.lpq_rgb import extract_lpq_rgb_features_cuda, extract_lpq_rgb_features_from_array
from pdhms.ml.minimap_v2_best_ensemble import cosine_similarity


def test_lpq_cpu_cuda_paths_are_equivalent_with_fallback() -> None:
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    image[16:48, 20:44] = [120, 90, 160]

    cpu = extract_lpq_rgb_features_from_array(image)
    cuda = extract_lpq_rgb_features_cuda(image, allow_cpu_fallback=True)

    assert cpu.shape == cuda.shape
    assert np.max(np.abs(cpu - cuda)) <= 1e-6
    assert cosine_similarity(cpu, cuda) >= 0.999999
