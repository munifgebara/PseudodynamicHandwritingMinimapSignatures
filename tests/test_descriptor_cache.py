from pathlib import Path

import numpy as np
from PIL import Image

from pdhms.ml.minimap_texture_search import TextureSearchSample, _load_or_create_descriptor_cache
from pdhms.features.texture_descriptors import TextureImageConfig


def test_descriptor_cache_invalidates_when_image_changes(tmp_path: Path) -> None:
    image_path = tmp_path / "subject_00001_task_02_v1.png"
    Image.fromarray(np.full((32, 32, 3), 255, dtype=np.uint8)).save(image_path)
    sample = TextureSearchSample(image_path, "00001", 2, "H", 60.0, "F")
    config = TextureImageConfig(image_size=32)

    first = _load_or_create_descriptor_cache("semantic_color_statistics", [sample], config, tmp_path / "cache")
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(image_path)
    second = _load_or_create_descriptor_cache("semantic_color_statistics", [sample], config, tmp_path / "cache")

    assert first["manifest"]["checksum"] != second["manifest"]["checksum"]
