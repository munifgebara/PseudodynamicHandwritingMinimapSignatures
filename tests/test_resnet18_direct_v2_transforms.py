from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights

from pdhms.ml.minimap_v2_resnet18 import deterministic_transform, transform_specification


def test_deterministic_transform_preserves_rgb_full_frame() -> None:
    array = np.zeros((512, 512, 3), dtype=np.uint8)
    array[:, :256] = [255, 0, 0]
    array[:, 256:] = [0, 255, 0]
    tensor = deterministic_transform(Image.fromarray(array, mode="RGB"))

    assert tuple(tensor.shape) == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()

    weights = ResNet18_Weights.IMAGENET1K_V1
    mean = torch.tensor(weights.transforms().mean).view(3, 1, 1)
    std = torch.tensor(weights.transforms().std).view(3, 1, 1)
    restored = tensor * std + mean
    assert restored[0, :, :100].mean() > restored[0, :, 124:].mean()
    assert restored[1, :, 124:].mean() > restored[1, :, :100].mean()


def test_train_validation_and_test_share_single_preprocessing_spec() -> None:
    spec = transform_specification()
    assert spec["resize"] == [224, 224]
    assert spec["source_size"] == [512, 512]
    assert spec["interpolation"] == "bilinear"
    assert spec["antialiasing"] is True
