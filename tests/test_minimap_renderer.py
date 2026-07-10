from pathlib import Path

import numpy as np

from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_renderer import MinimapRenderConfig, render_minimap_image


def test_render_minimap_image_creates_non_blank_rgb_image() -> None:
    data = SVCData(
        path=Path("synthetic.svc"),
        points=np.array(
            [
                [0, 0, 0, 1, 10, 20, 100],
                [10, 10, 10, 1, 20, 30, 300],
                [20, 20, 20, 0, 30, 40, 500],
                [30, 30, 30, 1, 40, 50, 700],
            ],
            dtype=float,
        ),
    )

    image = render_minimap_image(
        data,
        config=MinimapRenderConfig(image_size=128, margin=8, include_air=True),
    )

    pixels = np.asarray(image)
    assert image.mode == "RGB"
    assert image.size == (128, 128)
    assert np.any(pixels != 255)
