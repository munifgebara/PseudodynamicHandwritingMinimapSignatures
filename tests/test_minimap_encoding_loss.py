from pathlib import Path

import numpy as np

from pdhms.pahaw.dataset_index import SVCFileInfo
from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_encoding_loss import (
    EncodingLossAuditConfig,
    analyze_svc_minimap_encoding_loss,
    compute_pressure_width_quantization_error,
    decode_rgb_to_normalized,
    encode_normalized_rgb,
)
from pdhms.visualization.minimap_renderer import MinimapRenderConfig, render_minimap


def test_rgb_quantization_loss_is_bounded_by_half_step() -> None:
    values = np.linspace(0.0, 1.0, 1001)
    encoded = encode_normalized_rgb(values)
    decoded = decode_rgb_to_normalized(encoded)
    error = np.abs(decoded - values)

    assert encoded.min() >= 30
    assert encoded.max() <= 220
    assert float(error.max()) <= (0.5 / 190.0) + 1e-12


def test_pressure_width_quantization_error_is_finite() -> None:
    values = np.linspace(0.0, 1.0, 50)
    error = compute_pressure_width_quantization_error(
        values,
        min_width=0.8,
        max_width=6.0,
        antialias_scale=3,
    )

    assert error.shape == values.shape
    assert np.all(np.isfinite(error))


def test_synthetic_rendered_minimap_can_be_audited(tmp_path: Path) -> None:
    svc_path = tmp_path / "00001__2_1.svc"
    points = np.array(
        [
            [0, 0, 0, 1, 10, 20, 100],
            [20, 20, 10, 1, 20, 30, 300],
            [40, 30, 20, 1, 30, 40, 500],
            [55, 35, 35, 1, 40, 60, 700],
        ],
        dtype=float,
    )
    with svc_path.open("w", encoding="utf-8") as file:
        file.write(f"{len(points)}\n")
        for row in points:
            file.write(" ".join(str(value) for value in row) + "\n")

    data = SVCData(path=svc_path, points=points)
    minimap_root = tmp_path / "minimaps"
    minimap_path = minimap_root / "task_02" / "subject_00001_task_02_v1.png"
    render_minimap(data, minimap_path, config=MinimapRenderConfig(image_size=96, margin=8))

    info = SVCFileInfo(path=svc_path, subject_id="00001", task_id=2, repetition_id=1)
    config = EncodingLossAuditConfig(
        dataset_root=tmp_path,
        minimaps_root=minimap_root,
        output_root=tmp_path / "outputs",
        image_size=96,
        margin=8,
        overwrite=True,
    )
    result = analyze_svc_minimap_encoding_loss(info, config)

    assert result.file_row["png_status"] == "loaded"
    assert result.file_row["n_surface_segments"] == 3
    for row in result.channel_rows:
        assert row["n_surface_segments"] == 3
        assert row["exact_mae"] is not None
        assert np.isfinite(row["exact_mae"])
        assert row["png_sample_mae"] is not None
        assert np.isfinite(row["png_sample_mae"])
