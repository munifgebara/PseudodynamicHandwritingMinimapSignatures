from __future__ import annotations

from pathlib import Path

import numpy as np

from pdhms.pahaw.dataset_index import SVCFileInfo
from pdhms.pahaw.svc_loader import SVCData
from pdhms.visualization.minimap_v2 import (
    RobustRange,
    TaskScalingProfile,
    build_image_manifest,
    encode_segments_v2,
    v2_minimap_filename,
)


def test_v2_filename_and_manifest(tmp_path: Path) -> None:
    info = SVCFileInfo(path=tmp_path / "00001__2_1.svc", subject_id="00001", task_id=2, repetition_id=1)
    output = tmp_path / v2_minimap_filename(info)
    output.write_bytes(b"png-placeholder")
    data = SVCData(path=info.path, points=np.asarray([[0, 0, 0, 1, 0, 0, 0], [1, 0, 10, 1, 1, 1, 1]], dtype=np.float64))
    profile = TaskScalingProfile(2, RobustRange(0.0, 1.0), RobustRange(0.0, 1.0), RobustRange(0.0, 1.0), RobustRange(0.0, 1.0), 1, 1, 2, 0, "cpu")
    manifest = build_image_manifest(info=info, source_file=info.path, output_file=output, data=data, profile=profile, encoding=encode_segments_v2(data, profile), image_size=(512, 512), duration_seconds=0.1)

    assert v2_minimap_filename(info).endswith("_v2.png")
    assert "_v1" not in v2_minimap_filename(info)
    assert manifest["encoding_version"] == "2.0"
    assert manifest["minimum_stroke_width"] is not None
