from pathlib import Path

import numpy as np

from pdhms.features.dynamic_features import (
    extract_dynamic_features,
    extract_dynamic_features_from_file,
    velocity_from_samples,
)
from pdhms.pahaw.svc_loader import SVCData


def test_velocity_has_no_infinite_values_with_repeated_timestamps() -> None:
    velocity = velocity_from_samples([0, 1, 3], [0, 0, 0], [0, 0, 10])

    assert np.isfinite(velocity).all()


def test_pressure_features_use_pen_down_only() -> None:
    data = SVCData(
        path=Path("synthetic.svc"),
        points=np.array(
            [
                [0, 0, 0, 1, 0, 1, 10],
                [0, 1, 10, 1, 0, 1, 20],
                [0, 2, 20, 0, 0, 1, 999],
            ],
            dtype=float,
        ),
    )

    features, warnings = extract_dynamic_features(data)

    assert warnings == ()
    assert features["pressure_pen_down_mean"] == 15.0
    assert features["pressure_pen_down_max"] == 20.0


def test_incomplete_svc_file_returns_warning(tmp_path: Path) -> None:
    path = tmp_path / "00001__2_1.svc"
    path.write_text("3\n0 0 0 1 0 1 10\n0 1 10 1 0 1 20\n", encoding="utf-8")

    result = extract_dynamic_features_from_file(path, subject_id="00001", task_id=2)

    assert any("declared_count_mismatch" in warning for warning in result.warnings)
