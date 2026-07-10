from pathlib import Path

import numpy as np

from pdhms.pahaw.svc_loader import SVCData
from pdhms.preprocessing.kinematics import compute_segment_velocities


def test_compute_segment_velocities_uses_distance_over_time() -> None:
    data = SVCData(
        path=Path("synthetic.svc"),
        points=np.array(
            [
                [0, 0, 0, 1, 0, 0, 0],
                [4, 3, 10, 1, 0, 0, 0],
                [4, 6, 20, 1, 0, 0, 0],
            ],
            dtype=float,
        ),
    )

    velocities = compute_segment_velocities(data)

    np.testing.assert_allclose(velocities, np.array([0.5, 0.3]))
