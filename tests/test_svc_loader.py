from pathlib import Path

import numpy as np

from pdhms.pahaw.svc_loader import SVC_COLUMNS, load_svc_file


def test_load_svc_file_preserves_column_order(tmp_path: Path) -> None:
    svc_path = tmp_path / "00001__2_1.svc"
    svc_path.write_text(
        "2\n"
        "10 20 100 1 300 400 500\n"
        "11 21 110 0 301 401 501\n",
        encoding="utf-8",
    )

    data = load_svc_file(svc_path)

    assert SVC_COLUMNS == (
        "y",
        "x",
        "timestamp",
        "state",
        "azimuth",
        "altitude",
        "pressure",
    )
    assert len(data) == 2
    np.testing.assert_array_equal(data.y, np.array([10, 11], dtype=float))
    np.testing.assert_array_equal(data.x, np.array([20, 21], dtype=float))
    np.testing.assert_array_equal(data.timestamp, np.array([100, 110], dtype=float))
