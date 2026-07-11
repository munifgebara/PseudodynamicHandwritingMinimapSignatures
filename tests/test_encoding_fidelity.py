import numpy as np

from pdhms.visualization.encoding_fidelity import _audit_normalized_values


def test_encoding_quantization_metrics_are_finite() -> None:
    result = _audit_normalized_values("velocity", np.linspace(0, 1, 20))

    assert result.n_values == 20
    assert np.isfinite(result.mae)
    assert np.isfinite(result.rmse)
    assert result.unique_levels > 1
