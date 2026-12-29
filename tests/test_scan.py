import mlx.core as mx
import numpy as np
import pytest

from glidar.scan import SCANS


@pytest.mark.parametrize("name", list(SCANS))
@pytest.mark.parametrize("n", [1, 2, 31, 32, 33, 1023, 1024, 1025, 100_000, 1_048_577])
def test_matches_numpy(name, n):
    x = np.random.default_rng(n).integers(0, 10, n).astype(np.int32)
    got = np.array(SCANS[name](mx.array(x)))
    np.testing.assert_array_equal(got, np.cumsum(x))
