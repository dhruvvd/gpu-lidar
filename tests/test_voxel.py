import mlx.core as mx
import numpy as np
import pytest
from kiss_icp.voxelization import voxel_down_sample

from glidar.data import load
from glidar.voxel import SORTS, keys, keys_metal, voxel_filter


@pytest.fixture(scope="module")
def scan():
    return load("sim", 2)[0][1]


def cubes(p, size):
    return set(map(tuple, np.floor(np.asarray(p, np.float64) / size).astype(int)))


@pytest.mark.parametrize("how", [("mlx", "mlx"), ("two_pass", "mlx"), ("mine", "mlx"), ("mine", "mine")])
@pytest.mark.parametrize("size", [0.5, 1.5])
def test_same_cubes_as_kiss_icp(scan, how, size):
    ours = voxel_filter(scan, size, *how)
    a, b = cubes(ours, size), cubes(voxel_down_sample(scan.astype(np.float64), size), size)
    # float32 vs float64 can disagree for a point sitting exactly on a cube wall
    assert len(a ^ b) <= 0.002 * len(b)
    assert len(ours) - len(a) <= 0.002 * len(b)


def test_keeps_real_points(scan):
    real = set(map(tuple, scan.tolist()))
    assert all(tuple(p) in real for p in voxel_filter(scan, 1.5).astype(np.float32).tolist())


@pytest.mark.parametrize("name", list(SORTS))
def test_sorts(name):
    k = mx.array(np.random.default_rng(0).integers(0, 2 ** 30, 100_003).astype(np.uint32))
    s = np.array(k[SORTS[name](k)])
    np.testing.assert_array_equal(s, np.sort(np.array(k)))


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Mac GPU")
def test_metal_example_kernel(scan):
    p = mx.array(scan)
    assert (np.array(keys(p, 0.5)) != np.array(keys_metal(p, 0.5))).mean() < 0.002
