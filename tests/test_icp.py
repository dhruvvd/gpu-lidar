import mlx.core as mx
import numpy as np
from kiss_icp.voxelization import voxel_down_sample

from glidar import icp
from glidar.data import load


def test_1_nearest():
    r = np.random.default_rng(0)
    m = r.uniform(-15, 15, (4000, 3)).astype(np.float32)
    q = r.uniform(-16, 16, (500, 3)).astype(np.float32)
    got, d2 = map(np.asarray, icp.nearest(q, m, 1.0))
    true = ((q[:, None] - m[None]) ** 2).sum(-1)
    near = true.min(1) < 0.99
    assert near.sum() > 100
    np.testing.assert_allclose(d2[near], true.min(1)[near], rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(got[near], m[true.argmin(1)][near], rtol=1e-5)
    assert (d2[~near] >= 0.98).all()


def test_2_normal_equations():
    """b must be the slope of the robust cost, and pairs beyond max_dist must not count."""
    r = np.random.default_rng(1)
    q = r.uniform(-5, 5, (50, 3))
    target = q + r.normal(0, 0.3, (50, 3))
    target[0] = q[0] + 10
    k, d2 = 0.7, ((q - target) ** 2).sum(1)
    H, b = map(np.asarray, icp.normal_equations(q, target, d2, 3.0, k))

    def cost(dx):
        T = icp.small_move(dx)
        e2 = (((q @ T[:3, :3].T + T[:3, 3]) - target)[1:] ** 2).sum(1)
        return 0.5 * (k * e2 / (k + e2)).sum()
    slope = [(cost(h) - cost(-h)) / 2e-5 for h in 1e-5 * np.eye(6)]
    np.testing.assert_allclose(b, slope, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(H, H.T, rtol=1e-3, atol=1e-3)
    J = np.concatenate([np.tile(np.eye(3), (49, 1, 1)),
                        [[[0, z, -y], [-z, 0, x], [y, -x, 0]] for x, y, z in q[1:]]], 2)
    w = (k / (k + d2[1:])) ** 2
    np.testing.assert_allclose(H, np.einsum("nji,n,njk->ik", J, w, J), rtol=1e-3, atol=1e-2)


def test_2_normal_equations_stays_in_mlx():
    q = mx.array([[1.0, 2.0, 3.0]])
    H, b = icp.normal_equations(q, q, mx.array([0.0]), 1.0, 0.7)
    assert isinstance(H, mx.array)
    assert isinstance(b, mx.array)


def test_3_align_recovers_a_known_move():
    pts = voxel_down_sample(load(2)[0][0], 0.5)
    move = icp.small_move(np.array([0.3, -0.2, 0.05, 0.0, 0.01, 0.03]))
    back = np.linalg.inv(move)
    moved = pts[::3] @ back[:3, :3].T + back[:3, 3]
    far = np.eye(4)
    far[:3, 3] = [5000, -3000, 10]                       # catches float32 precision bugs
    T, _ = icp.align(moved, pts + far[:3, 3], far, 2.0, 0.7)
    np.testing.assert_allclose(T, far @ move, atol=2e-3)
