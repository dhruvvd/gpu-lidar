"""SPOILER: a working version of glidar/icp.py. Write your own first.

Lines a scan up with the map (point-to-point ICP), in MLX ops.

Repeat until the scan stops moving:
  1. for every scan point, find the nearest map point in the 27 cubes around it
  2. drop pairs that are too far apart, and give bad pairs less weight
  3. add up a 6x6 system over all pairs and solve it for a small move (3 shift + 3 turn)
"""
import mlx.core as mx
import numpy as np

BITS, PER_CELL, CHUNK = 10, 20, 4096  # KISS-ICP keeps at most 20 points per map cube
_SHIFTS = mx.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], mx.int32)


class Grid:
    """Map points sorted by cube, so each cube is one contiguous run."""

    def __init__(self, points, cell):
        p = mx.array(points, mx.float32)
        self.cell = cell
        c = mx.floor(p / cell).astype(mx.int32)
        self.lo = c.min(axis=0) - 2                      # leave room for neighbors at the edge
        if (c.max(axis=0) - self.lo).max().item() >= 2 ** BITS - 2:
            raise ValueError("map too wide for 10-bit cube coordinates")
        key = self._key(c - self.lo)
        order = mx.argsort(key)
        self.key, self.p = key[order], p[order]
        mx.eval(self.key, self.p, self.lo)

    @staticmethod
    def _key(c):
        c = c.astype(mx.uint32)
        return c[..., 0] | (c[..., 1] << BITS) | (c[..., 2] << 2 * BITS)

    def nearest(self, q):
        """q [N, 3] -> (nearest map point [N, 3], squared distance [N], inf if none nearby)."""
        c = mx.floor(q / self.cell).astype(mx.int32) - self.lo
        c = c[:, None] + _SHIFTS                          # [N, 27, 3]
        inside = ((c >= 0) & (c < 2 ** BITS)).all(axis=-1)
        k = self._key(mx.clip(c, 0, 2 ** BITS - 1))
        start = mx.searchsorted(self.key, k, side="left").astype(mx.int32)
        end = mx.searchsorted(self.key, k, side="right").astype(mx.int32)
        idx = start[..., None] + mx.arange(PER_CELL)      # [N, 27, 20] candidates
        ok = (idx < end[..., None]) & inside[..., None]
        idx, ok = idx.reshape(len(q), -1), ok.reshape(len(q), -1)
        cand = self.p[mx.minimum(idx, len(self.p) - 1)]
        d2 = mx.where(ok, ((cand - q[:, None]) ** 2).sum(-1), mx.inf)
        best = mx.argmin(d2, axis=1, keepdims=True)
        return (mx.take_along_axis(cand, best[..., None], axis=1)[:, 0],
                mx.take_along_axis(d2, best, axis=1)[:, 0])


def normal_equations(q, target, d2, max_dist, kernel):
    """Sum of J^T w J [6, 6] and J^T w r [6], with r = q - target and J = [I, -cross(q)]."""
    ok = d2 < max_dist ** 2
    r = mx.where(ok[:, None], q - target, 0.0)
    w = mx.where(ok, kernel ** 2 / (kernel + (r ** 2).sum(-1)) ** 2, 0.0)  # KISS-ICP's robust weight
    x, y, z, o, i = q[:, 0], q[:, 1], q[:, 2], mx.zeros(len(q)), mx.ones(len(q))
    J = mx.stack([mx.stack([i, o, o, o, z, -y], -1),
                  mx.stack([o, i, o, -z, o, x], -1),
                  mx.stack([o, o, i, y, -x, o], -1)], 1)  # [N, 3, 6]
    Jw = (J * w[:, None, None]).reshape(-1, 6)
    return Jw.T @ J.reshape(-1, 6), Jw.T @ r.reshape(-1)


def _step(dx):
    """Small move (shift, turn) -> 4x4 matrix."""
    v, a = dx[:3], dx[3:]
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.linalg.norm(a)
    A, B, C = (1 - t**2 / 6, 0.5 - t**2 / 24, 1 / 6 - t**2 / 120) if t < 1e-4 else (
        np.sin(t) / t, (1 - np.cos(t)) / t**2, (t - np.sin(t)) / t**3)
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + A * K + B * K @ K
    T[:3, 3] = (np.eye(3) + B * K + C * K @ K) @ v
    return T


def align(points, map_points, guess, max_dist, kernel, cell=1.0, iters=100, tol=1e-4):
    """Pose of the scan in the map, starting from guess. Returns (pose 4x4, iterations)."""
    if len(map_points) == 0:
        return guess, 0
    # Work relative to the sensor: float32 loses precision far from the origin.
    center = guess[:3, 3].copy()
    grid = Grid(np.asarray(map_points) - center, cell)
    T = guess.copy()
    T[:3, 3] = 0
    src = mx.array(np.asarray(points), mx.float32)
    for n in range(1, iters + 1):
        R, t = mx.array(T[:3, :3], mx.float32), mx.array(T[:3, 3], mx.float32)
        H, g = mx.zeros((6, 6)), mx.zeros(6)
        for s in range(0, len(src), CHUNK):
            q = src[s:s + CHUNK] @ R.T + t
            h, b = normal_equations(q, *grid.nearest(q), max_dist, kernel)
            H, g = H + h, g + b
            mx.eval(H, g)
        dx = np.linalg.solve(np.array(H, np.float64) + 1e-9 * np.eye(6), -np.array(g, np.float64))
        T = _step(dx) @ T
        if np.linalg.norm(dx) < tol:
            break
    T[:3, 3] += center
    return T, n
