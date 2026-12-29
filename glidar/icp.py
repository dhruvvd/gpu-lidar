"""YOUR alignment step from the KISS-ICP paper: line a scan up with the map.

Start slow and simple. NumPy is fine, and brute force is fine for nearest() while you get the
math right. Metal comes later. Work through the three functions in order:

    python -m pytest -q -rs tests/test_icp.py      each test says which function it needs
    python run.py --icp mine                       once all three pass

Stuck for too long? glidar/icp_solution.py has a working version.
"""
from itertools import product
import numpy as np
import mlx.core as mx

PER_CELL = 20
_OFFSETS = np.array(list(product((-1, 0, 1), repeat=3)), dtype=np.int64)


HEADER = """
template <typename P>
inline uint lower_bound(P keys, uint k, uint n) {
    uint lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        if (keys[mid] < k) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template <typename P>
inline uint upper_bound(P keys, uint k, uint n) {
    uint lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        if (keys[mid] <= k) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
"""

SOURCE = """
    uint i = thread_position_in_grid.x;
    if (i >= uint(q_shape[0])) return;

    float3 p = float3(q[3*i], q[3*i + 1], q[3*i + 2]);
    float c = cell[0];
    int3 size = int3(shape[0], shape[1], shape[2]);
    int3 cube = int3(metal::floor(p / c)) - int3(lo[0], lo[1], lo[2]);
    float d2_min = INFINITY;
    int best_j = -1;

    for (uint o = 0; o < uint(offsets_shape[0]); o++) {
        int3 neighbor = cube + int3(offsets[3*o], offsets[3*o + 1], offsets[3*o + 2]);
        if (metal::any(neighbor < int3(0)) || metal::any(neighbor >= size)) continue;

        uint key = uint(neighbor.x) + uint(size.x) *
                   (uint(neighbor.y) + uint(size.y) * uint(neighbor.z));
        uint start = lower_bound(keys, key, uint(keys_shape[0]));
        uint end = upper_bound(keys, key, uint(keys_shape[0]));

        for (uint slot = 0; slot < 20; slot++) {
            uint j = start + slot;
            if (j >= end) break;
            float3 d = p - float3(points[3*j], points[3*j + 1], points[3*j + 2]);
            float d2 = metal::dot(d, d);
            if (d2 < d2_min) {
                d2_min = d2;
                best_j = int(j);
            }
        }
    }

    if (d2_min > c*c) {
        d2_min = INFINITY;
        best_j = -1;
    }

    out_d2[i] = d2_min;
    out_idx[i] = best_j;
"""

kernel = mx.fast.metal_kernel(
    name="nearest",
    input_names=["q", "keys", "cell", "lo", "points", "offsets", "shape"],
    output_names=["out_d2", "out_idx"],
    header=HEADER,
    source=SOURCE,
)


class Grid:
    def __init__(self, map_points, cell):
        points = np.asarray(map_points)
        self.cell = cell
        cubes = np.floor(points / cell).astype(np.int64)
        self.lo = cubes.min(axis=0) - 1
        shifted = cubes - self.lo
        self.shape = shifted.max(axis=0) + 2

        keys = self._key(shifted)
        order = np.argsort(keys)
        self.keys = mx.array(keys[order], mx.uint32)
        self.points = mx.array(points[order], mx.float32)
        self.mx_cell = mx.array([cell], mx.float32)
        self.mx_lo = mx.array(self.lo, mx.int32)
        self.mx_offsets = mx.array(_OFFSETS, mx.int32)
        self.mx_shape = mx.array(self.shape, mx.int32)
        mx.eval(self.keys, self.points)

    def _key(self, cubes):
        """Pack integer cube coordinates into one sortable integer."""
        return (cubes[..., 0]
                + self.shape[0] * (cubes[..., 1]
                + self.shape[1] * cubes[..., 2]))

    def nearest(self, q):
        q = mx.array(np.asarray(q), mx.float32)
        if len(q) == 0:
            return mx.zeros((0, 3)), mx.zeros((0,))

        d2, idx = kernel(
            inputs=[q, self.keys, self.mx_cell, self.mx_lo, self.points,
                    self.mx_offsets, self.mx_shape],
            grid=(len(q), 1, 1),
            threadgroup=(min(256, len(q)), 1, 1),
            output_shapes=[(len(q),), (len(q),)],
            output_dtypes=[mx.float32, mx.int32],
        )
        target = self.points[mx.maximum(idx, mx.array(0, mx.int32))]
        return target, d2



def nearest(q, m, cell=1.0):
    """For every point, find the closest map point.

    q [N, 3] points, m [M, 3] map points
    returns (closest map point [N, 3], squared distance [N])

    Points with no map point within `cell` meters may return anything for the first value, as
    long as the squared distance is np.inf or the true (larger) squared distance.

    First version: compare all pairs, in chunks of points so you don't run out of memory.
    Next version:  sort the map into cubes of side `cell`, then look only in the 27 cubes
                   around each point. That is the one to turn into a Metal kernel.
    """
    if len(m) == 0:
        return np.zeros_like(q), np.full(len(q), np.inf)
    return Grid(m, cell).nearest(q)


def normal_equations(q, target, d2, max_dist, kernel):
    if not isinstance(q, mx.array):
        q = mx.array(np.asarray(q), mx.float32)
    if not isinstance(target, mx.array):
        target = mx.array(np.asarray(target), mx.float32)
    if not isinstance(d2, mx.array):
        d2 = mx.array(np.asarray(d2), mx.float32)

    ok = d2 < max_dist ** 2
    r = mx.where(ok[:, None], q - target, 0.0)
    w = mx.where(ok, (kernel / (kernel + (r ** 2).sum(-1))) ** 2, 0.0)
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    o, i = mx.zeros(len(q)), mx.ones(len(q))
    J = mx.stack([mx.stack([i, o, o, o, z, -y], -1),
                  mx.stack([o, i, o, -z, o, x], -1),
                  mx.stack([o, o, i, y, -x, o], -1)], 1)
    Jw = (J * w[:, None, None]).reshape(-1, 6)
    H = Jw.T @ J.reshape(-1, 6)
    b = Jw.T @ r.reshape(-1)
    return H, b

    """Turn the matched pairs into a 6x6 system.

    q [N, 3] points, target [N, 3] their matches, d2 [N] squared distances
    returns (H [6, 6], b [6])

    For each pair closer than max_dist:
        r = q - target                       what is left to fix
        J = [ I , -skew(q) ]                 [3, 6]: how r changes with a small shift and turn
        w = (kernel / (kernel + |r|^2))^2    far-apart pairs count less (Geman-McClure)
    H = sum of J^T w J      b = sum of J^T w r

    skew(q) is the matrix with skew(q) @ v == cross(q, v). The unknowns are ordered
    (shift x y z, turn x y z).
    """


def align(points, map_points, guess, max_dist, kernel,
          cell=1.0, iters=100, tol=1e-4):
    if len(map_points) == 0:
        return guess, 0
    center = guess[:3, 3].copy()
    local_map = np.asarray(map_points) - center
    grid = Grid(local_map, cell)
    T = guess.copy()
    T[:3, 3] -= center

    used = 0
    for used in range(1, iters + 1):
        q = points @ T[:3, :3].T + T[:3, 3]
        target, d2 = grid.nearest(q)
        H, b = normal_equations(q, target, d2, max_dist, kernel)
        mx.eval(H, b)
        dx = np.linalg.solve(np.array(H, np.float64) + 1e-9 * np.eye(6), -np.array(b, np.float64))
        T = small_move(dx) @ T

        if np.linalg.norm(dx) < tol:
            break

    T[:3, 3] += center
    return T, used
    

    """Pose of the scan in the map. guess is a 4x4 pose. Returns (pose 4x4, iterations used).

    Start from guess. Then repeat, at most `iters` times:
        1. move the points by the current pose
        2. nearest(), then normal_equations()
        3. solve H dx = -b
        4. new pose = small_move(dx) @ pose
        5. stop when the length of dx is below tol
    If the map is empty, return (guess, 0).

    small_move(dx) is given below. If you use float32 (MLX and Metal do), first subtract the
    guess position from both the map and the pose, and add it back at the end. Far from the
    origin, float32 is too coarse.
    """


def small_move(dx):
    """(shift, turn) -> 4x4 matrix. The turn is an axis times an angle (Rodrigues' formula)."""
    a = np.asarray(dx[3:], float)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.linalg.norm(a)
    T = np.eye(4)
    if t > 1e-12:
        T[:3, :3] += np.sin(t) / t * K + (1 - np.cos(t)) / t**2 * K @ K
    T[:3, 3] = dx[:3]
    return T
