"""A fake 64-beam LiDAR on a car driving through a made-up town. No downloads, and the
true pose of every scan is known, so you can measure how far off your odometry is.

    scans, poses = drive(n=60)     # scans: list of [N, 3] float32, poses: [n, 4, 4]
"""
import numpy as np

BEAMS, STEPS, MAX_RANGE, HEIGHT, NOISE = 64, 1900, 100.0, 1.8, 0.02


def _town(rng):
    """Axis-aligned boxes [x0 y0 z0 x1 y1 z1]: buildings, parked cars, poles."""
    b = []
    for side in (-1, 1):
        x = -90.0
        while x < 330:
            w, depth, h, gap = rng.uniform(6, 22), rng.uniform(6, 14), rng.uniform(3, 16), rng.uniform(1, 9)
            near = side * rng.uniform(13, 20)
            b.append([x, min(near, near + side * depth), 0, x + w, max(near, near + side * depth), h])
            if rng.random() < 0.7:
                cx, cy = x + rng.uniform(0, 8), side * rng.uniform(9, 11)
                b.append([cx, cy - 0.9, 0, cx + rng.uniform(3.8, 5), cy + 0.9, rng.uniform(1.4, 2)])
            if rng.random() < 0.8:
                px, py = x + rng.uniform(0, w), side * 12
                b.append([px, py, 0, px + 0.3, py + 0.3, rng.uniform(5, 8)])
            x += w + gap
    return np.array(b)


def _pose(i):
    """About 1 m per scan (10 m/s at 10 Hz), weaving gently."""
    x, y = 1.0 * i, 2.5 * np.sin(i / 14)
    yaw = np.arctan2(2.5 / 14 * np.cos(i / 14), 1.0)
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, HEIGHT]
    return T


def drive(n=60, seed=0):
    rng = np.random.default_rng(seed)
    boxes = _town(rng)
    az = np.linspace(-np.pi, np.pi, STEPS, endpoint=False)
    el = np.deg2rad(np.linspace(-24.8, 6, BEAMS))
    A, E = np.meshgrid(az, el)
    rays = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    scans, poses = [], []
    for i in range(n):
        T = _pose(i)
        d, o = rays @ T[:3, :3].T, T[:3, 3]
        down = d[:, 2] < -1e-6
        t = np.where(down, -o[2] / np.where(down, d[:, 2], -1.0), np.inf)        # ground
        inv = 1.0 / np.where(np.abs(d) < 1e-9, 1e-9, d)
        for b in boxes[(boxes[:, 0] < o[0] + MAX_RANGE) & (boxes[:, 3] > o[0] - MAX_RANGE)]:
            t1, t2 = (b[:3] - o) * inv, (b[3:] - o) * inv
            near, far = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
            t = np.where((near <= far) & (near > 0) & (near < t), near, t)
        hit = t < MAX_RANGE
        r = t[hit] + rng.normal(0, NOISE, hit.sum())
        scans.append((rays[hit] * r[:, None]).astype(np.float32))                # sensor frame
        poses.append(T)
    poses = np.array(poses)
    return scans, np.linalg.inv(poses[0]) @ poses                                # start at identity
