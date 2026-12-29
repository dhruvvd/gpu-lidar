"""KISS-ICP's loop with every stage swappable and timed."""
import time
from collections import defaultdict

import numpy as np
from kiss_icp.config import KISSConfig
from kiss_icp.mapping import get_voxel_hash_map
from kiss_icp.preprocess import get_preprocessor
from kiss_icp.registration import get_registration
from kiss_icp.threshold import get_threshold_estimator
from kiss_icp.voxelization import voxel_down_sample

from . import icp as my_icp
from . import icp_solution
from .voxel import voxel_filter


class Odometry:
    """keep: cube size for the points given to ICP, in meters. Smaller = more points.
    KISS-ICP uses 1.5. 0 means every point that survives preprocessing."""

    def __init__(self, voxel="kiss", icp="kiss", scan="mlx", sort="mlx", keep=1.5, map_cell=1.0):
        c = KISSConfig()
        c.mapping.voxel_size, c.data.deskew = map_cell, False
        self.voxel, self.icp, self.scan, self.sort, self.keep, self.cell = voxel, icp, scan, sort, keep, map_cell
        self.pre, self.reg = get_preprocessor(c), get_registration(c)
        self.map, self.thr = get_voxel_hash_map(c), get_threshold_estimator(c)
        self.pose, self.delta = np.eye(4), np.eye(4)
        self.ms, self.used, self.iters = defaultdict(list), [], []

    def _filter(self, p, size):
        return voxel_down_sample(p, size) if self.voxel == "kiss" else voxel_filter(p, size, self.scan, self.sort)

    def _timed(self, name, f):
        t = time.perf_counter()
        r = f()
        self.ms[name].append(1e3 * (time.perf_counter() - t))
        return r

    def _filters(self, pts):
        thin = self._filter(pts, 0.5 * self.cell)                       # goes into the map
        return thin, pts if self.keep == 0 else self._filter(thin, self.keep)

    def add(self, scan):
        pts = self._timed("clean up", lambda: np.asarray(
            self.pre.preprocess(scan.astype(np.float64), np.zeros(len(scan)), self.delta)))
        thin, src = self._timed("voxel filter", lambda: self._filters(pts))
        sigma, guess = self.thr.get_threshold(), self.pose @ self.delta

        def run_icp():
            if self.icp == "kiss":
                return self.reg.align_points_to_map(src, self.map, guess, 3 * sigma, sigma)
            module = my_icp if self.icp == "mine" else icp_solution
            T, n = module.align(src, self.map.point_cloud(), guess, 3 * sigma, sigma, self.cell)
            self.iters.append(n)
            return T

        new = self._timed("icp", run_icp)
        self.thr.update_model_deviation(np.linalg.inv(guess) @ new)

        def update_map():
            self.map.update(np.asarray(thin), new)

        self._timed("update map", update_map)
        self.delta, self.pose = np.linalg.inv(self.pose) @ new, new
        self.used.append(len(src))
        return new


def drift(est, true, step=20):
    """Mean position error after driving `step` scans, as a percentage of the distance."""
    est, true = np.asarray(est), np.asarray(true)
    e, d = [], []
    for i in range(len(true) - step):
        a, b = np.linalg.inv(est[i]) @ est[i + step], np.linalg.inv(true[i]) @ true[i + step]
        e.append(np.linalg.norm((np.linalg.inv(b) @ a)[:3, 3]))
        d.append(np.linalg.norm(b[:3, 3]))
    return 100 * np.sum(e) / max(np.sum(d), 1e-9)
