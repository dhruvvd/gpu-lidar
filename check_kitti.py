"""Where does the KITTI drift come from: KISS-ICP, or the GPS path we compare it with?

    python check_kitti.py [frames]
"""
import sys

import numpy as np

from glidar.data import ROOT, load
from glidar.pipeline import Odometry, drift

frames, step = int(sys.argv[1]) if len(sys.argv) > 1 else 200, 20
folder = sorted(ROOT.glob("kitti/*/*_sync"))[0]
scans, true = load("kitti", frames)
odo = Odometry()
est = np.array([odo.add(s) for s in scans])
n = len(scans)
ox = np.array([np.loadtxt(f) for f in sorted((folder / "oxts/data").glob("*.txt"))[:n]])


def move(T):
    return np.array([np.linalg.inv(T[i]) @ T[i + step] for i in range(n - step)])


a, b = move(est), move(true)
err = a[:, :3, 3] - b[:, :3, 3]
dist = np.linalg.norm(b[:, :3, 3], axis=1)
yaw = lambda T: np.rad2deg(np.unwrap(np.arctan2(T[:, 1, 0], T[:, 0, 0])))  # noqa: E731
path = lambda T: np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1)  # noqa: E731
speed = np.linalg.norm(ox[:, 8:11], axis=1)                    # measured speed, separate from GPS position
flat = 100 * np.linalg.norm(err[:, :2], axis=1).sum() / dist.sum()

print(f"\n{folder.name}: {n} scans, speed {speed.mean():.1f} m/s (min {speed.min():.1f}, max {speed.max():.1f})")
print(f"distance covered in {step} scans: median {np.median(dist):.1f} m, shortest {dist.min():.1f} m")
print(f"total turning: {np.abs(np.diff(yaw(true))).sum():.0f} degrees")
print(f"\ndrift            {drift(est, true):6.2f} %")
print(f"  ignoring height{flat:6.2f} %")
print(f"  skip 10 scans  {drift(est[10:], true[10:]):6.2f} %")
print(f"\nerror after {step} scans, in cm      forward    left      up")
print("  average (constant bias)    " + "".join(f"{100 * v:9.1f}" for v in err.mean(0)))
print("  spread                     " + "".join(f"{100 * v:9.1f}" for v in err.std(0)))
print(f"  turn error, degrees: average {(yaw(a) - yaw(b)).mean():.2f}, spread {(yaw(a) - yaw(b)).std():.2f}")
print(f"\npath length: KISS-ICP {path(est).sum():.2f} m, GPS {path(true).sum():.2f} m, "
      f"speed x 0.1036 s {0.1036 * ((speed[1:] + speed[:-1]) / 2).sum():.2f} m")
print(f"end point: KISS-ICP and GPS differ by {np.linalg.norm(est[-1][:3, 3] - true[-1][:3, 3]):.2f} m")
print(f"GPS: its own accuracy estimate {np.median(ox[:, 23]):.2f} m (worst {ox[:, 23].max():.2f}), "
      f"satellites {int(ox[:, 26].min())}-{int(ox[:, 26].max())}, "
      f"biggest height step {100 * np.abs(np.diff(ox[:, 2])).max():.1f} cm")
