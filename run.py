#!/usr/bin/env python3
"""Drive through a recording, time every stage and measure the drift.

  python run.py                                   KISS-ICP as it ships (CPU)
  python run.py --voxel gpu --scan mine           your prefix sum inside the voxel filter
  python run.py --icp mine --keep 0.5             your ICP with more points
  python run.py --data kitti --frames 150         real recording (WITH_KITTI=1 bash setup.sh)
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from glidar.data import load
from glidar.pipeline import Odometry, drift


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="sim", help="sim, kitti, or a KITTI drive folder")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--voxel", choices=["kiss", "gpu"], default="kiss")
    p.add_argument("--icp", choices=["kiss", "mine", "solution"], default="kiss")
    p.add_argument("--scan", choices=["mlx", "two_pass", "mine"], default="mlx")
    p.add_argument("--sort", choices=["mlx", "mine"], default="mlx")
    p.add_argument("--keep", type=float, default=1.5, help="cube size in m for ICP points; 0 = all points")
    a = p.parse_args()

    scans, true = load(a.data, a.frames)
    odo = Odometry(a.voxel, a.icp, a.scan, a.sort, a.keep)
    est = [odo.add(s) for s in scans]
    if len(est) < 30:
        print("(use 30+ frames for a meaningful drift number)")
    skip = min(5, len(est) // 2)                         # first scans: empty map, kernels compiling
    med = {k: float(np.median(v[skip:])) for k, v in odo.ms.items()}
    total = sum(med.values())
    err = drift(est, true) if len(est) > 20 else float("nan")
    settled = drift(est[10:], true[10:]) if len(est) > 30 else float("nan")

    print(f"\n{a.data}: {len(scans)} scans, {int(np.mean([len(s) for s in scans])):,} points each, "
          f"{int(np.median(odo.used)):,} used by ICP")
    for k, v in med.items():
        print(f"  {k:13}{v:9.2f} ms")
    print(f"  {'total':13}{total:9.2f} ms   = {1e3 / total:.0f} scans/s (a LiDAR makes about 10)")
    print(f"  drift        {err:9.2f} %" + (f"    ICP steps: {np.median(odo.iters):.0f}" if odo.iters else ""))
    print(f"  after scan 10{settled:9.2f} %")

    out = Path("results")
    out.mkdir(exist_ok=True)
    log, new = out / "runs.csv", not (out / "runs.csv").exists()
    with log.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["when", "data", "frames", "voxel", "icp", "scan", "sort", "keep", "icp_points",
                        *med, "total_ms", "drift_pct", "settled_pct"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), a.data, len(scans), a.voxel, a.icp, a.scan, a.sort, a.keep,
                    int(np.median(odo.used)), *(round(v, 3) for v in med.values()), round(total, 3), round(err, 3),
                    round(settled, 3)])
    draw(odo.map.point_cloud(), np.array(est), true, out / "map.png", a)
    print("saved results/map.png, added a row to results/runs.csv")


def draw(pts, est, true, path, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = np.asarray(pts)
    fig, ax = plt.subplots(figsize=(12, 6), facecolor="#0b0d12")
    ax.set_facecolor("#0b0d12")
    order = np.argsort(pts[:, 2])
    ax.scatter(*pts[order, :2].T, c=pts[order, 2], s=0.4, cmap="viridis", linewidths=0)
    ax.plot(*true[:, :2, 3].T, color="white", lw=3, label="true path")
    ax.plot(*est[:, :2, 3].T, color="#ff5c5c", lw=1.2, label="estimated path")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"voxel={a.voxel}  icp={a.icp}  keep={a.keep}", color="white")
    ax.legend(facecolor="#0b0d12", labelcolor="white", loc="upper right")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
