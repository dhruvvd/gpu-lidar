"""Load scans: the simulator (cached in data/sim.npz) or a KITTI raw drive folder."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data"


def load(name="sim", frames=60):
    """(scans, true poses). name: 'sim', 'kitti', or a path to a ..._drive_XXXX_sync folder."""
    if name == "sim":
        return _sim(frames)
    if name == "kitti":
        found = sorted(ROOT.glob("kitti/*/*_sync"))
        if not found:
            raise SystemExit("no KITTI drive in data/kitti. Run: WITH_KITTI=1 bash setup.sh")
        name = found[0]
    return _kitti(Path(name), frames)


def _sim(frames):
    f = ROOT / "sim.npz"
    if f.exists():
        z = np.load(f)
        if len(z["poses"]) >= frames:
            ends = np.cumsum(z["counts"])
            return [z["points"][e - c:e] for e, c in zip(ends[:frames], z["counts"])], z["poses"][:frames]
    from .sim import drive
    print(f"simulating {frames} scans (once) ...", flush=True)
    scans, poses = drive(frames)
    ROOT.mkdir(exist_ok=True)
    np.savez(f, points=np.concatenate(scans), counts=[len(s) for s in scans], poses=poses)
    return scans, poses


def _kitti(folder, frames):
    bins = sorted((folder / "velodyne_points/data").glob("*.bin"))[:frames]
    scans = [np.fromfile(b, np.float32).reshape(-1, 4)[:, :3] for b in bins]
    poses = []
    for b in bins:                                      # GPS/IMU: lat lon alt roll pitch yaw
        lat, lon, alt, r, p, y = np.loadtxt(folder / "oxts/data" / f"{b.stem}.txt")[:6]
        if not poses:
            scale = np.cos(np.deg2rad(lat))
        cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
        T = np.eye(4)
        T[:3, :3] = (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @
                     np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @
                     np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
        T[:3, 3] = [scale * 6378137 * np.deg2rad(lon),
                    scale * 6378137 * np.log(np.tan(np.deg2rad(90 + lat) / 2)), alt]
        poses.append(T)
    poses = np.linalg.inv(poses[0]) @ np.array(poses)
    # These are IMU poses. Move them to the LiDAR, using the calibration file.
    calib = folder.parent / "calib_imu_to_velo.txt"
    if not calib.exists():
        raise SystemExit(f"missing {calib}")
    rows = dict(line.split(":", 1) for line in calib.read_text().splitlines() if ":" in line)
    X = np.eye(4)
    X[:3, :3] = np.array(rows["R"].split(), float).reshape(3, 3)
    X[:3, 3] = np.array(rows["T"].split(), float)
    return scans, X @ poses @ np.linalg.inv(X)
