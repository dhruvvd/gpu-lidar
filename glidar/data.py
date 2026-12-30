"""Load simulated scans, cached in data/sim.npz."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data"


def load(frames=60):
    """Return simulated scans and their true poses."""
    return _sim(frames)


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
