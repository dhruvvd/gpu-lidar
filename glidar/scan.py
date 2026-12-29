"""Stage 2a: prefix sum.  [3, 1, 4] -> [3, 4, 8]

  mlx       mx.cumsum. On a long 1-D array MLX launches a single threadgroup.
  two_pass  the same answer from many threadgroups, still built from MLX ops.
  mine      yours. Starts as two_pass; replace it with Metal kernels.

Compare them:  python bench_scan.py      Check them:  python -m pytest -q tests/test_scan.py
"""
import mlx.core as mx

BLOCK = 1024


def mlx_scan(x):
    return mx.cumsum(x)


def two_pass(x):
    """Reduce-then-scan.
    Pass 1: total of every block.  Prefix-sum the totals: that is what comes before each block.
    Pass 2: prefix sum inside every block, plus what came before it."""
    n = x.size
    pad = -n % BLOCK
    b = mx.pad(x, (0, pad)).reshape(-1, BLOCK)
    totals = b.sum(axis=1)
    before = mx.cumsum(totals) - totals
    return (mx.cumsum(b, axis=1) + before[:, None]).reshape(-1)[:n]


def mine(x):
    # TODO stage 2:
    #   1. Pass 1 and pass 2 as two Metal kernels (simd_prefix_inclusive_sum helps in pass 2).
    #   2. One pass: each threadgroup waits for its left neighbor's total ("chained scan").
    #      Put a limit on every wait loop. An endless one can freeze the display.
    #   3. When the wait runs out, compute the neighbor's total yourself: Decoupled Fallback.
    # glidar/voxel.py has a complete small Metal kernel to copy the launch code from.
    return two_pass(x)


SCANS = {"mlx": mlx_scan, "two_pass": two_pass, "mine": mine}
