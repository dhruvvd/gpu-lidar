"""Stage 1 and 2: voxel filter. Keep one point per cube of space.

points -> integer key per cube -> sort by key -> flag the first of each run
       -> prefix sum gives each kept point its output position -> write them out
"""
import mlx.core as mx
import numpy as np

from .scan import SCANS

KEY_BITS = 10  # per axis, so at most 1024 cubes along each axis

# A complete Metal kernel, as an example of how MLX launches one. One thread per point.
_KEY_SRC = """
    uint i = thread_position_in_grid.x;
    int cx = int(metal::floor(p[3 * i]     / cell[0])) - lo[0];
    int cy = int(metal::floor(p[3 * i + 1] / cell[0])) - lo[1];
    int cz = int(metal::floor(p[3 * i + 2] / cell[0])) - lo[2];
    key[i] = uint(cx) | (uint(cy) << 10) | (uint(cz) << 20);
"""
_key_kernel = None


def keys_metal(p, size):
    """Same as keys(), as a Metal kernel. Needs a Mac."""
    global _key_kernel
    if _key_kernel is None:
        _key_kernel = mx.fast.metal_kernel(name="voxel_keys", input_names=["p", "cell", "lo"],
                                           output_names=["key"], source=_KEY_SRC)
    lo = mx.floor(p.min(axis=0) / size).astype(mx.int32)
    return _key_kernel(inputs=[p, mx.array([size], mx.float32), lo],
                       grid=(p.shape[0], 1, 1), threadgroup=(256, 1, 1),
                       output_shapes=[(p.shape[0],)], output_dtypes=[mx.uint32])[0]


def keys(p, size):
    c = mx.floor(p / size).astype(mx.int32)
    c = (c - c.min(axis=0)).astype(mx.uint32)
    return c[:, 0] | (c[:, 1] << KEY_BITS) | (c[:, 2] << 2 * KEY_BITS)


def sort_mine(key):
    # TODO stage 2b: an LSD radix sort. Per 8-bit digit: count, prefix sum, move. Needs your scan.
    return mx.argsort(key)


SORTS = {"mlx": mx.argsort, "mine": sort_mine}


def voxel_filter(points, size, scan="mlx", sort="mlx"):
    """points [N, 3] -> one point per occupied cube, [M, 3] float64 like KISS-ICP's own."""
    p = mx.array(np.asarray(points, np.float32))
    span = (p.max(axis=0) - p.min(axis=0)).max().item()
    if span / size >= 2 ** KEY_BITS - 1:
        raise ValueError(f"{span:.0f} m at {size} m cubes needs more than {KEY_BITS} bits per axis")
    key = keys(p, size)
    order = SORTS[sort](key)
    k = key[order]
    first = mx.concatenate([mx.array([True]), k[1:] != k[:-1]])
    slot = SCANS[scan](first.astype(mx.int32)) - 1
    out = mx.zeros((slot[-1].item() + 1, 3))
    out = out.at[slot].add(p[order] * first[:, None])  # only the flagged point is nonzero
    return np.array(out).astype(np.float64)
