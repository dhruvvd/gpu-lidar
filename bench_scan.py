#!/usr/bin/env python3
"""Prefix sum speed against a plain copy, which is about as fast as this could ever go."""
import statistics
import time

import mlx.core as mx

from glidar.scan import SCANS


def ms(f, x, runs=15):
    mx.eval(f(x))
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        mx.eval(f(x))
        t.append(time.perf_counter() - s)
    return 1e3 * statistics.median(t)


print(f"device: {mx.default_device()}\n{'elements':>12}" + "".join(f"{n:>12}" for n in ("copy", *SCANS)) + "   (ms)")
for n in (2 ** 17, 2 ** 20, 2 ** 23, 2 ** 25):
    x = mx.random.randint(0, 10, (n,)).astype(mx.int32)
    mx.eval(x)
    print(f"{n:12,}" + "".join(f"{ms(f, x):12.3f}" for f in (lambda x: x + 1, *SCANS.values())))
