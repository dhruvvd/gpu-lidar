# LiDAR odometry on a Mac GPU

A LiDAR is a spinning laser that measures about 100,000 points, ten times a second. Odometry
works out how the car moved by lining each scan up with a map built from the earlier ones.

This starts from [KISS-ICP](https://github.com/PRBonn/kiss-icp) (CPU, MIT license). The question:
**can the GPU line up more points in real time, and does that make the result better?**

## Why that question

KISS-ICP on 2 cloud CPU cores, 60 simulated scans of about 116,000 points:

| `--keep` | points used | ICP time | drift |
|---|---|---|---|
| 1.5 (default) | 2,331 | 32 ms | 0.65% |
| 0.75 | 6,071 | 80 ms | 0.20% |
| 0.5 | 11,275 | 128 ms | 0.17% |
| 0 (all) | 116,380 | 1,055 ms | 0.45% |

More points cut the drift by almost 4x, but ICP alone then took longer than the 100 ms between
scans. Using every point was slower and worse. Your Mac's CPU will be faster, so redo this table
first. These are simulated scans: check the result on a real recording before you claim it.

**Goal: `--keep 0.5` on the GPU, under 100 ms in total, with the same drift.**

## Commands

    source .venv/bin/activate
    python run.py                                        # KISS-ICP as it ships
    python run.py --keep 0.5                             # more points
    python run.py --icp mine --frames 25                 # your alignment
    python -m pytest -q -rs                              # what works, what is still to write

Each run prints the stage times, saves `results/map.png` and adds a row to `results/runs.csv`.

## Stages

1. **Read** the KISS-ICP paper, then redo the table above on your Mac.
2. **Write the alignment step** in `glidar/icp.py`: `nearest`, `normal_equations`, `align`.
   Slow and simple is right. Each has its own test in `tests/test_icp.py`.
   Stuck for more than a third of the flight? Open `glidar/icp_solution.py` (spoiler).
3. **Swap brute force for cubes** in `nearest`: sort the map by cube, look in the 27 around each point.
   The CUDA particles PDF explains this method.
4. **Metal.** Turn `nearest` into a kernel, one thread per point. Then the sums in
   `normal_equations`. This is the main part of the project.
5. **The experiment.** Sweep `--keep` on CPU and GPU, and plot drift against time.
6. **The demo.** A video of the map building up.

Optional: your own prefix sum (`mine` in `glidar/scan.py`, timed by `bench_scan.py`), from the
Decoupled Fallback paper. It speeds up the voxel filter, which is already the cheap stage.

## Good to know

- `glidar/voxel.py` has a complete small Metal kernel, `keys_metal`. Copy how it is launched.
- MLX is lazy: nothing runs until you use the result, so call `mx.eval(...)` before you stop a timer.
- Put a limit on every loop in a kernel that waits. An endless one can freeze the display.
- Heat and battery change the timings. Take final numbers plugged in.
- Commit after every change that passes the tests. That log is your write-up.

## Reading (in `reading/`)

Before stage 2: 1 KISS-ICP, 2 least squares to ICP, 3 robust estimation (only the part on why
least squares fails with outliers). `reading/icp-notebook.html` shows ICP in 2D with animations.
Before stage 4: 4 GPU slides, 5 grid neighbor search, and
`repos/mlx/docs/src/dev/custom_metal_kernels.rst`. The `extra-` files are for looking things up.
