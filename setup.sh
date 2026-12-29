#!/usr/bin/env bash
# Run on wifi, before you leave:   bash setup.sh
# With a real recording as well:   WITH_KITTI=1 bash setup.sh   (several hundred MB)
# Safe to rerun. No Xcode needed: MLX compiles Metal kernels at run time.
set -u
cd "$(dirname "$0")" || exit 1
FAILED=()
mkdir -p reading repos data
try() { local what="$1"; shift; echo "== $what"; "$@" || FAILED+=("$what"); }

python_env() {
  local py; py="$(command -v python3.12 || command -v python3.13 || command -v python3.11 || true)"
  if [ -z "$py" ]; then
    command -v brew >/dev/null || { echo "Install Python 3.12 first (python.org or Homebrew)"; return 1; }
    brew install python@3.12 && py="$(brew --prefix)/bin/python3.12"
  fi
  [ -x .venv/bin/python ] || "$py" -m venv .venv || return 1
  .venv/bin/pip install -q "${MLX_PKG:-mlx==0.33.0}" kiss-icp==1.3.0 numpy matplotlib pytest
}
repo() { [ -d "repos/$(basename "$1")/.git" ] || git clone -q --depth 1 "https://github.com/$1.git" "repos/$(basename "$1")"; }
get() { [ -s "$1" ] || { curl -fL -sS --retry 2 -o "$1.part" "$2" && mv "$1.part" "$1"; }; }
notebook() {
  [ -s reading/icp-notebook.html ] && return 0
  .venv/bin/pip install -q nbconvert &&
    .venv/bin/python -m nbconvert --to html --output-dir reading --output icp-notebook repos/notebooks/icp.ipynb
}
gpu() { .venv/bin/python -c 'import mlx.core as mx, sys; print(mx.default_device()); sys.exit(not mx.metal.is_available())'; }
simulate() { .venv/bin/python -c 'from glidar.data import load; load("sim", 60)'; }
tests() { .venv/bin/python -m pytest -q; }
kitti() {  # keep only the LiDAR scans and GPS/IMU, skip the camera images
  ls data/kitti/*/*_sync/velodyne_points/data/*.bin >/dev/null 2>&1 && return 0
  local n=2011_09_26_drive_0005
  mkdir -p data/kitti
  get "data/$n.zip" "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/$n/${n}_sync.zip" &&
    unzip -qo "data/$n.zip" '*/velodyne_points/data/*' '*/oxts/data/*' -d data/kitti && rm "data/$n.zip"
}

try "Python environment" python_env
try "Mac GPU visible to MLX" gpu
for r in PRBonn/kiss-icp b0nes164/Decoupled-Fallback-Paper ml-explore/mlx niosus/notebooks; do try "repo $r" repo "$r"; done
try "reading 1" get reading/1-kiss-icp.pdf https://arxiv.org/pdf/2209.15397
try "reading 2" get reading/2-least-squares-to-icp.pdf https://arxiv.org/pdf/2002.11051
try "ICP notebook as a web page" notebook
try "reading 3" get reading/3-robust-estimation-slides.pdf https://vnav.mit.edu/material/29-30-robustEstimationForSLAM-slides.pdf
try "reading 4" get reading/4-gpu-microarchitecture.pdf https://pages.cs.wisc.edu/~sinclair/courses/cs758/fall2019/handouts/lecture/cs758-fall19-gpu_uarch.pdf
try "reading 5" get reading/5-gpu-grid-neighbor-search.pdf https://developer.download.nvidia.com/assets/cuda/files/particles.pdf
try "extra: micro Lie theory" get reading/extra-micro-lie-theory.pdf https://arxiv.org/pdf/1812.01537
try "extra: VANICP" get reading/extra-vanicp-embedded-gpu.pdf https://arxiv.org/pdf/2512.04996
try "extra: Decoupled Fallback" get reading/extra-decoupled-fallback.pdf https://escholarship.org/content/qt0bk9z4bt/qt0bk9z4bt.pdf
try "extra: Metal language spec" get reading/extra-metal-spec.pdf https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
[ "${WITH_KITTI:-0}" = 1 ] && try "KITTI recording" kitti
try "simulated drive (takes a minute)" simulate
try "tests" tests
try "pipeline on the CPU" .venv/bin/python run.py
try "pipeline on the GPU" .venv/bin/python run.py --voxel gpu --icp solution

echo
if [ "${#FAILED[@]}" -eq 0 ]; then echo "READY. On the plane:  cd $PWD && source .venv/bin/activate"
else echo "NOT READY. Failed:"; printf '  - %s\n' "${FAILED[@]}"; exit 1; fi
