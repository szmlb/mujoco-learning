#!/usr/bin/env bash
# Regenerate simulation GIFs across all chapters into media/.
# Usage: bash scripts/make_gifs.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
PYTHON="${PYTHON:-conda run --no-capture-output -n ai python}"
for f in 01_basics/make_gifs.py 02_dynamics/make_gifs.py 03_control/make_gifs.py 04_cpu_parallel/make_gifs.py 05_gpu_parallel/make_gifs.py 06_rl/make_gifs.py 07_ecosystem/make_gifs.py; do
  echo "### ${f}"
  ${PYTHON} "${f}"
done
