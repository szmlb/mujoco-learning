#!/usr/bin/env bash
# Regenerate simulation GIFs across all chapters into media/.
# Usage: bash scripts/make_gifs.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
PYTHON="${PYTHON:-python}"
for f in 01_basics/make_gifs.py 02_dynamics/make_gifs.py 03_contact/make_gifs.py 04_control/make_gifs.py 05_cpu_parallel/make_gifs.py 06_gpu_parallel/make_gifs.py 07_rl/make_gifs.py 08_ecosystem/make_gifs.py; do
  echo "### ${f}"
  ${PYTHON} "${f}"
done
