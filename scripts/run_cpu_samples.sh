#!/usr/bin/env bash
# Run every CPU sample once as a smoke test. Usage: bash scripts/run_cpu_samples.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
PYTHON="${PYTHON:-conda run --no-capture-output -n ai python}"
for f in 01_basics/*.py 02_dynamics/*.py 03_control/*.py 04_cpu_parallel/*.py; do
  echo "### ${f}"
  ${PYTHON} "${f}"
done
