#!/usr/bin/env bash
# Run every CPU sample once as a smoke test. Usage: bash scripts/run_cpu_samples.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
PYTHON="${PYTHON:-conda run --no-capture-output -n ai python}"
# Note: 07_ecosystem/01..03 use mujoco_menagerie (requires network if uncached);
# 07_ecosystem/06_studio_plugin.py is a MuJoCo Studio plugin.
for f in 01_basics/*.py 02_dynamics/*.py 03_control/*.py 04_cpu_parallel/*.py 07_ecosystem/04_sysid.py 07_ecosystem/05_usd_export.py; do
  echo "### ${f}"
  ${PYTHON} "${f}"
done
