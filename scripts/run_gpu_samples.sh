#!/usr/bin/env bash
# Run every GPU sample once as a smoke test. Usage: bash scripts/run_gpu_samples.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
PYTHON="${PYTHON:-conda run --no-capture-output -n ai python}"
for f in 05_gpu_parallel/*.py; do
  echo "### ${f}"
  ${PYTHON} "${f}"
done
