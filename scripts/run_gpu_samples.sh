#!/usr/bin/env bash
# Run every GPU sample once as a smoke test.
# Usage:
#   bash scripts/run_gpu_samples.sh           # 05_gpu_parallel + short 06_rl smoke test
#   bash scripts/run_gpu_samples.sh --quick   # same as default (short 06_rl budgets)
#   QUICK=0 bash scripts/run_gpu_samples.sh   # full budgets for 06_rl
set -euo pipefail
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
PYTHON="${PYTHON:-conda run --no-capture-output -n ai python}"

QUICK="${QUICK:-1}"
if [[ "${1:-}" == "--quick" ]]; then
  QUICK=1
elif [[ "${1:-}" == "--full" ]]; then
  QUICK=0
fi

for f in 05_gpu_parallel/*.py; do
  echo "### ${f}"
  ${PYTHON} "${f}"
done

if [[ "${QUICK}" == "1" ]]; then
  echo "### 06_rl/05_check_playground_env.py --quick"
  ${PYTHON} 06_rl/05_check_playground_env.py --quick

  echo "### 06_rl/06_train_ppo_gpu.py (quick smoke test)"
  ${PYTHON} 06_rl/06_train_ppo_gpu.py \
    --num-timesteps 65536 --num-envs-list 256 --num-evals 2 \
    --csv-name _smoke_06_ppo_gpu_sweep.csv \
    --fig-name _smoke_06_ppo_gpu_curves.png \
    --params-name _smoke_06_ppo_gpu_params

  echo "### 06_rl/07_evaluate_gpu.py (quick smoke test)"
  ${PYTHON} 06_rl/07_evaluate_gpu.py \
    --params-name _smoke_06_ppo_gpu_params \
    --fig-name _smoke_06_eval_gpu_angles.png

  echo "### 06_rl/08_time_breakdown_gpu.py (quick smoke test)"
  ${PYTHON} 06_rl/08_time_breakdown_gpu.py \
    --num-timesteps 65536 --num-envs-list 256 \
    --csv-name _smoke_06_time_breakdown_gpu.csv \
    --fig-name _smoke_06_time_breakdown_gpu.png

  echo "### 06_rl/09_go1_playground.py --quick"
  ${PYTHON} 06_rl/09_go1_playground.py --quick
else
  echo "### 06_rl/05_check_playground_env.py"
  ${PYTHON} 06_rl/05_check_playground_env.py

  echo "### 06_rl/06_train_ppo_gpu.py"
  ${PYTHON} 06_rl/06_train_ppo_gpu.py

  echo "### 06_rl/07_evaluate_gpu.py"
  ${PYTHON} 06_rl/07_evaluate_gpu.py

  echo "### 06_rl/08_time_breakdown_gpu.py"
  ${PYTHON} 06_rl/08_time_breakdown_gpu.py

  echo "### 06_rl/09_go1_playground.py"
  ${PYTHON} 06_rl/09_go1_playground.py
fi
