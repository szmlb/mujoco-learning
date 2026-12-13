#!/usr/bin/env bash
# Run every GPU sample once as a smoke test.
# Usage:
#   bash scripts/run_gpu_samples.sh           # 06_gpu_parallel + short 07_rl smoke test
#   bash scripts/run_gpu_samples.sh --quick   # same as default (short 07_rl budgets)
#   QUICK=0 bash scripts/run_gpu_samples.sh   # full budgets for 07_rl
set -euo pipefail
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
PYTHON="${PYTHON:-python}"

QUICK="${QUICK:-1}"
if [[ "${1:-}" == "--quick" ]]; then
  QUICK=1
elif [[ "${1:-}" == "--full" ]]; then
  QUICK=0
fi

for f in 06_gpu_parallel/*.py; do
  echo "### ${f}"
  ${PYTHON} "${f}"
done

if [[ "${QUICK}" == "1" ]]; then
  echo "### 07_rl/05_check_playground_env.py --quick"
  ${PYTHON} 07_rl/05_check_playground_env.py --quick

  echo "### 07_rl/06_train_ppo_gpu.py (quick smoke test)"
  ${PYTHON} 07_rl/06_train_ppo_gpu.py \
    --num-timesteps 65536 --num-envs-list 256 --num-evals 2 \
    --csv-name _smoke_07_ppo_gpu_sweep.csv \
    --fig-name _smoke_07_ppo_gpu_curves.png \
    --params-name _smoke_07_ppo_gpu_params

  echo "### 07_rl/07_evaluate_gpu.py (quick smoke test)"
  ${PYTHON} 07_rl/07_evaluate_gpu.py \
    --params-name _smoke_07_ppo_gpu_params \
    --fig-name _smoke_07_eval_gpu_angles.png

  echo "### 07_rl/08_time_breakdown_gpu.py (quick smoke test)"
  ${PYTHON} 07_rl/08_time_breakdown_gpu.py \
    --num-timesteps 65536 --num-envs-list 256 \
    --csv-name _smoke_07_time_breakdown_gpu.csv \
    --fig-name _smoke_07_time_breakdown_gpu.png

  echo "### 07_rl/09_go1_playground.py --quick"
  ${PYTHON} 07_rl/09_go1_playground.py --quick

  echo "### 07_rl/10_g1_playground.py --quick"
  ${PYTHON} 07_rl/10_g1_playground.py --quick
else
  echo "### 07_rl/05_check_playground_env.py"
  ${PYTHON} 07_rl/05_check_playground_env.py

  echo "### 07_rl/06_train_ppo_gpu.py"
  ${PYTHON} 07_rl/06_train_ppo_gpu.py

  echo "### 07_rl/07_evaluate_gpu.py"
  ${PYTHON} 07_rl/07_evaluate_gpu.py

  echo "### 07_rl/08_time_breakdown_gpu.py"
  ${PYTHON} 07_rl/08_time_breakdown_gpu.py

  echo "### 07_rl/09_go1_playground.py"
  ${PYTHON} 07_rl/09_go1_playground.py

  echo "### 07_rl/10_g1_playground.py"
  ${PYTHON} 07_rl/10_g1_playground.py
fi
