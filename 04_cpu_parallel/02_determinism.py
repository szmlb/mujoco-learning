"""Check that mujoco.batch is bit-identical to a plain mj_step loop.

The result must not depend on the number of threads.

Run from the repository root:
    uv run python 04_cpu_parallel/02_determinism.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from mujoco import batch

from common.paths import model_path

NSIM, NSTEP = 16, 500


def initial_conditions(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random initial states and a random control sequence per simulation."""
    rng = np.random.default_rng(42)
    qpos = rng.uniform(-0.5, 0.5, size=(NSIM, model.nq))
    qvel = rng.normal(size=(NSIM, model.nv))
    ctrl = rng.uniform(-1.0, 1.0, size=(NSIM, NSTEP, model.nu))
    return qpos, qvel, ctrl


def run_plain_loop(model: mujoco.MjModel) -> np.ndarray:
    """Reference: one MjData stepped NSTEP times, simulation after simulation."""
    qpos0, qvel0, ctrl = initial_conditions(model)
    data = mujoco.MjData(model)
    final = np.empty((NSIM, model.nq))
    for i in range(NSIM):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = qpos0[i]
        data.qvel[:] = qvel0[i]
        for k in range(NSTEP):
            data.ctrl[:] = ctrl[i, k]
            mujoco.mj_step(model, data)
        final[i] = data.qpos
    return final


def run_batch(model: mujoco.MjModel, nthread: int) -> np.ndarray:
    """Same computation with mujoco.batch.rollout on nthread threads."""
    qpos0, qvel0, ctrl = initial_conditions(model)
    sims = batch.Batch(model, NSIM, nthread=nthread)
    sims.reset(stage=mujoco.mjtStage.mjSTAGE_NONE)
    sims.bind("qpos")[:] = qpos0
    sims.bind("qvel")[:] = qvel0
    # control: (nsim, nstep, ncontrol); default control_spec is mjSTATE_CTRL.
    sims.rollout(NSTEP, control=ctrl)
    return sims.bind("qpos").copy()


def main() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    reference = run_plain_loop(model)
    for nthread in (1, 2, 4):
        result = run_batch(model, nthread)
        identical = np.array_equal(result, reference)
        print(f"nthread={nthread}: bit-identical to plain loop = {identical}, "
              f"max |diff| = {np.abs(result - reference).max():.1e}")


if __name__ == "__main__":
    main()
