"""PD + bias compensation written as array operations over many simulations.

The control law of 01_pd_gravity.py, tau = Kp (q_d - q) - Kd qvel + c(q, qvel),
uses only elementwise operations, so the same line works on arrays of shape
(nv,) for one simulation and (nsim, nv) for many. Here it drives NSIM copies
of models/arm3.xml, each with its own target, stepped together by
mujoco.batch (chapter 05 explains the API in detail).

Checks:
    1. With step(stage=mjSTAGE_VEL), qfrc_bias is that of the current state,
       as after mj_step1, and every simulation reproduces the single-MjData
       loop of 01_pd_gravity.py bit for bit.
    2. Without it, qfrc_bias lags one step behind (section 1 of the README).
    3. Wall-clock time of a Python loop over NSIM MjData versus one batch.

Run from the repository root:
    python 04_control/05_batch_pd_gravity.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from mujoco import batch

from common.paths import model_path

KP = np.array([60.0, 40.0, 20.0])
KD = np.array([6.0, 4.0, 2.0])
NSIM = 64
DURATION = 3.0


def pd_bias(q_d: np.ndarray, qpos: np.ndarray, qvel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """tau = Kp (q_d - q) - Kd qvel + c. Works for shapes (nv,) and (nsim, nv)."""
    return KP * (q_d - qpos) - KD * qvel + bias


def targets(model: mujoco.MjModel) -> np.ndarray:
    rng = np.random.default_rng(0)
    q_home = model.key("home").qpos
    return q_home + rng.uniform(-0.5, 0.5, size=(NSIM, model.nq))


def run_single(model: mujoco.MjModel, q_d: np.ndarray) -> np.ndarray:
    """Reference: one MjData with mj_step1 / control / mj_step2. Returns qpos (nstep, nq)."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    nstep = int(DURATION / model.opt.timestep)
    hist = np.zeros((nstep, model.nq))
    for k in range(nstep):
        mujoco.mj_step1(model, data)
        data.ctrl[:] = pd_bias(q_d, data.qpos, data.qvel, data.qfrc_bias)
        mujoco.mj_step2(model, data)
        hist[k] = data.qpos
    return hist


def run_batch(model: mujoco.MjModel, q_d: np.ndarray, stage: int) -> np.ndarray:
    """All NSIM simulations in one mujoco.batch. Returns qpos (nstep, NSIM, nq)."""
    sims = batch.Batch(model, NSIM, nthread=0)
    qpos, qvel = sims.bind("qpos"), sims.bind("qvel")
    ctrl, bias = sims.bind("ctrl"), sims.bind("qfrc_bias")
    sims.reset(keyframe=model.key("home").id)  # runs mj_forward: bias is current
    nstep = int(DURATION / model.opt.timestep)
    hist = np.zeros((nstep, NSIM, model.nq))
    for k in range(nstep):
        ctrl[:] = pd_bias(q_d, qpos, qvel, bias)
        sims.step(nstep=1, stage=stage)
        hist[k] = qpos
    return hist


def main() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    q_d = targets(model)

    t0 = time.perf_counter()
    q_single = np.stack([run_single(model, q_d[i]) for i in range(NSIM)], axis=1)
    t_single = time.perf_counter() - t0

    t0 = time.perf_counter()
    q_batch = run_batch(model, q_d, mujoco.mjtStage.mjSTAGE_VEL)
    t_batch = time.perf_counter() - t0

    q_stale = run_batch(model, q_d, 0)

    nstep = int(DURATION / model.opt.timestep)
    print(f"{NSIM} simulations, {nstep} steps each, targets q_home + U(-0.5, 0.5)")
    print(f"max |q_d - q| at {DURATION:.0f} s over all sims          = {np.abs(q_d - q_batch[-1]).max():.2e} rad")
    print("max |q_batch - q_single| over all sims and steps:")
    print(f"  batch (stage=VEL) vs single loop         = {np.abs(q_batch - q_single).max():.2e}")
    print(f"  batch (no stage, stale bias) vs single   = {np.abs(q_stale - q_single).max():.2e}")
    print(f"wall time: python loop over MjData = {t_single:.2f} s, mujoco.batch = {t_batch:.2f} s "
          f"(x{t_single / t_batch:.1f})")


if __name__ == "__main__":
    main()
