"""Joint-space PD control with and without gravity compensation.

The 3-link arm starts at the "home" keyframe and is driven to a fixed target
q_d. Three control laws are compared:

    (a) PD                    tau = Kp e - Kd qvel
    (b) PD + gravity          tau = Kp e - Kd qvel + g(q)
    (c) PD + full bias        tau = Kp e - Kd qvel + c(q, qvel)   (qfrc_bias)

Run from the repository root:
    python 03_control/01_pd_gravity.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from common.paths import model_path, output_path

Q_TARGET = np.array([0.3, -0.5, 0.4])
KP = np.array([60.0, 40.0, 20.0])
KD = np.array([6.0, 4.0, 2.0])
DURATION = 3.0


def gravity_torque(model: mujoco.MjModel, scratch: mujoco.MjData, qpos: np.ndarray) -> np.ndarray:
    """Return g(q): the bias force evaluated at zero velocity.

    qfrc_bias = c(q, qvel) contains gravity *and* Coriolis/centrifugal terms.
    Setting qvel = 0 on a scratch MjData leaves only the gravity part.
    """
    scratch.qpos[:] = qpos
    scratch.qvel[:] = 0.0
    # mj_rne needs positions and com-based quantities (mj_kinematics,
    # mj_comPos) and velocities (mj_comVel); flg_acc=0 returns c(q, qvel).
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    mujoco.mj_comVel(model, scratch)
    result = np.zeros(model.nv)
    mujoco.mj_rne(model, scratch, 0, result)
    return result


def simulate_trajectory(mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one control law and return (time, joint error history, qpos history)."""
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    data = mujoco.MjData(model)
    scratch = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)

    nstep = int(DURATION / model.opt.timestep)
    times = np.zeros(nstep)
    errors = np.zeros((nstep, model.nv))
    qpos = np.zeros((nstep, model.nq))
    for k in range(nstep):
        # mj_step1 computes everything that depends on (qpos, qvel) only:
        # M, qfrc_bias, qfrc_passive, ... for the *current* state. The control
        # law then sets ctrl and mj_step2 finishes the step.
        mujoco.mj_step1(model, data)
        e = Q_TARGET - data.qpos
        tau = KP * e - KD * data.qvel
        if mode == "pd+gravity":
            tau += gravity_torque(model, scratch, data.qpos)
        elif mode == "pd+bias":
            tau += data.qfrc_bias  # c(q, qvel), fresh from mj_step1
        data.ctrl[:] = tau
        times[k] = data.time
        errors[k] = e
        qpos[k] = data.qpos
        mujoco.mj_step2(model, data)
    return times, errors, qpos


def simulate(mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Run one control law and return (time, joint error history)."""
    times, errors, _ = simulate_trajectory(mode)
    return times, errors


def main() -> None:
    modes = ["pd", "pd+gravity", "pd+bias"]
    results = {mode: simulate(mode) for mode in modes}

    # Predicted steady-state error of plain PD: Kp e_ss = g(q_ss). Solve the
    # fixed point by iterating e = Kp^-1 g(q_d - e).
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    scratch = mujoco.MjData(model)
    e_ss = np.zeros(model.nv)
    for _ in range(50):
        e_ss = gravity_torque(model, scratch, Q_TARGET - e_ss) / KP
    print(f"g(q_d)                       = {gravity_torque(model, scratch, Q_TARGET)}")
    print(f"predicted PD steady error     = {e_ss}")
    for mode in modes:
        _, err = results[mode]
        print(f"{mode:12s} final error [rad] = {err[-1]}  (max |e| = {np.abs(err[-1]).max():.2e})")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for j, ax in enumerate(axes):
        for mode in modes:
            t, err = results[mode]
            ax.plot(t, err[:, j], label=mode)
        ax.axhline(e_ss[j], color="gray", ls=":", lw=1)
        ax.set_title(f"joint {j + 1}")
        ax.set_xlabel("time [s]")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("error q_d - q [rad]")
    axes[0].legend()
    fig.tight_layout()
    out = output_path("03_pd_gravity.png")
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
