"""Computed-torque control, implemented two ways, against PD + bias.

Reference: q_d(t) = q_home + offset + A sin(w t) for each joint.
Computed-torque law (e = q_d - q):

    a_ref = qacc_d + Kd de + Kp e
    tau   = M(q) a_ref + c(q, qvel) - tau_passive

Implementation A builds the right-hand side from mj_fullM, qfrc_bias and
qfrc_passive. Implementation B sets qacc = a_ref on a scratch MjData and
calls mj_inverse, which returns the same force in qfrc_inverse.

Run from the repository root:
    python 03_control/02_computed_torque.py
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

OFFSET = np.array([0.1, -0.1, 0.1])
AMP = np.array([0.5, 0.4, 0.6])
OMEGA = np.array([2.0, 3.0, 4.0])
WN = 20.0  # closed-loop natural frequency [rad/s] of the error dynamics
KP = WN**2 * np.ones(3)
KD = 2.0 * WN * np.ones(3)  # critical damping
DURATION = 4.0


def reference(q_home: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (q_d, qvel_d, qacc_d) at time t."""
    s, c = np.sin(OMEGA * t), np.cos(OMEGA * t)
    q_d = q_home + OFFSET + AMP * s
    v_d = AMP * OMEGA * c
    a_d = -AMP * OMEGA**2 * s
    return q_d, v_d, a_d


def torque_fullm(model, data, a_ref, include_passive=True) -> np.ndarray:
    """Implementation A: tau = M a_ref + c - tau_passive from mjData fields."""
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    tau = mass @ a_ref + data.qfrc_bias
    if include_passive:
        # The joints have damping: qfrc_passive = -b qvel. Cancel it too.
        tau -= data.qfrc_passive
    return tau


def torque_inverse(model, scratch, data, a_ref) -> np.ndarray:
    """Implementation B: mj_inverse on a scratch MjData with qacc = a_ref."""
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = data.qvel
    scratch.qacc[:] = a_ref
    mujoco.mj_inverse(model, scratch)
    # qfrc_inverse = M qacc + c - qfrc_passive - qfrc_constraint
    return scratch.qfrc_inverse.copy()


def simulate(mode: str) -> dict:
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    data = mujoco.MjData(model)
    scratch = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    q_home = data.qpos.copy()
    # Plain PD gets the same closed-loop bandwidth only if its gains are
    # scaled by the inertia each joint sees. Use diag(M(q_home)).
    mujoco.mj_forward(model, data)
    mass0 = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass0)
    kp_pd, kd_pd = KP * np.diag(mass0), KD * np.diag(mass0)

    nstep = int(DURATION / model.opt.timestep)
    log = {"t": np.zeros(nstep), "e": np.zeros((nstep, 3)), "q": np.zeros((nstep, 3)),
           "tau": np.zeros((nstep, 3)), "diff_a_b": 0.0, "diff_naive_b": 0.0}
    for k in range(nstep):
        mujoco.mj_step1(model, data)  # M, qfrc_bias, qfrc_passive for this state
        q_d, v_d, a_d = reference(q_home, data.time)
        e = q_d - data.qpos
        de = v_d - data.qvel
        if mode == "pd+bias":
            tau = kp_pd * e + kd_pd * de + data.qfrc_bias
        else:
            a_ref = a_d + KD * de + KP * e
            tau_a = torque_fullm(model, data, a_ref)
            tau_b = torque_inverse(model, scratch, data, a_ref)
            tau_naive = torque_fullm(model, data, a_ref, include_passive=False)
            log["diff_a_b"] = max(log["diff_a_b"], np.abs(tau_a - tau_b).max())
            log["diff_naive_b"] = max(log["diff_naive_b"], np.abs(tau_naive - tau_b).max())
            tau = tau_a if mode == "ctc-fullM" else tau_b
        data.ctrl[:] = tau
        log["t"][k] = data.time
        log["e"][k] = e
        log["q"][k] = data.qpos
        log["tau"][k] = tau
        mujoco.mj_step2(model, data)
    return log


def main() -> None:
    modes = ["pd+bias", "ctc-fullM", "ctc-inverse"]
    logs = {mode: simulate(mode) for mode in modes}

    print(f"CTC gains: Kp = {KP[0]:.0f}, Kd = {KD[0]:.0f}; PD gains: the same times diag(M(q_home))")
    for mode in modes:
        log = logs[mode]
        steady = log["t"] >= 1.0
        rms = np.sqrt(np.mean(log["e"][steady] ** 2, axis=0))
        print(f"{mode:12s} RMS error after 1 s [rad] = {rms}")
    print(f"max |tau_A - tau_B|              = {logs['ctc-fullM']['diff_a_b']:.3e}")
    print(f"max |tau_A(no passive) - tau_B|  = {logs['ctc-fullM']['diff_naive_b']:.3e}")
    diff = np.abs(logs["ctc-fullM"]["e"] - logs["ctc-inverse"]["e"]).max()
    print(f"max |e_A - e_B| over the run     = {diff:.3e}")

    # Ideal error dynamics: e'' + Kd e' + Kp e = 0 with e(0) = OFFSET (the arm
    # starts at rest at q_home, the reference at q_home + OFFSET) and
    # e'(0) = v_d(0) = A w. Critical damping gives e = (e0 + (de0 + wn e0) t) exp(-wn t).
    t = logs["ctc-fullM"]["t"]
    e0, de0 = OFFSET, AMP * OMEGA
    e_ideal = (e0[None, :] + (de0 + WN * e0)[None, :] * t[:, None]) * np.exp(-WN * t)[:, None]
    dev = np.abs(logs["ctc-fullM"]["e"] - e_ideal).max()
    print(f"max |e_CTC - e_ideal|            = {dev:.3e}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for j, ax in enumerate(axes):
        for mode in ["pd+bias", "ctc-fullM"]:
            ax.plot(logs[mode]["t"], logs[mode]["e"][:, j], label=mode)
        ax.plot(t, e_ideal[:, j], "k:", lw=1, label="ideal (CTC)")
        ax.set_title(f"joint {j + 1}")
        ax.set_xlabel("time [s]")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("error q_d - q [rad]")
    axes[0].legend()
    fig.tight_layout()
    out = output_path("03_computed_torque.png")
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
