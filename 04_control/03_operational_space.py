"""Operational-space control of the planar 3-link arm.

Task: the tip site E follows a circle in the x-z plane (2 task coordinates,
3 joints, so one degree of redundancy). With J = the x and z rows of
mj_jacSite and M from mj_fullM:

    Lambda = (J M^-1 J^T)^-1                          task-space inertia
    F      = Lambda (xacc_d + Kd de + Kp e - Jdot qvel)
    Jbar   = M^-1 J^T Lambda                          dynamically consistent inverse
    N^T    = I - J^T Jbar^T                           null-space projector
    tau    = J^T F + N^T M (Kn (q0 - q) - Dn qvel) + c(q, qvel) - tau_passive

Run from the repository root:
    python 04_control/03_operational_space.py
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

ROWS = [0, 2]  # x and z: the arm moves in the x-z plane
RADIUS = 0.1
PERIOD = 2.0
WN = 20.0
KP, KD = WN**2, 2.0 * WN
KN, DN = 25.0, 10.0  # posture gains in the null space
DURATION = 6.0
EPS = 1e-6


def tip_jacobian(model, data, site_id) -> np.ndarray:
    """Return the 2 x nv translational Jacobian of the tip (x and z rows)."""
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, site_id)
    return jacp[ROWS]


def jdot_qvel(model, scratch, qpos, qvel, site_id) -> np.ndarray:
    """Return Jdot qvel by a forward difference of J along qvel.

    Jdot = dJ/dt = sum_i (dJ/dq_i) qvel_i, so Jdot qvel ~ (J(q + eps qvel) - J(q)) / eps qvel.
    All joints are hinges, so qpos + eps qvel is a valid configuration.
    """
    jacs = []
    for q in (qpos, qpos + EPS * qvel):
        scratch.qpos[:] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        jacs.append(tip_jacobian(model, scratch, site_id))
    return (jacs[1] - jacs[0]) / EPS @ qvel


def circle(center: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_d, xvel_d, xacc_d) in the x-z plane; the circle starts at the center."""
    w = 2.0 * np.pi / PERIOD
    # Ramp the radius smoothly so that the reference starts at rest at the center.
    s = min(t / 1.0, 1.0)
    r = RADIUS * (3 * s**2 - 2 * s**3)
    dr = RADIUS * (6 * s - 6 * s**2) if t < 1.0 else 0.0
    ddr = RADIUS * (6 - 12 * s) if t < 1.0 else 0.0
    c, sn = np.cos(w * t), np.sin(w * t)
    x = center + r * np.array([c, sn])
    v = dr * np.array([c, sn]) + r * w * np.array([-sn, c])
    a = ddr * np.array([c, sn]) + 2 * dr * w * np.array([-sn, c]) - r * w**2 * np.array([c, sn])
    return x, v, a


def simulate(use_null: bool) -> dict:
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    data = mujoco.MjData(model)
    scratch = mujoco.MjData(model)
    site_id = model.site("tip").id
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    q0 = data.qpos.copy()
    mujoco.mj_forward(model, data)
    center = data.site_xpos[site_id][ROWS].copy()

    nstep = int(DURATION / model.opt.timestep)
    log = {"t": np.zeros(nstep), "x": np.zeros((nstep, 2)), "x_d": np.zeros((nstep, 2)),
           "e": np.zeros((nstep, 2)), "q": np.zeros((nstep, model.nv)), "cond": np.zeros(nstep)}
    mass = np.zeros((model.nv, model.nv))
    for k in range(nstep):
        mujoco.mj_step1(model, data)  # kinematics, M, qfrc_bias for this state
        x_d, v_d, a_d = circle(center, data.time)
        jac = tip_jacobian(model, data, site_id)
        x = data.site_xpos[site_id][ROWS]
        e = x_d - x
        de = v_d - jac @ data.qvel

        mujoco.mj_fullM(model, data, mass)
        # M^-1 J^T via mj_solveM (uses the factorization from mj_step1).
        # mj_solveM treats each row of y as one right-hand side: rows of J in,
        # rows of (M^-1 J^T)^T out. Both arrays must be C-contiguous.
        minv_jt_rows = np.zeros((2, model.nv))
        mujoco.mj_solveM(model, data, minv_jt_rows, jac)
        minv_jt = minv_jt_rows.T
        lam = np.linalg.inv(jac @ minv_jt)
        f = lam @ (a_d + KD * de + KP * e - jdot_qvel(model, scratch, data.qpos, data.qvel, site_id))
        tau = jac.T @ f + data.qfrc_bias - data.qfrc_passive
        if use_null:
            jbar = minv_jt @ lam
            n_t = np.eye(model.nv) - jac.T @ jbar.T
            tau += n_t @ (mass @ (KN * (q0 - data.qpos) - DN * data.qvel))
        data.ctrl[:] = tau

        log["t"][k] = data.time
        log["x"][k], log["x_d"][k], log["e"][k] = x, x_d, e
        log["q"][k] = data.qpos
        log["cond"][k] = np.linalg.cond(lam)
        mujoco.mj_step2(model, data)
    log["q0"] = q0
    return log


def main() -> None:
    logs = {"with null space": simulate(True), "without null space": simulate(False)}
    for name, log in logs.items():
        steady = log["t"] >= 1.0
        err = np.linalg.norm(log["e"][steady], axis=1)
        drift = np.abs(log["q"] - log["q0"]).max(axis=0)
        print(f"{name:19s} max |e| after 1 s = {err.max():.2e} m, "
              f"max |q - q0| = {np.round(drift, 3)} rad, final q = {np.round(log['q'][-1], 3)}")
    cond = logs["with null space"]["cond"]
    print(f"cond(Lambda) along the path: {cond.min():.1f} .. {cond.max():.1f}")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ax = axes[0]
    ref = logs["with null space"]["x_d"]
    ax.plot(ref[:, 0], ref[:, 1], "k:", lw=1, label="reference")
    for name, log in logs.items():
        ax.plot(log["x"][:, 0], log["x"][:, 1], label=name, alpha=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title("tip path")
    ax.legend(fontsize=8)
    ax = axes[1]
    for name, log in logs.items():
        ax.semilogy(log["t"], np.linalg.norm(log["e"], axis=1) + 1e-12, label=name)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("|x_d - x| [m]")
    ax.set_title("task error")
    ax.grid(alpha=0.3)
    ax = axes[2]
    for name, log in logs.items():
        ax.plot(log["t"], log["q"] - log["q0"], label=[f"{name}, j{j + 1}" for j in range(3)])
    ax.set_xlabel("time [s]")
    ax.set_ylabel("q - q0 [rad]")
    ax.set_title("joint motion")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    fig.tight_layout()
    out = output_path("04_operational_space.png")
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
