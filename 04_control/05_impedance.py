"""Task-space impedance and stiffness control in free space and wall contact.

Demonstrates two controllers for the planar 3-link arm (task space x = (x_tip, z_tip),
one redundant DoF handled in the dynamically consistent null space):

    (a) Stiffness (compliance) control without force sensing:
        tau = g(q) + J^T (K_d (x_d - x) - D_d xdot) + N^T (-D_n qvel)
        Apparent inertia is the natural task-space inertia Lambda(q).
    (b) Impedance control with inertia shaping using measured F_ext:
        Target closed loop: M_d e_ddot + D_d e_dot + K_d e = F_ext,  e = x - x_d.
        F_ctrl = Lambda (xacc_d + M_d^-1 (F_ext - D_d e_dot - K_d e) - Jdot qvel) - F_ext
        tau    = J^T F_ctrl + N^T M (K_n (q_0 - q) - D_n qvel) + c(q, qvel) - tau_passive

Experiments:
    1. Free-space step external force (5 N along +x via xfrc_applied): compare steady-state
       displacement, 2nd-order transient (wn, zeta, overshoot, RMS error vs analytic), and
       x-z cross-coupling between (a) and (b).
    2. Wall contact (models/arm3_wall.xml): place x_d behind the wall by delta = 0.02 m,
       sweep K_d = [100, 300, 1000, 3000] N/m, and compare measured normal force and
       penetration against the soft-contact equilibrium prediction F = K_d (delta - p).

Saves:
    outputs/04_impedance.png

Run from the repository root:
    conda run -n ai python 04_control/05_impedance.py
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

ROWS = [0, 2]  # x and z in the x-z plane
WALL_FACE_X = 0.60
TIP_RADIUS = 0.02
X_CONTACT = WALL_FACE_X - TIP_RADIUS  # 0.58 m when tip_col touches wall at dist=0
EPS = 1e-6


def tip_jacobian(model: mujoco.MjModel, data: mujoco.MjData, site_id: int) -> np.ndarray:
    """Return the 2 x nv translational Jacobian of the tip site (x and z rows)."""
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, site_id)
    return jacp[ROWS]


def jdot_qvel(
    model: mujoco.MjModel,
    scratch: mujoco.MjData,
    qpos: np.ndarray,
    qvel: np.ndarray,
    site_id: int,
) -> np.ndarray:
    """Return Jdot qvel by finite difference of J along qvel."""
    jacs = []
    for q in (qpos, qpos + EPS * qvel):
        scratch.qpos[:] = q
        mujoco.mj_kinematics(model, scratch)
        scratch.qvel[:] = 0.0
        mujoco.mj_comPos(model, scratch)
        jacs.append(tip_jacobian(model, scratch, site_id))
    return ((jacs[1] - jacs[0]) / EPS) @ qvel


def gravity_torque(model: mujoco.MjModel, scratch: mujoco.MjData, qpos: np.ndarray) -> np.ndarray:
    """Return g(q) = c(q, 0) via mj_rne."""
    scratch.qpos[:] = qpos
    scratch.qvel[:] = 0.0
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    mujoco.mj_comVel(model, scratch)
    g = np.zeros(model.nv)
    mujoco.mj_rne(model, scratch, 0, g)
    return g


def task_space_matrices(
    model: mujoco.MjModel, data: mujoco.MjData, jac: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (Lambda, N^T) using mj_solveM on the mj_step1 factorization."""
    minv_jt_rows = np.zeros((2, model.nv))
    mujoco.mj_solveM(model, data, minv_jt_rows, jac)
    minv_jt = minv_jt_rows.T
    lam = np.linalg.inv(jac @ minv_jt)
    jbar = minv_jt @ lam
    n_t = np.eye(model.nv) - jac.T @ jbar.T
    return lam, n_t


def impedance_factor(violation: float, solimp: tuple[float, ...]) -> float:
    """Evaluate MuJoCo's piecewise-power sigmoid impedance d(r) for violation >= 0."""
    d0, dw, w, mid, p = solimp
    if w <= 0.0:
        return 0.5 * (d0 + dw)
    x = float(np.clip(violation / w, 0.0, 1.0))
    if x <= 0.0:
        y = 0.0
    elif x >= 1.0:
        y = 1.0
    elif p == 1.0:
        y = x
    elif x <= mid:
        y = (x**p) / (mid ** (p - 1.0))
    else:
        y = 1.0 - ((1.0 - x) ** p) / ((1.0 - mid) ** (p - 1.0))
    return d0 + y * (dw - d0)


def read_wall_contact_force(
    model: mujoco.MjModel, data: mujoco.MjData, tip_geom_id: int, wall_geom_id: int
) -> tuple[np.ndarray, float]:
    """Return (force_on_wall_xz [N], max_penetration [m]) over active tip-wall contacts."""
    f_wall_3d = np.zeros(3)
    cf = np.zeros(6)
    max_pen = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if {c.geom1, c.geom2} != {tip_geom_id, wall_geom_id}:
            continue
        max_pen = max(max_pen, max(0.0, -float(c.dist)))
        if c.efc_address < 0:
            continue
        mujoco.mj_contactForce(model, data, i, cf)
        # mj_contactForce is in the contact frame (rows of c.frame) acting on geom2.
        f_on_geom2 = c.frame.reshape(3, 3).T @ cf[:3]
        if c.geom1 == tip_geom_id:
            f_wall_3d += f_on_geom2
        else:
            f_wall_3d -= f_on_geom2
    return f_wall_3d[ROWS], max_pen


def simulate_free_space(
    mode: str,
    *,
    md_val: float = 1.0,
    kd_val: float = 100.0,
    zeta: float = 0.4,
    f_step: float = 5.0,
    duration: float = 3.0,
) -> dict:
    """Apply a step external force f_step along +x at the tip in free space."""
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    data = mujoco.MjData(model)
    scratch = mujoco.MjData(model)
    site_id = model.site("tip").id
    tip_body_id = model.body("link3").id

    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    q0 = data.qpos.copy()
    x_d = data.site_xpos[site_id][ROWS].copy()
    jac0 = tip_jacobian(model, data, site_id)
    lam0, _ = task_space_matrices(model, data, jac0)

    dd_val = 2.0 * zeta * np.sqrt(md_val * kd_val)
    kd_mat = kd_val * np.eye(2)
    dd_mat = dd_val * np.eye(2)
    md_inv = (1.0 / md_val) * np.eye(2)
    f_ext = np.array([f_step, 0.0])
    f_ext_3d = np.array([f_step, 0.0, 0.0])

    nstep = int(round(duration / model.opt.timestep))
    t_arr = np.zeros(nstep)
    e_arr = np.zeros((nstep, 2))
    mass = np.zeros((model.nv, model.nv))

    for k in range(nstep):
        mujoco.mj_step1(model, data)
        jac = tip_jacobian(model, data, site_id)
        x = data.site_xpos[site_id][ROWS].copy()
        xdot = jac @ data.qvel
        e = x - x_d
        lam, n_t = task_space_matrices(model, data, jac)

        # xfrc_applied applies a world-frame wrench about the body CoM (data.xipos).
        p_tip = data.site_xpos[site_id].copy()
        data.xfrc_applied[tip_body_id, :3] = f_ext_3d
        data.xfrc_applied[tip_body_id, 3:] = np.cross(p_tip - data.xipos[tip_body_id], f_ext_3d)

        if mode == "stiffness":
            g = gravity_torque(model, scratch, data.qpos)
            tau_task = jac.T @ (kd_mat @ (x_d - x) - dd_mat @ xdot)
            tau_null = n_t @ (-2.0 * data.qvel)
            data.ctrl[:] = g + tau_task + tau_null
        elif mode == "impedance":
            mujoco.mj_fullM(model, data, mass)
            jdq = jdot_qvel(model, scratch, data.qpos, data.qvel, site_id)
            a_ref = md_inv @ (f_ext - dd_mat @ xdot - kd_mat @ e)
            f_ctrl = lam @ (a_ref - jdq) - f_ext
            tau_null = n_t @ (mass @ (-2.0 * data.qvel))
            data.ctrl[:] = jac.T @ f_ctrl + tau_null + data.qfrc_bias - data.qfrc_passive
        else:
            raise ValueError(f"unknown mode: {mode}")

        t_arr[k] = data.time
        e_arr[k] = e
        mujoco.mj_step2(model, data)

    return {
        "t": t_arr,
        "e": e_arr,
        "lam0": lam0,
        "q0": q0,
        "md": md_val,
        "kd": kd_val,
        "dd": dd_val,
        "zeta": zeta,
        "f_step": f_step,
    }


def analytic_step_response(t: np.ndarray, md: float, kd: float, zeta: float, f_step: float) -> np.ndarray:
    """Closed-form step response of M_d xdd + D_d xd + K_d x = F_step (underdamped)."""
    wn = np.sqrt(kd / md)
    wd = wn * np.sqrt(1.0 - zeta**2)
    x_ss = f_step / kd
    return x_ss * (
        1.0
        - np.exp(-zeta * wn * t)
        * (np.cos(wd * t) + (zeta / np.sqrt(1.0 - zeta**2)) * np.sin(wd * t))
    )


def predict_wall_equilibrium(
    model: mujoco.MjModel, kd: float, delta: float, timeconst: float = 0.02, dampratio: float = 1.0
) -> tuple[float, float]:
    """Predict steady-state (penetration, normal_force) using 03_contact's soft-contact model.

    At static equilibrium:
      controller force: F_n = K_d * (delta - p)
      soft contact:     F_n = N_edges * d(p) * k(p) * p / ((1 - d(p)) * diagApprox)
    with N_edges = 4 and diagApprox = 2 * mu^2 * (1 + mu^2) * body_invweight0[link3, 0]
    for MuJoCo's default pyramidal friction cone (cone == 0).
    """
    tip_geom_id = model.geom("tip_col").id
    wall_geom_id = model.geom("wall").id
    link3_id = model.body("link3").id
    mu = max(float(model.geom_friction[tip_geom_id, 0]), float(model.geom_friction[wall_geom_id, 0]))
    solimp = tuple(float(v) for v in model.geom_solimp[tip_geom_id][:5])
    dmax = solimp[1]
    w0 = float(model.body_invweight0[link3_id, 0])
    if model.opt.cone == 0:
        diag_approx = 2.0 * mu**2 * (1.0 + mu**2) * w0
        n_edges = 4.0
    else:
        diag_approx = w0
        n_edges = 1.0

    def residual(p: float) -> float:
        d_p = impedance_factor(p, solimp)
        k_p = d_p / (dmax**2 * timeconst**2 * dampratio**2)
        f_contact = n_edges * (d_p * k_p / ((1.0 - d_p) * diag_approx)) * p
        f_ctrl = kd * (delta - p)
        return f_contact - f_ctrl

    lo, hi = 1e-12, delta
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if residual(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    p_pred = 0.5 * (lo + hi)
    return p_pred, kd * (delta - p_pred)


def simulate_wall_contact(
    kd_val: float,
    *,
    mode: str = "stiffness",
    delta: float = 0.02,
    md_val: float = 1.0,
    timeconst: float = 0.02,
    duration: float = 3.0,
    force_filter_alpha: float = 0.2,
) -> dict:
    """Press against the vertical wall at x_d = X_CONTACT + delta."""
    model = mujoco.MjModel.from_xml_path(model_path("arm3_wall.xml"))
    tip_geom_id = model.geom("tip_col").id
    wall_geom_id = model.geom("wall").id
    model.geom_solref[tip_geom_id, 0] = timeconst
    model.geom_solref[wall_geom_id, 0] = timeconst

    data = mujoco.MjData(model)
    scratch = mujoco.MjData(model)
    site_id = model.site("tip").id
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    q0 = data.qpos.copy()
    z0 = float(data.site_xpos[site_id][2])
    x_d = np.array([X_CONTACT + delta, z0])
    dd_val = 2.0 * 0.8 * np.sqrt(md_val * kd_val)
    kd_mat = kd_val * np.eye(2)
    dd_mat = dd_val * np.eye(2)
    md_inv = (1.0 / md_val) * np.eye(2)

    nstep = int(round(duration / model.opt.timestep))
    t_arr = np.zeros(nstep)
    fn_arr = np.zeros(nstep)
    pen_arr = np.zeros(nstep)
    q_arr = np.zeros((nstep, model.nq))
    mass = np.zeros((model.nv, model.nv))
    f_ext_filt = np.zeros(2)

    for k in range(nstep):
        mujoco.mj_step1(model, data)
        jac = tip_jacobian(model, data, site_id)
        x = data.site_xpos[site_id][ROWS].copy()
        xdot = jac @ data.qvel
        lam, n_t = task_space_matrices(model, data, jac)

        if mode == "stiffness":
            g = gravity_torque(model, scratch, data.qpos)
            tau_task = jac.T @ (kd_mat @ (x_d - x) - dd_mat @ xdot)
            tau_null = n_t @ (-2.0 * data.qvel)
            data.ctrl[:] = g + tau_task + tau_null
        elif mode == "impedance":
            mujoco.mj_fullM(model, data, mass)
            jdq = jdot_qvel(model, scratch, data.qpos, data.qvel, site_id)
            a_ref = md_inv @ (f_ext_filt - dd_mat @ xdot - kd_mat @ (x - x_d))
            f_ctrl = lam @ (a_ref - jdq) - f_ext_filt
            tau_null = n_t @ (mass @ (5.0 * (q0 - data.qpos) - 4.0 * data.qvel))
            data.ctrl[:] = jac.T @ f_ctrl + tau_null + data.qfrc_bias - data.qfrc_passive
        else:
            raise ValueError(f"unknown mode: {mode}")

        q_arr[k] = data.qpos
        mujoco.mj_step2(model, data)
        f_wall, pen = read_wall_contact_force(model, data, tip_geom_id, wall_geom_id)
        f_ext_filt = (1.0 - force_filter_alpha) * f_ext_filt + force_filter_alpha * (-f_wall)
        t_arr[k] = data.time
        fn_arr[k] = f_wall[0]
        pen_arr[k] = pen

    p_pred, fn_pred = predict_wall_equilibrium(model, kd_val, delta, timeconst=timeconst)
    return {
        "t": t_arr,
        "q": q_arr,
        "x_d": x_d,
        "fn": fn_arr,
        "pen": pen_arr,
        "fn_final": float(fn_arr[-1]),
        "pen_final": float(pen_arr[-1]),
        "fn_pred": fn_pred,
        "pen_pred": p_pred,
        "kd": kd_val,
        "delta": delta,
        "timeconst": timeconst,
    }


def main() -> None:
    print("== 1. Free-space step external force (F_ext = [5, 0] N) ==")
    res_stiff = simulate_free_space("stiffness")
    res_imp = simulate_free_space("impedance")

    t = res_imp["t"]
    wn = np.sqrt(res_imp["kd"] / res_imp["md"])
    x_ss_pred = res_imp["f_step"] / res_imp["kd"]
    x_ana = analytic_step_response(t, res_imp["md"], res_imp["kd"], res_imp["zeta"], res_imp["f_step"])
    os_ana = float(np.exp(-np.pi * res_imp["zeta"] / np.sqrt(1.0 - res_imp["zeta"] ** 2)) * 100.0)

    print(f"  Target 2nd-order: M_d={res_imp['md']:.1f} kg, K_d={res_imp['kd']:.1f} N/m, "
          f"D_d={res_imp['dd']:.2f} N*s/m -> wn={wn:.2f} rad/s, zeta={res_imp['zeta']:.2f}, "
          f"x_ss=F/K_d={x_ss_pred:.5f} m, analytic OS={os_ana:.2f}%")
    print(f"  Natural Lambda(q_home):\n{np.array2string(res_imp['lam0'], precision=4, prefix='    ')}")

    for label, res in [("stiffness (a)", res_stiff), ("impedance (b)", res_imp)]:
        ex = res["e"][:, 0]
        ez = res["e"][:, 1]
        os_sim = (float(ex.max()) - x_ss_pred) / x_ss_pred * 100.0
        rms_ana = float(np.sqrt(np.mean((ex - x_ana) ** 2)))
        print(
            f"  {label:14s}: x_ss={ex[-1]:.6f} m, OS={os_sim:5.2f}%, "
            f"RMS_vs_analytic={rms_ana:.2e} m, max|z-z_d|={np.abs(ez).max():.2e} m"
        )

    print("\n== 2. Wall contact: K_d sweep and soft-contact penetration ==")
    delta = 0.02
    kd_list = [100.0, 300.0, 1000.0, 3000.0]
    wall_logs = [simulate_wall_contact(kd, mode="stiffness", delta=delta) for kd in kd_list]
    soft_log = simulate_wall_contact(3000.0, mode="stiffness", delta=delta, timeconst=0.10)
    imp_wall_log = simulate_wall_contact(1000.0, mode="impedance", delta=delta)

    print(f"  Wall face x_w = {WALL_FACE_X:.2f} m, tip radius = {TIP_RADIUS:.2f} m -> "
          f"contact plane x_c = {X_CONTACT:.2f} m, x_d = {X_CONTACT + delta:.2f} m (delta = {delta*1e3:.1f} mm)")
    print("  K_d [N/m] | tc [s] | pred F_n [N] | sim F_n [N] | pred pen [mm] | sim pen [mm] | k_eff [kN/m]")
    for r in wall_logs + [soft_log]:
        k_eff = (r["fn_final"] / r["pen_final"] / 1e3) if r["pen_final"] > 0 else 0.0
        print(
            f"  {r['kd']:9.0f} | {r['timeconst']:6.2f} | {r['fn_pred']:12.4f} | "
            f"{r['fn_final']:11.4f} | {r['pen_pred']*1e3:13.5f} | {r['pen_final']*1e3:12.5f} | {k_eff:12.1f}"
        )
    print(
        f"  impedance (b) at K_d=1000, filtered F_ext (alpha=0.2): "
        f"sim F_n={imp_wall_log['fn_final']:.4f} N, sim pen={imp_wall_log['pen_final']*1e3:.5f} mm"
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    ax.plot(t, x_ana * 1e3, "k--", lw=1.5, label="analytic 2nd-order")
    ax.plot(t, res_imp["e"][:, 0] * 1e3, label="impedance (b)")
    ax.plot(t, res_stiff["e"][:, 0] * 1e3, label="stiffness (a)")
    ax.axhline(x_ss_pred * 1e3, color="gray", ls=":", lw=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("x - x_d [mm]")
    ax.set_title("Free-space step force (5 N along +x)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(t, res_imp["e"][:, 1] * 1e3, label="impedance (b)")
    ax.plot(t, res_stiff["e"][:, 1] * 1e3, label="stiffness (a)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("z - z_d [mm]")
    ax.set_title("Cross-axis coupling from Lambda_xz")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    kds = np.array([r["kd"] for r in wall_logs])
    fns_sim = np.array([r["fn_final"] for r in wall_logs])
    fns_pred = np.array([r["fn_pred"] for r in wall_logs])
    pens_sim = np.array([r["pen_final"] * 1e3 for r in wall_logs])
    pens_pred = np.array([r["pen_pred"] * 1e3 for r in wall_logs])
    ax.plot(kds, fns_pred, "k--", label="pred F_n = K_d(delta-p)")
    ax.plot(kds, fns_sim, "o", label="sim F_n")
    ax.set_xlabel("K_d [N/m]")
    ax.set_ylabel("Normal force F_n [N]")
    ax.set_title("Wall contact force and penetration")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(kds, pens_pred, "r:", label="pred pen")
    ax2.plot(kds, pens_sim, "rs", ms=5, label="sim pen")
    ax2.set_ylabel("Penetration [mm]", color="r")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    out = output_path("04_impedance.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
