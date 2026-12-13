"""Hybrid position/force control, force-loop stability, and contact transition.

Demonstrates three aspects of explicit force control on models/arm3_wall.xml:

    1. Raibert-Craig selection-matrix hybrid control (S = diag(0, 1) for z motion,
       I - S = diag(1, 0) for x normal force):
           F_n = F_d + K_P (F_d - F_meas) + K_I int(F_d - F_meas) dt - D_v xdot_n
       Track z_d(t) = z_0 + A sin(w t) along the wall while holding F_d = 10 N, and
       compare against pure stiffness/impedance control from 05_impedance.py.
    2. Stability vs environment stiffness: sweep solref timeconst (wall stiffness
       k_e ~ 1/tc^2) and proportional force gain K_P, and show how stiff walls
       narrow the stable K_P range and how normal velocity damping D_v restores
       stability (1-DOF model: actuator -> effective mass m_eff -> contact spring k_e).
    3. Contact transition: approach the wall in motion control at v_app in
       {0.05, 0.20, 0.50} m/s and switch to force control upon contact detection.

Saves:
    outputs/04_force_control.png

Run from the repository root:
    conda run -n ai python 04_control/06_force_control.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from common.paths import model_path, output_path

imp_mod = importlib.import_module("05_impedance")
ROWS = imp_mod.ROWS
X_CONTACT = imp_mod.X_CONTACT


def wall_sinusoid(z0: float, t: float, amp: float = 0.03, period: float = 6.0) -> tuple[float, float, float]:
    """Return (z_d, zdot_d, zddot_d): stay at z0 for 0.5 s, then smoothly ramp into a sinusoid."""
    if t < 0.5:
        return z0, 0.0, 0.0
    ts = t - 0.5
    w = 2.0 * np.pi / period
    s = min(ts / 0.5, 1.0)
    ramp = 3.0 * s**2 - 2.0 * s**3
    dramp = (6.0 * s - 6.0 * s**2) / 0.5 if ts < 0.5 else 0.0
    ddramp = (6.0 - 12.0 * s) / 0.25 if ts < 0.5 else 0.0
    sn, cn = np.sin(w * ts), np.cos(w * ts)
    zd = z0 + ramp * amp * sn
    zdd1 = dramp * amp * sn + ramp * amp * w * cn
    zdd2 = ddramp * amp * sn + 2.0 * dramp * amp * w * cn - ramp * amp * w**2 * sn
    return float(zd), float(zdd1), float(zdd2)


def simulate_sliding_task(
    mode: str,
    *,
    f_d: float = 10.0,
    wall_offset: float = 0.0,
    timeconst: float = 0.10,
    cone: str = "elliptic",
    duration: float = 7.0,
) -> dict:
    """Slide along the wall in z while regulating normal force to f_d.

    Defaults to cone="elliptic" and timeconst=0.10 s (a soft wall): with the default
    timeconst=0.02 s the force loop loses contact while sliding (see section 1 check).
    """
    model = mujoco.MjModel.from_xml_path(model_path("arm3_wall.xml"))
    model.opt.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC if cone == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL)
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
    dt = model.opt.timestep
    nstep = int(round(duration / dt))
    mass = np.zeros((model.nv, model.nv))

    t_arr = np.zeros(nstep)
    fn_arr = np.zeros(nstep)
    z_arr = np.zeros(nstep)
    zd_arr = np.zeros(nstep)
    q_arr = np.zeros((nstep, model.nq))

    f_on_wall = np.zeros(2)
    f_int = 0.0
    kp_f, ki_f, dv_f = 0.2, 40.0, 40.0
    kp_z, kd_z = 900.0, 60.0
    kd_imp, dd_imp = 500.0, 40.0

    for k in range(nstep):
        mujoco.mj_step1(model, data)
        jac = imp_mod.tip_jacobian(model, data, site_id)
        x = data.site_xpos[site_id][ROWS].copy()
        xdot = jac @ data.qvel
        lam, n_t = imp_mod.task_space_matrices(model, data, jac)
        mujoco.mj_fullM(model, data, mass)
        zd, zdd1, zdd2 = wall_sinusoid(z0, data.time)

        if mode == "hybrid":
            f_err = f_d - f_on_wall[0]
            if data.ncon > 0:
                f_int += f_err * dt
            f_n = f_d + kp_f * f_err + ki_f * f_int - dv_f * xdot[0]
            a_z = zdd2 + kd_z * (zdd1 - xdot[1]) + kp_z * (zd - x[1])
            f_motion = lam @ np.array([0.0, a_z])
            # Selection matrix S = diag(0, 1): force control on x, motion + friction comp on z.
            f_ctrl = np.array([f_n + f_motion[0], f_motion[1] + f_on_wall[1]])
            tau_null = n_t @ (mass @ (10.0 * (q0 - data.qpos) - 5.0 * data.qvel))
            data.ctrl[:] = jac.T @ f_ctrl + tau_null + data.qfrc_bias - data.qfrc_passive
        elif mode == "impedance":
            g = imp_mod.gravity_torque(model, scratch, data.qpos)
            x_d = np.array([X_CONTACT + wall_offset + f_d / kd_imp, zd])
            v_d = np.array([0.0, zdd1])
            tau_task = jac.T @ (kd_imp * (x_d - x) + dd_imp * (v_d - xdot))
            tau_null = n_t @ (-5.0 * data.qvel)
            data.ctrl[:] = g + tau_task + tau_null
        else:
            raise ValueError(f"unknown mode: {mode}")

        t_arr[k] = data.time
        z_arr[k] = x[1]
        zd_arr[k] = zd
        q_arr[k] = data.qpos
        mujoco.mj_step2(model, data)
        f_on_wall, _ = imp_mod.read_wall_contact_force(model, data, tip_geom_id, wall_geom_id)
        fn_arr[k] = f_on_wall[0]

    return {"t": t_arr, "q": q_arr, "fn": fn_arr, "z": z_arr, "zd": zd_arr, "f_d": f_d}


def run_stability_point(
    timeconst: float, kp_f: float, dv_f: float, *, dampratio: float = 0.2, duration: float = 2.5
) -> dict:
    """Measure force oscillation after stepping F_d from 5 N to 10 N at t = 0.5 s."""
    model = mujoco.MjModel.from_xml_path(model_path("arm3_wall.xml"))
    model.opt.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    tip_geom_id = model.geom("tip_col").id
    wall_geom_id = model.geom("wall").id
    model.geom_solref[tip_geom_id] = [timeconst, dampratio]
    model.geom_solref[wall_geom_id] = [timeconst, dampratio]

    data = mujoco.MjData(model)
    site_id = model.site("tip").id
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    q0 = data.qpos.copy()
    z0 = float(data.site_xpos[site_id][2])
    dt = model.opt.timestep
    nstep = int(round(duration / dt))
    mass = np.zeros((model.nv, model.nv))

    t_arr = np.zeros(nstep)
    fn_arr = np.zeros(nstep)
    f_meas = 0.0
    f_int = 0.0
    m_eff = 0.0

    for k in range(nstep):
        mujoco.mj_step1(model, data)
        jac = imp_mod.tip_jacobian(model, data, site_id)
        x = data.site_xpos[site_id][ROWS].copy()
        xdot = jac @ data.qvel
        minv_jt_rows = np.zeros((2, model.nv))
        mujoco.mj_solveM(model, data, minv_jt_rows, jac)
        minv_jt = minv_jt_rows.T
        lam = np.linalg.inv(jac @ minv_jt)
        n_t = np.eye(model.nv) - jac.T @ (minv_jt @ lam).T
        if k == nstep - 1:
            m_eff = 1.0 / float((jac[[0]] @ minv_jt[:, [0]])[0, 0])
        mujoco.mj_fullM(model, data, mass)

        f_d = 5.0 if data.time < 0.5 else 10.0
        kp_cur = 0.05 if data.time < 0.5 else kp_f
        f_err = f_d - f_meas
        if data.ncon > 0:
            f_int += f_err * dt
        f_n = f_d + kp_cur * f_err + 10.0 * f_int - dv_f * xdot[0]
        a_z = -40.0 * xdot[1] + 400.0 * (z0 - x[1])
        f_ctrl = np.array([f_n, lam[1, 1] * a_z])
        tau_null = n_t @ (mass @ (10.0 * (q0 - data.qpos) - 5.0 * data.qvel))
        data.ctrl[:] = jac.T @ f_ctrl + tau_null + data.qfrc_bias - data.qfrc_passive

        mujoco.mj_step2(model, data)
        f_wall, _ = imp_mod.read_wall_contact_force(model, data, tip_geom_id, wall_geom_id)
        f_meas = float(f_wall[0])
        t_arr[k] = data.time
        fn_arr[k] = f_meas

    eval_mask = t_arr >= 0.8
    fn_eval = fn_arr[eval_mask]
    return {
        "t": t_arr,
        "fn": fn_arr,
        "std": float(fn_eval.std()),
        "min": float(fn_eval.min()),
        "max": float(fn_eval.max()),
        "m_eff": m_eff,
    }


def simulate_transition(v_app: float, *, f_d: float = 10.0, duration: float = 2.0) -> dict:
    """Approach the wall in motion control at v_app and switch to force control on contact."""
    model = mujoco.MjModel.from_xml_path(model_path("arm3_wall.xml"))
    tip_geom_id = model.geom("tip_col").id
    wall_geom_id = model.geom("wall").id
    data = mujoco.MjData(model)
    scratch = mujoco.MjData(model)
    site_id = model.site("tip").id

    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    q0 = data.qpos.copy()
    x_init = data.site_xpos[site_id][ROWS].copy()
    dt = model.opt.timestep
    nstep = int(round(duration / dt))
    mass = np.zeros((model.nv, model.nv))

    t_arr = np.zeros(nstep)
    fn_arr = np.zeros(nstep)
    in_force_mode = False
    t_contact = np.nan
    f_meas = 0.0
    f_int = 0.0

    for k in range(nstep):
        mujoco.mj_step1(model, data)
        jac = imp_mod.tip_jacobian(model, data, site_id)
        x = data.site_xpos[site_id][ROWS].copy()
        xdot = jac @ data.qvel
        lam, n_t = imp_mod.task_space_matrices(model, data, jac)
        mujoco.mj_fullM(model, data, mass)
        jdq = imp_mod.jdot_qvel(model, scratch, data.qpos, data.qvel, site_id)

        if not in_force_mode and f_meas > 0.1:
            in_force_mode = True
            t_contact = float(data.time)

        if not in_force_mode:
            x_d = np.array([x_init[0] + v_app * data.time, x_init[1]])
            v_d = np.array([v_app, 0.0])
            a_ref = 40.0 * (v_d - xdot) + 400.0 * (x_d - x)
            f_ctrl = lam @ (a_ref - jdq)
        else:
            f_err = f_d - f_meas
            if data.ncon > 0:
                f_int += f_err * dt
            f_n = f_d + 0.10 * f_err + 25.0 * f_int - 30.0 * xdot[0]
            a_z = -40.0 * xdot[1] + 400.0 * (x_init[1] - x[1])
            f_motion = lam @ (np.array([0.0, a_z]) - jdq)
            f_ctrl = np.array([f_n + f_motion[0], f_motion[1]])

        tau_null = n_t @ (mass @ (10.0 * (q0 - data.qpos) - 5.0 * data.qvel))
        data.ctrl[:] = jac.T @ f_ctrl + tau_null + data.qfrc_bias - data.qfrc_passive

        mujoco.mj_step2(model, data)
        f_wall, _ = imp_mod.read_wall_contact_force(model, data, tip_geom_id, wall_geom_id)
        f_meas = float(f_wall[0])
        t_arr[k] = data.time
        fn_arr[k] = f_meas

    idx_c = int(round(t_contact / dt))
    bounces = int((fn_arr[idx_c:] < 0.1).sum())
    return {
        "t": t_arr,
        "fn": fn_arr,
        "v_app": v_app,
        "t_contact": t_contact,
        "f_impact": float(fn_arr[max(0, idx_c - 1)]),
        "peak_f": float(fn_arr.max()),
        "final_f": float(fn_arr[-1]),
        "bounces": bounces,
    }


def main() -> None:
    print("== 1. Hybrid position/force control vs pure impedance control (sliding along wall) ==")
    res_hyb = simulate_sliding_task("hybrid")
    res_imp0 = simulate_sliding_task("impedance", wall_offset=0.0)
    res_imp_off = simulate_sliding_task("impedance", wall_offset=-0.005)

    for label, res in [
        ("hybrid (S=diag(0,1))", res_hyb),
        ("impedance (nominal wall)", res_imp0),
        ("impedance (-5mm wall err)", res_imp_off),
    ]:
        mask = res["t"] >= 1.0
        rms_f = float(np.sqrt(np.mean((res["f_d"] - res["fn"][mask]) ** 2)))
        rms_z = float(np.sqrt(np.mean((res["zd"][mask] - res["z"][mask]) ** 2)))
        print(
            f"  {label:26s}: mean_F={res['fn'][mask].mean():6.3f} N, "
            f"range=[{res['fn'][mask].min():5.2f}, {res['fn'][mask].max():5.2f}] N, "
            f"RMS_F_err={rms_f:.3f} N, RMS_z_err={rms_z*1e3:.3f} mm"
        )

    print("  hybrid control: contact retention vs cone and wall stiffness (timeconst)")
    for cone in ("pyramidal", "elliptic"):
        for tc in (0.02, 0.10):
            r = simulate_sliding_task("hybrid", timeconst=tc, cone=cone)
            fn = r["fn"][r["t"] >= 1.0]
            print(
                f"    cone={cone:9s} tc={tc:.2f} s: F_n range=[{fn.min():5.2f}, {fn.max():5.2f}] N, "
                f"zero-force steps={int((fn < 1e-6).sum())}"
            )

    print("\n== 2. Stability vs environment stiffness (solref timeconst) and K_P ==")
    tcs = [0.10, 0.05, 0.02, 0.01]
    kps = [0.1, 0.3, 0.6, 0.9, 1.2]
    m_base = mujoco.MjModel.from_xml_path(model_path("arm3_wall.xml"))
    w0 = float(m_base.body_invweight0[m_base.body("link3").id, 0])
    dmax = float(m_base.geom_solimp[m_base.geom("tip_col").id, 1])

    stab_dv20 = {}
    stab_dv60 = {}
    for dv, store in [(20.0, stab_dv20), (60.0, stab_dv60)]:
        print(f"  [D_v = {dv:.0f} N*s/m, dampratio = 0.2, elliptic]  std(F_n) [N] for t >= 0.8 s:")
        header = "  tc [s] | k_e(dmax) [kN/m] | " + " | ".join(f"K_P={kp:4.1f}" for kp in kps)
        print(header)
        for tc in tcs:
            # Nominal linear contact stiffness at d = dmax in elliptic cone:
            k_e = 1.0 / ((1.0 - dmax) * tc**2 * 0.2**2 * w0)
            row_vals = []
            for kp in kps:
                r = run_stability_point(tc, kp, dv)
                store[(tc, kp)] = r
                row_vals.append(f"{r['std']:8.2f}")
            print(f"  {tc:6.2f} | {k_e/1e3:17.1f} | " + " | ".join(row_vals))

    print("\n== 3. Contact transition: motion-to-force switching ==")
    trans_logs = [simulate_transition(v) for v in (0.05, 0.20, 0.50)]
    for r in trans_logs:
        print(
            f"  v_app={r['v_app']:.2f} m/s: t_contact={r['t_contact']:.3f} s, "
            f"impact_F={r['f_impact']:5.2f} N, peak_F={r['peak_f']:5.2f} N, "
            f"final_F={r['final_f']:6.3f} N, post-contact zeros={r['bounces']}"
        )

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    ax = axes[0]
    ax.plot(res_hyb["t"], res_hyb["fn"], label="hybrid (F_d=10 N)")
    ax.plot(res_imp0["t"], res_imp0["fn"], label="impedance (nominal)", alpha=0.85)
    ax.plot(res_imp_off["t"], res_imp_off["fn"], label="impedance (-5 mm wall)", alpha=0.85)
    ax.axhline(10.0, color="k", ls=":", lw=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("Normal force F_n [N]")
    ax.set_title("Wall sliding: hybrid vs impedance")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    for tc in tcs:
        stds = [stab_dv20[(tc, kp)]["std"] for kp in kps]
        ax.plot(kps, stds, "o-", label=f"tc={tc:.2f}s, Dv=20")
    stds_dv60 = [stab_dv60[(0.02, kp)]["std"] for kp in kps]
    ax.plot(kps, stds_dv60, "s--", color="k", label="tc=0.02s, Dv=60")
    ax.set_xlabel("Force proportional gain K_P")
    ax.set_ylabel("std(F_n) [N] (t >= 0.8 s)")
    ax.set_title("Force loop stability vs stiffness")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    ax = axes[2]
    for r in trans_logs:
        ax.plot(r["t"], r["fn"], label=f"v_app={r['v_app']:.2f} m/s (peak {r['peak_f']:.1f} N)")
    ax.axhline(10.0, color="k", ls=":", lw=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("Normal force F_n [N]")
    ax.set_title("Contact transition (motion -> force)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = output_path("04_force_control.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
