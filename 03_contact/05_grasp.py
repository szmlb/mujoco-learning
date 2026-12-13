"""Parallel gripper lifting a box: force threshold, cone/impratio creep, and condim 3 vs 4.

Uses an inline MJCF parallel gripper (two fingers on slide joints with
position actuators plus a vertical lift slide joint) to lift a 0.5 kg box
(m g = 4.905 N):

    1. Grip force & friction sweep: verifies the no-slip condition
       2 * mu * F_n >= m * g using actuator_force and mj_contactForce.
    2. Pyramidal vs elliptic cone + impratio: measures slip/creep during hold
       when F_n is safely above the static threshold.
    3. Off-center grasp (condim=3 vs condim=4) with spherical fingertips:
       with 1 contact per finger face, condim=3 allows rotation about the grip
       axis while condim=4 resists the gravity torque via torsional friction.

Run from the repository root:
    conda run -n ai python 03_contact/05_grasp.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

BOX_MASS = 0.5
LIFT_HEIGHT = 0.20


def build_gripper_model(
    *,
    mu: float = 0.5,
    kp: float = 500.0,
    cone: str = "elliptic",
    impratio: float = 10.0,
    condim: int = 3,
    mu_torsion: float = 0.03,
    finger_type: str = "box",
    box_y_offset: float = 0.0,
) -> mujoco.MjModel:
    """Create a parallel gripper + 0.5 kg box MJCF model."""
    if finger_type == "box":
        f_geom = (
            '<geom name="{name}" type="box" size="0.01 0.03 0.03" '
            f'condim="{condim}" friction="{mu} {mu_torsion} 0.0001" rgba="0.3 0.55 0.85 1"/>'
        )
        offset = 0.05
    elif finger_type == "sphere":
        f_geom = (
            '<geom name="{name}" type="sphere" size="0.02" '
            f'condim="{condim}" friction="{mu} {mu_torsion} 0.0001" rgba="0.3 0.55 0.85 1"/>'
        )
        offset = 0.06
    else:
        raise ValueError(f"unknown finger_type: {finger_type}")

    xml = f"""
    <mujoco>
      <option timestep="0.001" integrator="implicitfast" cone="{cone}" impratio="{impratio}"/>
      <worldbody>
        <light pos="0 -1 2" dir="0 0.5 -1"/>
        <geom name="floor" type="plane" size="2 2 0.1" rgba="0.85 0.85 0.85 1"/>
        <body name="box" pos="0 {box_y_offset} 0.04">
          <freejoint/>
          <geom name="box" type="box" size="0.04 0.06 0.04" mass="{BOX_MASS}"
                condim="{condim}" friction="{mu} {mu_torsion} 0.0001" rgba="0.85 0.45 0.25 1"/>
        </body>
        <body name="carriage" pos="0 0 0.05">
          <joint name="lift" type="slide" axis="0 0 1" range="-0.1 0.5"/>
          <geom type="box" size="0.08 0.01 0.01" pos="0 0 0.08"
                contype="0" conaffinity="0" mass="0.2" rgba="0.35 0.35 0.4 1"/>
          <body name="left" pos="-{offset} 0 0">
            <joint name="j_left" type="slide" axis="-1 0 0"/>
            {f_geom.format(name="g_left")}
          </body>
          <body name="right" pos="{offset} 0 0">
            <joint name="j_right" type="slide" axis="1 0 0"/>
            {f_geom.format(name="g_right")}
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="a_lift" joint="lift" kp="500" kv="45"/>
        <position name="a_left" joint="j_left" kp="{kp}" kv="20"/>
        <position name="a_right" joint="j_right" kp="{kp}" kv="20"/>
      </actuator>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def _finger_normal_force(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Return average per-finger normal force [N] from mj_contactForce."""
    cf = np.zeros(6)
    box_id = model.geom("box").id
    finger_ids = {model.geom("g_left").id, model.geom("g_right").id}
    fn_total = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        pair = {c.geom1, c.geom2}
        if box_id in pair and bool(pair & finger_ids):
            mujoco.mj_contactForce(model, data, i, cf)
            fn_total += float(cf[0])
    return 0.5 * fn_total


def simulate_grasp(
    model: mujoco.MjModel,
    squeeze: float,
    *,
    close_s: float = 0.3,
    lift_s: float = 1.0,
    hold_s: float = 1.0,
    record_qpos: bool = False,
) -> dict[str, float | np.ndarray]:
    """Close, smoothly lift to LIFT_HEIGHT, and hold; return metrics (and optional trajectory)."""
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    n_close = int(round(close_s / dt))
    n_lift = int(round(lift_s / dt))
    n_hold = int(round(hold_s / dt))
    qpos_hist = []

    # Phase 1: squeeze while lift stays at 0.
    data.ctrl[:] = [0.0, -squeeze, -squeeze]
    for _ in range(n_close):
        mujoco.mj_step(model, data)
        if record_qpos:
            qpos_hist.append(data.qpos.copy())

    fn_squeeze = _finger_normal_force(model, data)
    act_squeeze = float(abs(data.actuator_force[1]))
    z0_rel = float(data.body("box").xpos[2] - data.body("carriage").xpos[2])

    # Phase 2: cosine-ramp lift to avoid an impulsive jump on the carriage.
    for k in range(n_lift):
        s = 0.5 * (1.0 - np.cos(np.pi * (k + 1) / n_lift))
        data.ctrl[:] = [LIFT_HEIGHT * s, -squeeze, -squeeze]
        mujoco.mj_step(model, data)
        if record_qpos:
            qpos_hist.append(data.qpos.copy())

    # Phase 3: hold at target height.
    data.ctrl[:] = [LIFT_HEIGHT, -squeeze, -squeeze]
    for _ in range(n_hold):
        mujoco.mj_step(model, data)
        if record_qpos:
            qpos_hist.append(data.qpos.copy())

    box_z = float(data.body("box").xpos[2])
    car_z = float(data.body("carriage").xpos[2])
    slip = (car_z + z0_rel) - box_z
    fn_hold = _finger_normal_force(model, data)
    act_hold = float(abs(data.actuator_force[1]))
    qw, qx, qy, qz = data.body("box").xquat
    roll_deg = float(np.rad2deg(np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))))

    out: dict[str, float | np.ndarray] = {
        "fn_squeeze": fn_squeeze,
        "act_squeeze": act_squeeze,
        "fn_hold": fn_hold,
        "act_hold": act_hold,
        "box_z": box_z,
        "slip": slip,
        "roll_deg": roll_deg,
    }
    if record_qpos:
        out["qpos"] = np.array(qpos_hist)
    return out


def section_force_and_mu_sweep() -> None:
    print("== 1. Grip force and friction sweep vs no-slip condition 2*mu*F_n >= m*g ==")
    mg = BOX_MASS * 9.81
    print(f"  box weight m*g = {mg:.3f} N -> F_n,min = m*g / (2*mu)")
    print("   mu | F_n,min[N] | squeeze[m] | F_n,pre[N] | act_f[N] | box_z[m] | slip [mm] | lifted")
    for mu in [0.3, 0.5, 0.8]:
        fn_min = mg / (2.0 * mu)
        for squeeze in [0.007, 0.011, 0.015, 0.020]:
            m = build_gripper_model(mu=mu, cone="elliptic", impratio=10.0)
            r = simulate_grasp(m, squeeze)
            lifted = "YES" if r["box_z"] > 0.15 else "NO (dropped)"
            print(
                f"  {mu:3.1f} | {fn_min:10.3f} | {squeeze:10.3f} | {r['fn_squeeze']:10.2f} | "
                f"{r['act_squeeze']:8.2f} | {r['box_z']:8.4f} | {r['slip'] * 1e3:9.2f} | {lifted}"
            )


def section_cone_and_impratio() -> None:
    print("\n== 2. Pyramidal vs elliptic + impratio creep during lift/hold (mu=0.5, squeeze=0.015) ==")
    print("  cone      | impratio | F_n,hold [N] | box_z [m] | slip [mm]")
    for cone in ["pyramidal", "elliptic"]:
        for impr in [1, 10, 100]:
            m = build_gripper_model(mu=0.5, cone=cone, impratio=float(impr))
            r = simulate_grasp(m, squeeze=0.015)
            print(
                f"  {cone:9s} | {impr:8d} | {r['fn_hold']:12.2f} | "
                f"{r['box_z']:9.4f} | {r['slip'] * 1e3:9.3f}"
            )


def section_offcenter_condim() -> None:
    print("\n== 3. Off-center grasp (dy = 0.03 m, spherical fingertips): condim 3 vs 4 ==")
    # With 1 contact per finger, condim=3 provides zero torsional resistance;
    # gravity torque about grip axis = m * g * dy = 0.5 * 9.81 * 0.03 = 0.147 Nm.
    dy = 0.03
    tau_grav = BOX_MASS * 9.81 * dy
    print(f"  gravity torque m*g*dy = {tau_grav:.4f} N*m, mu_torsion = 0.03 m (2*mu_t*F_n ~ 0.53 N*m)")
    print("  condim | F_n,hold [N] | box_z [m] | roll [deg] | slip [mm]")
    for condim in [3, 4]:
        m = build_gripper_model(
            mu=0.8,
            cone="elliptic",
            impratio=50.0,
            condim=condim,
            mu_torsion=0.03,
            finger_type="sphere",
            box_y_offset=dy,
        )
        r = simulate_grasp(m, squeeze=0.020)
        print(
            f"  {condim:6d} | {r['fn_hold']:12.2f} | {r['box_z']:9.4f} | "
            f"{r['roll_deg']:10.2f} | {r['slip'] * 1e3:9.2f}"
        )


def main() -> None:
    section_force_and_mu_sweep()
    section_cone_and_impratio()
    section_offcenter_condim()


if __name__ == "__main__":
    main()
