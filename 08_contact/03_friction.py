"""Friction cones, incline critical angle, creep, torsional/rolling friction, and parameter mixing.

Demonstrates MuJoCo's friction models and parameter combination rules:

    1. Default friction=(1, 0.005, 0.0001) and condim in {1, 3, 4, 6}.
    2. Incline critical angle: box on a slope with mu = 0.5 (theta_c = atan(0.5)
       = 26.565 deg), comparing pyramidal vs elliptic cones across angles.
    3. Soft friction creep below theta_c (theta = 20 deg): creep speed for
       cone=pyramidal vs elliptic, impratio in {1, 10, 100}, and
       noslip_iterations > 0.
    4. Torsional (condim=4) and rolling (condim=6) friction: stopping times
       for a spinning sphere and a rolling sphere vs rigid Coulomb predictions.
    5. Contact parameter combination rules from data.contact: equal priority
       (max friction/condim, global solmix average vs series, summed margin/gap),
       unequal priority override, and explicit <pair> override.

Run from the repository root:
    conda run -n ai python 08_contact/03_friction.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np


def _build_incline(
    angle_deg: float,
    *,
    mu: float = 0.5,
    cone: str = "pyramidal",
    impratio: float = 1.0,
    noslip_iterations: int = 0,
    timestep: float = 0.002,
) -> mujoco.MjModel:
    # Wide, flat box (0.1 x 0.1 x 0.02 half-sizes) so atan(w/h) = 78.7 deg >> theta_c
    # and the box slides rather than tipping.
    xml = f"""
    <mujoco>
      <option timestep="{timestep}" cone="{cone}" impratio="{impratio}"
              noslip_iterations="{noslip_iterations}"/>
      <worldbody>
        <geom name="slope" type="plane" size="10 10 0.1" euler="0 {angle_deg} 0"
              friction="{mu} 0.005 0.0001"/>
        <body name="box" pos="0 0 0.025" euler="0 {angle_deg} 0">
          <freejoint/>
          <geom name="box" type="box" size="0.1 0.1 0.02" mass="1.0"
                friction="{mu} 0.005 0.0001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def _run_incline(model: mujoco.MjModel, settle_s: float = 0.3, measure_s: float = 1.5) -> tuple[float, float]:
    """Settle briefly, then measure displacement along the slope and final speed."""
    data = mujoco.MjData(model)
    n_settle = int(settle_s / model.opt.timestep)
    n_meas = int(measure_s / model.opt.timestep)
    for _ in range(n_settle):
        mujoco.mj_step(model, data)
    p0 = data.qpos[:3].copy()
    for _ in range(n_meas):
        mujoco.mj_step(model, data)
    disp = float(np.linalg.norm(data.qpos[:3] - p0))
    speed = float(np.linalg.norm(data.qvel[:3]))
    return disp, speed


def section_defaults() -> None:
    print("== 1. Default friction and condim values ==")
    xml = "<mujoco><worldbody><geom type='plane' size='1 1 0.1'/></worldbody></mujoco>"
    model = mujoco.MjModel.from_xml_string(xml)
    print(f"  default geom_condim   = {int(model.geom_condim[0])}")
    print(f"  default geom_friction = {model.geom_friction[0]}  (sliding, torsional, rolling)")
    print("  condim rows: 1 = normal, 3 = +2 sliding, 4 = +1 torsional, 6 = +2 rolling")


def section_incline() -> None:
    print("\n== 2. Incline critical angle: theta_c = atan(mu) vs simulation ==")
    mu = 0.5
    theta_c = float(np.rad2deg(np.arctan(mu)))
    print(f"  mu = {mu:.2f} -> predicted critical angle theta_c = {theta_c:.3f} deg")
    print("  angle [deg] | pyr disp [m] | pyr speed [m/s] | ell disp [m] | ell speed [m/s]")
    for ang in [22.0, 25.0, 26.0, 26.5, 27.0, 28.0, 30.0]:
        d_p, v_p = _run_incline(_build_incline(ang, mu=mu, cone="pyramidal"))
        d_e, v_e = _run_incline(_build_incline(ang, mu=mu, cone="elliptic", impratio=10.0))
        print(f"  {ang:11.1f} | {d_p:12.5f} | {v_p:15.5f} | {d_e:12.5f} | {v_e:15.5f}")


def section_creep() -> None:
    print("\n== 3. Soft friction creep below theta_c (theta = 20 deg < 26.565 deg) ==")
    theta_deg = 20.0
    print("  cone      | impratio | noslip | creep speed [m/s] | disp over 1.5 s [m]")
    for cone in ["pyramidal", "elliptic"]:
        for impr in [1, 10, 100]:
            m = _build_incline(theta_deg, mu=0.5, cone=cone, impratio=float(impr), noslip_iterations=0)
            disp, speed = _run_incline(m)
            print(f"  {cone:9s} | {impr:8d} | {0:6d} | {speed:17.3e} | {disp:19.3e}")
    for impr in [1, 10]:
        m = _build_incline(theta_deg, mu=0.5, cone="elliptic", impratio=float(impr), noslip_iterations=10)
        disp, speed = _run_incline(m)
        print(f"  {'elliptic':9s} | {impr:8d} | {10:6d} | {speed:17.3e} | {disp:19.3e}")


def section_torsional_and_rolling() -> None:
    print("\n== 4. Torsional (condim=4) and rolling (condim=6) friction ==")
    # (a) Spinning sphere (single contact point): I = 2/5 m r^2 = 0.004 kg m^2
    # Rigid Coulomb prediction: tau_z = mu_t * m * g -> t_stop = w0 * I / (mu_t * m * g)
    m_ball, r_ball = 1.0, 0.1
    I_ball = 0.4 * m_ball * r_ball**2
    g = 9.81
    w0 = 10.0
    mu_t = 0.02
    t_spin_pred = w0 * I_ball / (mu_t * m_ball * g)

    print(f"  [Spinning sphere, single contact: w0={w0:.1f} rad/s, mu_torsion={mu_t}]")
    print(f"  rigid Coulomb t_stop = {t_spin_pred:.4f} s")
    for condim in [3, 4]:
        xml = f"""
        <mujoco>
          <option timestep="0.001" cone="elliptic" impratio="100"/>
          <worldbody>
            <geom type="plane" size="2 2 0.1" condim="1"/>
            <body pos="0 0 {r_ball}">
              <freejoint/>
              <geom type="sphere" size="{r_ball}" mass="{m_ball}"
                    condim="{condim}" friction="0.5 {mu_t} 0.005"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qvel[5] = w0
        t_stop = None
        for _ in range(3000):
            mujoco.mj_step(model, data)
            if t_stop is None and abs(data.qvel[5]) < 0.01:
                t_stop = float(data.time)
        stop_str = f"{t_stop:.4f} s" if t_stop is not None else "never (>3.0 s)"
        print(f"    condim={condim}: t_stop = {stop_str:14s}, final wz = {data.qvel[5]:.4f} rad/s")

    # (b) Rolling sphere: initial pure rolling v0 = r * w_y = 1.0 m/s
    # Rigid rolling friction torque tau_y = mu_r * m * g -> (m + I/r^2) a = -tau_y / r
    v0 = 1.0
    mu_r = 0.005
    a_roll = -(mu_r * m_ball * g) / ((1.0 + I_ball / (m_ball * r_ball**2)) * r_ball)
    t_roll_pred = v0 / (-a_roll)
    print(f"  [Rolling sphere, pure rolling: v0={v0:.1f} m/s, mu_rolling={mu_r}]")
    print(f"  rigid rolling t_stop = {t_roll_pred:.4f} s")
    for condim in [4, 6]:
        xml = f"""
        <mujoco>
          <option timestep="0.001" cone="elliptic" impratio="10"/>
          <worldbody>
            <geom type="plane" size="20 20 0.1" condim="1"/>
            <body pos="0 0 {r_ball}">
              <freejoint/>
              <geom type="sphere" size="{r_ball}" mass="{m_ball}"
                    condim="{condim}" friction="0.5 0.02 {mu_r}"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qvel[0] = v0
        data.qvel[4] = v0 / r_ball
        t_stop = None
        for _ in range(5000):
            mujoco.mj_step(model, data)
            if t_stop is None and abs(data.qvel[0]) < 0.005:
                t_stop = float(data.time)
        stop_str = f"{t_stop:.4f} s" if t_stop is not None else "never (>5.0 s)"
        print(f"    condim={condim}: t_stop = {stop_str:14s}, final vx = {data.qvel[0]:.4f} m/s")


def section_combination_rules() -> None:
    print("\n== 5. Parameter combination rules in data.contact (MuJoCo 4.1.0) ==")
    # Note: per-geom solmix was removed in MuJoCo 4.0.0; solmix and fricmix are global <option>s.
    cases = [
        ("equal prio (default max/avg)", "", 'condim="1" friction="0.2 0.01 0.001" solref="0.02 1.0" margin="0.001"',
         'condim="4" friction="0.8 0.002 0.005" solref="0.06 0.5" margin="0.002"', ""),
        ("equal prio (fricmix=min, solmix=series)", 'fricmix="min" solmix="series"',
         'condim="1" friction="0.2 0.01 0.001" solref="0.02 1.0" margin="0.001"',
         'condim="4" friction="0.8 0.002 0.005" solref="0.06 0.5" margin="0.002"', ""),
        ("unequal priority (g1 prio=1 > g2 prio=0)", "",
         'priority="1" condim="1" friction="0.2 0.01 0.001" solref="0.02 1.0" margin="0.001"',
         'priority="0" condim="4" friction="0.8 0.002 0.005" solref="0.06 0.5" margin="0.002"', ""),
        ("explicit <pair> overrides everything", "",
         'priority="1" condim="1" friction="0.2 0.01 0.001" solref="0.02 1.0" margin="0.001"',
         'priority="0" condim="4" friction="0.8 0.002 0.005" solref="0.06 0.5" margin="0.002"',
         '<contact><pair geom1="g1" geom2="g2" condim="3" friction="0.5 0.5 0.02 0.003 0.003" solref="0.04 0.8" margin="0.005"/></contact>'),
    ]
    print("  case                                     | dim | fric[0,2,3]         | solref       | inclmargin")
    for label, opt, g1, g2, pair_xml in cases:
        xml = f"""
        <mujoco>
          <option {opt}/>
          <worldbody>
            <geom name="g1" type="plane" size="2 2 0.1" {g1}/>
            <body pos="0 0 0.095">
              <freejoint/>
              <geom name="g2" type="sphere" size="0.1" mass="1.0" {g2}/>
            </body>
          </worldbody>
          {pair_xml}
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        c = d.contact[0]
        fr = f"({c.friction[0]:.2f},{c.friction[2]:.3f},{c.friction[3]:.3f})"
        sr = f"({c.solref[0]:.3f},{c.solref[1]:.3f})"
        print(f"  {label:40s} | {c.dim:3d} | {fr:19s} | {sr:12s} | {c.includemargin:10.4f}")


def main() -> None:
    section_defaults()
    section_incline()
    section_creep()
    section_torsional_and_rolling()
    section_combination_rules()


if __name__ == "__main__":
    main()
