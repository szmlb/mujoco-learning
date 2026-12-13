"""MuJoCo actuators versus control laws written in Python.

A 1-DoF pendulum (same geometry as models/pendulum.xml) is driven to q_d by:

    (a) motor   + PD in Python   ctrl = kp (q_d - q) - kv qvel
    (b) position actuator        ctrl = q_d,   force = kp (ctrl - q) - kv qvel
    (c) general actuator         gain = kp, bias = [0, -kp, -kv] (same as (b))
    (d) velocity actuator        ctrl = qvel_d, force = kv (ctrl - qvel)

and compares their trajectories under the Euler and implicitfast integrators,
their stability with a large kv, and gravity compensation done in MJCF
(body gravcomp) instead of in Python.

Run from the repository root:
    python 03_control/04_actuators.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

KP, KV = 50.0, 10.0
Q_D = 1.0
DURATION = 3.0

PENDULUM = """
<mujoco>
  <option timestep="0.002" integrator="{integrator}"/>
  <worldbody>
    <body name="pole" gravcomp="{gravcomp}">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -1" size="0.01" mass="0"/>
      <geom type="sphere" pos="0 0 -1" size="0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator>{actuator}</actuator>
</mujoco>
"""

ACTUATORS = {
    "motor": '<motor joint="hinge"/>',
    "position": '<position joint="hinge" kp="{kp}" kv="{kv}"/>',
    "general": ('<general joint="hinge" gaintype="fixed" gainprm="{kp}" '
                'biastype="affine" biasprm="0 -{kp} -{kv}"/>'),
    "velocity": '<velocity joint="hinge" kv="{kv}"/>',
}


def build(actuator: str, integrator: str = "Euler", kp: float = KP, kv: float = KV,
          gravcomp: float = 0.0) -> mujoco.MjModel:
    xml = PENDULUM.format(integrator=integrator, gravcomp=gravcomp,
                          actuator=ACTUATORS[actuator].format(kp=kp, kv=kv))
    return mujoco.MjModel.from_xml_string(xml)


def run(model: mujoco.MjModel, ctrl_fn, duration: float = DURATION) -> np.ndarray:
    """Simulate with ctrl = ctrl_fn(data) and return the qpos history."""
    data = mujoco.MjData(model)
    nstep = int(duration / model.opt.timestep)
    qs = np.zeros(nstep)
    for k in range(nstep):
        data.ctrl[0] = ctrl_fn(data)
        mujoco.mj_step(model, data)
        qs[k] = data.qpos[0]
    return qs


def python_pd(kp: float, kv: float):
    return lambda d: kp * (Q_D - d.qpos[0]) - kv * d.qvel[0]


def setpoint(_d) -> float:
    return Q_D


def main() -> None:
    print("== 1. Same law, three implementations ==")
    for integrator in ["Euler", "implicitfast"]:
        q_a = run(build("motor", integrator), python_pd(KP, KV))
        q_b = run(build("position", integrator), setpoint)
        q_c = run(build("general", integrator), setpoint)
        print(f"{integrator:12s} max|q_motor+PD - q_position| = {np.abs(q_a - q_b).max():.3e}, "
              f"max|q_position - q_general| = {np.abs(q_b - q_c).max():.3e}")

    print("\n== 2. Large kv: explicit (Python) vs implicit (actuator) damping ==")
    # The pendulum inertia is about 1 kg m^2, so an explicit damping term is
    # stable only while dt * kv / I < 2, i.e. kv < 1000 for dt = 0.002.
    kv_big = 1500.0
    q_a = run(build("motor", "Euler"), python_pd(KP, kv_big))
    q_b = run(build("position", "Euler", kv=kv_big), setpoint)
    q_c = run(build("position", "implicitfast", kv=kv_big), setpoint)
    print(f"kv = {kv_big:.0f}: motor+PD, Euler        max|q| = {np.nanmax(np.abs(q_a)):.3e}")
    print(f"kv = {kv_big:.0f}: position, Euler        max|q| = {np.nanmax(np.abs(q_b)):.3e}")
    print(f"kv = {kv_big:.0f}: position, implicitfast q(3 s) = {q_c[-1]:.4f}, "
          f"first-order estimate 1 - exp(-t kp / kv) = {1 - np.exp(-DURATION * KP / kv_big):.4f}")

    print("\n== 3. Velocity actuator ==")
    for gravcomp in [0.0, 1.0]:
        model = build("velocity", "implicitfast", kv=KV, gravcomp=gravcomp)
        data = mujoco.MjData(model)
        data.ctrl[0] = 1.0  # desired angular velocity [rad/s]
        vels = []
        for _ in range(int(DURATION / model.opt.timestep)):
            mujoco.mj_step(model, data)
            vels.append(data.qvel[0])
        last = np.array(vels[-int(1.0 / model.opt.timestep):])
        print(f"ctrl = 1.0 rad/s, kv = {KV:.0f}, gravcomp = {gravcomp:.0f}: "
              f"qvel in the last second = {last.min():.3f} .. {last.max():.3f}")

    print("\n== 4. Gravity compensation in MJCF (body gravcomp) ==")
    mgl = 1.0 * 9.81 * 1.0
    for gravcomp in [0.0, 1.0]:
        q = run(build("position", "implicitfast", gravcomp=gravcomp), setpoint, duration=5.0)
        print(f"gravcomp = {gravcomp:.0f}: final error q_d - q = {Q_D - q[-1]:+.4e} rad")
    # Steady state without gravcomp: kp (q_d - q) = m g l sin q.
    q_ss = Q_D
    for _ in range(100):
        q_ss = Q_D - mgl * np.sin(q_ss) / KP
    print(f"predicted without gravcomp: q_d - q = {Q_D - q_ss:+.4e} rad")


if __name__ == "__main__":
    main()
