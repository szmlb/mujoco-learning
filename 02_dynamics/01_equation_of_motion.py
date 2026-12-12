"""Check the equation of motion that MuJoCo solves, term by term.

    M(q) qacc + c(q, qvel) = tau_act + tau_passive + tau_constraint

Run from the repository root:
    uv run python 02_dynamics/01_equation_of_motion.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from common.paths import model_path


def full_mass_matrix(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return the dense joint-space inertia matrix M(q), shape (nv, nv)."""
    mass = np.zeros((model.nv, model.nv))
    # MuJoCo stores M(q) in a sparse format (data.M); mj_fullM expands it.
    # Note: since MuJoCo 3.10 the signature is mj_fullM(m, d, dst), and
    # the legacy mjData.qM was removed in 3.11.
    mujoco.mj_fullM(model, data, mass)
    return mass


def check_pendulum_analytically() -> None:
    """Compare M and the bias force with the closed form for a point pendulum."""
    model = mujoco.MjModel.from_xml_path(model_path("pendulum.xml"))
    data = mujoco.MjData(model)
    m, l, g = 1.0, 1.0, -model.opt.gravity[2]
    r = model.geom("bob").size[0]  # the bob is a solid sphere, not a point

    theta = 0.7
    data.qpos[0] = theta
    data.qvel[0] = 1.3
    mujoco.mj_forward(model, data)

    mass = full_mass_matrix(model, data)
    # The hinge axis is +y and the bob hangs at -z. For a rotation theta about
    # +y the bob moves to (-l sin(theta), 0, -l cos(theta)), so the gravity
    # torque about +y is -m g l sin(theta). MuJoCo's bias force is
    # c = -(gravity torque) + Coriolis/centrifugal (zero for 1 DoF).
    bias_expected = m * g * l * np.sin(theta)
    print("== Pendulum (closed form) ==")
    # Parallel-axis theorem: point-mass term plus the sphere's own inertia.
    mass_expected = m * l**2 + 0.4 * m * r**2
    print(f"M      : mujoco = {mass[0, 0]:.6f}, expected m l^2 + 2/5 m r^2 = {mass_expected:.6f}")
    print(f"c(q,v) : mujoco = {data.qfrc_bias[0]:.6f}, expected m g l sin(q) = {bias_expected:.6f}")


def check_cartpole_balance() -> None:
    """Verify M qacc + c = sum of generalized forces on a random cart-pole state."""
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    data.qpos[:] = [0.3, 0.8]  # inside the slider range: no limit constraint
    data.qvel[:] = rng.normal(size=model.nv)
    data.ctrl[:] = 0.4
    mujoco.mj_forward(model, data)

    mass = full_mass_matrix(model, data)
    lhs = mass @ data.qacc + data.qfrc_bias
    rhs = data.qfrc_actuator + data.qfrc_passive + data.qfrc_applied + data.qfrc_constraint
    print("\n== Cart-pole (term-by-term balance) ==")
    print(f"M =\n{np.round(mass, 5)}")
    print(f"M qacc + c        = {lhs}")
    print(f"sum of forces     = {rhs}")
    print(f"max |residual|    = {np.abs(lhs - rhs).max():.3e}")

    # Inverse dynamics: given qacc, recover the force that must be applied.
    # qfrc_inverse = M qacc + c - qfrc_passive - qfrc_constraint, which should
    # equal what the actuators (and qfrc_applied) produced in the forward pass.
    mujoco.mj_inverse(model, data)
    print(f"mj_inverse(qacc)  = {data.qfrc_inverse}")
    print(f"qfrc_actuator     = {data.qfrc_actuator}")


def main() -> None:
    check_pendulum_analytically()
    check_cartpole_balance()


if __name__ == "__main__":
    main()
