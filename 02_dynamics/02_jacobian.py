"""Site Jacobian: compare mj_jacSite with finite differences.

For the pole tip site E expressed in the world frame W,
    {}^W v_E = {}^W J_E(q) qvel.

Run from the repository root:
    python 02_dynamics/02_jacobian.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from common.paths import model_path


def site_position(model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray, site_id: int) -> np.ndarray:
    """Return the world position of a site for a given qpos (kinematics only)."""
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    return data.site_xpos[site_id].copy()


def site_jacobian(
    model: mujoco.MjModel, data: mujoco.MjData, site_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute translational and rotational site Jacobians (jacp, jacr)."""
    # mj_jacSite needs kinematics and the com-based quantities.
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    return jacp, jacr


def main() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    data = mujoco.MjData(model)
    site_id = model.site("pole_tip").id

    q0 = np.array([0.2, 0.5])
    data.qpos[:] = q0
    jacp, jacr = site_jacobian(model, data, site_id)

    # Central finite differences. All joints here are scalar (slide/hinge),
    # so qpos and qvel have the same layout. For free/ball joints use
    # mj_integratePos to perturb along the tangent space instead.
    eps = 1e-6
    jacp_fd = np.zeros_like(jacp)
    for i in range(model.nv):
        dq = np.zeros(model.nv)
        dq[i] = eps
        p_plus = site_position(model, data, q0 + dq, site_id)
        p_minus = site_position(model, data, q0 - dq, site_id)
        jacp_fd[:, i] = (p_plus - p_minus) / (2 * eps)

    np.set_printoptions(precision=6, suppress=True)
    print("translational Jacobian (mj_jacSite):\n", jacp)
    print("translational Jacobian (finite diff):\n", jacp_fd)
    print(f"max |difference| = {np.abs(jacp - jacp_fd).max():.3e}")
    print("rotational Jacobian (mj_jacSite):\n", jacr)

    # The same Jacobian maps joint velocities to the site's linear velocity.
    qvel = np.array([0.3, -1.0])
    print(f"\nv_E = J qvel = {jacp @ qvel}")


if __name__ == "__main__":
    main()
