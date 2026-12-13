"""Generate GIFs for chapter 02_dynamics in media/02_dynamics/.

Run from the repository root:
    MUJOCO_GL=egl conda run --no-capture-output -n ai python 02_dynamics/make_gifs.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from common.gif import add_arrow, make_camera, render_qpos, save_gif, tile_sequences
from common.paths import media_path, model_path

eom_mod = importlib.import_module("01_equation_of_motion")
jac_mod = importlib.import_module("02_jacobian")


def _analytic_rk4_step(model: mujoco.MjModel, q: float, v: float, dt: float) -> tuple[float, float]:
    """One RK4 step of the closed-form pendulum ODE M ddq + c(q) = 0."""
    def acc(theta: float) -> float:
        m_val, c_val = eom_mod.pendulum_analytic_inertia_and_bias(model, theta)
        return -c_val / m_val

    k1_q, k1_v = v, acc(q)
    k2_q, k2_v = v + 0.5 * dt * k1_v, acc(q + 0.5 * dt * k1_q)
    k3_q, k3_v = v + 0.5 * dt * k2_v, acc(q + 0.5 * dt * k2_q)
    k4_q, k4_v = v + dt * k3_v, acc(q + dt * k3_q)
    q_next = q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
    v_next = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return q_next, v_next


def make_analytic_comparison() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("pendulum.xml"))
    data = mujoco.MjData(model)
    dt = model.opt.timestep  # 0.002 s (RK4)
    fps = 20
    steps_per_frame = int(round(1.0 / (fps * dt)))
    n_frames = fps * 4

    theta0, vel0 = 0.7, 1.3
    data.qpos[0] = theta0
    data.qvel[0] = vel0
    q_ana, v_ana = theta0, vel0

    q_mj_seq = np.empty((n_frames, 1))
    q_ana_seq = np.empty((n_frames, 1))
    lbl_mj, lbl_ana = [], []

    for k in range(n_frames):
        mujoco.mj_forward(model, data)
        m_mj = eom_mod.full_mass_matrix(model, data)[0, 0]
        c_mj = float(data.qfrc_bias[0])
        _, c_ana = eom_mod.pendulum_analytic_inertia_and_bias(model, q_ana)
        q_mj_seq[k, 0] = data.qpos[0]
        q_ana_seq[k, 0] = q_ana
        diff = abs(float(data.qpos[0]) - q_ana)
        lbl_mj.append(f"MuJoCo | M={m_mj:.3f} | c={c_mj:+.2f}")
        lbl_ana.append(f"Analytic | c={c_ana:+.2f} | |dq|={diff:.1e}")
        for _ in range(steps_per_frame):
            mujoco.mj_step(model, data)
            q_ana, v_ana = _analytic_rk4_step(model, q_ana, v_ana, dt)

    cam = make_camera(lookat=(0.0, 0.0, -0.35), distance=2.5, azimuth=90.0, elevation=-5.0)
    frames_mj = render_qpos(model, q_mj_seq, camera=cam, width=210, height=200, labels=lbl_mj)
    frames_ana = render_qpos(model, q_ana_seq, camera=cam, width=210, height=200, labels=lbl_ana)
    grid = tile_sequences([frames_mj, frames_ana], ncols=2)
    save_gif(grid, media_path("02_dynamics", "pendulum_analytic.gif"), fps=fps)


def make_jacobian_velocity() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    data = mujoco.MjData(model)
    site_id = model.site("pole_tip").id

    data.qpos[:] = [0.2, 0.5]
    data.qvel[:] = [0.3, -1.0]
    fps = 20
    steps_per_frame = int(round(1.0 / (fps * model.opt.timestep)))
    n_frames = fps * 4

    qpos_seq = np.empty((n_frames, model.nq))
    qvel_seq = np.empty((n_frames, model.nv))
    vel_seq = np.empty((n_frames, 3))
    labels = []

    for k in range(n_frames):
        mujoco.mj_forward(model, data)
        jacp, _ = jac_mod.site_jacobian(model, data, site_id)
        v_tip = jacp @ data.qvel
        qpos_seq[k] = data.qpos
        qvel_seq[k] = data.qvel
        vel_seq[k] = v_tip
        labels.append(f"v_E = J qvel | ({v_tip[0]:+.2f}, {v_tip[2]:+.2f}) m/s")
        mujoco.mj_step(model, data, nstep=steps_per_frame)

    def draw_vel(scene: mujoco.MjvScene, d: mujoco.MjData, idx: int) -> None:
        p = d.site_xpos[site_id]
        add_arrow(scene, p, p + 0.25 * vel_seq[idx], width=0.015, rgba=(0.1, 0.85, 0.25, 0.95))

    cam = make_camera(lookat=(0.0, 0.0, 0.25), distance=2.6, azimuth=90.0, elevation=-10.0)
    frames = render_qpos(
        model,
        qpos_seq,
        qvel_seq=qvel_seq,
        camera=cam,
        width=320,
        height=200,
        labels=labels,
        on_frame=draw_vel,
    )
    save_gif(frames, media_path("02_dynamics", "jacobian_velocity.gif"), fps=fps)


def main() -> None:
    make_analytic_comparison()
    make_jacobian_velocity()


if __name__ == "__main__":
    main()
