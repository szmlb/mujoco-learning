"""Generate GIFs for chapter 07_ecosystem in media/07_ecosystem/.

Produces:
    - media/07_ecosystem/panda_ik_minimize.gif : Franka Panda tracking a 3D
      pose trajectory solved via mujoco.minimize.least_squares.
    - media/07_ecosystem/sysid_arm3_comparison.gif : side-by-side comparison on
      arm3's validation trajectory between wrong nominal parameters (left) and
      mujoco.sysid-identified parameters (right), with a green marker showing
      the ground-truth tip position.

Run from the repository root:
    MUJOCO_GL=egl conda run --no-capture-output -n ai python 07_ecosystem/make_gifs.py
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import mujoco_menagerie as mm
import numpy as np
from mujoco import minimize, sysid

from common.gif import add_marker, make_camera, render_qpos, save_gif, tile_sequences
from common.paths import media_path

min_mod = importlib.import_module("03_minimize")
sysid_mod = importlib.import_module("04_sysid")


def make_panda_ik_gif() -> None:
    """Render Franka Panda tracking a 3D circular pose target solved by mujoco.minimize."""
    spec = mm.get("franka_emika_panda").spec("panda_nohand")
    spec.worldbody.add_light(pos=[0.0, -1.5, 2.5], dir=[0.0, 0.6, -1.0])
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        rgba=[0.82, 0.85, 0.88, 1.0],
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    site_id = model.site("attachment_site").id
    lb = model.jnt_range[:, 0].copy()
    ub = model.jnt_range[:, 1].copy()
    bounds = [lb, ub]

    q_cur = model.key("home").qpos.copy()
    data.qpos[:] = q_cur
    mujoco.mj_kinematics(model, data)
    center = data.site_xpos[site_id].copy()
    q_tgt = np.empty(4)
    mujoco.mju_mat2Quat(q_tgt, data.site_xmat[site_id])
    q_tgt_conj = np.empty(4)
    mujoco.mju_negQuat(q_tgt_conj, q_tgt)

    n_frames = 72
    fps = 20
    q_seq = np.empty((n_frames, model.nq))
    p_targets = np.empty((n_frames, 3))

    for k in range(n_frames):
        theta = 2.0 * np.pi * k / n_frames
        p_tgt = center + np.array([0.08 * np.sin(2.0 * theta), 0.16 * np.cos(theta), 0.10 * np.sin(theta)])
        p_targets[k] = p_tgt

        def residual(x: np.ndarray) -> np.ndarray:
            out = np.empty((6, x.shape[1]), dtype=np.float64)
            for c in range(x.shape[1]):
                rp, rr = min_mod.pose_residual(model, data, site_id, x[:, c], p_tgt, q_tgt_conj)
                out[:3, c] = rp
                out[3:, c] = rr
            return out

        def jac_fn(x: np.ndarray, r: np.ndarray) -> np.ndarray:
            del r
            return min_mod.site_jacobian_6d(model, data, site_id, x[:, 0])

        q_cur, _ = minimize.least_squares(
            q_cur,
            residual,
            bounds=bounds,
            jacobian=jac_fn,
            max_iter=30,
            verbose=minimize.Verbosity.SILENT,
        )
        q_seq[k] = q_cur

    def draw_target(scene: mujoco.MjvScene, _d: mujoco.MjData, idx: int) -> None:
        for p_wp in p_targets[::3]:
            add_marker(scene, p_wp, size=0.008, rgba=(0.2, 0.7, 0.95, 0.55))
        add_marker(scene, p_targets[idx], size=0.032, rgba=(0.95, 0.2, 0.2, 0.85))

    cam = make_camera(lookat=(0.25, 0.0, 0.45), distance=1.45, azimuth=135.0, elevation=-22.0)
    labels = [f"Panda IK (mujoco.minimize) | step {k + 1}/{n_frames}" for k in range(n_frames)]
    frames = render_qpos(model, q_seq, camera=cam, width=360, height=270, labels=labels, on_frame=draw_target)
    save_gif(frames, media_path("07_ecosystem", "panda_ik_minimize.gif"), fps=fps)


def make_sysid_gif() -> None:
    """Render side-by-side arm3 validation trajectory: nominal (left) vs identified (right)."""
    rng = np.random.default_rng(sysid_mod.SEED)
    base_spec = sysid_mod.make_arm3_sensor_spec()
    true_params = sysid_mod.build_param_dict(use_true=True)
    init_params = sysid_mod.build_param_dict(use_true=False)

    init_fit, ctrl_fit, sens_fit_noisy, _ = sysid_mod.generate_measured(
        base_spec, true_params, sysid_mod.multisine_excitation, rng=rng
    )
    opt_params, *_ = sysid_mod.run_identification(
        "gif_fit", base_spec, init_params, init_fit, ctrl_fit, sens_fit_noisy
    )

    init_val, ctrl_val, _, _ = sysid_mod.generate_measured(
        base_spec, true_params, sysid_mod.validation_excitation, rng=None
    )

    # Roll out true, nominal (initial), and identified models on the validation excitation.
    def rollout_qpos_and_tip(params: sysid.ParameterDict) -> tuple[mujoco.MjModel, np.ndarray, np.ndarray]:
        m = sysid.apply_param_modifiers(params, base_spec.copy())
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        n_steps = len(ctrl_val.data) - 1
        qpos_hist = np.empty((n_steps, m.nq))
        tip_hist = np.empty((n_steps, 3))
        tip_id = m.site("tip").id
        for k in range(n_steps):
            d.ctrl[:] = ctrl_val.data[k]
            mujoco.mj_step(m, d)
            qpos_hist[k] = d.qpos
            tip_hist[k] = d.site_xpos[tip_id]
        return m, qpos_hist, tip_hist

    _, _, tip_true = rollout_qpos_and_tip(true_params)
    m_init, q_init, _ = rollout_qpos_and_tip(init_params)
    m_opt, q_opt, _ = rollout_qpos_and_tip(opt_params)

    stride = 25  # dt=1 ms -> 25 ms/frame -> 120 frames over 3 s at 20 fps (0.5x real time)
    sub_tip = tip_true[::stride]
    sub_init = q_init[::stride]
    sub_opt = q_opt[::stride]
    times = np.arange(len(sub_init)) * (stride * m_init.opt.timestep)

    def draw_true_tip(scene: mujoco.MjvScene, _d: mujoco.MjData, idx: int) -> None:
        add_marker(scene, sub_tip[idx], size=0.032, rgba=(0.15, 0.85, 0.25, 0.9))

    cam = make_camera(lookat=(0.0, 0.0, 0.0), distance=2.25, azimuth=90.0, elevation=-5.0)
    labels_init = [f"nominal (init) | t={t:.2f}s" for t in times]
    labels_opt = [f"identified (sysid) | t={t:.2f}s" for t in times]

    frames_init = render_qpos(
        m_init, sub_init, camera=cam, width=280, height=220, labels=labels_init, on_frame=draw_true_tip
    )
    frames_opt = render_qpos(
        m_opt, sub_opt, camera=cam, width=280, height=220, labels=labels_opt, on_frame=draw_true_tip
    )

    grid = tile_sequences([frames_init, frames_opt], ncols=2)
    save_gif(grid, media_path("07_ecosystem", "sysid_arm3_comparison.gif"), fps=20)


def main() -> None:
    make_panda_ik_gif()
    make_sysid_gif()


if __name__ == "__main__":
    main()
