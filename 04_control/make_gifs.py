"""Generate GIFs for chapter 04_control in media/04_control/.

Run from the repository root:
    MUJOCO_GL=egl python 04_control/make_gifs.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from common.gif import add_arrow, add_marker, make_camera, render_qpos, save_gif, tile_sequences
from common.paths import media_path, model_path

pd_mod = importlib.import_module("01_pd_gravity")
ctc_mod = importlib.import_module("02_computed_torque")
osc_mod = importlib.import_module("03_operational_space")
imp_mod = importlib.import_module("05_impedance")
fc_mod = importlib.import_module("06_force_control")


def _arm_camera() -> mujoco.MjvCamera:
    return make_camera(lookat=(0.35, 0.0, 0.0), distance=1.85, azimuth=90.0, elevation=0.0)


def _tip_world_pos(model: mujoco.MjModel, scratch: mujoco.MjData, qpos: np.ndarray) -> np.ndarray:
    scratch.qpos[:] = qpos
    mujoco.mj_kinematics(model, scratch)
    return scratch.site("tip").xpos.copy()


def make_pd_gravity() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    scratch = mujoco.MjData(model)
    target_pos = _tip_world_pos(model, scratch, pd_mod.Q_TARGET)
    cam = _arm_camera()
    stride, fps = 50, 20

    def draw_target(scene: mujoco.MjvScene, _d: mujoco.MjData, _i: int) -> None:
        add_marker(scene, target_pos, size=0.028, rgba=(0.9, 0.2, 0.2, 0.9))

    seqs = []
    for mode, tag in [("pd", "PD"), ("pd+gravity", "PD+grav")]:
        t, err, qpos = pd_mod.simulate_trajectory(mode)
        sub_t, sub_e, sub_q = t[::stride], err[::stride], qpos[::stride]
        labels = [f"{tag} | |e|={np.linalg.norm(e):.3f}" for e in sub_e]
        frames = render_qpos(
            model,
            sub_q,
            camera=cam,
            width=220,
            height=200,
            labels=labels,
            on_frame=draw_target,
        )
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("04_control", "pd_gravity.gif"), fps=fps)


def make_computed_torque() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    scratch = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, scratch, model.key("home").id)
    q_home = scratch.qpos.copy()
    cam = _arm_camera()
    stride, fps = 50, 20

    logs = {
        "PD+bias": ctc_mod.simulate("pd+bias"),
        "CTC": ctc_mod.simulate("ctc-fullM"),
    }
    sub_t = logs["CTC"]["t"][::stride]
    ref_tips = np.array(
        [_tip_world_pos(model, scratch, ctc_mod.reference(q_home, float(t))[0]) for t in sub_t]
    )

    def draw_ref(scene: mujoco.MjvScene, _d: mujoco.MjData, idx: int) -> None:
        add_marker(scene, ref_tips[idx], size=0.028, rgba=(0.9, 0.2, 0.2, 0.9))

    seqs = []
    for tag, log in logs.items():
        sub_e = log["e"][::stride]
        sub_q = log["q"][::stride]
        labels = [f"{tag} | |e|={np.linalg.norm(e):.4f}" for e in sub_e]
        frames = render_qpos(
            model,
            sub_q,
            camera=cam,
            width=220,
            height=200,
            labels=labels,
            on_frame=draw_ref,
        )
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("04_control", "computed_torque.gif"), fps=fps)


def make_operational_space() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    cam = _arm_camera()
    stride, fps = 50, 20

    logs = {
        "null space": osc_mod.simulate(True),
        "no null space": osc_mod.simulate(False),
    }
    sub_xd = logs["null space"]["x_d"][::stride]
    # Precompute the full circle points after ramp-up (t >= 1 s) for visual guide.
    steady_idx = logs["null space"]["t"] >= 1.0
    circle_pts = logs["null space"]["x_d"][steady_idx][::80]

    def draw_circle(scene: mujoco.MjvScene, _d: mujoco.MjData, idx: int) -> None:
        for px, pz in circle_pts:
            add_marker(scene, (px, 0.0, pz), size=0.009, rgba=(0.2, 0.7, 0.9, 0.55))
        tx, tz = sub_xd[idx]
        add_marker(scene, (tx, 0.0, tz), size=0.026, rgba=(0.9, 0.2, 0.2, 0.95))

    seqs = []
    for tag, log in logs.items():
        sub_e = log["e"][::stride]
        sub_q = log["q"][::stride]
        labels = [f"{tag} | |e|={np.linalg.norm(e) * 1e3:.2f}mm" for e in sub_e]
        frames = render_qpos(
            model,
            sub_q,
            camera=cam,
            width=220,
            height=200,
            labels=labels,
            on_frame=draw_circle,
        )
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("04_control", "osc_circle.gif"), fps=fps)


def make_impedance_wall() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("arm3_wall.xml"))
    cam = make_camera(lookat=(0.40, 0.0, 0.0), distance=1.75, azimuth=90.0, elevation=0.0)
    stride, fps = 40, 20
    site_id = model.site("tip").id

    logs = {
        "Kd=100": imp_mod.simulate_wall_contact(100.0, mode="stiffness", delta=0.02, duration=2.0),
        "Kd=3000": imp_mod.simulate_wall_contact(3000.0, mode="stiffness", delta=0.02, duration=2.0),
    }

    seqs = []
    for tag, log in logs.items():
        sub_q = log["q"][::stride]
        sub_fn = log["fn"][::stride]
        sub_pen = log["pen"][::stride]
        xd = log["x_d"]
        labels = [f"{tag} | Fn={fn:.1f}N" for fn in sub_fn]

        def draw_overlay(
            scene: mujoco.MjvScene, d: mujoco.MjData, idx: int, xd_pt=xd, f_seq=sub_fn
        ) -> None:
            add_marker(scene, (xd_pt[0], -0.03, xd_pt[1]), size=0.018, rgba=(0.9, 0.2, 0.2, 0.9))
            fn = float(f_seq[idx])
            if fn > 0.2:
                tip_p = d.site_xpos[site_id]
                arrow_len = min(0.22, 0.03 + 0.003 * fn)
                p0 = np.array([tip_p[0] + 0.02, -0.035, tip_p[2]])
                p1 = p0 + np.array([arrow_len, 0.0, 0.0])
                add_arrow(scene, p0, p1, width=0.008, rgba=(0.15, 0.8, 0.25, 0.95))

        frames = render_qpos(
            model,
            sub_q,
            camera=cam,
            width=220,
            height=200,
            labels=labels,
            on_frame=draw_overlay,
        )
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("04_control", "impedance_wall.gif"), fps=fps)


def make_force_control_slide() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("arm3_wall.xml"))
    cam = make_camera(lookat=(0.40, 0.0, 0.0), distance=1.75, azimuth=90.0, elevation=0.0)
    stride, fps = 70, 20
    site_id = model.site("tip").id

    logs = {
        "hybrid": fc_mod.simulate_sliding_task("hybrid", duration=7.0),
        "imped (-5mm)": fc_mod.simulate_sliding_task("impedance", wall_offset=-0.005, duration=7.0),
    }

    seqs = []
    for tag, log in logs.items():
        sub_q = log["q"][::stride]
        sub_fn = log["fn"][::stride]
        sub_zd = log["zd"][::stride]
        labels = [f"{tag} | Fn={fn:.1f}N" for fn in sub_fn]

        def draw_overlay(
            scene: mujoco.MjvScene, d: mujoco.MjData, idx: int, zd_seq=sub_zd, f_seq=sub_fn
        ) -> None:
            add_marker(
                scene,
                (fc_mod.X_CONTACT, -0.03, float(zd_seq[idx])),
                size=0.016,
                rgba=(0.9, 0.2, 0.2, 0.95),
            )
            fn = float(f_seq[idx])
            if fn > 0.2:
                tip_p = d.site_xpos[site_id]
                arrow_len = 0.012 * fn
                p0 = np.array([tip_p[0] + 0.02, -0.035, tip_p[2]])
                p1 = p0 + np.array([arrow_len, 0.0, 0.0])
                add_arrow(scene, p0, p1, width=0.008, rgba=(0.15, 0.8, 0.25, 0.95))

        frames = render_qpos(
            model,
            sub_q,
            camera=cam,
            width=220,
            height=200,
            labels=labels,
            on_frame=draw_overlay,
        )
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("04_control", "force_control_slide.gif"), fps=fps)


def main() -> None:
    make_pd_gravity()
    make_computed_torque()
    make_operational_space()
    make_impedance_wall()
    make_force_control_slide()


if __name__ == "__main__":
    main()
