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

from common.gif import add_marker, make_camera, render_qpos, save_gif, tile_sequences
from common.paths import media_path, model_path

pd_mod = importlib.import_module("01_pd_gravity")
rate_mod = importlib.import_module("03_control_rate")
ctc_mod = importlib.import_module("04_computed_torque")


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


def make_control_rate() -> None:
    """Python PD held for 20 ms (left) versus a position actuator with the same gains (right)."""
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    scratch = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, scratch, model.key("home").id)
    q_home = scratch.qpos.copy()
    cam = _arm_camera()
    stride, fps, decimation = 50, 20, 20

    logs = {
        "python PD": rate_mod.simulate("python", decimation),
        "position act.": rate_mod.simulate("position", decimation),
    }
    sub_t = logs["position act."]["t"][::stride]
    ref_tips = np.array([_tip_world_pos(model, scratch, rate_mod.reference(q_home, float(t))) for t in sub_t])

    def draw_ref(scene: mujoco.MjvScene, _d: mujoco.MjData, idx: int) -> None:
        add_marker(scene, ref_tips[idx], size=0.028, rgba=(0.9, 0.2, 0.2, 0.9))

    seqs = []
    for tag, log in logs.items():
        sub_e = log["e"][::stride]
        sub_q = log["q"][::stride].copy()
        # After divergence the log stops: hold the last valid pose.
        valid = ~np.isnan(sub_q[:, 0])
        last = np.flatnonzero(valid)[-1]
        sub_q[~valid] = sub_q[last]
        labels = [f"{tag} 20 ms | |e|={np.linalg.norm(e):.3f}" if ok else f"{tag} 20 ms | diverged"
                  for e, ok in zip(sub_e, valid)]
        frames = render_qpos(model, sub_q, camera=cam, width=220, height=200, labels=labels,
                             on_frame=draw_ref)
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("04_control", "control_rate.gif"), fps=fps)


def main() -> None:
    make_pd_gravity()
    make_control_rate()
    make_computed_torque()


if __name__ == "__main__":
    main()
