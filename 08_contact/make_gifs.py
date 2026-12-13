"""Generate GIFs for chapter 08_contact in media/08_contact/.

Run from the repository root:
    MUJOCO_GL=egl conda run -n ai python 08_contact/make_gifs.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from common.gif import make_camera, render_qpos, save_gif, tile_sequences
from common.paths import media_path

grasp_mod = importlib.import_module("05_grasp")


def make_bounce_dampratio() -> None:
    """Side-by-side comparison of bounce restitution for dampratio = 0.1, 0.4, 1.0."""
    dt = 0.0005
    duration = 1.6
    nstep = int(round(duration / dt))
    stride = 80  # 25 fps
    fps = 25
    cam = make_camera(lookat=(0.0, 0.0, 0.30), distance=1.35, azimuth=90.0, elevation=-8.0)

    seqs = []
    for zeta, rgba in [
        (0.1, "0.90 0.35 0.25 1"),
        (0.4, "0.25 0.65 0.85 1"),
        (1.0, "0.30 0.75 0.45 1"),
    ]:
        xml = f"""
        <mujoco>
          <option timestep="{dt}"/>
          <asset>
            <texture type="2d" name="grid" builtin="checker" width="256" height="256"
                     rgb1="0.82 0.82 0.84" rgb2="0.92 0.92 0.94"/>
            <material name="floor_mat" texture="grid" texrepeat="6 6"/>
          </asset>
          <worldbody>
            <light pos="0 -1.5 2.5" dir="0 0.5 -1"/>
            <geom type="plane" size="2 2 0.1" material="floor_mat" condim="1" solref="0.02 {zeta}"/>
            <body pos="0 0 0.6">
              <freejoint/>
              <geom type="sphere" size="0.1" mass="1.0" rgba="{rgba}" condim="1" solref="0.02 {zeta}"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        qpos_hist = []
        for k in range(nstep):
            mujoco.mj_step(model, data)
            if k % stride == 0:
                qpos_hist.append(data.qpos.copy())
        labels = [f"zeta={zeta:.1f} | z={q[2] - 0.1:.2f}m" for q in qpos_hist]
        frames = render_qpos(model, qpos_hist, camera=cam, width=200, height=220, labels=labels)
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=3)
    save_gif(grid, media_path("08_contact", "bounce_dampratio.gif"), fps=fps)


def make_incline_angle() -> None:
    """Side-by-side box on an incline below (20 deg) and above (30 deg) atan(0.5)=26.6 deg."""
    dt = 0.002
    duration = 1.6
    nstep = int(round(duration / dt))
    stride = 25  # 20 fps
    fps = 20

    seqs = []
    for angle_deg, rgba in [(20.0, "0.25 0.65 0.85 1"), (30.0, "0.90 0.35 0.25 1")]:
        xml = f"""
        <mujoco>
          <option timestep="{dt}" cone="elliptic" impratio="10"/>
          <asset>
            <texture type="2d" name="grid" builtin="checker" width="256" height="256"
                     rgb1="0.80 0.80 0.82" rgb2="0.92 0.92 0.94"/>
            <material name="slope_mat" texture="grid" texrepeat="12 12"/>
          </asset>
          <worldbody>
            <light pos="0 -1.5 2.5" dir="0 0.5 -1"/>
            <geom name="slope" type="plane" size="5 5 0.1" euler="0 {angle_deg} 0"
                  material="slope_mat" friction="0.5 0.005 0.0001"/>
            <body name="box" pos="0 0 0.025" euler="0 {angle_deg} 0">
              <freejoint/>
              <geom name="box" type="box" size="0.1 0.1 0.02" mass="1.0"
                    rgba="{rgba}" friction="0.5 0.005 0.0001"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        qpos_hist = []
        disp_hist = []
        p0 = None
        for k in range(nstep):
            mujoco.mj_step(model, data)
            if k == 0:
                p0 = data.qpos[:3].copy()
            if k % stride == 0:
                qpos_hist.append(data.qpos.copy())
                disp_hist.append(float(np.linalg.norm(data.qpos[:3] - p0)))
        cam = make_camera(lookat=(0.35, 0.0, -0.15), distance=1.70, azimuth=90.0, elevation=-12.0)
        tag = "stick" if angle_deg < 26.5 else "slide"
        labels = [f"{angle_deg:.0f}deg ({tag}) | dx={dx:.2f}m" for dx in disp_hist]
        frames = render_qpos(model, qpos_hist, camera=cam, width=260, height=200, labels=labels)
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("08_contact", "incline_angle.gif"), fps=fps)


def make_grasp_slip() -> None:
    """Side-by-side parallel gripper lift: below (slip) vs above (hold) 2*mu*Fn >= mg."""
    stride = 50  # dt=0.001 -> 20 fps
    fps = 20
    cam = make_camera(lookat=(0.0, 0.0, 0.14), distance=0.58, azimuth=90.0, elevation=-12.0)

    seqs = []
    for squeeze, tag in [(0.007, "Fn=3.4N (slip)"), (0.015, "Fn=7.3N (hold)")]:
        model = grasp_mod.build_gripper_model(mu=0.5, cone="elliptic", impratio=10.0)
        res = grasp_mod.simulate_grasp(model, squeeze=squeeze, record_qpos=True)
        sub_q = res["qpos"][::stride]
        labels = [f"{tag} | z={q[2]:.2f}m" for q in sub_q]
        frames = render_qpos(model, sub_q, camera=cam, width=240, height=220, labels=labels)
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("08_contact", "grasp_slip.gif"), fps=fps)


def main() -> None:
    make_bounce_dampratio()
    make_incline_angle()
    make_grasp_slip()


if __name__ == "__main__":
    main()
