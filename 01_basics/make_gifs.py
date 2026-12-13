"""Generate GIFs for chapter 01_basics in media/01_basics/.

Run from the repository root:
    MUJOCO_GL=egl conda run --no-capture-output -n ai python 01_basics/make_gifs.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco

from common.gif import make_camera, render_qpos, save_gif, tile_sequences
from common.paths import media_path, model_path

integrators_mod = importlib.import_module("02_integrators_and_energy")
offscreen_mod = importlib.import_module("03_render_offscreen")


def make_cartpole_free() -> None:
    fps = 20
    model, qpos_seq, times = offscreen_mod.simulate_cartpole(duration=4.0, fps=fps)
    labels = [f"cartpole free swing | t = {t:.1f} s" for t in times]
    frames = render_qpos(
        model,
        qpos_seq,
        camera=offscreen_mod.cartpole_camera(),
        width=320,
        height=200,
        labels=labels,
    )
    save_gif(frames, media_path("01_basics", "cartpole_free.gif"), fps=fps)


def make_integrators_comparison() -> None:
    timestep, duration = 0.01, 20.0
    stride = 15  # 0.15 s sim per frame -> 133 frames over 20 s
    fps = 22
    model = mujoco.MjModel.from_xml_path(model_path("pendulum.xml"))
    camera = make_camera(lookat=(0.0, 0.0, -0.35), distance=2.5, azimuth=90.0, elevation=-5.0)

    seqs = []
    for name in ("Euler", "RK4"):
        integ = integrators_mod.INTEGRATORS[name]
        times, energy, qpos = integrators_mod.simulate_trajectory(integ, timestep, duration)
        e0 = energy[0]
        sub_t = times[::stride]
        sub_de = (energy - e0)[::stride]
        sub_qpos = qpos[::stride]
        labels = [f"{name} | t={t:4.1f}s | dE={de:+.3f}J" for t, de in zip(sub_t, sub_de)]
        frames = render_qpos(
            model,
            sub_qpos,
            camera=camera,
            width=220,
            height=200,
            labels=labels,
        )
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("01_basics", "integrators_pendulum.gif"), fps=fps)


def main() -> None:
    make_cartpole_free()
    make_integrators_comparison()


if __name__ == "__main__":
    main()
