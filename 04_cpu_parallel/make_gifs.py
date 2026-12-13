"""Generate GIFs for chapter 04_cpu_parallel in media/04_cpu_parallel/.

Run from the repository root:
    MUJOCO_GL=egl conda run --no-capture-output -n ai python 04_cpu_parallel/make_gifs.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.gif import make_camera, render_qpos, save_gif, tile_sequences
from common.paths import media_path

dr_mod = importlib.import_module("04_domain_randomization")
ps_mod = importlib.import_module("05_predictive_sampling")


def make_domain_randomization() -> None:
    res = dr_mod.run_domain_randomization()
    model = res["model"]
    stride, fps = 5, 20
    # Pick 6 worlds spanning the randomized pole mass range.
    order = np.argsort(res["pole_mass"])
    picks = order[np.linspace(0, len(order) - 1, 6, dtype=int)]
    cam = make_camera(lookat=(0.5, 0.0, 0.05), distance=4.0, azimuth=90.0, elevation=-12.0)

    seqs = []
    for idx in picks:
        mass_ratio = res["pole_mass"][idx] / 0.2
        damp = res["cart_damping"][idx]
        lbl = f"m x{mass_ratio:.2f} | b={damp:.2f}"
        sub_q = res["qpos"][idx, ::stride]
        labels = [lbl] * len(sub_q)
        frames = render_qpos(model, sub_q, camera=cam, width=160, height=115, labels=labels)
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=3)
    save_gif(grid, media_path("04_cpu_parallel", "domain_randomization.gif"), fps=fps)


def make_predictive_sampling() -> None:
    res = ps_mod.run_predictive_sampling()
    model = res["model"]
    stride, fps = 5, 20
    sub_t = res["t"][::stride]
    sub_q = res["qpos"][::stride]
    sub_u = res["ctrl"][::stride]
    labels = [f"predictive sampling | t={t:.1f}s | u={u:+.2f}" for t, u in zip(sub_t, sub_u)]
    cam = make_camera(lookat=(0.0, 0.0, 0.2), distance=3.2, azimuth=90.0, elevation=-10.0)
    frames = render_qpos(model, sub_q, camera=cam, width=320, height=200, labels=labels)
    save_gif(frames, media_path("04_cpu_parallel", "predictive_sampling.gif"), fps=fps)


def main() -> None:
    make_domain_randomization()
    make_predictive_sampling()


if __name__ == "__main__":
    main()
