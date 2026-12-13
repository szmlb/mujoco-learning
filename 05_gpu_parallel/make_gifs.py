"""Generate GIFs for chapter 05_gpu_parallel in media/05_gpu_parallel/.

Run from the repository root:
    XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl conda run --no-capture-output -n ai python 05_gpu_parallel/make_gifs.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import warp as wp
from mujoco import mjx

from common.gif import make_camera, render_qpos, save_gif, tile_sequences
from common.paths import media_path, model_path

basics_mod = importlib.import_module("01_mjx_basics")
autodiff_mod = importlib.import_module("04_autodiff")


def make_mjx_box_pile() -> None:
    wp.config.quiet = True
    m = mujoco.MjModel.from_xml_path(model_path("box_pile.xml"))
    mx_warp = mjx.put_model(m, impl="warp")
    nworld = 6
    nstep = 400
    stride, fps = 4, 25

    d_ref = mujoco.MjData(m)
    mujoco.mj_forward(m, d_ref)
    rng = np.random.default_rng(0)
    qpos0 = np.tile(d_ref.qpos, (nworld, 1)).astype(np.float32)
    z_offsets = np.linspace(0.0, 0.35, nworld)
    for w in range(nworld):
        for b in range(m.njnt):
            adr = m.jnt_qposadr[b]
            qpos0[w, adr + 2] += float(z_offsets[w])
            qpos0[w, adr : adr + 2] += rng.uniform(-0.04, 0.04, size=2).astype(np.float32)
            # Random small tilt quaternion per box.
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis) + 1e-8
            angle = rng.uniform(-0.4, 0.4)
            quat = np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)], dtype=np.float32)
            qpos0[w, adr + 3 : adr + 7] = quat

    qpos0_j = jnp.asarray(qpos0)
    dx0 = jax.vmap(
        lambda qp: mjx.make_data(m, impl="warp", naconmax=300 * nworld, njmax=1200).replace(
            qpos=qp
        )
    )(qpos0_j)
    rollout_fn = jax.jit(lambda mx, dx: basics_mod.rollout_mjx_qpos(mx, dx, nstep))
    qpos_traj = np.asarray(rollout_fn(mx_warp, dx0))  # (nstep, nworld, nq)

    cam = make_camera(lookat=(0.0, 0.0, 0.14), distance=1.35, azimuth=45.0, elevation=-25.0)
    seqs = []
    for w in range(nworld):
        sub_q = qpos_traj[::stride, w, :]
        lbl = f"MJX-Warp #{w} (+{z_offsets[w]:.2f}m)"
        frames = render_qpos(
            m, sub_q, camera=cam, width=160, height=120, labels=[lbl] * len(sub_q)
        )
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=3)
    save_gif(grid, media_path("05_gpu_parallel", "mjx_box_pile.gif"), fps=fps)


def make_autodiff_iterations() -> None:
    snap_iters = (0, 30, 100, 300)
    res = autodiff_mod.optimize_swingup(snapshot_iters=snap_iters, verbose=False)
    m = res["model"]
    stride, fps = 3, 20
    cam = make_camera(lookat=(0.0, 0.0, -0.1), distance=2.7, azimuth=90.0, elevation=-5.0)

    seqs = []
    for it in snap_iters:
        loss_val, thetas = res["snapshots"][it]
        sub_q = thetas[::stride, None]
        tag = "init (iter 0)" if it == 0 else f"iter {it}"
        lbl = f"{tag} | L={loss_val:.3f}"
        frames = render_qpos(
            m, sub_q, camera=cam, width=210, height=170, labels=[lbl] * len(sub_q)
        )
        seqs.append(frames)

    grid = tile_sequences(seqs, ncols=2)
    save_gif(grid, media_path("05_gpu_parallel", "autodiff_pendulum.gif"), fps=fps)


def main() -> None:
    make_mjx_box_pile()
    make_autodiff_iterations()


if __name__ == "__main__":
    main()
