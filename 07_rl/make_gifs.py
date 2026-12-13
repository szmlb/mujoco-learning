"""Generate GIFs for chapter 07_rl in media/07_rl/.

Run from the repository root:
    XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl python 07_rl/make_gifs.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import mujoco
import numpy as np

from batch_env import BatchCartPoleSwingUp
from cartpole_env import EPISODE_STEPS, FRAME_SKIP, CartPoleSwingUpEnv
from common.gif import make_camera, render_qpos, resize_gif, save_gif, tile_sequences
from common.paths import media_path, model_path, output_path
from playground_cartpole import PlaygroundCartPoleSwingUp

eval_mod = importlib.import_module("03_evaluate")
eval_gpu_mod = importlib.import_module("07_evaluate_gpu")


def _cartpole_camera() -> mujoco.MjvCamera:
    return make_camera(lookat=(0.0, 0.0, 0.2), distance=3.5, azimuth=90.0, elevation=-10.0)


def make_cpu_policy_swingup() -> None:
    act = eval_mod.load_policy("07_ppo_cartpole.pt")
    env = CartPoleSwingUpEnv()
    obs, _ = env.reset(seed=7)
    dt = FRAME_SKIP * env.model.opt.timestep
    qpos_seq = [env.data.qpos.copy()]
    for _ in range(EPISODE_STEPS - 1):
        obs, *_ = env.step(act(obs[None])[0])
        qpos_seq.append(env.data.qpos.copy())
    env.close()

    stride = 2
    fps = int(round(1.0 / (stride * dt)))  # 25 fps
    sub_q = np.asarray(qpos_seq)[::stride]
    times = np.arange(0, EPISODE_STEPS, stride) * dt
    labels = [f"CPU PPO | t = {t:.1f} s" for t in times]
    frames = render_qpos(
        env.model,
        sub_q,
        camera=_cartpole_camera(),
        width=320,
        height=200,
        labels=labels,
    )
    save_gif(frames, media_path("07_rl", "cpu_policy_swingup.gif"), fps=fps)


def make_robustness_masses() -> None:
    policies = [
        ("nom", eval_mod.load_policy("07_ppo_cartpole.pt")),
        ("DR", eval_mod.load_policy("07_ppo_cartpole_dr.pt")),
    ]
    scales = [0.25, 1.0, 2.0]
    n_scales = len(scales)
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    cam = _cartpole_camera()
    stride = 3
    dt = FRAME_SKIP * model.opt.timestep
    fps = int(round(1.0 / (stride * dt)))  # ~17 fps

    seqs = []
    for pol_name, act in policies:
        env = BatchCartPoleSwingUp(n_scales, seed=7)
        obs = env.reset()
        env.set_pole_mass(env.nominal_pole_mass * np.asarray(scales))
        qpos_hist = np.empty((EPISODE_STEPS, n_scales, model.nq))
        qpos_hist[0] = env.qpos
        for t in range(EPISODE_STEPS - 1):
            obs, *_ = env.step(act(obs))
            qpos_hist[t + 1] = env.qpos
        for i, s in enumerate(scales):
            sub_q = qpos_hist[::stride, i]
            lbl = f"{pol_name} | m x{s:g}"
            frames = render_qpos(
                model,
                sub_q,
                camera=cam,
                width=160,
                height=115,
                labels=[lbl] * len(sub_q),
            )
            seqs.append(frames)

    grid = tile_sequences(seqs, ncols=n_scales)
    save_gif(grid, media_path("07_rl", "robustness_masses.gif"), fps=fps)


def make_gpu_policy_swingup() -> None:
    pg_env = PlaygroundCartPoleSwingUp(config_overrides={"impl": "jax"})
    policy = eval_gpu_mod.load_brax_policy(
        "07_ppo_gpu_params", pg_env.observation_size, pg_env.action_size
    )
    reset_fn = jax.jit(pg_env.reset)
    step_fn = jax.jit(pg_env.step)
    act_fn = jax.jit(lambda o: policy(o[None, :], jax.random.PRNGKey(0))[0][0])

    state = reset_fn(jax.random.PRNGKey(7))
    qpos_seq = [np.asarray(state.data.qpos, dtype=np.float64)]
    for _ in range(EPISODE_STEPS - 1):
        act = act_fn(state.obs)
        state = step_fn(state, act)
        qpos_seq.append(np.asarray(state.data.qpos, dtype=np.float64))

    dt = FRAME_SKIP * pg_env.mj_model.opt.timestep
    stride = 2
    fps = int(round(1.0 / (stride * dt)))  # 25 fps
    sub_q = np.asarray(qpos_seq)[::stride]
    times = np.arange(0, EPISODE_STEPS, stride) * dt
    labels = [f"Playground PPO | t = {t:.1f} s" for t in times]
    frames = render_qpos(
        pg_env.mj_model,
        sub_q,
        camera=_cartpole_camera(),
        width=320,
        height=200,
        labels=labels,
    )
    save_gif(frames, media_path("07_rl", "gpu_policy_swingup.gif"), fps=fps)


def copy_go1_gif() -> None:
    src = output_path("07_go1.gif")
    if src.exists():
        resize_gif(src, media_path("07_rl", "07_go1.gif"), max_width=320)
    else:
        print(f"skip Go1 GIF: {src} not found")


def copy_g1_gif() -> None:
    src = output_path("07_g1.gif")
    if src.exists():
        resize_gif(src, media_path("07_rl", "07_g1.gif"), max_width=320)
    else:
        print(f"skip G1 GIF: {src} not found")


def main() -> None:
    make_cpu_policy_swingup()
    make_robustness_masses()
    make_gpu_policy_swingup()
    copy_go1_gif()
    copy_g1_gif()


if __name__ == "__main__":
    main()
