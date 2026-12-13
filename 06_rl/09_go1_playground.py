"""Train Brax PPO on MuJoCo Playground's Go1JoystickFlatTerrain (Unitree Go1).

Uses locomotion_params.brax_ppo_config("Go1JoystickFlatTerrain") with the
full 200M-step default (which finishes in ~6-8 minutes on an RTX 5070 once the
MJX-Warp per-step solver convergence warning is masked off).

Saves:
  - outputs/06_go1_params
  - outputs/06_go1_curve.png
  - outputs/06_go1.gif

Run from the repository root:
    MUJOCO_GL=egl conda run --no-capture-output -n ai python 06_rl/09_go1_playground.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import functools
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brax.io import model as brax_model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
import jax
import jax.numpy as jp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params
import numpy as np
from PIL import Image
import warp as wp

from common.gif import resize_gif
from common.paths import media_path, output_path
from playground_cartpole import ensure_brax_jax_compat


def disable_warp_overflow_warnings(env) -> None:
    """Silence per-step MJX-Warp solver convergence printf on iterations=1 models."""
    if hasattr(env.mjx_model.opt, "_impl") and hasattr(env.mjx_model.opt._impl, "warn_overflow"):
        env._mjx_model = env.mjx_model.tree_replace({"opt._impl.warn_overflow": 0})


def save_curve(history: list[dict], path: Path) -> None:
    """Plot eval episode reward (mean +/- std) against environment steps."""
    steps = np.array([h["steps"] for h in history])
    mean = np.array([h["reward"] for h in history])
    std = np.array([h["reward_std"] for h in history])

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(steps / 1e6, mean, marker="o", markersize=4, label="eval return")
    ax.fill_between(steps / 1e6, mean - std, mean + std, alpha=0.2)
    ax.set_xlabel("environment steps [millions]")
    ax.set_ylabel("eval episode return")
    ax.set_title("Go1JoystickFlatTerrain (Brax PPO, MJX-Warp on RTX 5070)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def render_rollout(env, make_policy, params, out_gif: Path, n_steps: int = 200) -> None:
    """Roll out the trained policy deterministically and save a GIF via env.render."""
    policy = make_policy(params, deterministic=True)
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    rng = jax.random.PRNGKey(42)
    state = reset_fn(rng)
    # Command a steady forward trot (vx = 1.0 m/s, vy = 0, yaw = 0.2 rad/s).
    cmd = jp.array([1.0, 0.0, 0.2], dtype=jp.float32)
    state.info["command"] = cmd
    state.info["steps_until_next_cmd"] = jp.int32(n_steps + 10)
    state = state.replace(obs=env._get_obs(state.data, state.info))

    trajectory = [state]
    for _ in range(n_steps):
        state.info["command"] = cmd
        rng, act_key = jax.random.split(rng)
        act, _ = policy(state.obs, act_key)
        state = step_fn(state, act)
        trajectory.append(state)

    # Subsample every 2nd control step (25 fps at ctrl_dt = 0.02 s).
    frames = env.render(trajectory[::2], height=240, width=320, camera="track")
    images = [Image.fromarray(f) for f in frames]
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        out_gif,
        save_all=True,
        append_images=images[1:],
        duration=int(round(2 * env.dt * 1000)),
        loop=0,
    )


def main() -> None:
    ppo_cfg = locomotion_params.brax_ppo_config("Go1JoystickFlatTerrain")

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-timesteps", type=int, default=int(ppo_cfg.num_timesteps))
    parser.add_argument("--num-evals", type=int, default=int(ppo_cfg.num_evals))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--params-name", type=str, default="06_go1_params")
    parser.add_argument("--fig-name", type=str, default="06_go1_curve.png")
    parser.add_argument("--gif-name", type=str, default="06_go1.gif")
    parser.add_argument("--quick", action="store_true", help="Short smoke-test run (5M steps).")
    args = parser.parse_args()

    if args.quick:
        args.num_timesteps = 5_000_000
        args.num_evals = 3
        if args.params_name == "06_go1_params":
            args.params_name = "_smoke_06_go1_params"
        if args.fig_name == "06_go1_curve.png":
            args.fig_name = "_smoke_06_go1_curve.png"
        if args.gif_name == "06_go1.gif":
            args.gif_name = "_smoke_06_go1.gif"

    wp.config.quiet = True
    ensure_brax_jax_compat()

    env = registry.load("Go1JoystickFlatTerrain")
    eval_env = registry.load("Go1JoystickFlatTerrain")
    disable_warp_overflow_warnings(env)
    disable_warp_overflow_warnings(eval_env)

    rand_fn = registry.get_domain_randomizer("Go1JoystickFlatTerrain")
    net_factory = functools.partial(ppo_networks.make_ppo_networks, **ppo_cfg.network_factory)

    train_kwargs = dict(ppo_cfg)
    del train_kwargs["network_factory"]
    train_kwargs["num_timesteps"] = args.num_timesteps
    train_kwargs["num_evals"] = args.num_evals

    history: list[dict] = []
    t_wall0 = time.perf_counter()

    def progress(num_steps: int, metrics: dict) -> None:
        rew = float(metrics["eval/episode_reward"])
        std = float(metrics.get("eval/episode_reward_std", 0.0))
        t_train = float(metrics.get("training/walltime", 0.0))
        sps = float(metrics.get("training/sps", 0.0))
        elapsed = time.perf_counter() - t_wall0
        history.append({
            "steps": int(num_steps),
            "reward": rew,
            "reward_std": std,
            "train_wall_s": t_train,
            "sps": sps,
        })
        print(
            f"  steps={num_steps:>11,}  eval_reward={rew:6.2f} +/- {std:5.2f}  "
            f"train_wall={t_train:6.1f}s  total={elapsed:6.1f}s  sps={sps:>9,.0f}",
            flush=True,
        )

    print(
        f"Training Go1JoystickFlatTerrain: num_timesteps={args.num_timesteps:,}, "
        f"num_envs={ppo_cfg.num_envs}, impl={env.mjx_model.impl.value}",
        flush=True,
    )
    make_policy, params, metrics = ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        randomization_fn=rand_fn,
        network_factory=net_factory,
        seed=args.seed,
        progress_fn=progress,
        **train_kwargs,
    )
    total_wall_s = time.perf_counter() - t_wall0

    params_out = output_path(args.params_name)
    curve_out = output_path(args.fig_name)
    gif_out = output_path(args.gif_name)

    brax_model.save_params(str(params_out), params)
    save_curve(history, curve_out)

    # Render using a fresh clean env instance (without vmap wrappers).
    render_env = registry.load("Go1JoystickFlatTerrain")
    disable_warp_overflow_warnings(render_env)
    render_rollout(render_env, make_policy, params, gif_out, n_steps=50 if args.quick else 200)
    if not args.quick:
        if not args.fig_name.startswith("_smoke_"):
            shutil.copy2(curve_out, media_path("06_rl", args.fig_name))
        if not args.gif_name.startswith("_smoke_"):
            resize_gif(gif_out, media_path("06_rl", args.gif_name), max_width=320)

    final_rew = float(metrics.get("eval/episode_reward", history[-1]["reward"]))
    print(f"\nGo1 final eval reward: {final_rew:.2f}")
    print(f"Total wall time      : {total_wall_s:.1f} s (train_wall={history[-1]['train_wall_s']:.1f} s)")
    print(f"Saved params         : {params_out}")
    print(f"Saved curve          : {curve_out}")
    print(f"Saved rollout GIF    : {gif_out}")


if __name__ == "__main__":
    main()
