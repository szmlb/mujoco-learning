"""Shared training, plotting, and rollout-GIF helpers for Playground locomotion tasks."""

from __future__ import annotations

import argparse
import functools
import inspect
import shutil
import time
from pathlib import Path
from typing import Sequence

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
    """Silence per-step MJX-Warp solver convergence printf on low-iteration models."""
    if hasattr(env.mjx_model.opt, "_impl") and hasattr(env.mjx_model.opt._impl, "warn_overflow"):
        env._mjx_model = env.mjx_model.tree_replace({"opt._impl.warn_overflow": 0})


def save_curve(history: list[dict], path: Path, title: str) -> None:
    """Plot eval episode reward (mean +/- std) against environment steps."""
    steps = np.array([h["steps"] for h in history])
    mean = np.array([h["reward"] for h in history])
    std = np.array([h["reward_std"] for h in history])

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(steps / 1e6, mean, marker="o", markersize=4, label="eval return")
    ax.fill_between(steps / 1e6, mean - std, mean + std, alpha=0.2)
    ax.set_xlabel("environment steps [millions]")
    ax.set_ylabel("eval episode return")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _refresh_obs(env, state) -> object:
    """Recompute observation after overriding state.info['command'] for Go1 or G1."""
    sig = inspect.signature(env._get_obs)
    if len(sig.parameters) == 2:
        return env._get_obs(state.data, state.info)
    contact = jp.array([
        state.data.sensordata[env._mj_model.sensor_adr[sid]] > 0
        for sid in env._feet_floor_found_sensor
    ])
    return env._get_obs(state.data, state.info, contact)


def render_rollout(
    env,
    make_policy,
    params,
    out_gif: Path,
    *,
    cmd: Sequence[float],
    n_steps: int = 200,
) -> dict:
    """Roll out the trained policy deterministically, save a GIF, and return rollout stats."""
    policy = make_policy(params, deterministic=True)
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    rng = jax.random.PRNGKey(42)
    state = reset_fn(rng)
    cmd_arr = jp.array(cmd, dtype=jp.float32)
    state.info["command"] = cmd_arr
    if "steps_until_next_cmd" in state.info:
        state.info["steps_until_next_cmd"] = jp.int32(n_steps + 10)
    if "step" in state.info:
        state.info["step"] = jp.int32(0)
    state = state.replace(obs=_refresh_obs(env, state))

    x0 = np.asarray(state.data.qpos[:2], dtype=np.float64).copy()
    trajectory = [state]
    total_rew = 0.0
    for _ in range(n_steps):
        state.info["command"] = cmd_arr
        if "step" in state.info:
            state.info["step"] = jp.int32(0)
        rng, act_key = jax.random.split(rng)
        act, _ = policy(state.obs, act_key)
        state = step_fn(state, act)
        total_rew += float(state.reward)
        trajectory.append(state)

    x1 = np.asarray(state.data.qpos[:2], dtype=np.float64).copy()
    disp = float(np.linalg.norm(x1 - x0))
    terminated_early = any(float(s.done) > 0.5 for s in trajectory)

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
    return {
        "x0": x0,
        "x1": x1,
        "displacement_m": disp,
        "total_reward": total_rew,
        "terminated_early": terminated_early,
        "n_steps": n_steps,
    }


def run_playground_ppo(
    env_name: str,
    *,
    label: str,
    default_prefix: str,
    rollout_cmd: Sequence[float],
    mask_overflow: bool = True,
) -> None:
    """CLI entry point for training Brax PPO on a Playground locomotion environment."""
    ppo_cfg = locomotion_params.brax_ppo_config(env_name)
    default_params = f"{default_prefix}_params"
    default_fig = f"{default_prefix}_curve.png"
    default_gif = f"{default_prefix}.gif"

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-timesteps", type=int, default=int(ppo_cfg.num_timesteps))
    parser.add_argument("--num-envs", type=int, default=int(ppo_cfg.num_envs))
    parser.add_argument("--num-evals", type=int, default=int(ppo_cfg.num_evals))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--params-name", type=str, default=default_params)
    parser.add_argument("--fig-name", type=str, default=default_fig)
    parser.add_argument("--gif-name", type=str, default=default_gif)
    parser.add_argument("--quick", action="store_true", help="Short smoke-test run (5M steps).")
    args = parser.parse_args()

    if args.quick:
        args.num_timesteps = 5_000_000
        args.num_evals = 3
        if args.params_name == default_params:
            args.params_name = f"_smoke_{default_params}"
        if args.fig_name == default_fig:
            args.fig_name = f"_smoke_{default_fig}"
        if args.gif_name == default_gif:
            args.gif_name = f"_smoke_{default_gif}"

    wp.config.quiet = True
    ensure_brax_jax_compat()

    env = registry.load(env_name)
    eval_env = registry.load(env_name)
    if mask_overflow:
        disable_warp_overflow_warnings(env)
        disable_warp_overflow_warnings(eval_env)

    rand_fn = registry.get_domain_randomizer(env_name)
    net_factory = functools.partial(ppo_networks.make_ppo_networks, **ppo_cfg.network_factory)

    train_kwargs = dict(ppo_cfg)
    del train_kwargs["network_factory"]
    train_kwargs["num_timesteps"] = args.num_timesteps
    train_kwargs["num_envs"] = args.num_envs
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
            "total_wall_s": elapsed,
            "sps": sps,
        })
        print(
            f"  steps={num_steps:>11,}  eval_reward={rew:6.2f} +/- {std:5.2f}  "
            f"train_wall={t_train:6.1f}s  total={elapsed:6.1f}s  sps={sps:>9,.0f}",
            flush=True,
        )

    print(
        f"Training {env_name}: num_timesteps={args.num_timesteps:,}, "
        f"num_envs={args.num_envs}, impl={env.mjx_model.impl.value}, "
        f"nq={env.mj_model.nq}, nv={env.mj_model.nv}, nu={env.mj_model.nu}, "
        f"obs={env.observation_size}",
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
    title = f"{env_name} (Brax PPO, MJX-Warp on RTX 5070)"
    save_curve(history, curve_out, title)

    render_env = registry.load(env_name)
    if mask_overflow:
        disable_warp_overflow_warnings(render_env)
    rollout_stats = render_rollout(
        render_env,
        make_policy,
        params,
        gif_out,
        cmd=rollout_cmd,
        n_steps=50 if args.quick else 200,
    )
    if not args.quick:
        if not args.fig_name.startswith("_smoke_"):
            shutil.copy2(curve_out, media_path("07_rl", args.fig_name))
        if not args.gif_name.startswith("_smoke_"):
            resize_gif(gif_out, media_path("07_rl", args.gif_name), max_width=320)

    final_rew = float(metrics.get("eval/episode_reward", history[-1]["reward"]))
    final_std = float(metrics.get("eval/episode_reward_std", history[-1]["reward_std"]))
    jit_est = total_wall_s - history[-1]["train_wall_s"]
    print(f"\n{label} final eval reward : {final_rew:.2f} +/- {final_std:.2f}")
    print(
        f"Total wall time      : {total_wall_s:.1f} s "
        f"(train_wall={history[-1]['train_wall_s']:.1f} s, non_train/JIT~={jit_est:.1f} s)"
    )
    print(
        f"Rollout ({rollout_stats['n_steps']} steps, cmd={list(rollout_cmd)}): "
        f"disp={rollout_stats['displacement_m']:.2f} m, "
        f"x0={np.round(rollout_stats['x0'], 2)}, x1={np.round(rollout_stats['x1'], 2)}, "
        f"early_term={rollout_stats['terminated_early']}"
    )
    print(f"Saved params         : {params_out}")
    print(f"Saved curve          : {curve_out}")
    print(f"Saved rollout GIF    : {gif_out}")
