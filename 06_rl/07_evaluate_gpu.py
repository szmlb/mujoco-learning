"""Evaluate the trained Brax PPO policy in both Playground (GPU) and CPU envs.

Loads outputs/06_ppo_gpu_params, evaluates deterministic swing-up success rate
(|theta| < 0.2 rad for the entire last 1 s across 64 episodes, matching
03_evaluate.py) in:
  1. PlaygroundCartPoleSwingUp (JAX on GPU)
  2. CartPoleSwingUpEnv (CPU Gymnasium single env, using numpy obs -> JAX policy)

Saves the trajectory comparison plot to outputs/06_eval_gpu_angles.png.

Run from the repository root:
    conda run --no-capture-output -n ai python 06_rl/07_evaluate_gpu.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import importlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
import jax
import jax.numpy as jp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from cartpole_env import EPISODE_STEPS, FRAME_SKIP, CartPoleSwingUpEnv, observation as cpu_obs
from common.paths import media_path, output_path
from playground_cartpole import PlaygroundCartPoleSwingUp

train_mod = importlib.import_module("06_train_ppo_gpu")
NUM_EVAL = 64
UPRIGHT_TOL = 0.2  # rad


def load_brax_policy(params_name: str, obs_size: int, action_size: int):
    """Reconstruct the Brax PPO deterministic inference function from saved params."""
    params = brax_model.load_params(str(output_path(params_name)))
    net_factory = train_mod.make_network_factory()
    ppo_net = net_factory(
        observation_size=obs_size,
        action_size=action_size,
        preprocess_observations_fn=running_statistics.normalize,
    )
    make_policy = ppo_networks.make_inference_fn(ppo_net)
    return make_policy(params, deterministic=True)


def eval_playground(env: PlaygroundCartPoleSwingUp, policy, seed: int = 123):
    """Evaluate 64 parallel episodes in Playground and return angles and initial states."""
    vmap_reset = jax.jit(jax.vmap(env.reset))
    vmap_step = jax.vmap(env.step)

    @jax.jit
    def rollout(keys):
        state0 = vmap_reset(keys)
        theta0 = jp.arctan2(state0.obs[:, 2], state0.obs[:, 1])

        def body(st, _):
            act, _ = policy(st.obs, jax.random.PRNGKey(0))
            st_next = vmap_step(st, act)
            theta = jp.arctan2(st_next.obs[:, 2], st_next.obs[:, 1])
            return st_next, (theta, st_next.reward)

        _, (thetas_rest, rews) = jax.lax.scan(body, state0, None, length=EPISODE_STEPS - 1)
        thetas = jp.concatenate([theta0[None, :], thetas_rest], axis=0)
        return thetas, jp.sum(rews, axis=0), state0.data.qpos, state0.data.qvel

    keys = jax.random.split(jax.random.PRNGKey(seed), NUM_EVAL)
    thetas, returns, qpos0, qvel0 = rollout(keys)
    return (
        np.asarray(thetas),
        np.asarray(returns),
        np.asarray(qpos0, dtype=np.float64),
        np.asarray(qvel0, dtype=np.float64),
    )


def eval_cpu(policy, qpos0: np.ndarray, qvel0: np.ndarray):
    """Evaluate the Brax policy on CPU CartPoleSwingUpEnv from matching initial states."""
    act_jit = jax.jit(lambda obs_j: policy(obs_j, jax.random.PRNGKey(0))[0])

    cpu_env = CartPoleSwingUpEnv()
    angles = np.zeros((EPISODE_STEPS, NUM_EVAL))
    returns = np.zeros(NUM_EVAL)

    for i in range(NUM_EVAL):
        cpu_env.reset(seed=i)
        cpu_env.data.qpos[:] = qpos0[i]
        cpu_env.data.qvel[:] = qvel0[i]
        mujoco.mj_forward(cpu_env.model, cpu_env.data)
        obs = cpu_obs(cpu_env.data.qpos, cpu_env.data.qvel)
        angles[0, i] = np.arctan2(obs[2], obs[1])

        ep_ret = 0.0
        for t in range(EPISODE_STEPS - 1):
            action = np.asarray(act_jit(jp.asarray(obs[None, :], dtype=jp.float32))[0])
            obs, rew, _, _, _ = cpu_env.step(action)
            angles[t + 1, i] = np.arctan2(obs[2], obs[1])
            ep_ret += rew
        returns[i] = ep_ret

    cpu_env.close()
    return angles, returns


def summarize(name: str, angles: np.ndarray, returns: np.ndarray, dt: float) -> tuple[float, float]:
    """Print success rate, median time-to-upright, and mean return."""
    last_second = angles[-int(round(1.0 / dt)):]
    success = np.all(np.abs(last_second) < UPRIGHT_TOL, axis=0)
    time_axis = np.arange(EPISODE_STEPS) * dt
    first_up = np.array([
        time_axis[np.argmax(np.abs(angles[:, i]) < UPRIGHT_TOL)] if success[i] else np.nan
        for i in range(NUM_EVAL)
    ])
    med_up = float(np.nanmedian(first_up)) if np.any(success) else float("nan")
    print(
        f"[{name:<14}] success rate: {success.mean():6.2%}  "
        f"mean return: {returns.mean():6.1f} +/- {returns.std():4.1f}  "
        f"median time to upright: {med_up:.2f} s"
    )
    return float(success.mean()), med_up


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params-name", type=str, default="06_ppo_gpu_params")
    parser.add_argument("--fig-name", type=str, default="06_eval_gpu_angles.png")
    parser.add_argument("--impl", type=str, default="jax", choices=["jax", "warp"])
    args = parser.parse_args()

    pg_env = PlaygroundCartPoleSwingUp(config_overrides={"impl": args.impl})
    policy = load_brax_policy(args.params_name, pg_env.observation_size, pg_env.action_size)

    dt = FRAME_SKIP * pg_env.mj_model.opt.timestep
    time_axis = np.arange(EPISODE_STEPS) * dt

    angles_pg, returns_pg, qpos0, qvel0 = eval_playground(pg_env, policy, seed=123)
    angles_cpu, returns_cpu = eval_cpu(policy, qpos0, qvel0)

    succ_pg, _ = summarize("Playground GPU", angles_pg, returns_pg, dt)
    succ_cpu, _ = summarize("CPU Gym Env", angles_cpu, returns_cpu, dt)
    max_angle_diff = float(np.max(np.abs(angles_pg - angles_cpu)))
    print(f"max |theta_playground - theta_cpu| across {NUM_EVAL}x{EPISODE_STEPS}: {max_angle_diff:.3e} rad")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, angles, title in [
        (axes[0], angles_pg, f"Playground GPU ({succ_pg:.0%} success)"),
        (axes[1], angles_cpu, f"CPU CartPoleSwingUpEnv ({succ_cpu:.0%} success)"),
    ]:
        ax.plot(time_axis, angles, color="tab:blue", alpha=0.28)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.fill_between(
            [time_axis[-int(round(1.0 / dt))], time_axis[-1]],
            -UPRIGHT_TOL,
            UPRIGHT_TOL,
            color="tab:green",
            alpha=0.15,
            label=f"|theta| < {UPRIGHT_TOL} rad (last 1 s)",
        )
        ax.set_xlabel("time [s]")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8)

    axes[0].set_ylabel("pole angle [rad] (0 = upright)")
    fig.suptitle(f"GPU-Trained Brax PPO Policy Transfer ({NUM_EVAL} initial states)")
    fig.tight_layout()
    out = output_path(args.fig_name)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    if not args.fig_name.startswith("_smoke_"):
        shutil.copy2(out, media_path("06_rl", args.fig_name))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
