"""Sanity checks and env-only throughput for PlaygroundCartPoleSwingUp.

1. Compares PlaygroundCartPoleSwingUp (JAX and Warp backends) against the CPU
   CartPoleSwingUpEnv from identical initial states and random action sequences.
2. Measures env-only throughput (env-steps/s) using jax.vmap + jax.jit +
   jax.lax.scan with a random policy across num_envs = [256, 1024, 4096, 8192],
   reporting JIT time and steady-state throughput separately.

Run from the repository root:
    conda run --no-capture-output -n ai python 06_rl/05_check_playground_env.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import warp as wp

from cartpole_env import EPISODE_STEPS, CartPoleSwingUpEnv, observation as cpu_obs
from playground_cartpole import PlaygroundCartPoleSwingUp

NUM_ENVS_LIST = [256, 1024, 4096, 8192]
ROLLOUT_STEPS = EPISODE_STEPS
REPEATS = 5


def check_equivalence(impl: str = "jax", num_episodes: int = 4) -> tuple[float, float]:
    """Compare Playground env against CPU CartPoleSwingUpEnv over full episodes."""
    pg_env = PlaygroundCartPoleSwingUp(config_overrides={"impl": impl})
    reset_fn = jax.jit(pg_env.reset)
    step_fn = jax.jit(pg_env.step)

    cpu_env = CartPoleSwingUpEnv()
    rng_np = np.random.default_rng(42)

    max_obs_diff = 0.0
    max_rew_diff = 0.0

    for ep in range(num_episodes):
        state = reset_fn(jax.random.PRNGKey(ep))
        cpu_env.reset(seed=ep)
        cpu_env.data.qpos[:] = np.asarray(state.data.qpos, dtype=np.float64)
        cpu_env.data.qvel[:] = np.asarray(state.data.qvel, dtype=np.float64)
        mujoco.mj_forward(cpu_env.model, cpu_env.data)

        obs_c = cpu_obs(cpu_env.data.qpos, cpu_env.data.qvel)
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(np.asarray(state.obs) - obs_c))))

        actions = rng_np.uniform(-1.0, 1.0, size=(EPISODE_STEPS, 1)).astype(np.float32)
        for t in range(EPISODE_STEPS):
            state = step_fn(state, jp.asarray(actions[t]))
            obs_c, rew_c, _, _, _ = cpu_env.step(actions[t])
            obs_p = np.asarray(state.obs)
            rew_p = float(state.reward)
            max_obs_diff = max(max_obs_diff, float(np.max(np.abs(obs_p - obs_c))))
            max_rew_diff = max(max_rew_diff, abs(rew_p - rew_c))

    cpu_env.close()
    print(
        f"equivalence (impl={impl}, {num_episodes}x{EPISODE_STEPS} steps): "
        f"max |obs diff| = {max_obs_diff:.3e}, max |reward diff| = {max_rew_diff:.3e}"
    )
    return max_obs_diff, max_rew_diff


def benchmark_throughput(impl: str, num_envs_list: list[int], nstep: int) -> list[dict]:
    """Measure JIT compile time and steady-state env-only throughput."""
    env = PlaygroundCartPoleSwingUp(config_overrides={"impl": impl})
    vmap_reset = jax.jit(jax.vmap(env.reset))
    vmap_step = jax.vmap(env.step)

    @jax.jit
    def rollout_random(state, key):
        def body(carry, _):
            st, k = carry
            k, sub = jax.random.split(k)
            act = jax.random.uniform(
                sub, shape=(st.obs.shape[0], env.action_size), minval=-1.0, maxval=1.0
            )
            return (vmap_step(st, act), k), None

        (final_state, _), _ = jax.lax.scan(body, (state, key), None, length=nstep)
        return final_state

    results = []
    for n_envs in num_envs_list:
        keys = jax.random.split(jax.random.PRNGKey(0), n_envs)

        # Warmup / compile reset + rollout together as JIT time.
        t0 = time.perf_counter()
        state = vmap_reset(keys)
        out = rollout_random(state, jax.random.PRNGKey(1))
        jax.block_until_ready(out.obs)
        jit_s = time.perf_counter() - t0

        times = []
        for r in range(REPEATS):
            t0 = time.perf_counter()
            state = vmap_reset(keys)
            out = rollout_random(state, jax.random.PRNGKey(r + 2))
            jax.block_until_ready(out.obs)
            times.append(time.perf_counter() - t0)

        med_s = float(np.median(times))
        sps = (n_envs * nstep) / med_s
        results.append({
            "impl": impl,
            "num_envs": n_envs,
            "jit_s": jit_s,
            "med_s": med_s,
            "sps": sps,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a shorter check for smoke tests.")
    args = parser.parse_args()

    wp.config.quiet = True
    print(f"JAX {jax.__version__}, devices: {jax.devices()}")

    check_equivalence(impl="jax", num_episodes=2 if args.quick else 4)
    check_equivalence(impl="warp", num_episodes=2 if args.quick else 4)

    nstep = 50 if args.quick else ROLLOUT_STEPS
    num_envs_list = [256, 1024] if args.quick else NUM_ENVS_LIST

    print(f"\nEnv-only throughput (reset + {nstep} random steps, median of {REPEATS} runs):")
    print(f"{'impl':<6} {'num_envs':>8} {'jit_s':>8} {'rollout_ms':>11} {'env-steps/s':>14}")
    print("-" * 52)
    for impl in ("jax", "warp"):
        rows = benchmark_throughput(impl, num_envs_list, nstep)
        for r in rows:
            print(
                f"{r['impl']:<6} {r['num_envs']:>8d} {r['jit_s']:>8.2f} "
                f"{r['med_s']*1e3:>11.2f} {r['sps']:>14,.0f}"
            )


if __name__ == "__main__":
    main()
