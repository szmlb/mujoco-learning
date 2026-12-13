"""Sanity checks for the environments before any learning.

1. Gymnasium's env checker on the single environment.
2. The batch environment reproduces the single environment bit for bit.
3. Throughput of single vs batch environment with random actions.

Run from the repository root (requires the `rl` extras: gymnasium, torch):
    python 07_rl/01_check_envs.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from gymnasium.utils.env_checker import check_env

from batch_env import BatchCartPoleSwingUp
from cartpole_env import EPISODE_STEPS, CartPoleSwingUpEnv


def check_equivalence(num_envs: int = 8) -> None:
    """Feed the same initial states and actions to both implementations."""
    venv = BatchCartPoleSwingUp(num_envs, seed=1)
    obs_b = venv.reset()
    rng = np.random.default_rng(2)
    actions = rng.uniform(-1, 1, size=(EPISODE_STEPS - 1, num_envs, 1))

    envs = [CartPoleSwingUpEnv() for _ in range(num_envs)]
    for i, env in enumerate(envs):
        env.reset(seed=0)
        # Copy the batch env's randomized initial state into the single env.
        env.data.qpos[:] = venv.qpos[i]
        env.data.qvel[:] = venv.qvel[i]

    max_obs_diff, max_rew_diff = 0.0, 0.0
    for k in range(actions.shape[0]):
        obs_b, rew_b, *_ = venv.step(actions[k])
        for i, env in enumerate(envs):
            obs_s, rew_s, *_ = env.step(actions[k, i])
            max_obs_diff = max(max_obs_diff, np.abs(obs_s - obs_b[i]).max())
            max_rew_diff = max(max_rew_diff, abs(rew_s - rew_b[i]))
    print(f"batch vs single env: max |obs diff| = {max_obs_diff:.1e}, max |reward diff| = {max_rew_diff:.1e}")


def benchmark(num_envs: int = 256, nstep: int = 500) -> None:
    """Environment steps per second with random actions."""
    rng = np.random.default_rng(0)
    env = CartPoleSwingUpEnv()
    env.reset(seed=0)
    t0 = time.perf_counter()
    for _ in range(nstep * 20):
        _, _, term, trunc, _ = env.step(rng.uniform(-1, 1, size=1))
        if term or trunc:
            env.reset()
    single = nstep * 20 / (time.perf_counter() - t0)

    venv = BatchCartPoleSwingUp(num_envs)
    venv.reset()
    actions = rng.uniform(-1, 1, size=(nstep, num_envs, 1))
    t0 = time.perf_counter()
    for k in range(nstep):
        venv.step(actions[k])
    vec = nstep * num_envs / (time.perf_counter() - t0)
    print(f"single env: {single:,.0f} env-steps/s, batch env ({num_envs} envs): {vec:,.0f} env-steps/s")


def main() -> None:
    check_env(CartPoleSwingUpEnv(), skip_render_check=True)
    print("gymnasium check_env: passed")
    check_equivalence()
    benchmark()


if __name__ == "__main__":
    main()
