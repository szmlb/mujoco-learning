"""Evaluate the trained PPO policy: success rate, trajectories, and a GIF.

Run from the repository root after 02_train_ppo.py:
    MUJOCO_GL=osmesa python 07_rl/03_evaluate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from batch_env import BatchCartPoleSwingUp
from cartpole_env import EPISODE_STEPS, FRAME_SKIP, CartPoleSwingUpEnv
from common.paths import output_path
from ppo import ActorCritic, PPOConfig, RunningNorm

NUM_EVAL = 64
UPRIGHT_TOL = 0.2  # rad


def load_policy(name: str = "07_ppo_cartpole.pt"):
    ckpt = torch.load(output_path(name), weights_only=False)
    cfg = PPOConfig(**ckpt["config"])
    agent = ActorCritic(5, 1, cfg.hidden, cfg.init_log_std)
    agent.load_state_dict(ckpt["agent"])
    obs_norm = RunningNorm(5)
    obs_norm.load_state_dict(ckpt["obs_norm"])

    def act(raw_obs: np.ndarray) -> np.ndarray:
        # Deterministic evaluation: use the mean action.
        with torch.no_grad():
            return agent.actor(torch.from_numpy(obs_norm(raw_obs))).numpy().astype(np.float64)

    return act


def main() -> None:
    act = load_policy()

    # 1. Batch evaluation from randomized initial states (different seed).
    env = BatchCartPoleSwingUp(NUM_EVAL, seed=123)
    obs = env.reset()
    angles = np.zeros((EPISODE_STEPS, NUM_EVAL))
    for t in range(EPISODE_STEPS - 1):
        obs, *_ = env.step(act(obs))
        # obs = [x, cos, sin, xdot, thetadot]; recover the wrapped angle.
        angles[t + 1] = np.arctan2(obs[:, 2], obs[:, 1])
    angles[0] = np.pi
    dt = FRAME_SKIP * env.model.opt.timestep
    time_axis = np.arange(EPISODE_STEPS) * dt

    last_second = angles[-int(1.0 / dt):]
    success = np.all(np.abs(last_second) < UPRIGHT_TOL, axis=0)
    first_up = np.array([
        time_axis[np.argmax(np.abs(angles[:, i]) < UPRIGHT_TOL)] if success[i] else np.nan
        for i in range(NUM_EVAL)
    ])
    print(f"success rate (|theta| < {UPRIGHT_TOL} rad for the last 1 s): {success.mean():.2%}")
    print(f"time to first reach upright: median {np.nanmedian(first_up):.2f} s")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(time_axis, angles, color="tab:blue", alpha=0.3)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("pole angle [rad] (0 = upright)")
    ax.set_title(f"Learned swing-up policy, {NUM_EVAL} initial states")
    fig.tight_layout()
    out = output_path("07_eval_angles.png")
    fig.savefig(out, dpi=120)
    print(f"saved: {out}")

    # 2. Render one episode with the single (Gymnasium) environment.
    single = CartPoleSwingUpEnv(render_mode="rgb_array")
    obs, _ = single.reset(seed=7)
    frames = [single.render()]
    for _ in range(EPISODE_STEPS - 1):
        obs, *_ = single.step(act(obs[None])[0])
        frames.append(single.render())
    single.close()
    out = output_path("07_policy.gif")
    images = [Image.fromarray(f) for f in frames[::2]]
    images[0].save(out, save_all=True, append_images=images[1:], duration=int(2 * dt * 1000), loop=0)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
