"""Cart-pole swing-up as a single Gymnasium environment.

This is the reference implementation: one MjData, stepped from Python. The
vectorized version in batch_env.py must produce identical transitions.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import mujoco
import numpy as np

from common.paths import model_path

FRAME_SKIP = 2          # physics substeps per action (0.02 s per action)
EPISODE_STEPS = 250     # 5 s episodes
INIT_NOISE = 0.05       # uniform noise on the initial state


def observation(qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
    """[x, cos(theta), sin(theta), xdot, thetadot] for (..., nq) / (..., nv) inputs.

    Using cos/sin removes the 2*pi discontinuity of the pole angle.
    """
    x, theta = qpos[..., 0], qpos[..., 1]
    return np.stack(
        [x, np.cos(theta), np.sin(theta), qvel[..., 0], qvel[..., 1]], axis=-1
    ).astype(np.float32)


def reward(qpos: np.ndarray, qvel: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Dense swing-up reward in [-?, 1]; theta = 0 is the upright pole.

    upright: 1 when upright, 0 when hanging down.
    Penalties keep the cart centered and the motion smooth.
    """
    upright = 0.5 * (1.0 + np.cos(qpos[..., 1]))
    centered = 0.05 * qpos[..., 0] ** 2
    still = 0.01 * qvel[..., 1] ** 2 * upright  # only matters near the top
    effort = 0.01 * action[..., 0] ** 2
    return (upright - centered - still - effort).astype(np.float32)


def initial_state(rng: np.random.Generator, n: int, model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Pole hanging down with small uniform noise, for n environments."""
    qpos = model.key("down").qpos + rng.uniform(-INIT_NOISE, INIT_NOISE, size=(n, model.nq))
    qvel = rng.uniform(-INIT_NOISE, INIT_NOISE, size=(n, model.nv))
    return qpos, qvel


class CartPoleSwingUpEnv(gym.Env):
    """Gymnasium environment: swing the pole up and balance it."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, render_mode: str | None = None):
        self.model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
        self.data = mujoco.MjData(self.model)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(5,), dtype=np.float32)
        lo, hi = self.model.actuator_ctrlrange[0]
        self.action_space = gym.spaces.Box(lo, hi, shape=(1,), dtype=np.float32)
        self.render_mode = render_mode
        self._renderer = None
        self._t = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        qpos, qvel = initial_state(self.np_random, 1, self.model)
        self.data.qpos[:] = qpos[0]
        self.data.qvel[:] = qvel[0]
        mujoco.mj_forward(self.model, self.data)
        self._t = 0
        return observation(self.data.qpos, self.data.qvel), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), self.action_space.low, self.action_space.high)
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=FRAME_SKIP)
        self._t += 1
        obs = observation(self.data.qpos, self.data.qvel)
        rew = float(reward(self.data.qpos, self.data.qvel, action))
        terminated = False                      # no failure state in swing-up
        truncated = self._t >= EPISODE_STEPS    # time limit
        return obs, rew, terminated, truncated, {}

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=240, width=400)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.0, 0.0, 0.2]
        camera.distance, camera.azimuth, camera.elevation = 3.5, 90.0, -10.0
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
