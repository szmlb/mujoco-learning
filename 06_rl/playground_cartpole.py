"""MuJoCo Playground MjxEnv for the cart-pole swing-up task.

Matches the task definition in 06_rl/cartpole_env.py (models/cartpole.xml,
FRAME_SKIP, EPISODE_STEPS, INIT_NOISE, observation, reward formula, and
truncation-only episode semantics) so CPU and GPU policies and environments
can be compared directly.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco_playground._src import mjx_env

from cartpole_env import EPISODE_STEPS, FRAME_SKIP, INIT_NOISE
from common.paths import model_path


def ensure_brax_jax_compat() -> None:
    """Polyfill jax.device_put_replicated removed in JAX 0.12 for Brax 0.14."""
    if hasattr(jax, "device_put_replicated"):
        try:
            jax.device_put_replicated(jp.zeros(()), jax.local_devices()[:1])
            return
        except AttributeError:
            pass

    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    def _device_put_replicated(x, devices):
        devices = list(devices)
        mesh = Mesh(devices, ("_rep",))
        sharding = NamedSharding(mesh, PartitionSpec("_rep"))

        def _put(v):
            v = jp.asarray(v)
            rep = jp.broadcast_to(v[None, ...], (len(devices),) + v.shape)
            return jax.device_put(rep, sharding)

        return jax.tree_util.tree_map(_put, x)

    jax.device_put_replicated = _device_put_replicated


def default_config() -> config_dict.ConfigDict:
    """Default environment config aligned with CartPoleSwingUpEnv."""
    return config_dict.create(
        ctrl_dt=0.01 * FRAME_SKIP,
        sim_dt=0.01,
        episode_length=EPISODE_STEPS,
        action_repeat=1,
        impl="jax",
        naconmax=0,
        njmax=4,
    )


class PlaygroundCartPoleSwingUp(mjx_env.MjxEnv):
    """MuJoCo Playground cart-pole swing-up environment."""

    def __init__(
        self,
        config: Optional[config_dict.ConfigDict] = None,
        config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
    ):
        if config is None:
            config = default_config()
        super().__init__(config, config_overrides=config_overrides)

        self._xml_path = model_path("cartpole.xml")
        self._mj_model = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)

        self._down_qpos = jp.asarray(self._mj_model.key("down").qpos, dtype=jp.float32)
        lo, hi = self._mj_model.actuator_ctrlrange[0]
        self._ctrl_lo = jp.float32(lo)
        self._ctrl_hi = jp.float32(hi)

    def _get_obs(self, data: mjx.Data) -> jax.Array:
        """[x, cos(theta), sin(theta), xdot, thetadot] matching cartpole_env.py."""
        x, theta = data.qpos[0], data.qpos[1]
        return jp.stack(
            [x, jp.cos(theta), jp.sin(theta), data.qvel[0], data.qvel[1]]
        ).astype(jp.float32)

    def _get_reward(
        self, data: mjx.Data, action: jax.Array
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Dense swing-up reward matching cartpole_env.py."""
        x, theta = data.qpos[0], data.qpos[1]
        thetadot = data.qvel[1]
        upright = 0.5 * (1.0 + jp.cos(theta))
        centered = 0.05 * x ** 2
        still = 0.01 * (thetadot ** 2) * upright
        effort = 0.01 * action[0] ** 2
        rew = (upright - centered - still - effort).astype(jp.float32)
        components = {
            "reward/upright": upright,
            "reward/centered": -centered,
            "reward/still": -still,
            "reward/effort": -effort,
        }
        return rew, components

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, key_qpos, key_qvel = jax.random.split(rng, 3)
        qpos = self._down_qpos + jax.random.uniform(
            key_qpos, (self.mjx_model.nq,), minval=-INIT_NOISE, maxval=INIT_NOISE
        )
        qvel = jax.random.uniform(
            key_qvel, (self.mjx_model.nv,), minval=-INIT_NOISE, maxval=INIT_NOISE
        )
        data = mjx_env.make_data(
            self.mj_model,
            qpos=qpos,
            qvel=qvel,
            impl=self.mjx_model.impl.value,
            naconmax=self._config.naconmax,
            njmax=self._config.njmax,
        )
        data = mjx.forward(self.mjx_model, data)

        obs = self._get_obs(data)
        reward = jp.zeros((), dtype=jp.float32)
        done = jp.zeros((), dtype=jp.float32)
        metrics = {
            "reward/upright": jp.zeros((), dtype=jp.float32),
            "reward/centered": jp.zeros((), dtype=jp.float32),
            "reward/still": jp.zeros((), dtype=jp.float32),
            "reward/effort": jp.zeros((), dtype=jp.float32),
        }
        info = {"rng": rng}
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        action = jp.clip(jp.asarray(action, dtype=jp.float32), self._ctrl_lo, self._ctrl_hi)
        data = mjx_env.step(self.mjx_model, state.data, action, self.n_substeps)
        obs = self._get_obs(data)
        reward, components = self._get_reward(data, action)
        # No early termination in swing-up; EpisodeWrapper truncates at EPISODE_STEPS.
        done = jp.zeros((), dtype=jp.float32)
        metrics = dict(state.metrics)
        metrics.update(components)
        return state.replace(data=data, obs=obs, reward=reward, done=done, metrics=metrics)

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return self.mjx_model.nu

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model
