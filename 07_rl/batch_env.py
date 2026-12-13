"""Vectorized cart-pole swing-up on mujoco.batch.

All environments are advanced by one Batch.step call per action. Finished
episodes are reset in place (auto-reset), and the observation before the
reset is returned in info["final_obs"] so that the learner can bootstrap
the value of truncated episodes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from mujoco import batch

from cartpole_env import EPISODE_STEPS, FRAME_SKIP, initial_state, observation, reward
from common.paths import model_path


class BatchCartPoleSwingUp:
    """num_envs cart-poles with a Gymnasium-like vector API."""

    def __init__(self, num_envs: int, nthread: int = 0, seed: int = 0, mass_scale: float = 1.0):
        """mass_scale > 1 enables domain randomization: at every reset the pole
        mass of that environment is drawn log-uniformly from
        [m / mass_scale, m * mass_scale]."""
        self.model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
        self.num_envs = num_envs
        self.sims = batch.Batch(self.model, num_envs, nthread=nthread)
        self.qpos = self.sims.bind("qpos")
        self.qvel = self.sims.bind("qvel")
        self.ctrl = self.sims.bind("ctrl")
        self.rng = np.random.default_rng(seed)
        self.t = np.zeros(num_envs, dtype=np.int64)
        self.ctrl_lo, self.ctrl_hi = self.model.actuator_ctrlrange[0]
        self.obs_dim, self.act_dim = 5, 1

        self.mass_scale = mass_scale
        self.pole = self.model.body("pole").id
        self.nominal_pole_mass = float(self.model.body_mass[self.pole])
        # Per-environment model field; stays shared (cheaper) when unused.
        self.body_mass = self.sims.expand("body_mass") if mass_scale > 1.0 else None

    def set_pole_mass(self, masses: np.ndarray, ids: np.ndarray | None = None) -> None:
        """Set the pole mass of the given environments (all by default)."""
        if self.body_mass is None:
            self.body_mass = self.sims.expand("body_mass")
        ids = np.arange(self.num_envs) if ids is None else ids
        self.body_mass[ids, self.pole] = masses
        # body_mass is an input of mj_setConst: refresh the derived constants.
        self.sims.set_const(ids=ids)

    def _reset_ids(self, ids: np.ndarray) -> None:
        """Reset the given environments to a randomized initial state."""
        if len(ids) == 0:
            return
        # Skip the forward pass: the state is overwritten right after.
        self.sims.reset(ids=ids, stage=mujoco.mjtStage.mjSTAGE_NONE)
        if self.mass_scale > 1.0:
            log_s = np.log(self.mass_scale)
            scale = np.exp(self.rng.uniform(-log_s, log_s, size=len(ids)))
            self.set_pole_mass(self.nominal_pole_mass * scale, ids)
        qpos, qvel = initial_state(self.rng, len(ids), self.model)
        self.qpos[ids] = qpos
        self.qvel[ids] = qvel
        self.t[ids] = 0

    def reset(self) -> np.ndarray:
        self._reset_ids(np.arange(self.num_envs))
        return observation(self.qpos, self.qvel)

    def step(self, actions: np.ndarray):
        actions = np.clip(actions, self.ctrl_lo, self.ctrl_hi)
        self.ctrl[:] = actions
        self.sims.step(nstep=FRAME_SKIP)
        self.t += 1

        obs = observation(self.qpos, self.qvel)
        rew = reward(self.qpos, self.qvel, actions)
        terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = self.t >= EPISODE_STEPS

        info = {}
        done_ids = np.flatnonzero(terminated | truncated)
        if len(done_ids) > 0:
            info["final_obs"] = obs[done_ids].copy()
            info["done_ids"] = done_ids
            self._reset_ids(done_ids)
            obs[done_ids] = observation(self.qpos[done_ids], self.qvel[done_ids])
        return obs, rew, terminated, truncated, info
