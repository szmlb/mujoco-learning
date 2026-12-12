"""Minimal PPO (clipped objective, GAE) for continuous actions, in PyTorch.

Kept in one file on purpose: every piece of the algorithm is visible.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class PPOConfig:
    num_envs: int = 64
    rollout_steps: int = 128          # per env per update
    total_env_steps: int = 3_000_000
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    epochs: int = 8
    minibatch_size: int = 2048
    lr: float = 3e-4
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    init_log_std: float = -0.5
    seed: int = 0
    mass_scale: float = 1.0           # >1: randomize pole mass in [m/s, m*s]


class RunningNorm:
    """Running mean/variance for observation normalization (Welford, batched)."""

    def __init__(self, dim: int, eps: float = 1e-4):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        b_mean, b_var, b_count = x.mean(0), x.var(0), x.shape[0]
        delta = b_mean - self.mean
        total = self.count + b_count
        self.mean = self.mean + delta * b_count / total
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / total
        self.var = m2 / total
        self.count = total

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


def mlp(in_dim: int, out_dim: int, hidden: int, out_gain: float) -> nn.Sequential:
    """Two-layer tanh MLP with orthogonal initialization."""
    layers = [nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out_dim)]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, gain=out_gain)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian policy pi(a|s) = N(mu(s), diag(sigma^2)) and value V(s)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, init_log_std: float):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, hidden, out_gain=0.01)
        self.critic = mlp(obs_dim, 1, hidden, out_gain=1.0)
        # State-independent log standard deviation, learned.
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


def compute_gae(rewards, values, next_values, dones, gamma, lam):
    """Generalized advantage estimation over a (T, N) rollout.

    delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}

    next_values[t] is V of the true next state, i.e. of the final observation
    for an episode that was truncated (and then auto-reset) at step t.
    dones marks true terminations only; truncation still bootstraps, but the
    advantage recursion must not run across the episode boundary.
    """
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(T)):
        not_term = 1.0 - dones["terminated"][t]
        not_end = 1.0 - (dones["terminated"][t] | dones["truncated"][t])
        delta = rewards[t] + gamma * next_values[t] * not_term - values[t]
        last = delta + gamma * lam * not_end * last
        adv[t] = last
    return adv, adv + values
