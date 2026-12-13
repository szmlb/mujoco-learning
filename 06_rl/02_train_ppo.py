"""Train PPO on the mujoco.batch cart-pole swing-up, on the CPU.

Run from the repository root (requires the `rl` extras: gymnasium, torch):
    python 06_rl/02_train_ppo.py [--total-env-steps 3000000] [--num-envs 64]
The policy is saved to outputs/06_ppo_cartpole.pt and the learning curve to
outputs/06_learning_curve.png. With --mass-scale 2.0 the pole mass is
randomized per episode and the files get a _dr suffix.
"""

import argparse
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from batch_env import BatchCartPoleSwingUp
from common.paths import output_path
from ppo import ActorCritic, PPOConfig, RunningNorm, compute_gae


def parse_config() -> PPOConfig:
    parser = argparse.ArgumentParser()
    for f in fields(PPOConfig):
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    return PPOConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_config()
    torch.manual_seed(cfg.seed)
    # Small networks: thread overhead outweighs intra-op parallelism. Leave the
    # CPUs to the simulation threads of mujoco.batch.
    torch.set_num_threads(1)

    env = BatchCartPoleSwingUp(cfg.num_envs, seed=cfg.seed, mass_scale=cfg.mass_scale)
    T, N = cfg.rollout_steps, cfg.num_envs
    agent = ActorCritic(env.obs_dim, env.act_dim, cfg.hidden, cfg.init_log_std)
    optim = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    obs_norm = RunningNorm(env.obs_dim)

    raw_obs = env.reset()
    num_updates = cfg.total_env_steps // (T * N)
    ep_return = np.zeros(N)
    finished_returns: list[float] = []
    log = {"env_steps": [], "return": [], "sim_time": [], "learn_time": []}
    t_sim = t_learn = 0.0
    t_start = time.perf_counter()

    for update in range(num_updates):
        # Linear learning-rate decay.
        for g in optim.param_groups:
            g["lr"] = cfg.lr * (1.0 - update / num_updates)

        buf_obs = np.zeros((T, N, env.obs_dim), np.float32)
        buf_act = np.zeros((T, N, env.act_dim), np.float32)
        buf_logp = np.zeros((T, N), np.float32)
        buf_rew = np.zeros((T, N), np.float32)
        buf_val = np.zeros((T, N), np.float32)
        buf_next_val = np.zeros((T, N), np.float32)
        buf_term = np.zeros((T, N), bool)
        buf_trunc = np.zeros((T, N), bool)

        # ---- 1. Collect T steps from N environments -------------------------
        obs_norm.update(raw_obs)
        for t in range(T):
            obs = obs_norm(raw_obs)
            tic = time.perf_counter()
            with torch.no_grad():
                obs_t = torch.from_numpy(obs)
                dist = agent.dist(obs_t)
                action = dist.sample()
                logp = dist.log_prob(action).sum(-1)
                value = agent.value(obs_t)
            t_learn += time.perf_counter() - tic

            tic = time.perf_counter()
            next_raw, rew, term, trunc, info = env.step(action.numpy().astype(np.float64))
            t_sim += time.perf_counter() - tic

            # Value of the true next state; for auto-reset envs use final_obs.
            true_next = next_raw.copy()
            if "final_obs" in info:
                true_next[info["done_ids"]] = info["final_obs"]
            with torch.no_grad():
                next_val = agent.value(torch.from_numpy(obs_norm(true_next))).numpy()

            buf_obs[t], buf_act[t], buf_logp[t] = obs, action.numpy(), logp.numpy()
            buf_rew[t], buf_val[t], buf_next_val[t] = rew, value.numpy(), next_val
            buf_term[t], buf_trunc[t] = term, trunc

            ep_return += rew
            for i in np.flatnonzero(term | trunc):
                finished_returns.append(ep_return[i])
                ep_return[i] = 0.0
            raw_obs = next_raw

        # ---- 2. Advantages ---------------------------------------------------
        adv, ret = compute_gae(
            buf_rew, buf_val, buf_next_val, {"terminated": buf_term, "truncated": buf_trunc},
            cfg.gamma, cfg.gae_lambda,
        )

        # ---- 3. PPO update ---------------------------------------------------
        tic = time.perf_counter()
        b_obs = torch.from_numpy(buf_obs.reshape(T * N, -1))
        b_act = torch.from_numpy(buf_act.reshape(T * N, -1))
        b_logp = torch.from_numpy(buf_logp.reshape(-1))
        b_adv = torch.from_numpy(adv.reshape(-1))
        b_ret = torch.from_numpy(ret.reshape(-1))
        for _ in range(cfg.epochs):
            perm = torch.randperm(T * N)
            for start in range(0, T * N, cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                dist = agent.dist(b_obs[idx])
                logp = dist.log_prob(b_act[idx]).sum(-1)
                ratio = (logp - b_logp[idx]).exp()
                a = b_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                # Clipped surrogate: L = E[min(r A, clip(r, 1-eps, 1+eps) A)]
                pg_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * a).mean()
                v_loss = 0.5 * (agent.value(b_obs[idx]) - b_ret[idx]).pow(2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                optim.step()
        t_learn += time.perf_counter() - tic

        # ---- 4. Logging ------------------------------------------------------
        env_steps = (update + 1) * T * N
        if finished_returns:
            mean_ret = float(np.mean(finished_returns[-N:]))
            log["env_steps"].append(env_steps)
            log["return"].append(mean_ret)
            log["sim_time"].append(t_sim)
            log["learn_time"].append(t_learn)
        if update % 20 == 0 or update == num_updates - 1:
            elapsed = time.perf_counter() - t_start
            print(f"update {update:4d}/{num_updates}  steps {env_steps:>9,}  "
                  f"return {log['return'][-1] if log['return'] else float('nan'):7.1f}  "
                  f"std {agent.log_std.exp().item():.3f}  "
                  f"elapsed {elapsed:6.1f}s (sim {t_sim:5.1f}s, nn {t_learn:5.1f}s)")

    ckpt = output_path(f"06_ppo_cartpole{'_dr' if cfg.mass_scale > 1.0 else ''}.pt")
    torch.save({"agent": agent.state_dict(), "obs_norm": obs_norm.state_dict(), "config": asdict(cfg)}, ckpt)
    print(f"saved: {ckpt}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(log["env_steps"], log["return"])
    ax.set_xlabel("environment steps")
    ax.set_ylabel(f"mean episode return ({250} steps)")
    ax.set_title("PPO on cart-pole swing-up (mujoco.batch, CPU)")
    fig.tight_layout()
    out = output_path(f"06_learning_curve{'_dr' if cfg.mass_scale > 1.0 else ''}.png")
    fig.savefig(out, dpi=120)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
