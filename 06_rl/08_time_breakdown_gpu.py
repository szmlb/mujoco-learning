"""Measure GPU time breakdown: env stepping vs policy inference vs PPO updates.

For num_envs in [256, 1024, 4096] at ~3e6 env steps (same budget as CPU first half):
  (a) env_only: Brax-wrapped PlaygroundCartPoleSwingUp stepped with dummy actions
      for the exact same number of batches and unroll_length (excluding JIT).
  (b) rollout_with_policy: acting.generate_unroll with the PPO policy forward pass
      (excluding JIT).
  (c) full_ppo: full Brax PPO training excluding JIT compilation.

Run from the repository root:
    conda run --no-capture-output -n ai python 06_rl/08_time_breakdown_gpu.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import csv
import functools
import importlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brax.training import acting
from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo import networks as ppo_networks
import jax
import jax.numpy as jp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mujoco_playground import wrapper
import numpy as np
import warp as wp

from cartpole_env import EPISODE_STEPS
from common.paths import media_path, output_path
from playground_cartpole import PlaygroundCartPoleSwingUp

train_mod = importlib.import_module("06_train_ppo_gpu")
RESULT_PREFIX = "BREAKDOWN_RESULT:"


def time_env_only(wrapped_env, num_envs: int, unroll_length: int, num_batches: int) -> float:
    """Measure steady-state wall time for env stepping (with AutoReset + EpisodeWrapper)."""
    key0 = jax.random.split(jax.random.PRNGKey(0), num_envs)
    state0 = jax.jit(wrapped_env.reset)(key0)
    dummy_act = jp.zeros((num_envs, wrapped_env.action_size), dtype=jp.float32)

    @jax.jit
    def run_batches(st):
        def one_batch(s, _):
            def one_step(st_in, _):
                return wrapped_env.step(st_in, dummy_act), None

            s_out, _ = jax.lax.scan(one_step, s, None, length=unroll_length)
            return s_out, None

        s_end, _ = jax.lax.scan(one_batch, st, None, length=num_batches)
        return s_end

    # Warmup JIT, then time steady-state execution.
    out = run_batches(state0)
    jax.block_until_ready(out.obs)

    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        out = run_batches(state0)
        jax.block_until_ready(out.obs)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def time_rollout_with_policy(
    wrapped_env, num_envs: int, unroll_length: int, num_batches: int
) -> float:
    """Measure steady-state wall time for acting.generate_unroll (env + policy forward)."""
    key0 = jax.random.split(jax.random.PRNGKey(0), num_envs)
    state0 = jax.jit(wrapped_env.reset)(key0)

    obs_tuple = state0.obs.shape[1:]
    obs_spec = specs.Array(obs_tuple, jp.dtype("float32"))
    net_factory = train_mod.make_network_factory()
    ppo_net = net_factory(
        observation_size=obs_tuple,
        action_size=wrapped_env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
    )
    make_policy = ppo_networks.make_inference_fn(ppo_net)
    norm_params = running_statistics.init_state(obs_spec)
    pol_params = ppo_net.policy_network.init(jax.random.PRNGKey(1))
    policy = make_policy((norm_params, pol_params), deterministic=False)

    @jax.jit
    def run_batches(st, key):
        def one_batch(carry, _):
            s, k = carry
            k, sub = jax.random.split(k)
            s_next, _ = acting.generate_unroll(
                wrapped_env,
                s,
                policy,
                sub,
                unroll_length,
                extra_fields=("truncation", "episode_metrics", "episode_done"),
            )
            return (s_next, k), None

        (s_end, _), _ = jax.lax.scan(one_batch, (st, key), None, length=num_batches)
        return s_end

    out = run_batches(state0, jax.random.PRNGKey(2))
    jax.block_until_ready(out.obs)

    times = []
    for r in range(3):
        t0 = time.perf_counter()
        out = run_batches(state0, jax.random.PRNGKey(3 + r))
        jax.block_until_ready(out.obs)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def run_worker(num_envs: int, num_timesteps: int, impl: str) -> dict:
    """Measure (a) env-only, (b) rollout+policy, and (c) full PPO for one num_envs."""
    wp.config.quiet = True

    # Run full PPO first via train_mod.run_worker to get exact actual_timesteps & train time.
    tmp_params = output_path(f"_tmp_breakdown_n{num_envs}")
    ppo_res = train_mod.run_worker(
        num_envs=num_envs,
        num_timesteps=num_timesteps,
        num_evals=11,
        impl=impl,
        seed=0,
        params_out=tmp_params,
    )
    if tmp_params.exists():
        tmp_params.unlink()

    actual_steps = ppo_res["actual_timesteps"]
    num_batches = actual_steps // (num_envs * train_mod.PPO_UNROLL_LENGTH)

    env = PlaygroundCartPoleSwingUp(config_overrides={"impl": impl})
    wrapped_env = wrapper.wrap_for_brax_training(
        env, episode_length=EPISODE_STEPS, action_repeat=1, full_reset=True
    )

    env_only_s = time_env_only(wrapped_env, num_envs, train_mod.PPO_UNROLL_LENGTH, num_batches)
    rollout_policy_s = time_rollout_with_policy(
        wrapped_env, num_envs, train_mod.PPO_UNROLL_LENGTH, num_batches
    )
    full_ppo_s = ppo_res["train_wall_no_jit_s"]
    policy_fwd_s = max(0.0, rollout_policy_s - env_only_s)
    sgd_update_s = max(0.0, full_ppo_s - rollout_policy_s)

    return {
        "impl": impl,
        "num_envs": num_envs,
        "actual_timesteps": actual_steps,
        "num_batches": num_batches,
        "env_only_s": env_only_s,
        "policy_fwd_s": policy_fwd_s,
        "rollout_policy_s": rollout_policy_s,
        "sgd_update_s": sgd_update_s,
        "full_ppo_s": full_ppo_s,
        "jit_s": ppo_res["jit_s"],
    }


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "impl",
        "num_envs",
        "actual_timesteps",
        "num_batches",
        "env_only_s",
        "policy_fwd_s",
        "rollout_policy_s",
        "sgd_update_s",
        "full_ppo_s",
        "jit_s",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_plot(rows: list[dict], path: Path) -> None:
    """Stacked bar chart comparing CPU (first half) vs GPU time breakdown."""
    labels = ["CPU\n(64 envs)"] + [f"GPU\n({r['num_envs']} envs)" for r in rows]
    # CPU first-half reference numbers from ROADMAP.md / 06_rl/README.md (3e6 steps):
    # 43 s total, 3.9 s simulation, 34.0 s neural net (remaining 5.1 s GAE/Python overhead).
    sim_times = [3.9] + [r["env_only_s"] for r in rows]
    fwd_times = [0.0] + [r["policy_fwd_s"] for r in rows]
    nn_update_times = [34.0] + [r["sgd_update_s"] for r in rows]
    other_times = [43.0 - 3.9 - 34.0] + [0.0 for _ in rows]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.bar(x, sim_times, label="Environment simulation")
    ax.bar(x, fwd_times, bottom=sim_times, label="Policy inference (rollout)")
    bottom2 = np.array(sim_times) + np.array(fwd_times)
    ax.bar(x, nn_update_times, bottom=bottom2, label="NN / PPO update (SGD + GAE)")
    bottom3 = bottom2 + np.array(nn_update_times)
    ax.bar(x, other_times, bottom=bottom3, color="tab:gray", label="CPU Python/GAE overhead")

    totals = bottom3 + np.array(other_times)
    for i, total in enumerate(totals):
        ax.text(i, total + 1.0, f"{total:.1f}s", ha="center", va="bottom", fontsize=9)

    ax.set_ylim(0, float(np.max(totals)) * 1.15)
    ax.set_xticks(x, labels)
    ax.set_ylabel("wall time excluding JIT [s]")
    ax.set_title("Time Breakdown (~3M env steps): CPU (i7-14700F) vs GPU (RTX 5070)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-timesteps", type=int, default=3_000_000)
    parser.add_argument("--num-envs-list", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--impl", type=str, default="jax", choices=["jax", "warp"])
    parser.add_argument("--csv-name", type=str, default="06_time_breakdown_gpu.csv")
    parser.add_argument("--fig-name", type=str, default="06_time_breakdown_gpu.png")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate plot from existing CSV.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-num-envs", type=int, default=256, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.plot_only:
        with open(output_path("06_time_breakdown_gpu.csv"), newline="") as f:
            rows = [
                {k: (float(v) if k in ("env_only_s", "policy_fwd_s", "sgd_update_s", "full_ppo_s") else int(v) if k in ("num_envs", "actual_timesteps", "num_batches") else v) for k, v in row.items()}
                for row in csv.DictReader(f)
            ]
        fig_out = output_path("06_time_breakdown_gpu.png")
        save_plot(rows, fig_out)
        shutil.copy2(fig_out, media_path("06_rl", "06_time_breakdown_gpu.png"))
        print("regenerated plot from CSV")
        return

    if args.worker:
        res = run_worker(args.worker_num_envs, args.num_timesteps, args.impl)
        print(RESULT_PREFIX + json.dumps(res), flush=True)
        return

    rows: list[dict] = []
    for n_envs in args.num_envs_list:
        print(f"=== Timing breakdown for num_envs={n_envs} ===", flush=True)
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--worker-num-envs",
            str(n_envs),
            "--num-timesteps",
            str(args.num_timesteps),
            "--impl",
            args.impl,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        res = None
        for line in proc.stdout.splitlines():
            if line.startswith(RESULT_PREFIX):
                res = json.loads(line[len(RESULT_PREFIX):])
            else:
                print(line, flush=True)
        if proc.returncode != 0 or res is None:
            raise RuntimeError(f"Worker failed for num_envs={n_envs}")
        rows.append(res)

    print("\n=== GPU Time Breakdown (~3M steps, excluding JIT) ===")
    print(
        f"{'num_envs':>8} {'steps':>10} {'env_s':>8} {'fwd_s':>8} "
        f"{'sgd_s':>8} {'full_s':>8} {'env%':>7} {'nn%':>7} {'jit_s':>8}"
    )
    print("-" * 80)
    for r in rows:
        env_pct = 100.0 * r["env_only_s"] / r["full_ppo_s"]
        nn_pct = 100.0 * (r["policy_fwd_s"] + r["sgd_update_s"]) / r["full_ppo_s"]
        print(
            f"{r['num_envs']:>8d} {r['actual_timesteps']:>10,} {r['env_only_s']:>8.2f} "
            f"{r['policy_fwd_s']:>8.2f} {r['sgd_update_s']:>8.2f} {r['full_ppo_s']:>8.2f} "
            f"{env_pct:>6.1f}% {nn_pct:>6.1f}% {r['jit_s']:>8.2f}"
        )

    csv_out = output_path(args.csv_name)
    fig_out = output_path(args.fig_name)
    save_csv(rows, csv_out)
    save_plot(rows, fig_out)
    if not args.fig_name.startswith("_smoke_"):
        shutil.copy2(fig_out, media_path("06_rl", args.fig_name))
    print(f"\nSaved CSV : {csv_out}")
    print(f"Saved plot: {fig_out}")


if __name__ == "__main__":
    main()
