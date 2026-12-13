"""Train Brax PPO on PlaygroundCartPoleSwingUp across num_envs on the GPU.

Sweeps num_envs in [256, 1024, 4096] by default, running each num_envs in a
child process (--worker) so GPU memory is cleanly released between runs.
Hyperparameters start from Playground's dm_control_suite CartpoleSwingup
Brax PPO config, adapted to the 250-step swing-up task.

Run from the repository root:
    conda run --no-capture-output -n ai python 06_rl/06_train_ppo_gpu.py
    conda run --no-capture-output -n ai python 06_rl/06_train_ppo_gpu.py --num-timesteps 20000000
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import functools
import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brax.io import model as brax_model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
import jax
import jax.numpy as jp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mujoco_playground import wrapper
import numpy as np
import warp as wp

from cartpole_env import EPISODE_STEPS, FRAME_SKIP
from common.paths import media_path, output_path
from playground_cartpole import PlaygroundCartPoleSwingUp, ensure_brax_jax_compat

# Hyperparameters (adapted from mujoco_playground dm_control_suite CartpoleSwingup):
#   unroll_length         = 25      (250 / 10; dm_control_suite uses 30 for 1000-step episodes)
#   num_minibatches       = 16      (batch_size = num_envs // 16 so 1 unroll per training_step)
#   num_updates_per_batch = 16      (matches dm_control_suite CartpoleSwingup)
#   discounting           = 0.995   (matches dm_control_suite CartpoleSwingup)
#   learning_rate         = 1e-3    (matches dm_control_suite)
#   entropy_cost          = 5e-3    (slightly lower than 1e-2 for sharper convergence by 3e6)
#   reward_scaling        = 10.0    (matches dm_control_suite)
#   clipping_epsilon      = 0.2     (matches CPU first half)
#   max_grad_norm         = 0.5     (stabilizes large-batch/high-LR updates)
#   normalize_observations = True
#   policy/value hidden   = (64, 64) (matches CPU first half width)
PPO_UNROLL_LENGTH = 25
PPO_NUM_MINIBATCHES = 16
PPO_NUM_UPDATES_PER_BATCH = 16
PPO_DISCOUNTING = 0.995
PPO_LEARNING_RATE = 1e-3
PPO_ENTROPY_COST = 5e-3
PPO_REWARD_SCALING = 10.0
PPO_CLIP_EPS = 0.2
PPO_MAX_GRAD_NORM = 0.5
POLICY_HIDDEN = (64, 64)
VALUE_HIDDEN = (64, 64)

UPRIGHT_TOL = 0.2
NUM_SUCCESS_EVAL = 64
RESULT_PREFIX = "WORKER_RESULT:"


def make_network_factory():
    """PPO network factory shared between training and evaluation."""
    return functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=POLICY_HIDDEN,
        value_hidden_layer_sizes=VALUE_HIDDEN,
    )


def evaluate_swingup_success(make_policy, params, impl: str, seed: int = 123) -> tuple[float, float]:
    """Compute swing-up success rate (|theta| < 0.2 rad for last 1 s) in Playground."""
    env = PlaygroundCartPoleSwingUp(config_overrides={"impl": impl})
    policy = make_policy(params, deterministic=True)
    dt = FRAME_SKIP * env.mj_model.opt.timestep
    last_steps = int(round(1.0 / dt))

    vmap_reset = jax.jit(jax.vmap(env.reset))
    vmap_step = jax.vmap(env.step)

    @jax.jit
    def eval_rollout(keys):
        state0 = vmap_reset(keys)
        theta0 = jp.arctan2(state0.obs[:, 2], state0.obs[:, 1])

        def step_fn(st, _):
            act, _ = policy(st.obs, jax.random.PRNGKey(0))
            st_next = vmap_step(st, act)
            theta = jp.arctan2(st_next.obs[:, 2], st_next.obs[:, 1])
            return st_next, (theta, st_next.reward)

        _, (thetas_rest, rews) = jax.lax.scan(step_fn, state0, None, length=EPISODE_STEPS - 1)
        thetas = jp.concatenate([theta0[None, :], thetas_rest], axis=0)
        return thetas, jp.sum(rews, axis=0)

    keys = jax.random.split(jax.random.PRNGKey(seed), NUM_SUCCESS_EVAL)
    thetas, returns = eval_rollout(keys)
    thetas_np = np.asarray(thetas)
    success = np.all(np.abs(thetas_np[-last_steps:]) < UPRIGHT_TOL, axis=0)
    return float(success.mean()), float(np.mean(returns))


def run_worker(
    num_envs: int,
    num_timesteps: int,
    num_evals: int,
    impl: str,
    seed: int,
    params_out: Path,
) -> dict:
    """Run one Brax PPO training job in the current process."""
    wp.config.quiet = True
    ensure_brax_jax_compat()

    env = PlaygroundCartPoleSwingUp(config_overrides={"impl": impl})
    eval_env = PlaygroundCartPoleSwingUp(config_overrides={"impl": impl})

    batch_size = max(1, num_envs // PPO_NUM_MINIBATCHES)
    assert batch_size * PPO_NUM_MINIBATCHES == num_envs, (
        f"num_envs={num_envs} must be divisible by {PPO_NUM_MINIBATCHES}"
    )

    wrap_fn = functools.partial(wrapper.wrap_for_brax_training, full_reset=True)
    history: list[dict] = []
    prev_train_wall = 0.0
    train_epoch_times: list[float] = []
    eval_epoch_times: list[float] = []

    def progress(num_steps: int, metrics: dict) -> None:
        nonlocal prev_train_wall
        eval_t = float(metrics.get("eval/epoch_eval_time", 0.0))
        eval_epoch_times.append(eval_t)
        cur_train_wall = float(metrics.get("training/walltime", 0.0))
        if num_steps > 0:
            train_epoch_times.append(cur_train_wall - prev_train_wall)
            prev_train_wall = cur_train_wall
        reward_mean = float(metrics["eval/episode_reward"])
        reward_std = float(metrics.get("eval/episode_reward_std", 0.0))
        sps = float(metrics.get("training/sps", 0.0))
        history.append({
            "steps": int(num_steps),
            "reward": reward_mean,
            "reward_std": reward_std,
            "raw_train_wall_s": cur_train_wall,
            "sps": sps,
        })
        print(
            f"  [n={num_envs:4d}] steps={num_steps:>10,}  "
            f"eval_reward={reward_mean:6.1f} +/- {reward_std:5.1f}  "
            f"train_wall={cur_train_wall:5.2f}s  sps={sps:>10,.0f}",
            flush=True,
        )

    t_total0 = time.perf_counter()
    make_policy, params, _ = ppo.train(
        environment=env,
        eval_env=eval_env,
        num_timesteps=num_timesteps,
        num_evals=num_evals,
        episode_length=EPISODE_STEPS,
        action_repeat=1,
        num_envs=num_envs,
        num_eval_envs=64,
        batch_size=batch_size,
        num_minibatches=PPO_NUM_MINIBATCHES,
        num_updates_per_batch=PPO_NUM_UPDATES_PER_BATCH,
        unroll_length=PPO_UNROLL_LENGTH,
        discounting=PPO_DISCOUNTING,
        learning_rate=PPO_LEARNING_RATE,
        entropy_cost=PPO_ENTROPY_COST,
        reward_scaling=PPO_REWARD_SCALING,
        clipping_epsilon=PPO_CLIP_EPS,
        max_grad_norm=PPO_MAX_GRAD_NORM,
        normalize_observations=True,
        num_resets_per_eval=0,
        wrap_env_fn=wrap_fn,
        network_factory=make_network_factory(),
        deterministic_eval=True,
        seed=seed,
        progress_fn=progress,
    )
    total_wall_s = time.perf_counter() - t_total0

    # Separate JIT compilation time from steady-state training wall time.
    # Epochs 0 and 1 can both include XLA compilation (initial compile plus
    # weak-type recompile after _strip_weak_type), so estimate steady epoch time
    # from epochs 2+ when available.
    if len(train_epoch_times) >= 4:
        steady_epoch_s = float(np.median(train_epoch_times[2:]))
        train_wall_no_jit_s = steady_epoch_s * len(train_epoch_times)
        train_jit_s = max(0.0, prev_train_wall - train_wall_no_jit_s)
    elif len(train_epoch_times) >= 2:
        steady_epoch_s = float(np.median(train_epoch_times[1:]))
        train_wall_no_jit_s = steady_epoch_s * len(train_epoch_times)
        train_jit_s = max(0.0, prev_train_wall - train_wall_no_jit_s)
    else:
        steady_epoch_s = prev_train_wall / max(1, len(train_epoch_times))
        train_jit_s = 0.0
        train_wall_no_jit_s = max(1e-6, prev_train_wall)

    if len(eval_epoch_times) >= 2:
        steady_eval_s = float(np.median(eval_epoch_times[1:]))
        eval_jit_s = max(0.0, eval_epoch_times[0] - steady_eval_s)
    else:
        eval_jit_s = 0.0

    jit_s = train_jit_s + eval_jit_s
    actual_steps = history[-1]["steps"]
    steps_per_s = actual_steps / max(1e-6, train_wall_no_jit_s)

    for idx, h in enumerate(history):
        if idx == 0:
            h["wall_no_jit_s"] = 0.0
        else:
            h["wall_no_jit_s"] = idx * steady_epoch_s

    success_rate, det_return = evaluate_swingup_success(make_policy, params, impl=impl)
    brax_model.save_params(str(params_out), params)

    return {
        "impl": impl,
        "num_envs": num_envs,
        "requested_timesteps": num_timesteps,
        "actual_timesteps": actual_steps,
        "jit_s": jit_s,
        "train_jit_s": train_jit_s,
        "eval_jit_s": eval_jit_s,
        "train_wall_no_jit_s": train_wall_no_jit_s,
        "total_wall_s": total_wall_s,
        "steps_per_s": steps_per_s,
        "final_eval_reward": history[-1]["reward"],
        "det_eval_return": det_return,
        "success_rate": success_rate,
        "params_path": str(params_out),
        "history": history,
    }


def save_csv(rows: list[dict], path: Path) -> None:
    """Save sweep summary table to CSV."""
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "impl",
        "num_envs",
        "requested_timesteps",
        "actual_timesteps",
        "jit_s",
        "train_jit_s",
        "eval_jit_s",
        "train_wall_no_jit_s",
        "total_wall_s",
        "steps_per_s",
        "final_eval_reward",
        "det_eval_return",
        "success_rate",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_curves(results: list[dict], path: Path, title_suffix: str) -> None:
    """Plot eval reward vs env steps and vs wall time (excluding JIT)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for res in results:
        hist = res["history"]
        steps = [h["steps"] for h in hist]
        wall = [h["wall_no_jit_s"] for h in hist]
        rew = [h["reward"] for h in hist]
        label = (
            f"num_envs={res['num_envs']} "
            f"(succ={res['success_rate']:.0%}, {res['train_wall_no_jit_s']:.1f}s)"
        )
        axes[0].plot(steps, rew, marker="o", markersize=4, label=label)
        axes[1].plot(wall, rew, marker="o", markersize=4, label=label)

    axes[0].set_xlabel("environment steps")
    axes[0].set_ylabel("eval episode return")
    axes[0].set_title("Return vs. Environment Steps")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("training wall time excluding JIT [s]")
    axes[1].set_title("Return vs. Training Wall Time (excl. JIT)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.suptitle(f"Brax PPO on PlaygroundCartPoleSwingUp ({title_suffix})")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-timesteps", type=int, default=3_000_000)
    parser.add_argument("--num-envs-list", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--num-evals", type=int, default=11)
    parser.add_argument("--impl", type=str, default="jax", choices=["jax", "warp"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv-name", type=str, default="06_ppo_gpu_sweep.csv")
    parser.add_argument("--fig-name", type=str, default="06_ppo_gpu_curves.png")
    parser.add_argument("--params-name", type=str, default="06_ppo_gpu_params")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-num-envs", type=int, default=256, help=argparse.SUPPRESS)
    parser.add_argument("--worker-params-out", type=str, default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        res = run_worker(
            num_envs=args.worker_num_envs,
            num_timesteps=args.num_timesteps,
            num_evals=args.num_evals,
            impl=args.impl,
            seed=args.seed,
            params_out=Path(args.worker_params_out),
        )
        print(RESULT_PREFIX + json.dumps(res), flush=True)
        return

    print(
        f"Brax PPO sweep: impl={args.impl}, num_timesteps={args.num_timesteps:,}, "
        f"num_envs={args.num_envs_list}",
        flush=True,
    )

    results: list[dict] = []
    tmp_param_files: list[Path] = []
    for n_envs in args.num_envs_list:
        print(f"\n=== num_envs = {n_envs} ===", flush=True)
        worker_params = output_path(f"_tmp_{args.params_name}_n{n_envs}")
        tmp_param_files.append(worker_params)
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--worker-num-envs",
            str(n_envs),
            "--worker-params-out",
            str(worker_params),
            "--num-timesteps",
            str(args.num_timesteps),
            "--num-evals",
            str(args.num_evals),
            "--impl",
            args.impl,
            "--seed",
            str(args.seed),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        res = None
        for line in proc.stdout.splitlines():
            if line.startswith(RESULT_PREFIX):
                res = json.loads(line[len(RESULT_PREFIX):])
            else:
                print(line, flush=True)
        if proc.returncode != 0 or res is None:
            print(f"Worker failed for num_envs={n_envs} (returncode={proc.returncode})", flush=True)
            continue
        results.append(res)

    if not results:
        raise RuntimeError("All worker runs failed.")

    # Pick the best policy by (success_rate, final_eval_reward) and copy to target path.
    best = max(results, key=lambda r: (round(r["success_rate"], 4), r["final_eval_reward"]))
    best_params = brax_model.load_params(best["params_path"])
    params_out = output_path(args.params_name)
    brax_model.save_params(str(params_out), best_params)
    for tmp in tmp_param_files:
        if tmp.exists():
            tmp.unlink()

    csv_out = output_path(args.csv_name)
    fig_out = output_path(args.fig_name)
    save_csv(results, csv_out)
    save_curves(results, fig_out, f"impl={args.impl}, budget={args.num_timesteps:,}")
    if not args.fig_name.startswith("_smoke_"):
        shutil.copy2(fig_out, media_path("06_rl", args.fig_name))

    print("\n=== Sweep Summary ===")
    print(
        f"{'num_envs':>8} {'steps':>10} {'jit_s':>7} {'train_s':>8} "
        f"{'steps/s':>12} {'eval_ret':>9} {'success':>8}"
    )
    print("-" * 70)
    for r in results:
        print(
            f"{r['num_envs']:>8d} {r['actual_timesteps']:>10,} {r['jit_s']:>7.2f} "
            f"{r['train_wall_no_jit_s']:>8.2f} {r['steps_per_s']:>12,.0f} "
            f"{r['final_eval_reward']:>9.1f} {r['success_rate']:>7.1%}"
        )
    print(
        f"\nBest policy: num_envs={best['num_envs']} "
        f"(eval_ret={best['final_eval_reward']:.1f}, success={best['success_rate']:.1%})"
    )
    print(f"Saved params: {params_out}")
    print(f"Saved CSV   : {csv_out}")
    print(f"Saved plot  : {fig_out}")


if __name__ == "__main__":
    main()
