"""Measure simulation throughput: plain loop vs mujoco.rollout vs mujoco.batch.

Throughput is reported in simulation steps per second summed over all
simulations. Results depend strongly on the model, nsim and the CPU.

Run from the repository root:
    uv run python 04_cpu_parallel/03_throughput.py [--model box_pile.xml]
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from mujoco import batch, rollout

from common.paths import model_path


def bench_plain_loop(model: mujoco.MjModel, nsim: int, nstep: int) -> float:
    """One MjData per simulation, stepped from Python on a single thread."""
    datas = [mujoco.MjData(model) for _ in range(nsim)]
    t0 = time.perf_counter()
    for data in datas:
        mujoco.mj_step(model, data, nstep=nstep)
    return time.perf_counter() - t0


def bench_plain_loop_per_step(model: mujoco.MjModel, nsim: int, nstep: int) -> float:
    """RL-style pattern: Python visits every simulation at every step."""
    datas = [mujoco.MjData(model) for _ in range(nsim)]
    ctrl = np.zeros((nsim, model.nu))
    t0 = time.perf_counter()
    for _ in range(nstep):
        for i, data in enumerate(datas):
            data.ctrl[:] = ctrl[i]
            mujoco.mj_step(model, data)
    return time.perf_counter() - t0


def bench_batch_per_step(model: mujoco.MjModel, nsim: int, nstep: int, nthread: int) -> float:
    """RL-style pattern with mujoco.batch: one call per step for all sims."""
    sims = batch.Batch(model, nsim, nthread=nthread, persistent=True)
    sims.reset()
    ctrl = sims.bind("ctrl")
    actions = np.zeros((nsim, model.nu))
    t0 = time.perf_counter()
    for _ in range(nstep):
        ctrl[:] = actions
        sims.step()
    return time.perf_counter() - t0


def bench_rollout(model: mujoco.MjModel, nsim: int, nstep: int, nthread: int) -> float:
    """The older mujoco.rollout module (open-loop trajectories, thread pool)."""
    datas = [mujoco.MjData(model) for _ in range(nthread)]
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    state0 = np.zeros(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, datas[0], state0, spec)
    initial_state = np.tile(state0, (nsim, 1))
    control = np.zeros((nsim, nstep, model.nu))
    with rollout.Rollout(nthread=nthread) as runner:
        t0 = time.perf_counter()
        runner.rollout(model, datas, initial_state, control, nstep=nstep)
        return time.perf_counter() - t0


def bench_batch(model: mujoco.MjModel, nsim: int, nstep: int, nthread: int) -> float:
    """mujoco.batch.step on nthread threads."""
    sims = batch.Batch(model, nsim, nthread=nthread)
    sims.reset()
    t0 = time.perf_counter()
    sims.step(nstep=nstep)
    return time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="box_pile.xml")
    parser.add_argument("--nsim", type=int, default=64)
    parser.add_argument("--nstep", type=int, default=200)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(model_path(args.model))
    total_steps = args.nsim * args.nstep
    ncpu = os.cpu_count() or 1
    print(f"model={args.model} (nv={model.nv}), nsim={args.nsim}, nstep={args.nstep}, cpus={ncpu}")

    def report(label: str, seconds: float, base: float | None = None) -> None:
        speedup = "" if base is None else f"  (x{base / seconds:.2f} vs plain loop)"
        print(f"{label:<28} {total_steps / seconds:>12,.0f} steps/s{speedup}")

    base = bench_plain_loop(model, args.nsim, args.nstep)
    report("plain loop (1 thread)", base)
    threads = sorted({1, 2, 4, ncpu} & set(range(1, ncpu + 1)))
    for n in threads:
        report(f"mujoco.rollout nthread={n}", bench_rollout(model, args.nsim, args.nstep, n), base)
    for n in threads:
        report(f"mujoco.batch   nthread={n}", bench_batch(model, args.nsim, args.nstep, n), base)

    # Stepping one substep at a time from Python, as an RL environment does.
    print("\n-- one Python call per step (RL-style) --")
    base = bench_plain_loop_per_step(model, args.nsim, args.nstep)
    report("plain loop per step", base)
    for n in threads:
        report(f"batch.step() nthread={n}", bench_batch_per_step(model, args.nsim, args.nstep, n), base)


if __name__ == "__main__":
    main()
