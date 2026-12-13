"""Cart-pole swing-up with predictive sampling, using mujoco.batch as the planner.

At every planning step the current state is copied into all NSAMPLE
simulations, each rolls out a perturbed control sequence over the horizon,
and the best sequence becomes the new nominal (Howell et al., 2022,
"Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo").

Run from the repository root:
    python 05_cpu_parallel/05_predictive_sampling.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from mujoco import batch

from common.paths import model_path, output_path

NSAMPLE = 128       # parallel rollouts per planning step
HORIZON = 80        # rollout length in substeps (0.8 s)
NKNOT = 8           # zero-order-hold control knots over the horizon
NOISE = 0.5         # std of the knot perturbation
REPLAN_EVERY = 2    # substeps executed between plans
DURATION = 6.0      # seconds of closed-loop simulation


def running_cost(qpos: np.ndarray, qvel: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
    """Cost per sample and step; qpos[..., 1] = 0 is the upright pole."""
    upright = 1.0 - np.cos(qpos[..., 1])
    cart = qpos[..., 0] ** 2
    vel = qvel[..., 0] ** 2 + 0.1 * qvel[..., 1] ** 2
    effort = ctrl[..., 0] ** 2
    return 5.0 * upright + 1.0 * cart + 0.05 * vel + 0.01 * effort


def knots_to_controls(knots: np.ndarray) -> np.ndarray:
    """(n, NKNOT) knots -> (n, HORIZON, 1) zero-order-hold control sequence."""
    reps = int(np.ceil(HORIZON / NKNOT))
    return np.repeat(knots, reps, axis=1)[:, :HORIZON, None]


def run_predictive_sampling() -> dict:
    """Run closed-loop predictive sampling swing-up and return trajectory + stats."""
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    data = mujoco.MjData(model)  # the "real" system
    mujoco.mj_resetDataKeyframe(model, data, model.key("down").id)

    planner = batch.Batch(model, NSAMPLE)
    plan_qpos = planner.bind("qpos")
    plan_qvel = planner.bind("qvel")
    rng = np.random.default_rng(0)
    nominal = np.zeros(NKNOT)
    lo, hi = model.actuator_ctrlrange[0]

    log_t, log_q, log_u = [], [], []
    nplan = int(DURATION / (REPLAN_EVERY * model.opt.timestep))
    t_plan = 0.0
    for _ in range(nplan):
        # 1. Sample perturbed knot sequences around the nominal; keep the
        #    nominal itself as sample 0 so the cost never gets worse.
        knots = nominal + NOISE * rng.normal(size=(NSAMPLE, NKNOT))
        knots[0] = nominal
        knots = np.clip(knots, lo, hi)
        controls = knots_to_controls(knots)

        # 2. Copy the current state into every planner simulation and roll out.
        tic = time.perf_counter()
        planner.reset(stage=mujoco.mjtStage.mjSTAGE_NONE)
        plan_qpos[:] = data.qpos
        plan_qvel[:] = data.qvel
        rec = planner.rollout(HORIZON, control=controls, record=("qpos", "qvel"))
        t_plan += time.perf_counter() - tic

        # 3. Pick the best sample.
        cost = running_cost(rec["qpos"], rec["qvel"], controls).sum(axis=1)
        best = int(np.argmin(cost))
        nominal = knots[best]

        # 4. Apply the first control of the best sequence to the real system,
        #    then shift the nominal by the time that passed.
        u = controls[best, :REPLAN_EVERY, 0]
        for k in range(REPLAN_EVERY):
            data.ctrl[0] = u[k]
            mujoco.mj_step(model, data)
            log_t.append(data.time)
            log_q.append(data.qpos.copy())
            log_u.append(u[k])
        shift = REPLAN_EVERY / (HORIZON / NKNOT)
        grid = np.arange(NKNOT) + shift
        nominal = np.interp(grid, np.arange(NKNOT), nominal)

    return {
        "model": model,
        "t": np.array(log_t),
        "qpos": np.array(log_q),
        "ctrl": np.array(log_u),
        "nplan": nplan,
        "t_plan": t_plan,
    }


def main() -> None:
    res = run_predictive_sampling()
    log_t, log_q, log_u = res["t"], res["qpos"], res["ctrl"]
    nplan, t_plan = res["nplan"], res["t_plan"]
    angle = np.arctan2(np.sin(log_q[:, 1]), np.cos(log_q[:, 1]))
    print(f"planning: {nplan} plans, {NSAMPLE}x{HORIZON} substeps each, "
          f"{nplan * NSAMPLE * HORIZON / t_plan:,.0f} substeps/s")
    print(f"final |pole angle from upright| = {abs(angle[-1]):.3f} rad, cart = {log_q[-1, 0]:.3f} m")

    fig, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(log_t, angle)
    axes[0].set_ylabel("pole angle [rad]")
    axes[1].plot(log_t, log_q[:, 0])
    axes[1].set_ylabel("cart [m]")
    axes[2].plot(log_t, log_u)
    axes[2].set_ylabel("ctrl")
    axes[2].set_xlabel("time [s]")
    fig.suptitle("Cart-pole swing-up with predictive sampling")
    fig.tight_layout()
    out = output_path("05_predictive_sampling.png")
    fig.savefig(out, dpi=120)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
