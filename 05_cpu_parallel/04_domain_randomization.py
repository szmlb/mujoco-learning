"""Per-simulation model parameters with Batch.expand (domain randomization).

Every simulation gets its own pole mass, slider damping and gravity, and the
same open-loop control is applied to all of them. The spread of the resulting
trajectories shows how sensitive the system is to model errors.

Run from the repository root:
    python 05_cpu_parallel/04_domain_randomization.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from mujoco import batch

from common.paths import model_path, output_path

NSIM, NSTEP = 64, 300


def run_domain_randomization() -> dict:
    """Run 64 domain-randomized cartpoles with identical open-loop control."""
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    rng = np.random.default_rng(0)
    sims = batch.Batch(model, NSIM)

    # expand() turns a model field into a live (nsim, ...) array, initialised
    # with the model's value. Model arrays use MjModel names, options use
    # 'opt.<name>'.
    body_mass = sims.expand("body_mass")          # (nsim, nbody)
    dof_damping = sims.expand("dof_damping")      # (nsim, nv)
    gravity = sims.expand("opt.gravity")          # (nsim, 3)

    pole = model.body("pole").id
    body_mass[:, pole] *= rng.uniform(0.5, 1.5, NSIM)
    dof_damping[:, 0] = rng.uniform(0.0, 1.0, NSIM)
    gravity[:, 2] = -9.81 * rng.uniform(0.95, 1.05, NSIM)

    # body_mass is an input of mj_setConst (derived quantities such as
    # body_subtreemass depend on it), so recompute the constants per sim.
    sims.set_const()
    subtreemass = sims.expanded("body_subtreemass").copy()

    # A bang-bang open-loop push, identical for every simulation.
    t = np.arange(NSTEP) * model.opt.timestep
    u = np.where((t % 1.0) < 0.5, 0.6, -0.6)[None, :, None]
    control = np.broadcast_to(u, (NSIM, NSTEP, model.nu)).copy()

    sims.reset(keyframe=model.key("down").id)
    rec = sims.rollout(NSTEP, control=control, record=("qpos",))
    return {
        "model": model,
        "t": t,
        "qpos": rec["qpos"],
        "pole_mass": body_mass[:, pole].copy(),
        "cart_damping": dof_damping[:, 0].copy(),
        "gravity_z": gravity[:, 2].copy(),
        "subtreemass": subtreemass,
    }


def main() -> None:
    res = run_domain_randomization()
    model, t, qpos = res["model"], res["t"], res["qpos"]
    # set_const() made the derived constants per-simulation as well.
    print(f"body_subtreemass of the cart, first 4 sims: {res['subtreemass'][:4, model.body('cart').id]}")

    fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    for i in range(NSIM):
        axes[0].plot(t, qpos[i, :, 0], color="tab:blue", alpha=0.25)
        axes[1].plot(t, qpos[i, :, 1], color="tab:orange", alpha=0.25)
    axes[0].set_ylabel("cart position [m]")
    axes[1].set_ylabel("pole angle [rad]")
    axes[1].set_xlabel("time [s]")
    fig.suptitle(f"Same control, {NSIM} randomized models")
    fig.tight_layout()
    out = output_path("05_domain_randomization.png")
    fig.savefig(out, dpi=120)

    final = qpos[:, -1, :]
    print(f"final cart position: mean={final[:, 0].mean():.3f}, std={final[:, 0].std():.3f}")
    print(f"final pole angle   : mean={final[:, 1].mean():.3f}, std={final[:, 1].std():.3f}")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
