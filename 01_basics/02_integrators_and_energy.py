"""Compare integrators on a frictionless pendulum by tracking energy drift.

Run from the repository root:
    python 01_basics/02_integrators_and_energy.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from common.paths import model_path, output_path

INTEGRATORS = {
    "Euler": mujoco.mjtIntegrator.mjINT_EULER,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    "RK4": mujoco.mjtIntegrator.mjINT_RK4,
}


def simulate_trajectory(
    integrator: int, timestep: float, duration: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate the pendulum from horizontal and return (time, total energy, qpos)."""
    model = mujoco.MjModel.from_xml_path(model_path("pendulum.xml"))
    model.opt.integrator = integrator
    model.opt.timestep = timestep
    # Energy computation is off by default; enable it.
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("horizontal").id)
    mujoco.mj_forward(model, data)

    nstep = int(round(duration / timestep))
    times = np.empty(nstep)
    energy = np.empty(nstep)
    qpos = np.empty((nstep, model.nq))
    for k in range(nstep):
        mujoco.mj_step(model, data)
        times[k] = data.time
        # data.energy = [potential, kinetic]
        energy[k] = data.energy.sum()
        qpos[k] = data.qpos
    return times, energy, qpos


def simulate(integrator: int, timestep: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the pendulum from horizontal and return (time, total energy)."""
    times, energy, _ = simulate_trajectory(integrator, timestep, duration)
    return times, energy


def main() -> None:
    timestep, duration = 0.01, 20.0
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, integ in INTEGRATORS.items():
        t, e = simulate(integ, timestep, duration)
        drift = e - e[0]
        print(f"{name:>12}: max |energy drift| = {np.abs(drift).max():.3e} J")
        ax.plot(t, drift, label=name)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("E(t) - E(0) [J]")
    ax.set_title(f"Energy drift of a frictionless pendulum (dt = {timestep} s)")
    ax.legend()
    fig.tight_layout()
    out = output_path("01_energy_drift.png")
    fig.savefig(out, dpi=120)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
