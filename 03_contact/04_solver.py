"""Constraint solvers (Newton, CG, PGS), iterations, tolerance, and timestep.

Benchmarks MuJoCo's three constraint solvers on models/box_pile.xml (32 free
boxes = 192 DoFs falling onto a floor) and on a 5-box vertical stack:

    1. Solver & iterations sweep on box_pile.xml (Newton vs CG vs PGS):
       reports mean/max solver_niter, max penetration, final potential and
       kinetic energy, and wall time per step.
    2. Tolerance sweep (Newton) and cone type (pyramidal vs elliptic).
    3. Timestep sweep (Newton): shows how larger timesteps force refsafe
       clamping and increase transient impact penetration.
    4. 5-box stack with insufficient iterations: PGS/CG sag under a chain of
       stacked contacts while Newton converges in a few iterations.

Run from the repository root:
    conda run -n ai python 03_contact/04_solver.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from common.paths import model_path

SOLVERS = [
    ("Newton", mujoco.mjtSolver.mjSOL_NEWTON),
    ("CG", mujoco.mjtSolver.mjSOL_CG),
    ("PGS", mujoco.mjtSolver.mjSOL_PGS),
]


def run_box_pile(
    solver: mujoco.mjtSolver,
    *,
    iterations: int = 100,
    tolerance: float = 1e-8,
    timestep: float = 0.005,
    cone: mujoco.mjtCone = mujoco.mjtCone.mjCONE_PYRAMIDAL,
    duration: float = 2.0,
) -> dict[str, float | int]:
    """Simulate models/box_pile.xml and collect solver/energy/penetration stats."""
    model = mujoco.MjModel.from_xml_path(model_path("box_pile.xml"))
    model.opt.solver = solver
    model.opt.iterations = iterations
    model.opt.tolerance = tolerance
    model.opt.timestep = timestep
    model.opt.cone = cone
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    data = mujoco.MjData(model)

    nstep = int(round(duration / timestep))
    niters = np.empty(nstep, dtype=int)
    max_pen = 0.0
    t0 = time.perf_counter()
    for k in range(nstep):
        mujoco.mj_step(model, data)
        niters[k] = int(data.solver_niter[0])
        if data.ncon > 0:
            max_pen = max(max_pen, float(-np.min(data.contact.dist[: data.ncon])))
    wall_ms = (time.perf_counter() - t0) / nstep * 1e3

    # Refresh energy at final state.
    mujoco.mj_forward(model, data)
    return {
        "mean_iter": float(np.mean(niters)),
        "max_iter": int(np.max(niters)),
        "max_pen_mm": max_pen * 1e3,
        "pe": float(data.energy[0]),
        "ke": float(data.energy[1]),
        "wall_ms": wall_ms,
    }


def section_solvers_and_iterations() -> None:
    print("== 1. Solver & iterations sweep on models/box_pile.xml (2.0 s, dt=0.005) ==")
    print("  solver | iters | mean_it | max_it | max_pen[mm] |  PE [J] |   KE [J] | wall [ms/step]")
    for name, sol in SOLVERS:
        for iters in [5, 20, 100]:
            r = run_box_pile(sol, iterations=iters)
            print(
                f"  {name:6s} | {iters:5d} | {r['mean_iter']:7.2f} | {r['max_iter']:6d} | "
                f"{r['max_pen_mm']:11.3f} | {r['pe']:7.4f} | {r['ke']:8.2e} | {r['wall_ms']:14.3f}"
            )


def section_tolerance_and_cone() -> None:
    print("\n== 2. Tolerance sweep (Newton) and friction cone cost (box_pile, dt=0.005) ==")
    print("  cone      |    tol | mean_it | max_it | max_pen[mm] |   KE [J] | wall [ms/step]")
    for tol in [1e-2, 1e-5, 1e-8, 1e-12]:
        r = run_box_pile(mujoco.mjtSolver.mjSOL_NEWTON, tolerance=tol)
        print(
            f"  pyramidal | {tol:6.0e} | {r['mean_iter']:7.2f} | {r['max_iter']:6d} | "
            f"{r['max_pen_mm']:11.3f} | {r['ke']:8.2e} | {r['wall_ms']:14.3f}"
        )
    r_ell = run_box_pile(
        mujoco.mjtSolver.mjSOL_NEWTON,
        tolerance=1e-8,
        cone=mujoco.mjtCone.mjCONE_ELLIPTIC,
    )
    print(
        f"  elliptic  | {1e-8:6.0e} | {r_ell['mean_iter']:7.2f} | {r_ell['max_iter']:6d} | "
        f"{r_ell['max_pen_mm']:11.3f} | {r_ell['ke']:8.2e} | {r_ell['wall_ms']:14.3f}"
    )


def section_timestep() -> None:
    print("\n== 3. Timestep sweep on models/box_pile.xml (Newton, tol=1e-8) ==")
    print("  dt [s] | mean_it | max_it | max_pen[mm] |  PE [J] |   KE [J] | wall [ms/step]")
    for dt in [0.002, 0.005, 0.010, 0.020]:
        r = run_box_pile(mujoco.mjtSolver.mjSOL_NEWTON, timestep=dt)
        print(
            f"  {dt:6.3f} | {r['mean_iter']:7.2f} | {r['max_iter']:6d} | "
            f"{r['max_pen_mm']:11.3f} | {r['pe']:7.4f} | {r['ke']:8.2e} | {r['wall_ms']:14.3f}"
        )


def section_stacked_boxes() -> None:
    print("\n== 4. 5-box vertical stack with low iteration budget (iterations=5, dt=0.002) ==")
    # Each box has half-height 0.05 m (height 0.1 m), dropped with 0.01 m gaps;
    # ideal stack top center z = 0.45 m.
    boxes_xml = "\n".join(
        f'<body name="b{i}" pos="0 0 {0.06 + 0.11 * i}"><freejoint/>'
        f'<geom type="box" size="0.05 0.05 0.05" mass="0.5"/></body>'
        for i in range(5)
    )
    xml = f"""
    <mujoco>
      <option timestep="0.002" iterations="5" tolerance="1e-8"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        {boxes_xml}
      </worldbody>
    </mujoco>
    """
    print("  solver | top_z [m] (ideal 0.45) | z_sag [mm] | max_pen [mm] | ||qvel||    | mean_iter")
    for name, sol in SOLVERS:
        model = mujoco.MjModel.from_xml_string(xml)
        model.opt.solver = sol
        data = mujoco.MjData(model)
        niters = []
        for _ in range(1000):  # 2.0 s
            mujoco.mj_step(model, data)
            niters.append(int(data.solver_niter[0]))
        top_z = float(data.body("b4").xpos[2])
        sag_mm = (0.45 - top_z) * 1e3
        max_pen = float(-np.min(data.contact.dist[: data.ncon])) * 1e3 if data.ncon > 0 else 0.0
        qvel_norm = float(np.linalg.norm(data.qvel))
        print(
            f"  {name:6s} | {top_z:24.5f} | {sag_mm:10.3f} | {max_pen:12.3f} | "
            f"{qvel_norm:11.3e} | {np.mean(niters):9.2f}"
        )


def main() -> None:
    section_solvers_and_iterations()
    section_tolerance_and_cone()
    section_timestep()
    section_stacked_boxes()


if __name__ == "__main__":
    main()
