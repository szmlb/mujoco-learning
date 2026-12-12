"""Load a model and inspect mjModel / mjData.

Run from the repository root:
    uv run python 01_basics/01_model_and_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from common.paths import model_path


def main() -> None:
    # mjModel: everything that does not change during simulation
    # (sizes, kinematic tree, inertias, options). Compiled from MJCF.
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))

    # mjData: the simulation state and all quantities computed from it.
    data = mujoco.MjData(model)

    print("== Sizes ==")
    print(f"nq (generalized positions)  = {model.nq}")
    print(f"nv (generalized velocities) = {model.nv}")
    print(f"nu (actuators)              = {model.nu}")
    print(f"nbody (incl. world body 0)  = {model.nbody}")
    print(f"timestep                    = {model.opt.timestep}")

    print("\n== Names and ids ==")
    for i in range(model.njnt):
        jnt = model.joint(i)
        print(f"joint {i}: name={jnt.name!r}, type={int(jnt.type[0])}, "
              f"qposadr={int(jnt.qposadr[0])}, dofadr={int(jnt.dofadr[0])}")
    hinge_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hinge")
    print(f"mj_name2id(joint, 'hinge') = {hinge_id}")

    print("\n== State before mj_forward ==")
    # Load the 'down' keyframe: the pole hangs below the cart.
    mujoco.mj_resetDataKeyframe(model, data, model.key("down").id)
    print(f"qpos = {data.qpos}")
    # Derived quantities are stale until a forward pass is run.
    print(f"xpos[pole] (stale) = {data.body('pole').xpos}")

    # mj_forward computes everything that depends on (qpos, qvel, ctrl, ...)
    # without integrating time.
    mujoco.mj_forward(model, data)
    print("\n== After mj_forward ==")
    print(f"site pole_tip position (world) = {data.site('pole_tip').xpos}")
    print(f"sensordata = {data.sensordata}")
    print(f"sensor 'pole_angle' = {data.sensor('pole_angle').data}")

    print("\n== Step with a constant control ==")
    data.ctrl[:] = 0.5
    t0 = data.time
    for _ in range(100):
        mujoco.mj_step(model, data)
    print(f"time: {t0:.2f} -> {data.time:.2f}")
    print(f"qpos = {np.round(data.qpos, 4)}, qvel = {np.round(data.qvel, 4)}")

    # Model parameters can be edited at runtime; no recompilation is needed
    # for most numeric fields.
    print("\n== Edit a model parameter ==")
    print(f"pole mass before = {model.body('pole').mass}")
    model.body("pole").mass[0] = 0.4
    print(f"pole mass after  = {model.body('pole').mass}")


if __name__ == "__main__":
    main()
