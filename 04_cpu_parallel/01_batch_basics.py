"""First steps with mujoco.batch: many cart-poles stepped on a thread pool.

Run from the repository root:
    uv run python 04_cpu_parallel/01_batch_basics.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from mujoco import batch

from common.paths import model_path


def main() -> None:
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    nsim = 8

    # nthread=0 uses all CPUs. Each simulation keeps only its integration
    # state; an MjData per worker thread is reused for the computation.
    sims = batch.Batch(model, nsim, nthread=0)
    print(f"nsim={sims.nsim}, nthread={sims.nthread}, "
          f"state size per sim={sims.nstate}, persistent={sims.persistent}")

    # bind() returns live (nsim, ...) arrays. State/input fields (qpos, qvel,
    # ctrl, ...) are writable views; derived fields are read-only copies that
    # are refreshed after every call.
    qpos = sims.bind("qpos")
    qvel = sims.bind("qvel")
    ctrl = sims.bind("ctrl")
    time = sims.bind("time")
    sensordata = sims.bind("sensordata")
    print(f"qpos {qpos.shape} writable={qpos.flags.writeable}")
    print(f"sensordata {sensordata.shape} writable={sensordata.flags.writeable}")

    # Reset every simulation to the 'down' keyframe (and run mj_forward).
    sims.reset(keyframe=model.key("down").id)

    # Write different inputs per simulation with ordinary numpy indexing.
    qvel[:, 1] = np.linspace(-1.0, 1.0, nsim)  # different initial pole speed
    ctrl[:, 0] = np.linspace(-0.5, 0.5, nsim)  # different constant push

    # Advance 1 s (100 substeps of 0.01 s) for all simulations at once.
    # The GIL is released, so other Python threads keep running meanwhile.
    sims.step(nstep=100)

    np.set_printoptions(precision=4, suppress=True)
    print(f"\ntime      = {time}")
    print(f"cart pos  = {qpos[:, 0]}")
    print(f"pole angle= {qpos[:, 1]}")

    # As with mj_step, derived fields (sensors etc.) describe the state
    # *before* the last substep. Ask for the position/velocity stages at the
    # new state if the observation must match qpos exactly: either
    # forward(stage=...) after the fact, or step(..., stage=mjSTAGE_VEL), which
    # costs nothing extra in a persistent batch.
    print(f"\nsensor cart_pos (before last substep) = {sensordata[:3, 0]}")
    sims.forward(stage=mujoco.mjtStage.mjSTAGE_VEL)
    print(f"sensor cart_pos (after forward VEL)   = {sensordata[:3, 0]}")
    print(f"qpos[:, 0]                             = {qpos[:3, 0]}")

    # Named views mirror MjData's named access.
    hinge = sims.joint("hinge")
    print(f"\njoint('hinge').qpos shape = {hinge.qpos.shape}")

    # Select a subset of simulations with ids, e.g. to reset finished episodes.
    sims.reset(ids=[0, 3], keyframe=model.key("down").id)
    print(f"after partial reset, time = {time}")

    # get_data() copies one simulation into a regular MjData (for rendering,
    # debugging, or calling any mj_* function).
    data3 = sims.get_data(3)
    print(f"sim 3 as MjData: qpos={data3.qpos}, time={data3.time}")


if __name__ == "__main__":
    main()
