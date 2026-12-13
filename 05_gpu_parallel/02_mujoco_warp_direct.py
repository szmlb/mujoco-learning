"""MuJoCo Warp direct API (mujoco.mjx.third_party.mujoco_warp) vs MJX-Warp.

Compares the vendored MuJoCo Warp Python API (mutable wp.array, explicit
nworld, optional CUDA graph capture via wp.ScopedCapture) with MJX's
functional PyTree wrapper (impl='warp', jax.vmap + jax.lax.scan).

Run from the repository root:
    conda run -n ai python 05_gpu_parallel/02_mujoco_warp_direct.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx.third_party.mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco import mjx

from common.paths import model_path

NWORLD = 1024
NSTEP = 200
REPEATS = 5


def init_arrays(m: mujoco.MjModel, nworld: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate identical initial states and constant controls across backends."""
    d_ref = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d_ref, m.key("down").id)
    qpos0 = np.tile(d_ref.qpos, (nworld, 1)).astype(np.float32)
    qpos0[:, 0] = np.linspace(-0.2, 0.2, nworld, dtype=np.float32)
    qpos0[:, 1] += np.linspace(-0.3, 0.3, nworld, dtype=np.float32)
    qvel0 = np.zeros((nworld, m.nv), dtype=np.float32)
    qvel0[:, 1] = np.linspace(-0.5, 0.5, nworld, dtype=np.float32)
    ctrl0 = np.linspace(-0.4, 0.4, nworld, dtype=np.float32)[:, None]
    return qpos0, qvel0, ctrl0


def reset_warp_data(
    m: mujoco.MjModel,
    mw: mjw.Model,
    dw: mjw.Data,
    qpos0: np.ndarray,
    qvel0: np.ndarray,
    ctrl0: np.ndarray,
) -> None:
    """Reset Warp Data in-place and upload initial state/control arrays."""
    mjw.reset_data(mw, dw)
    wp.copy(dw.qpos, wp.array(qpos0, dtype=wp.float32, device="cuda:0"))
    wp.copy(dw.qvel, wp.array(qvel0, dtype=wp.float32, device="cuda:0"))
    wp.copy(dw.ctrl, wp.array(ctrl0, dtype=wp.float32, device="cuda:0"))
    wp.synchronize()


def main() -> None:
    wp.init()
    m = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    qpos0, qvel0, ctrl0 = init_arrays(m, NWORLD)

    # --- 1. Inspect API differences ---
    mw = mjw.put_model(m)
    dw = mjw.make_data(m, nworld=NWORLD, nconmax=0, njmax=4)

    mx_warp = mjx.put_model(m, impl="warp")
    dx_warp0 = jax.vmap(
        lambda qp, qv, u: mjx.make_data(
            m, impl="warp", naconmax=0, njmax=4
        ).replace(qpos=qp, qvel=qv, ctrl=u)
    )(jnp.asarray(qpos0), jnp.asarray(qvel0), jnp.asarray(ctrl0))

    print("=== API comparison (cartpole.xml, nworld=1024) ===")
    print(f"mjw.Model type : {type(mw).__module__}.{type(mw).__name__}")
    print(f"mjw.Data  type : {type(dw).__module__}.{type(dw).__name__}")
    print(f"dw.qpos   type : {type(dw.qpos)}, shape={dw.qpos.shape}, dtype={dw.qpos.dtype}")
    print(f"mjx.Model type : {type(mx_warp).__module__}.{type(mx_warp).__name__}")
    print(f"mjx.Data  type : {type(dx_warp0).__module__}.{type(dx_warp0).__name__}")
    print(f"dx.qpos   type : {type(dx_warp0.qpos)}, shape={dx_warp0.qpos.shape}, dtype={dx_warp0.qpos.dtype}")

    # --- 2a. Direct MuJoCo Warp: eager kernel launches from Python ---
    reset_warp_data(m, mw, dw, qpos0, qvel0, ctrl0)
    mjw.step(mw, dw)  # warm up / JIT compile Warp kernels
    wp.synchronize()

    eager_times = []
    for _ in range(REPEATS):
        reset_warp_data(m, mw, dw, qpos0, qvel0, ctrl0)
        t0 = time.perf_counter()
        for _ in range(NSTEP):
            mjw.step(mw, dw)
        wp.synchronize()
        eager_times.append(time.perf_counter() - t0)
    qpos_eager = dw.qpos.numpy().copy()

    # --- 2b. Direct MuJoCo Warp: CUDA graph of 1 step, launched NSTEP times ---
    reset_warp_data(m, mw, dw, qpos0, qvel0, ctrl0)
    with wp.ScopedCapture() as cap_step:
        mjw.step(mw, dw)
    graph_step = cap_step.graph
    wp.capture_launch(graph_step)  # warm up
    wp.synchronize()

    graph_step_times = []
    for _ in range(REPEATS):
        reset_warp_data(m, mw, dw, qpos0, qvel0, ctrl0)
        t0 = time.perf_counter()
        for _ in range(NSTEP):
            wp.capture_launch(graph_step)
        wp.synchronize()
        graph_step_times.append(time.perf_counter() - t0)
    qpos_graph_step = dw.qpos.numpy().copy()

    # --- 2c. Direct MuJoCo Warp: CUDA graph of full NSTEP rollout ---
    reset_warp_data(m, mw, dw, qpos0, qvel0, ctrl0)
    with wp.ScopedCapture() as cap_rollout:
        for _ in range(NSTEP):
            mjw.step(mw, dw)
    graph_rollout = cap_rollout.graph
    wp.capture_launch(graph_rollout)  # warm up
    wp.synchronize()

    graph_rollout_times = []
    for _ in range(REPEATS):
        reset_warp_data(m, mw, dw, qpos0, qvel0, ctrl0)
        t0 = time.perf_counter()
        wp.capture_launch(graph_rollout)
        wp.synchronize()
        graph_rollout_times.append(time.perf_counter() - t0)
    qpos_graph_rollout = dw.qpos.numpy().copy()

    # Demonstrate mjw.get_data_into for a single world.
    d_host = mujoco.MjData(m)
    mjw.get_data_into(d_host, m, dw, world_id=0)

    # --- 3. MJX-Warp: jax.jit + jax.lax.scan + jax.vmap ---
    vmap_step = jax.vmap(mjx.step, in_axes=(None, 0))

    @jax.jit
    def mjx_rollout(mx: mjx.Model, dx: mjx.Data) -> mjx.Data:
        def body(d: mjx.Data, _: None) -> tuple[mjx.Data, None]:
            return vmap_step(mx, d), None

        dx_end, _ = jax.lax.scan(body, dx, None, length=NSTEP)
        return dx_end

    # Warm up (compile XLA + Warp FFI graph).
    dx_end = mjx_rollout(mx_warp, dx_warp0)
    jax.block_until_ready(dx_end.qpos)

    mjx_times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        dx_end = mjx_rollout(mx_warp, dx_warp0)
        jax.block_until_ready(dx_end.qpos)
        mjx_times.append(time.perf_counter() - t0)
    qpos_mjx = np.asarray(dx_end.qpos)

    # --- 4. Report timing and numerical consistency ---
    total_steps = NWORLD * NSTEP
    print(f"\n=== Timing (nworld={NWORLD}, nstep={NSTEP}, median of {REPEATS}) ===")
    for label, times in [
        ("mjw direct (eager, Python loop)", eager_times),
        ("mjw direct (1-step graph x NSTEP)", graph_step_times),
        ("mjw direct (NSTEP-step graph)", graph_rollout_times),
        ("MJX-Warp   (jit + lax.scan)", mjx_times),
    ]:
        med = float(np.median(times))
        print(f"{label:<36} {med * 1e3:8.2f} ms  ({total_steps / med:12,.0f} steps/s)")

    print("\n=== Consistency (max |qpos diff|) ===")
    print(f"eager vs 1-step graph    : {np.max(np.abs(qpos_eager - qpos_graph_step)):.3e}")
    print(f"eager vs NSTEP-step graph: {np.max(np.abs(qpos_eager - qpos_graph_rollout)):.3e}")
    print(f"eager vs MJX-Warp        : {np.max(np.abs(qpos_eager - qpos_mjx)):.3e}")
    print(f"world 0 via get_data_into: qpos={d_host.qpos}")


if __name__ == "__main__":
    main()
