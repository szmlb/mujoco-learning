"""MJX basics: MJX-JAX (impl='jax') and MJX-Warp (impl='warp') with jax.vmap/jit.

Demonstrates put_model, make_data, put_data, get_data, the immutable PyTree
(.replace) style, and compares batched rollouts on GPU against CPU mj_step.

Run from the repository root:
    conda run -n ai python 05_gpu_parallel/01_mjx_basics.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import warp as wp
from mujoco import mjx

from common.paths import model_path

NWORLD = 8
NSTEP = 100


def step_cpu(
    m: mujoco.MjModel,
    qpos0: np.ndarray,
    qvel0: np.ndarray,
    ctrl: np.ndarray,
    nstep: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out each world on CPU in float64 using mujoco.mj_step."""
    nworld = qpos0.shape[0]
    qpos_out = np.zeros_like(qpos0)
    qvel_out = np.zeros_like(qvel0)
    for i in range(nworld):
        d = mujoco.MjData(m)
        d.qpos[:] = qpos0[i]
        d.qvel[:] = qvel0[i]
        d.ctrl[:] = ctrl[i]
        mujoco.mj_step(m, d, nstep=nstep)
        qpos_out[i] = d.qpos
        qvel_out[i] = d.qvel
    return qpos_out, qvel_out


def rollout_mjx(
    mx: mjx.Model,
    dx_init: mjx.Data,
    nstep: int,
) -> mjx.Data:
    """Step a batched mjx.Data for nstep steps using jax.lax.scan + jax.vmap."""
    vmap_step = jax.vmap(mjx.step, in_axes=(None, 0))

    def body(dx: mjx.Data, _: None) -> tuple[mjx.Data, None]:
        return vmap_step(mx, dx), None

    dx_final, _ = jax.lax.scan(body, dx_init, None, length=nstep)
    return dx_final


def rollout_mjx_qpos(
    mx: mjx.Model,
    dx_init: mjx.Data,
    nstep: int,
) -> jax.Array:
    """Step a batched mjx.Data for nstep steps and return qpos of shape (nstep, nworld, nq)."""
    vmap_step = jax.vmap(mjx.step, in_axes=(None, 0))

    def body(dx: mjx.Data, _: None) -> tuple[mjx.Data, jax.Array]:
        dx_next = vmap_step(mx, dx)
        return dx_next, dx_next.qpos

    _, qpos_traj = jax.lax.scan(body, dx_init, None, length=nstep)
    return qpos_traj


def main() -> None:
    wp.config.quiet = True

    print(f"JAX {jax.__version__}, devices: {jax.devices()}")
    print(f"MuJoCo {mujoco.__version__}, Warp {wp.__version__}")

    m = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))

    # 1. put_model: place MjModel on the GPU with either 'jax' or 'warp' impl.
    mx_jax = mjx.put_model(m, impl="jax")
    mx_warp = mjx.put_model(m, impl="warp")
    print(f"\nmx_jax.impl={mx_jax.impl}, mx_warp.impl={mx_warp.impl}")

    # 2. Immutable PyTree style: make_data / put_data + .replace().
    # Notice: for impl='warp', make_data/put_data requires the host MjModel `m`
    # (not `mx_warp`) and explicit capacity bounds `naconmax` and `njmax`.
    d_host = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d_host, m.key("down").id)
    d_jax_single = mjx.put_data(m, d_host, impl="jax")
    d_jax_replaced = d_jax_single.replace(qvel=jnp.array([0.5, -0.5]))
    print(
        "PyTree immutability check: "
        f"original qvel={np.asarray(d_jax_single.qvel)}, "
        f"replaced qvel={np.asarray(d_jax_replaced.qvel)}"
    )

    # 3. Initial states and controls for NWORLD=8 parallel worlds.
    qpos0 = np.tile(d_host.qpos, (NWORLD, 1))
    qpos0[:, 0] = np.linspace(-0.3, 0.3, NWORLD)
    qpos0[:, 1] += np.linspace(-0.4, 0.4, NWORLD)
    qvel0 = np.zeros((NWORLD, m.nv))
    qvel0[:, 1] = np.linspace(-1.0, 1.0, NWORLD)
    ctrl0 = np.linspace(-0.6, 0.6, NWORLD)[:, None]

    # Batch over initial states with jax.vmap.
    # For cartpole.xml: contype=0, conaffinity=0 (no contacts), slider has limit
    # constraints so njmax=4 per world is ample and naconmax=0 suffices.
    qpos0_j = jnp.asarray(qpos0, dtype=jnp.float32)
    qvel0_j = jnp.asarray(qvel0, dtype=jnp.float32)
    ctrl0_j = jnp.asarray(ctrl0, dtype=jnp.float32)

    dx_jax0 = jax.vmap(
        lambda qp, qv, u: mjx.make_data(mx_jax).replace(qpos=qp, qvel=qv, ctrl=u)
    )(qpos0_j, qvel0_j, ctrl0_j)

    dx_warp0 = jax.vmap(
        lambda qp, qv, u: mjx.make_data(
            m, impl="warp", naconmax=0, njmax=4
        ).replace(qpos=qp, qvel=qv, ctrl=u)
    )(qpos0_j, qvel0_j, ctrl0_j)

    print(
        f"Batched qpos shapes: jax={dx_jax0.qpos.shape}, warp={dx_warp0.qpos.shape}"
    )

    # 4. JIT-compile and run NSTEP=100 steps for both MJX implementations.
    run_jax = jax.jit(lambda mx, dx: rollout_mjx(mx, dx, NSTEP))
    run_warp = jax.jit(lambda mx, dx: rollout_mjx(mx, dx, NSTEP))

    dx_jax_end = run_jax(mx_jax, dx_jax0)
    dx_warp_end = run_warp(mx_warp, dx_warp0)
    jax.block_until_ready(dx_jax_end.qpos)
    jax.block_until_ready(dx_warp_end.qpos)

    # 5. Compare against CPU float64 mujoco.mj_step.
    qpos_cpu, qvel_cpu = step_cpu(m, qpos0, qvel0, ctrl0, NSTEP)
    qpos_jax = np.asarray(dx_jax_end.qpos)
    qvel_jax = np.asarray(dx_jax_end.qvel)
    qpos_warp = np.asarray(dx_warp_end.qpos)
    qvel_warp = np.asarray(dx_warp_end.qvel)

    diff_jax_qpos = np.max(np.abs(qpos_jax - qpos_cpu))
    diff_warp_qpos = np.max(np.abs(qpos_warp - qpos_cpu))
    diff_jw_qpos = np.max(np.abs(qpos_jax - qpos_warp))

    diff_jax_qvel = np.max(np.abs(qvel_jax - qvel_cpu))
    diff_warp_qvel = np.max(np.abs(qvel_warp - qvel_cpu))
    diff_jw_qvel = np.max(np.abs(qvel_jax - qvel_warp))

    print(f"\nAfter {NSTEP} steps ({NSTEP * m.opt.timestep:.2f} s), nworld={NWORLD}:")
    print(f"  max |qpos_jax  - qpos_cpu | = {diff_jax_qpos:.3e}  (qvel: {diff_jax_qvel:.3e})")
    print(f"  max |qpos_warp - qpos_cpu | = {diff_warp_qpos:.3e}  (qvel: {diff_warp_qvel:.3e})")
    print(f"  max |qpos_jax  - qpos_warp| = {diff_jw_qpos:.3e}  (qvel: {diff_jw_qvel:.3e})")

    # 6. get_data: convert batched mjx.Data back to a list of CPU MjData.
    host_datas_jax = mjx.get_data(m, dx_jax_end)
    host_datas_warp = mjx.get_data(m, dx_warp_end)
    print(
        f"\nget_data returned {len(host_datas_jax)} MjData objects (jax) "
        f"and {len(host_datas_warp)} MjData objects (warp)."
    )
    print(f"  world 0 qpos (CPU) : {qpos_cpu[0]}")
    print(f"  world 0 qpos (JAX) : {host_datas_jax[0].qpos}")
    print(f"  world 0 qpos (Warp): {host_datas_warp[0].qpos}")


if __name__ == "__main__":
    main()
