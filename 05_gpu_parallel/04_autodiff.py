"""Differentiable physics with MJX-JAX: open-loop pendulum swing-up via jax.grad.

Optimizes an open-loop torque sequence through jax.lax.scan(mjx.step) using
optax.adam so that a hanging pendulum (theta=0) swings up to upright
(theta=+/-pi, thetadot=0) despite torque limit |tau| <= 5 N m (< mgl = 9.81 N m).
Verifies jax.grad against central finite differences and demonstrates why
impl='warp' cannot be differentiated with jax.grad.

Run from the repository root:
    conda run -n ai python 05_gpu_parallel/04_autodiff.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import optax
import warp as wp
from mujoco import mjx

from common.paths import media_path, model_path, output_path

DT = 0.01
NSTEP = 230  # 2.30 s horizon
MAX_TORQUE = 5.0
ADAM_STEPS = 300
LR = 0.1
FD_EPS = 5e-3


def build_swingup_problem():
    """Set up pendulum.xml on MJX-JAX and return (model, loss_fn, eval_trajectory)."""
    m = mujoco.MjModel.from_xml_path(model_path("pendulum.xml"))
    # Use dt=0.01 s (230 steps = 2.30 s) so reverse-mode AD over the full
    # horizon runs quickly while remaining accurate under RK4.
    m.opt.timestep = DT
    mx = mjx.put_model(m, impl="jax")
    dx0 = mjx.make_data(mx)

    def loss_fn(u_raw: jax.Array) -> jax.Array:
        ctrl_seq = MAX_TORQUE * jnp.tanh(u_raw)

        def step_body(d: mjx.Data, u: jax.Array) -> tuple[mjx.Data, None]:
            return mjx.step(mx, d.replace(ctrl=u)), None

        dx_end, _ = jax.lax.scan(step_body, dx0, ctrl_seq)
        theta, thetadot = dx_end.qpos[0], dx_end.qvel[0]
        # In pendulum.xml, theta=0 is hanging down (z=-1) and theta=+/-pi is up.
        loss_pos = 1.0 + jnp.cos(theta)
        loss_vel = 0.02 * thetadot**2
        loss_ctrl = 1e-4 * jnp.mean(ctrl_seq**2)
        return loss_pos + loss_vel + loss_ctrl

    @jax.jit
    def eval_trajectory(u_raw: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        ctrl_seq = MAX_TORQUE * jnp.tanh(u_raw)

        def step_body(
            d: mjx.Data, u: jax.Array
        ) -> tuple[mjx.Data, tuple[jax.Array, jax.Array, jax.Array]]:
            d_next = mjx.step(mx, d.replace(ctrl=u))
            return d_next, (d_next.qpos[0], d_next.qvel[0], u[0])

        _, (thetas, thetadots, ctrls) = jax.lax.scan(step_body, dx0, ctrl_seq)
        return thetas, thetadots, ctrls

    return m, loss_fn, eval_trajectory


def optimize_swingup(
    snapshot_iters: tuple[int, ...] = (), verbose: bool = True
) -> dict:
    """Run Adam trajectory optimization and return trajectory, loss history, and snapshots."""
    wp.config.quiet = True
    m, loss_fn, eval_trajectory = build_swingup_problem()

    # Start slightly away from 0 to avoid the exact saddle point at theta=0.
    params = 0.3 * jnp.sin(jnp.linspace(0.0, 2.0 * jnp.pi, NSTEP))[:, None]
    optimizer = optax.adam(LR)
    opt_state = optimizer.init(params)

    @jax.jit
    def update(
        p: jax.Array, state: optax.OptState
    ) -> tuple[jax.Array, optax.OptState, jax.Array, jax.Array]:
        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, state = optimizer.update(grads, state)
        p = optax.apply_updates(p, updates)
        return p, state, loss, jnp.linalg.norm(grads)

    snap_set = set(snapshot_iters)
    snapshots: dict[int, tuple[float, np.ndarray]] = {}
    loss_hist = []
    t0 = time.perf_counter()
    for it in range(ADAM_STEPS + 1):
        prev_params = params
        params, opt_state, loss_val, grad_norm = update(params, opt_state)
        if it in snap_set:
            # iter 0 records the initial trajectory (matching loss_val); later iters record updated params.
            snap_p = prev_params if it == 0 else params
            th, _, _ = eval_trajectory(snap_p)
            snap_loss = float(loss_val) if it == 0 else float(loss_fn(snap_p))
            snapshots[it] = (snap_loss, np.asarray(th))
        if verbose:
            if it == 0:
                jax.block_until_ready(loss_val)
                t_first = time.perf_counter() - t0
                print(
                    f"  iter {it:3d}: loss={float(loss_val):.6f}, "
                    f"|grad|={float(grad_norm):.4f} (incl. JIT {t_first:.2f}s)"
                )
            elif it % 50 == 0:
                print(
                    f"  iter {it:3d}: loss={float(loss_val):.6f}, "
                    f"|grad|={float(grad_norm):.4f}"
                )
        loss_hist.append(float(loss_val))
    jax.block_until_ready(params)
    wall_s = time.perf_counter() - t0

    thetas, thetadots, ctrls = eval_trajectory(params)
    return {
        "model": m,
        "loss_hist": loss_hist,
        "thetas": np.asarray(thetas),
        "thetadots": np.asarray(thetadots),
        "ctrls": np.asarray(ctrls),
        "snapshots": snapshots,
        "wall_s": wall_s,
    }


def main() -> None:
    wp.config.quiet = True

    m, loss_fn, _ = build_swingup_problem()
    loss_jit = jax.jit(loss_fn)
    vg_jit = jax.jit(jax.value_and_grad(loss_fn))

    # --- 1. Gradient check against central finite differences ---
    u_check = 0.6 * jnp.sin(jnp.linspace(0.0, 2.0 * jnp.pi, NSTEP))[:, None]
    val_check, grad_check = vg_jit(u_check)
    jax.block_until_ready(grad_check)

    check_indices = [25, 75, 150]
    print("=== Gradient check: jax.grad vs central finite differences ===")
    rel_errors = []
    for idx in check_indices:
        e_vec = jnp.zeros_like(u_check).at[idx, 0].set(FD_EPS)
        f_plus = float(loss_jit(u_check + e_vec))
        f_minus = float(loss_jit(u_check - e_vec))
        fd = (f_plus - f_minus) / (2.0 * FD_EPS)
        ad = float(grad_check[idx, 0])
        rel = abs(ad - fd) / (abs(ad) + 1e-12)
        rel_errors.append(rel)
        print(
            f"  step {idx:3d}: jax.grad={ad:+.6f}, central_FD={fd:+.6f}, rel_err={rel:.3e}"
        )
    print(f"Max relative error across checked steps: {max(rel_errors):.3e}")

    # --- 2. Trajectory optimization with optax.adam ---
    print(f"\n=== Optimizing {NSTEP}-step swing-up ({NSTEP * DT:.2f} s) with optax.adam ===")
    res = optimize_swingup(verbose=True)
    loss_hist = res["loss_hist"]
    thetas_np = res["thetas"]
    thetadots_np = res["thetadots"]
    ctrls_np = res["ctrls"]
    print(f"Total optimization wall time: {res['wall_s']:.2f} s")
    print(
        f"Terminal state: theta={thetas_np[-1]:.4f} rad "
        f"(cos(theta)={np.cos(thetas_np[-1]):.5f}), "
        f"thetadot={thetadots_np[-1]:.4f} rad/s"
    )

    # --- 3. Plot optimization progress and resulting trajectory ---
    t_axis = np.arange(1, NSTEP + 1) * DT
    fig, axes = plt.subplots(3, 1, figsize=(8, 7))
    axes[0].plot(loss_hist, color="tab:blue", linewidth=1.8)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Adam iteration")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("MJX-JAX Trajectory Optimization (Pendulum Swing-Up)")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.4)

    axes[1].plot(t_axis, thetas_np, color="tab:orange", label="theta [rad]")
    axes[1].axhline(np.pi, color="tab:gray", linestyle=":", label="+/- pi (upright)")
    axes[1].axhline(-np.pi, color="tab:gray", linestyle=":")
    axes[1].set_ylabel("Angle [rad]")
    axes[1].legend(loc="best")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].plot(t_axis, ctrls_np, color="tab:green", label="torque [N m]")
    axes[2].set_xlabel("Time [s]")
    axes[2].set_ylabel("Torque [N m]")
    axes[2].set_ylim(-MAX_TORQUE * 1.1, MAX_TORQUE * 1.1)
    axes[2].legend(loc="best")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_plot = output_path("05_gpu_parallel/autodiff_pendulum.png")
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=150)
    shutil.copy2(out_plot, media_path("05_gpu_parallel", "autodiff_pendulum.png"))
    print(f"Saved plot: {out_plot}")

    # --- 4. Demonstrate why MJX-Warp cannot be differentiated with jax.grad ---
    mx_warp = mjx.put_model(m, impl="warp")
    dx_warp0 = mjx.make_data(m, impl="warp", naconmax=0, njmax=0)
    print("\n=== Attempting jax.grad with impl='warp' ===")
    try:
        jax.grad(lambda u: mjx.step(mx_warp, dx_warp0.replace(ctrl=u)).qpos[0])(
            jnp.array([0.5], dtype=jnp.float32)
        )
    except Exception as exc:
        print(f"Expected failure ({type(exc).__name__}): {exc}")

    # --- 5. Pitfall: constraints (e.g. joint limits) trigger lax.while_loop ---
    m_cp = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    mx_cp = mjx.put_model(m_cp, impl="jax")
    dx_cp = mjx.make_data(mx_cp)
    print("\n=== Attempting reverse-mode jax.grad with constraints (cartpole.xml) ===")
    try:
        jax.grad(lambda u: mjx.step(mx_cp, dx_cp.replace(ctrl=u)).qpos[1])(
            jnp.array([0.5], dtype=jnp.float32)
        )
    except Exception as exc:
        print(f"Expected failure ({type(exc).__name__}): {str(exc).splitlines()[0]}")


if __name__ == "__main__":
    main()
