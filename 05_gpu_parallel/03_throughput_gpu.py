"""Throughput benchmark: CPU mujoco.batch vs MJX-JAX vs MJX-Warp.

Measures simulation steps/s across nworld = [1, 16, 64, 256, 1024, 4096, 16384]
for cartpole.xml and box_pile.xml. Excludes JIT compile time (warmup first),
uses jax.lax.scan + jax.block_until_ready, reports the median of repetitions,
checks contact overflow on box_pile.xml, and saves a CSV and log-log plot to
outputs/05_gpu_parallel/.

Run from the repository root:
    conda run -n ai python 05_gpu_parallel/03_throughput_gpu.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import csv
import gc
import json
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import warp as wp
from mujoco import batch, mjx

import shutil
from common.paths import media_path, model_path, output_path

NWORLDS = [1, 16, 64, 256, 1024, 4096, 16384]
NSTEP = 200
REPEATS = 3

# Model specs: (filename, ncon_per_world_alloc, njmax_per_world)
MODELS = [
    ("cartpole.xml", 0, 4),
    ("box_pile.xml", 300, 1200),
]


def cpu_reference_contacts(m: mujoco.MjModel, nstep: int) -> tuple[int, int, int]:
    """Return (final_ncon, max_ncon, max_nefc) over nstep CPU mj_step calls."""
    d = mujoco.MjData(m)
    max_ncon = 0
    max_nefc = 0
    for _ in range(nstep):
        mujoco.mj_step(m, d)
        max_ncon = max(max_ncon, int(d.ncon))
        max_nefc = max(max_nefc, int(d.nefc))
    return int(d.ncon), max_ncon, max_nefc


def bench_cpu_batch(
    m: mujoco.MjModel, nworld: int, nstep: int, nthread: int
) -> float:
    """Measure median seconds for nstep steps on CPU mujoco.batch."""
    sims = batch.Batch(m, nsim=nworld, nthread=nthread)
    sims.reset()
    sims.step(nstep=nstep)  # warmup
    times = []
    for _ in range(REPEATS):
        sims.reset()
        t0 = time.perf_counter()
        sims.step(nstep=nstep)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def make_mjx_rollout_fn(nstep: int):
    """Build a JIT-compiled lax.scan rollout function for batched mjx.step."""
    vmap_step = jax.vmap(mjx.step, in_axes=(None, 0))

    @jax.jit
    def rollout(mx: mjx.Model, dx: mjx.Data) -> mjx.Data:
        def body(d: mjx.Data, _: None) -> tuple[mjx.Data, None]:
            return vmap_step(mx, d), None

        dx_end, _ = jax.lax.scan(body, dx, None, length=nstep)
        return dx_end

    return rollout


def bench_mjx(
    m: mujoco.MjModel,
    impl: str,
    nworld: int,
    nstep: int,
    ncon_per_world: int,
    njmax: int,
    cpu_final_ncon: int,
) -> tuple[float, float, float]:
    """Run MJX (jax or warp) and return (median_run_s, jit_s, avg_ncon_per_world)."""
    mx = mjx.put_model(m, impl=impl)
    if impl == "jax":
        dx0 = jax.vmap(lambda _: mjx.make_data(mx))(jnp.arange(nworld))
    else:
        naconmax = max(1, ncon_per_world * nworld)
        dx0 = jax.vmap(
            lambda _: mjx.make_data(
                m, impl="warp", naconmax=naconmax, njmax=njmax
            )
        )(jnp.arange(nworld))

    rollout_fn = make_mjx_rollout_fn(nstep)

    # Warmup (includes XLA compilation / Warp graph capture).
    t0 = time.perf_counter()
    out = rollout_fn(mx, dx0)
    jax.block_until_ready(out.qpos)
    jit_s = time.perf_counter() - t0

    # Check contacts / overflow on contact-rich scenes.
    avg_ncon = 0.0
    if impl == "warp":
        overflow = int(out._impl.overflow[0])
        total_nacon = int(out._impl.nacon[0])
        avg_ncon = total_nacon / nworld
        if overflow != 0:
            warnings.warn(
                f"MJX-Warp overflow={overflow} at nworld={nworld} "
                f"(nacon={total_nacon}, naconmax={ncon_per_world * nworld}, njmax={njmax})"
            )
        if cpu_final_ncon > 0 and avg_ncon < 0.8 * cpu_final_ncon:
            warnings.warn(
                f"MJX-Warp contacts may be dropped: avg_ncon={avg_ncon:.1f} vs CPU={cpu_final_ncon}"
            )
    elif cpu_final_ncon > 0:
        active = int((out._impl.contact.dist[0] < 0).sum())
        avg_ncon = float(active)
        if active < 0.8 * cpu_final_ncon:
            warnings.warn(
                f"MJX-JAX active contacts={active} < CPU={cpu_final_ncon}"
            )

    # Timed runs (all start from dx0 so contact evolution is identical).
    times = []
    for _ in range(REPEATS):
        del out
        t0 = time.perf_counter()
        out = rollout_fn(mx, dx0)
        jax.block_until_ready(out.qpos)
        times.append(time.perf_counter() - t0)

    del dx0, out, rollout_fn, mx
    gc.collect()
    return float(np.median(times)), jit_s, avg_ncon


def find_breakeven(
    rows: list[dict], model_name: str, gpu_impl: str
) -> tuple[int | None, float | None]:
    """Return (first_tested_nworld, log_interpolated_nworld) where GPU > CPU."""
    cpu_map = {
        r["nworld"]: r["steps_per_s"]
        for r in rows
        if r["model"] == model_name and r["backend"] == "cpu_batch" and r["status"] == "ok"
    }
    gpu_rows = [
        r
        for r in rows
        if r["model"] == model_name and r["backend"] == gpu_impl and r["status"] == "ok"
    ]
    gpu_rows.sort(key=lambda r: r["nworld"])

    prev = None
    for r in gpu_rows:
        nw = r["nworld"]
        if nw not in cpu_map:
            continue
        g_sps = r["steps_per_s"]
        c_sps = cpu_map[nw]
        if g_sps > c_sps:
            interp = float(nw)
            if prev is not None:
                nw0, g0, c0 = prev
                d0 = math.log10(g0) - math.log10(c0)
                d1 = math.log10(g_sps) - math.log10(c_sps)
                if d1 != d0:
                    frac = -d0 / (d1 - d0)
                    interp = 10 ** (
                        math.log10(nw0) + frac * (math.log10(nw) - math.log10(nw0))
                    )
            return nw, interp
        prev = (nw, g_sps, c_sps)
    return None, None


def save_csv(rows: list[dict], path: Path) -> None:
    """Write benchmark results to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "backend",
        "nworld",
        "nstep",
        "median_s",
        "jit_s",
        "steps_per_s",
        "avg_ncon",
        "status",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_plot(rows: list[dict], path: Path) -> None:
    """Generate a log-log throughput plot comparing CPU batch, MJX-JAX, and MJX-Warp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    styles = {
        "cpu_batch": ("CPU mujoco.batch", "o-", "tab:gray"),
        "mjx_jax": ("MJX-JAX (GPU)", "s-", "tab:blue"),
        "mjx_warp": ("MJX-Warp (GPU)", "^-", "tab:orange"),
    }

    for ax, (fname, _, _) in zip(axes, MODELS):
        for backend, (label, marker, color) in styles.items():
            pts = [
                r
                for r in rows
                if r["model"] == fname and r["backend"] == backend and r["status"] == "ok"
            ]
            pts.sort(key=lambda r: r["nworld"])
            if not pts:
                continue
            xs = [r["nworld"] for r in pts]
            ys = [r["steps_per_s"] for r in pts]
            ax.loglog(xs, ys, marker, color=color, label=label, linewidth=2, markersize=6)

        ax.set_title(fname)
        ax.set_xlabel("nworld (parallel environments)")
        ax.set_xticks(NWORLDS)
        ax.set_xticklabels([str(n) for n in NWORLDS], rotation=30)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend()

    axes[0].set_ylabel("Throughput [steps / s]")
    fig.suptitle("CPU mujoco.batch vs MJX-JAX vs MJX-Warp (RTX 5070 / i7-14700F)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


ROWS_PREFIX = "ROWS_JSON:"


def worker(fname: str, impl: str, cpu_final_ncon: int) -> None:
    """Run the nworld sweep of one (model, impl) pair and print its rows as JSON."""
    wp.config.quiet = True
    backend_name = f"mjx_{impl}"
    _, ncon_per_w, njmax = next(spec for spec in MODELS if spec[0] == fname)
    m = mujoco.MjModel.from_xml_path(model_path(fname))
    rows: list[dict] = []
    for nw in NWORLDS:
        try:
            med_s, jit_s, avg_ncon = bench_mjx(
                m, impl, nw, NSTEP, ncon_per_w, njmax, cpu_final_ncon
            )
            sps = (nw * NSTEP) / med_s
            ncon_info = f"  avg_ncon={avg_ncon:.1f}" if cpu_final_ncon > 0 else ""
            print(
                f"  {backend_name:<9} nw={nw:<5}  {med_s*1e3:9.2f} ms  "
                f"{sps:13,.0f} steps/s  (jit={jit_s:.2f}s){ncon_info}",
                flush=True,
            )
            rows.append({
                "model": fname,
                "backend": backend_name,
                "nworld": nw,
                "nstep": NSTEP,
                "median_s": f"{med_s:.6f}",
                "jit_s": f"{jit_s:.3f}",
                "steps_per_s": sps,
                "avg_ncon": float(avg_ncon),
                "status": "ok",
            })
        except Exception as exc:
            msg = str(exc).splitlines()[0][:120]
            print(f"  {backend_name:<9} nw={nw:<5}  STOPPED ({type(exc).__name__}: {msg})", flush=True)
            rows.append({
                "model": fname,
                "backend": backend_name,
                "nworld": nw,
                "nstep": NSTEP,
                "median_s": "",
                "jit_s": "",
                "steps_per_s": 0.0,
                "avg_ncon": 0.0,
                "status": f"oom:{type(exc).__name__}",
            })
            break
    print(ROWS_PREFIX + json.dumps(rows), flush=True)


def main() -> None:
    wp.config.quiet = True
    nthread = os.cpu_count() or 1
    print(f"CPU threads: {nthread}, GPU devices: {jax.devices()}")
    print(f"nstep={NSTEP}, repeats={REPEATS}, nworlds={NWORLDS}")

    rows: list[dict] = []

    for fname, ncon_per_w, njmax in MODELS:
        m = mujoco.MjModel.from_xml_path(model_path(fname))
        cpu_final_ncon, cpu_max_ncon, cpu_max_nefc = cpu_reference_contacts(m, NSTEP)
        print(
            f"\n=== {fname} (nq={m.nq}, nv={m.nv}, CPU final ncon={cpu_final_ncon}, "
            f"max ncon={cpu_max_ncon}, max nefc={cpu_max_nefc}) ==="
        )

        # 1. CPU mujoco.batch
        for nw in NWORLDS:
            med_s = bench_cpu_batch(m, nw, NSTEP, nthread)
            sps = (nw * NSTEP) / med_s
            print(f"  cpu_batch nw={nw:<5}  {med_s*1e3:9.2f} ms  {sps:13,.0f} steps/s")
            rows.append({
                "model": fname,
                "backend": "cpu_batch",
                "nworld": nw,
                "nstep": NSTEP,
                "median_s": f"{med_s:.6f}",
                "jit_s": "0.000000",
                "steps_per_s": sps,
                "avg_ncon": cpu_final_ncon,
                "status": "ok",
            })

        # 2. GPU MJX-JAX and MJX-Warp. Each (model, impl) sweep runs in its own
        # child process: after an OOM, JAX and Warp keep GPU memory reserved in
        # the process, and the next sweep would then run out of memory early.
        for impl, backend_name in [("jax", "mjx_jax"), ("warp", "mjx_warp")]:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", fname, impl, str(cpu_final_ncon)],
                stdout=subprocess.PIPE, text=True, check=True,
            )
            for line in proc.stdout.splitlines():
                if line.startswith(ROWS_PREFIX):
                    rows.extend(json.loads(line[len(ROWS_PREFIX):]))
                else:
                    print(line)

    csv_out = output_path("05_gpu_parallel/throughput.csv")
    plot_out = output_path("05_gpu_parallel/throughput.png")
    media_plot = media_path("05_gpu_parallel", "throughput.png")
    save_csv(rows, csv_out)
    save_plot(rows, plot_out)
    shutil.copy2(plot_out, media_plot)

    print("\n=== Break-even nworld (GPU > CPU mujoco.batch) ===")
    for fname, _, _ in MODELS:
        for backend_name in ("mjx_jax", "mjx_warp"):
            first_nw, interp_nw = find_breakeven(rows, fname, backend_name)
            if first_nw is None:
                print(f"  {fname:<13} {backend_name:<9}: GPU never exceeded CPU before OOM")
            else:
                print(
                    f"  {fname:<13} {backend_name:<9}: first_tested={first_nw}, "
                    f"log-interp~={interp_nw:.0f}"
                )

    print(f"\nSaved CSV : {csv_out}")
    print(f"Saved plot: {plot_out}")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()
