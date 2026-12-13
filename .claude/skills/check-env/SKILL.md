---
name: check-env
description: Check whether the current Python environment can run each chapter of this MuJoCo repository (MuJoCo version, mujoco.batch, offscreen rendering, RL, GPU / JAX / Warp, sysid / USD / Menagerie) and say what to install. Use when the user sets up the repo, or when a sample fails with an import, rendering or GPU error.
---

# Check the environment

Do not install anything; report and suggest commands. Ask which environment to use if more than one is
plausible (a `.venv/` in the repo, an active conda env).

## Steps

1. Run the checks below from the repo root as one script in `outputs/experiments/check_env.py` (each check
   in its own `try` so one failure does not hide the others), and print one line per check:
   - Python version (3.11 or later).
   - `mujoco.__version__` (4.1.0 or later expected) and `from mujoco import batch`.
   - Offscreen rendering: `mujoco.Renderer` on `models/cartpole.xml` with the current `MUJOCO_GL`
     (try `egl`, then `osmesa` in a subprocess if unset).
   - `.[rl]`: `gymnasium`, `torch`.
   - `.[gpu]`: `jax` and `jax.devices()` (a CUDA device must be listed), `mujoco.mjx`, `warp`,
     `mujoco_playground`. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing `jax`.
   - `.[ecosystem]`: `mujoco.sysid` (the namespace is empty when its extra dependencies are missing; check an
     attribute such as `optimize`), `from mujoco.usd import exporter`, `mujoco_menagerie`.
   - `nvidia-smi` presence and GPU name, if available.
2. Summarize as a table: chapter, runnable (yes / no), what is missing, the command to fix it
   (`pip install -e ".[rl]"` and so on, from `00_setup/README.md`).
3. For a failure that matches a known issue, point to it: `00_setup/README.md` (3.x to 4.x upgrade breaking
   `mujoco._specs`, rendering backends) and `docs/roadmap.md` (section on MuJoCo pitfalls).
