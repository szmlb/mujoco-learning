# Conventions for this repository

- Docs (README.md in each chapter) are written in Japanese, in the "dearu" style.
- Code comments and docstrings are in English.
- No emoji or decorative icons in docs.
- Math uses LaTeX. Frame notation: {}^A X_B (A = reference frame, B = target frame);
  vectors between points: {}^A p_{B \rightarrow C}.
- Samples are run from the repo root: `uv run python <chapter>/<file>.py`. They import
  `common.paths` via a sys.path insert and write figures to `outputs/` (git-ignored).
- Target MuJoCo version: 4.1.0. `mujoco.batch` (CPU parallel) exists since 3.17.0.
- Smoke test for CPU samples: `bash scripts/run_cpu_samples.sh` (MUJOCO_GL=osmesa on headless Linux).
