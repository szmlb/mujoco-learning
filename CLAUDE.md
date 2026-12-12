# Conventions for this repository

- Docs (README.md in each chapter) are written in Japanese, in the "dearu" style.
- Code comments and docstrings are in English.
- No emoji or decorative icons in docs.
- Math uses LaTeX. Frame notation: {}^A X_B (A = reference frame, B = target frame);
  vectors between points: {}^A p_{B \rightarrow C}.
- Samples are run from the repo root in the shared sabi-ai conda env `ai`:
  `conda run -n ai python <chapter>/<file>.py`. Do not use uv; do not create a separate env. They import
  `common.paths` via a sys.path insert and write figures to `outputs/` (git-ignored).
- Target MuJoCo version: 4.1.0 (the version in `ai`). `mujoco.batch` (CPU parallel) exists since 3.17.0.
- `ai` is shared with other projects: confirm before installing anything into it, and dry-run first
  (`pip install --dry-run`) to see what it would change. GPU packages (mujoco-mjx[warp], playground, jax CUDA)
  are not installed yet: check for nvidia-* clashes with torch cu128 before adding them.
- Smoke test for CPU samples: `bash scripts/run_cpu_samples.sh` (MUJOCO_GL=egl on the NVIDIA workstation, osmesa on headless Linux).
- Read ROADMAP.md first: progress, the order of the remaining chapters, and known API pitfalls.
  Update its progress table when a chapter is finished.
- GPU chapters (05, second half of 06) are run on the user's local NVIDIA GPU.
- Chat with the user in Japanese, "desu/masu" style.
