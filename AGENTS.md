# AGENTS.md

Instructions for AI coding agents (Claude Code, Antigravity, Codex, and others) working in this repository.
Most people who open an agent here are **learners** who cloned the repo to study MuJoCo; a few are contributors.

## What this repository is

Japanese explanations (`<chapter>/README.md`) plus runnable Python samples for MuJoCo 4.1, focused on parallel
simulation (CPU `mujoco.batch`, GPU MJX / MuJoCo Warp) and reinforcement learning.

| Path | Contents |
| --- | --- |
| `00_setup/` | Environment setup, `pyproject.toml` extras, rendering backends |
| `01_basics/` ... `08_ecosystem/` | One chapter each: `README.md` (theory, results) + numbered samples `NN_*.py` + `make_gifs.py` |
| `common/` | `paths.py` (repo root, `models/`, `outputs/`), `gif.py` |
| `models/` | MJCF models shared by all chapters |
| `scripts/` | `run_cpu_samples.sh`, `run_gpu_samples.sh`, `make_gifs.sh` (use `$PYTHON`, default `python`) |
| `outputs/` | Figures and checkpoints written by samples (git-ignored) |
| `media/` | GIFs and figures embedded in the READMEs (tracked) |
| `docs/00_notation.md` | Notation and writing rules |
| `docs/roadmap.md` | Purpose, future work, known MuJoCo API pitfalls |

Chapter requirements: 01-05 need only the base install; 07 (first half) needs `.[rl]`; 06 and 07 (second half)
need `.[gpu]` and an NVIDIA GPU; 08 needs `.[ecosystem]` and network access for Menagerie on first use.

## Running samples

- Always from the repo root: `python <chapter>/<file>.py`. Samples add the repo root to `sys.path` to import `common`.
- Headless rendering: `MUJOCO_GL=egl` (NVIDIA GPU) or `MUJOCO_GL=osmesa` (CPU only).
- Many samples take CLI flags (`--help`). Prefer small settings (fewer steps, fewer envs) when running only to check
  behaviour, and say so when you do.
- Do not install packages without asking the user which environment to use. Suggest `pip install -e ".[<extra>]"`.

## Answering a learner's question

1. **Ground the answer in this repo.** Read the chapter `README.md` section and the sample code before answering.
   Cite locations as `path:line` and quote the few lines that matter instead of paraphrasing from memory.
2. **Connect code and theory.** When code implements an equation in the README, show which variable is which
   symbol (for example `qfrc_bias` is $c(q, \dot{q})$). Keep the README's notation: ${}^A X_B$ for the quantity of
   frame $B$ seen from frame $A$, ${}^A p_{B \rightarrow C}$ for the vector from point $B$ to point $C$.
3. **Run instead of guessing** when the question is about behaviour or numbers ("what happens if ..."). Write
   variants to `outputs/experiments/` (git-ignored) rather than editing tracked samples, unless the user asks.
4. **Numbers in the READMEs were measured on the author's machine** (Intel Core i7-14700F, RTX 5070). The user's
   timings will differ; correctness checks (errors, success rates) should roughly match. If they do not, help debug.
5. **Check MuJoCo API facts** against the installed version (`help(mujoco.xxx)`, `mujoco.__version__`) or the
   official docs (https://mujoco.readthedocs.io). APIs changed a lot between 3.x and 4.x; `docs/roadmap.md`
   lists pitfalls found while writing the samples.
6. Answer in the language the user writes in.

Claude Code users also have project skills in `.claude/skills/` (`/explain-sample`, `/experiment`,
`/check-env`, `/quiz`). Other agents can read those `SKILL.md` files as step-by-step procedures.

## Conventions for contributors

- Chapter docs (`README.md`) are Japanese in the "dearu" style; code comments and docstrings are English.
- No emoji or decorative icons in docs. Math uses LaTeX with the frame notation above.
- Numbers written in a README must come from an actual run; state the hardware and versions next to them.
- Check MuJoCo API and version claims against the official changelog before writing them.
- Target MuJoCo 4.1.0. `mujoco.batch` exists since 3.17.0.
- After changing a CPU chapter, run `bash scripts/run_cpu_samples.sh`. When a chapter is finished, update the
  chapter table and gallery in `README.md`.
