---
name: experiment
description: Run a "what if" experiment on a sample of this MuJoCo repository - change a parameter (gain, timestep, integrator, number of parallel sims, model property, learning budget), run the baseline and the variant, and explain the difference with the chapter's theory. Use when the user asks what happens if something is changed, or wants to compare settings.
argument-hint: "<sample and what to change, e.g. 04_control/01_pd_gravity.py with Kp x10>"
---

# Run an experiment

Request: `$ARGUMENTS`. If the sample or the change is unclear, ask one short question first.

## Rules

- Never edit tracked files. Put modified copies, scripts and results under `outputs/experiments/<short-name>/`
  (git-ignored). A copied sample still finds `common` if it keeps the `sys.path.insert(...)` line pointing at the
  repo root (adjust `parents[...]` for the new depth).
- Prefer an existing CLI flag (`python <sample> --help`) over copying the file.
- Keep runs short: reduce steps, episodes or environments when that does not change the conclusion, and say so.
  GPU samples need an NVIDIA GPU and `.[gpu]`; if `/check-env` shows none, say the experiment cannot run here.
- Use the same seed for baseline and variant so the difference comes from the change.

## Steps

1. Read the sample and the matching section of the chapter `README.md` to find where the knob lives
   (`path:line`) and what the theory predicts.
2. State the prediction before running: what should change and why, in one or two sentences.
3. Run the baseline and the variant. Collect the numbers that answer the question (errors, energy drift,
   steps/s, success rate, return); write a small table. If figures are produced, save them side by side and
   name the files.
4. Compare the result with the prediction. Explain agreements with the theory, and investigate disagreements
   (check units, timestep, solver settings, randomness) rather than explaining them away.
5. Suggest one follow-up experiment.
