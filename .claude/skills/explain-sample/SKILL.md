---
name: explain-sample
description: Walk a learner through one sample script (or a whole chapter) of this MuJoCo repository - what it demonstrates, how the code maps to the theory in the chapter README, which MuJoCo APIs it uses, how to run it, and what to try next. Use when the user asks what a sample does, how it works, or how to use it.
argument-hint: "<path to sample .py, or chapter dir such as 03_control>"
---

# Explain a sample

Target: `$ARGUMENTS` (a sample path such as `03_control/02_computed_torque.py`, or a chapter directory).
If it is empty, ask which chapter or sample the user wants, and list the chapter table from `README.md`.
If a chapter directory is given, give a one-paragraph overview of each sample in order, then offer to go deeper
into one of them.

## Steps

1. Read the sample's module docstring and `main()` / argument parser first, then the rest of the file.
2. Find the section of the chapter `README.md` that covers this sample (search for the file name). Read only
   that section, not the whole README.
3. Open any model it loads from `models/` and note the parts that matter (joints, actuators, `<option>`).
4. Write the explanation with these headings (in the user's language; Japanese by default for this repo):
   - **What it shows**: one or two sentences, and the question the sample answers.
   - **How to run**: the exact command from the repo root, required extras (`.[rl]`, `.[gpu]`,
     `.[ecosystem]`), `MUJOCO_GL` if it renders, CLI flags, expected runtime, files written to `outputs/`.
   - **Code walkthrough**: the flow in 4-8 steps, each with `path:line` and the few lines that matter. Map
     variables to the README's symbols (for example `data.qfrc_bias` is $c(q, \dot{q})$, `mj_fullM` gives
     $M(q)$). Keep the notation ${}^A X_B$ and ${}^A p_{B \rightarrow C}$.
   - **Key MuJoCo APIs**: each API used, one line on what it computes, and what to watch out for (check
     `ROADMAP.md` section 5 for known pitfalls).
   - **Reading the output**: what the printed numbers and figures mean and what values indicate success. The
     README's numbers were measured on the author's machine (i7-14700F, RTX 5070); timings will differ.
   - **Try next**: two or three concrete changes (a flag, a gain, a model parameter) and what the learner should
     expect to see. Mention `/experiment` to run them.
5. If the user wants, run the sample with small settings and explain the actual output. Do not edit tracked
   files.
