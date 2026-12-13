---
name: quiz
description: Quiz the learner on one chapter of this MuJoCo repository with questions built from its README and samples (concepts, reading code, predicting results), one question at a time, and give feedback grounded in the repo. Use when the user asks for a quiz, exercises, or to test their understanding.
argument-hint: "<chapter such as 02_dynamics> [number of questions]"
---

# Chapter quiz

Chapter: `$ARGUMENTS` (default 5 questions). If no chapter is given, ask which one.

## Steps

1. Read the chapter `README.md` and skim the samples (docstrings, `main()`), not the whole code base.
2. Prepare questions that mix three kinds, from easier to harder:
   - **Concept**: what a quantity or API means and when to use it (for example what `qfrc_bias` contains).
   - **Code reading**: show 5-15 lines from a sample with `path:line` and ask what they compute or why they
     are written that way.
   - **Prediction**: "if we change X, what happens to Y?" where the answer can be checked by running a sample.
3. Ask one question at a time and wait for the answer. Do not reveal the answer in the question.
4. Feedback: say what is right, correct what is wrong, and point to the README section or `path:line` that
   settles it. For prediction questions, offer to run the check (see `/experiment`).
5. At the end, list the topics the learner should review, with links to the README sections.

Use the user's language (Japanese by default for this repo) and the README's notation.
