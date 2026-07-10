# Code-review exercise: the IK solver PR

You are the reviewer for a pull request titled **"Add IK solver and ros node"**
(branch `review-exercise/ik-solver`). It adds a gradient-descent inverse
kinematics solver, a ROS 2 node exposing it, and a 4-DOF variant of the arm.

Here's the catch, and it is the whole point of the exercise:

> **CI is green.** Every test passes. `ruff` is clean. And the PR still should
> not be merged as-is.

Your job is to find out why — the way you would in a real review, where the
test suite tells you *what was checked*, not *what is good*.

## Your task

1. Read the baseline library on `main` first (it's small — 5 modules). You
   can't review a diff against a codebase you don't know.
2. Review the PR diff. Aim to produce a real review: file/line-anchored
   comments, each with a severity and a suggested fix.
   - **blocking** — you would not merge until this is addressed
   - **should-fix** — worth a comment and a follow-up
   - **nit** — style/polish
3. For every finding, ask yourself the interviewer's favorite follow-up:
   *"Why didn't the test suite catch this?"*
4. When you're done (give yourself 45–60 minutes), compare against the
   reference implementation of the same feature (`feature/ik-solver`) and then
   — only then — open the answer key in [`REVIEW_GUIDE.md`](REVIEW_GUIDE.md).

## Ground rules

- Both branches pass the identical test suite. Nothing here is a "find the
  failing test" puzzle.
- The defects are realistic — the kind a rushed engineer ships — not trick
  code. If something smells wrong, it probably is; say so and say why.
- Run the code! `pixi run test`, open a Python REPL, time the solver on both
  branches. Reviews are allowed to gather evidence.

## What a strong review demonstrates (interview lens)

- **PyTorch**: knowing what belongs inside vs. outside an optimization loop,
  when gradients need to be off, why global RNG state is a smell.
- **NumPy**: vectorization instincts; respect for the caller's data.
- **ROS 2**: what work belongs in a constructor vs. callback, what should be a
  parameter, how failures should surface.
- **Judgment**: severity calibration — separating "blocks merge" from "nit",
  and saying *why* in one or two sentences each.
