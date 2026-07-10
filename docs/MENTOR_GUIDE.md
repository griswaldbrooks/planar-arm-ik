# Mentor guide: running the review session

This repo is a mock code-review interview. The interviewer said the real thing
covers *"torch/numpy, ROS, implementing robot models, code reviewing"* — this
exercise hits all four in one artifact.

## The setup

- `main` — a small, clean planar-arm kinematics library (URDF parser, NumPy
  FK/Jacobian, differentiable PyTorch FK, an rclpy node) with a solid test
  suite. This is the pre-existing codebase the PR lands on.
- `feature/ik-solver` — the **good** rendition of the feature. Reference
  answer.
- `review-exercise/ik-solver` — the **bad** rendition. Same public API, same
  tests (byte-identical test files), all green — with ~20 planted, documented
  defects across four domains and three severities.
- `docs/REVIEW_GUIDE.md` — the answer key: every planted defect with location,
  severity, why the tests can't see it, and the review comment a strong
  candidate would write.

## Suggested session (60–90 min)

1. **Warm-up (10 min).** Have her read `main` and explain the FK conventions
   back to you — the ASCII drawing in the README is the reference. Quick oral
   questions: why does the torch FK exist alongside the numpy one? What does
   the Jacobian's reversed-cumsum trick compute?
2. **The review (45–60 min).** Point her at the bad PR. She reviews it live,
   thinking aloud, writing real comments (GitHub review UI or a doc). Your
   job: stay silent except for the interviewer's classic prompts —
   *"How serious is that?"*, *"Why didn't CI catch it?"*, *"What would you
   suggest instead?"*
3. **Score (10 min).** Walk the answer key together. The severity-weighted
   hit-rate matters less than whether her *blocking* calls were right — a
   candidate who finds all 6 high-severity items and half the mediums is
   interview-ready; one who lists 15 nits but misses the silent exception
   swallow is not.
4. **Flip it (optional, 15 min).** Show `feature/ik-solver` and have her
   review *that*. Recognizing good code — and resisting the urge to invent
   complaints about it — is also an interview signal.

## Interview-transfer notes

- The *"why didn't tests catch it"* follow-up is the highest-value drill in
  here: it converts every finding into a testing-philosophy answer.
- If time is short, the highest-yield files are `src/arm_kinematics/ik.py`
  (torch) and `src/arm_kinematics/ros/ik_node.py` (ROS 2) — the URDF and test
  files are identical between branches by construction.
- Everything (env, ROS 2 Jazzy, torch) reproduces on her machine with
  `pixi install` — no system ROS needed. Linux and Apple-silicon are locked in
  `pixi.lock`.

## How this repo was built

Scaffolded and orchestrated with Claude Code: the baseline library was written
and verified first; then a workflow of Sonnet agents authored the good branch,
fanned out per-domain defect catalogs (torch / numpy / ROS 2 / style), composed
the bad branch under a hard both-suites-green constraint, and adversarially
verified the result (independent test runs, a blind review of the bad branch,
a strict review of the good branch, and a defect-by-defect manifest audit).
