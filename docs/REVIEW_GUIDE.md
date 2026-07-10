# REVIEW_GUIDE — the answer key

> **Stop.** If you haven't done the exercise in [`EXERCISE.md`](EXERCISE.md)
> yet, close this file. Spoilers for the entire PR follow.

This is the complete catalog of defects planted in the
`review-exercise/ik-solver` branch. Every one of them was verified to be
(a) actually present in the diff, (b) findable by a reviewer reading the
diff, and (c) invisible to the test suite — the branch passes the identical
57 tests and `ruff check` that the good branch passes.

**Totals: 25 planted findings — 9 blocking, 12 should-fix, 4 nits — plus 2
bonus findings at the end that apply beyond the diff itself.**

## Scoring yourself

| Result | Reading |
|---|---|
| All 9 blocking + most should-fix | Interview-ready; polish severity wording |
| 6+ blocking, some should-fix | Solid; drill the domains you missed |
| < 6 blocking | Re-read the "why CI is green" column — train yourself to ask *what the tests don't say* |

Severity calibration matters as much as the find itself: a reviewer who
flags everything as blocking is as hard to work with as one who finds
nothing. For each finding, ask: *what concretely breaks, for whom, when?*

## Blocking (would block merge) — 9 findings

### `torch-1` — Global torch.manual_seed() mutates process-wide RNG state on every solve
**PyTorch** · `src/arm_kinematics/ik.py` · _sample_initial_candidates, uses torch.manual_seed(seed) + un-generator'd torch.rand instead of a local torch.Generator

**In the code:** torch.manual_seed(seed) followed by generator-less torch.rand((num_restarts, arm.num_dof)) in _sample_initial_candidates.

**Why CI is still green:** Because the same seed value is set globally at the start of every call, calling solve_ik twice with the same seed still yields identical sampled candidates and identical results, so test_same_seed_gives_same_result still passes. No test in the suite checks torch's global RNG state before/after a call, or runs solve_ik interleaved with other code that consumes torch randomness, so the side effect is invisible to the suite.

**The review comment to aim for:**
> solve_ik calls torch.manual_seed(seed) directly instead of drawing from a local torch.Generator, which resets the process-wide default RNG every time IK is solved. In the ROS node this fires on every incoming PoseStamped message, so any other code in the same process that relies on torch's global RNG (another model, a different node, a test running in the same session) gets silently re-seeded and its 'randomness' becomes deterministic and coupled to whatever seed IK was last called with. Please switch back to a local Generator scoped to this function, as the docstring already promises ('solving IK never perturbs global RNG state').

### `torch-6` — torch.set_default_dtype(torch.float64) mutates global process state at import time
**PyTorch** · `src/arm_kinematics/ik.py` · module scope, right after imports, before class/def definitions

**In the code:** `torch.set_default_dtype(torch.float64)` at module scope immediately after imports, before any class/def, with a comment explaining the rationale but still a global mutation at import time.

**Why CI is still green:** Every existing torch test in the suite (test_kinematics_torch.py, and this module's own tests via NumPy round-trips) already passes explicit dtype=torch.float64 wherever it constructs a tensor, so the mutated global default never changes any assertion's outcome; and because pytest imports every test module up front in one process, by the time any test runs the default has already been silently changed for the whole session regardless of import order, so nothing exposes the change as a failure.

**The review comment to aim for:**
> Importing arm_kinematics.ik now has the side effect of calling torch.set_default_dtype(torch.float64) at module scope, which changes the default dtype for every tensor constructed anywhere else in the process from that point on -- including in other modules/nodes that assume the standard float32 default and never expected an unrelated import to change it. This is exactly the kind of global mutation that causes hard-to-reproduce, import-order-dependent bugs elsewhere in a larger application or test session. Please remove the global call and pass dtype=torch.float64 explicitly at each tensor construction site, the way the rest of this module already does for limits/target.

### `torch-7` — .data used to bypass autograd instead of .detach() when returning the result
**PyTorch** · `src/arm_kinematics/ik.py` · solve_ik, restart-selection loop and final extraction: `q_final.data.numpy()` / `best_q.data.numpy()`

**In the code:** Both `angles_np = q_final.data.numpy()` in the restart-selection loop and `joint_angles = best_q.data.numpy().astype(np.float64)` at the end use .data instead of .detach().

**Why CI is still green:** `.data.numpy()` returns numerically identical values to `.detach().numpy()` for this simple read-once-and-discard usage, and the tests only check the resulting NumPy array's dtype/shape/values -- they have no way to observe that `.data` silently detaches from autograd bookkeeping (no version-counter checks, no safety against the underlying storage being mutated in place elsewhere in the graph) rather than doing so safely and explicitly.

**The review comment to aim for:**
> best_angles.data.numpy() is doing the same job .detach().numpy() would, but by reaching into .data instead -- the classic workaround for the 'can't call numpy() on a tensor that requires grad' error. .data is a known footgun: it bypasses autograd's version-counter safety checks entirely, so if this tensor (or a view of its storage) is ever mutated in place elsewhere while still part of a live graph, you get silently wrong gradients with no error raised, unlike the exception .detach() would surface. Please detach the tensor properly (q.detach() on the winning restart, or track best_angles = q.detach().clone() when it's selected) rather than reaching for .data.

### `numpy-1` — In-place np.clip mutates the caller's initial_angles array
**NumPy** · `src/arm_kinematics/ik.py` · _sample_initial_candidates: `np.clip(initial_angles, lower_np, upper_np, out=initial_angles)`

**In the code:** `np.clip(initial_angles, lower_np, upper_np, out=initial_angles)` in _sample_initial_candidates mutates the caller-supplied initial_angles array in place.

**Why CI is still green:** The only test exercising this path, `test_accepts_initial_angles`, passes `np.zeros(arm.num_dof)`. Zero lies inside every joint's limits for both URDFs, so the in-place clip is a no-op on the values -- and the test never re-reads the array it passed in afterward, so it can't observe that the object identity/contents were touched at all. Any caller who passes a warm-start array that is actually out-of-limits (or who reuses that array across multiple solves) would hit silent corruption that no test in the suite constructs.

**The review comment to aim for:**
> `np.clip(initial_angles, lower, upper, out=initial_angles)` mutates the exact array object the caller handed us -- `solve_ik` should never have a side effect on its inputs. Copy first (`np.clip(initial_angles, lower, upper)` returns a new array, or drop `out=` entirely) so a caller's warm-start array survives an IK call unchanged, especially since it's plausible callers reuse the same buffer across ticks in the ROS node.

### `numpy-2` — Broad except around target dtype conversion silently substitutes a zero target
**NumPy** · `src/arm_kinematics/ik.py` · solve_ik, target conversion: `try: target = torch.as_tensor(np.asarray(target_xy, dtype=np.float64)) except (TypeError, ValueError): target = torch.zeros(...)`

**In the code:** try/except (TypeError, ValueError) around the target dtype conversion in solve_ik silently falls back to torch.zeros(_POSITION_DIMS) on any conversion failure, masking bad input as a valid (0,0) target.

**Why CI is still green:** Every test in `test_ik.py` and `test_ik_node.py` calls `solve_ik` (directly or via a `PoseStamped`) with a clean 2-tuple/array of floats, so `np.asarray(..., dtype=np.float64)` never raises and the except branch is never exercised. There is no test that feeds malformed/NaN target data through `solve_ik` or the ROS node, so this fallback path is completely untested even though it changes program behavior from 'fail loudly on bad input' to 'silently solve for a different target than requested.'

**The review comment to aim for:**
> Catching `TypeError`/`ValueError` around the target conversion and falling back to the origin is a dangerous silent failure mode -- if a caller (or a corrupted `PoseStamped`) ever passes a malformed target, the arm will silently drive to (0, 0) instead of the system surfacing an error. This should not be caught at all; let the `np.asarray` failure propagate so bad input fails fast and loud, matching how the rest of the module (`kinematics_np._validate`, `PlanarArm.within_limits`) already raises on malformed shapes.

### `ros2-1` — Bare except Exception around solve_ik silently swallows solve failures
**ROS 2** · `src/arm_kinematics/ros/ik_node.py` · _on_target_pose: `try: result = solve_ik(...) except Exception: return` with no logging

**In the code:** `try: result = solve_ik(...) except Exception: return` in _on_target_pose swallows any solve failure with no logging at all.

**Why CI is still green:** Both test cases in test_ik_node.py (`test_publishes_solution_for_reachable_target`, `test_publishes_nothing_for_unreachable_target`) drive `solve_ik` with valid, well-formed targets that either converge or cleanly fail to converge — neither path raises an exception inside `solve_ik`, so the except branch is never exercised and the tests observe identical pass/fail behavior whether or not the swallow is present.

**The review comment to aim for:**
> This `except Exception: return` around the solve call will hide real bugs — malformed messages, NaNs propagating through the Adam optimizer, shape mismatches if the URDF/arm changes — with zero trace in the logs. If you need to guard against a crash-prone dependency, catch the narrowest exception type you actually expect and log it via `self.get_logger().error(...)` (or `.exception(...)` for the traceback) before returning, so an operator watching `/rosout` can tell 'solver never converged' apart from 'solver is throwing.'

### `ros2-2` — Callback discards the injected arm and re-parses the URDF from disk on every message
**ROS 2** · `src/arm_kinematics/ros/ik_node.py` · _on_target_pose: `self._arm = load_urdf(DEFAULT_URDF)` at the top, overwriting the constructor-injected arm

**In the code:** First line of _on_target_pose is `self._arm = load_urdf(DEFAULT_URDF)`, discarding the constructor-injected arm and re-parsing the URDF from disk on every incoming message.

**Why CI is still green:** `tests/conftest.py`'s `arm` fixture loads the exact same file (`urdf/planar_arm.urdf`) that `DEFAULT_URDF` points to, so the re-parsed `PlanarArm` is numerically identical to the one the test passed in — the test can't tell the difference. The 4-DOF arm fixture used elsewhere in `test_ik.py` is never exercised against `IKSolverNode`, so the silent substitution of a hardcoded 3-DOF model for whatever arm was actually injected never surfaces.

**The review comment to aim for:**
> This throws away dependency injection: the constructor takes an `arm` precisely so callers can point the node at any URDF (a different robot, a 4-DOF variant, a test double), but the callback immediately overwrites it with a hardcoded path re-parsed from disk. It happens to be harmless in tests because the fixture and `DEFAULT_URDF` resolve to the same file, but in production this would silently solve IK against the wrong kinematic model for any non-default arm, and it adds a filesystem read + XML parse to the hot path of every single target message. Parse once in `__init__` (or accept the injected `arm` as-is) and drop this line.

### `ros2-4` — Publisher is created inside the callback instead of once in __init__
**ROS 2** · `src/arm_kinematics/ros/ik_node.py` · _publish_solution: `publisher = self.create_publisher(JointState, "ik_solution", 10)` created fresh every call, never stored/destroyed

**In the code:** _publish_solution does `publisher = self.create_publisher(JointState, "ik_solution", 10)` fresh on every call; it is a local variable, never stored on self or destroyed.

**Why CI is still green:** Each test only ever exercises one or two target messages inside a generous timeout window (2-5s), so there's enough time for graph discovery to complete for the freshly-created publisher before the deadline, and the test only checks that a message eventually arrives — it never runs long enough or with enough messages to reveal the unbounded accumulation of publisher/DDS entities that would degrade a long-running node.

**The review comment to aim for:**
> Creating a publisher per callback instead of once in `__init__` means every converged solve allocates a brand-new DDS publisher entity that's never destroyed — over the life of a long-running node this leaks middleware resources and adds discovery latency to every publish (a new publisher has to (re)match the subscriber's graph before the message goes out). Create `self._publisher` once in `__init__` alongside the subscription, exactly like the reference pattern used elsewhere in this package (`JointStatePublisher`), and just call `self._publisher.publish(msg)` here.

### `style-2` — IK node recomputes convergence with a hardcoded tolerance instead of trusting IKResult.converged
**Python** · `src/arm_kinematics/ros/ik_node.py` · _on_target_pose: `if result.position_error > 1e-4:` instead of `if not result.converged:`

**In the code:** `if result.position_error > 1e-4:` in _on_target_pose recomputes convergence with a hardcoded literal instead of using `if not result.converged:`, duplicating (and risking drift from) the actual tolerance kwarg.

**Why CI is still green:** Every ROS-node test drives `solve_ik` with the default `tolerance=1e-4` (never passes a custom `tolerance` through `solve_ik_kwargs`/`solve_options`), so the hardcoded `1e-4` in the node happens to match `result.converged` in every test case. A caller who constructs `IKSolverNode(arm, tolerance=1e-3)` (a perfectly reasonable, supported call per solve_ik's signature) would silently get a node whose publish/drop decision no longer matches the solver's own convergence tolerance — an untested combination.

**The review comment to aim for:**
> This re-derives convergence from `result.position_error > 1e-4` instead of just checking `result.converged`. That duplicates business logic that already lives in `solve_ik`, hardcodes its default tolerance as a second source of truth, and will silently disagree with the solver the moment someone constructs this node with a non-default `tolerance` — the node would publish an unconverged solution (or drop a converged one) with no error, no log, nothing. Use `result.converged` directly.


## Should-fix (worth a review comment and a follow-up) — 12 findings

### `torch-2` — Restarts optimized in a Python loop instead of one batched tensor op
**PyTorch** · `src/arm_kinematics/ik.py` · solve_ik, `for restart_idx in range(candidates.shape[0]):` wraps a full per-restart optimizer/inner loop

**In the code:** solve_ik has `for restart_idx in range(candidates.shape[0]):` wrapping the entire per-restart Adam optimizer + inner step loop; no batching across restarts.

**Why CI is still green:** The tests only assert on the final IKResult (converged, position_error, joint_angles, iterations) for the winning restart -- nothing checks how many times forward_kinematics/backward were invoked, whether GPU/vectorized batching was used, or wall-clock time, so functionally-identical-but-unbatched execution passes every assertion.

**The review comment to aim for:**
> This restructures the solver to optimize each restart sequentially in a Python loop, throwing away the batching the module docstring calls out ('optimized as a single batch (no Python loop over restarts)'). With num_restarts=8 this is 8x the Python-level overhead and forgoes any vectorization benefit from doing one batched forward/backward per step; on a GPU it would also serialize 8 kernel launches per step instead of one. Please go back to stacking the restarts into a single (B, num_dof) tensor and running one shared optimizer/loop over the batch.

### `torch-3` — Unnecessary retain_graph=True on every backward() call
**PyTorch** · `src/arm_kinematics/ik.py` · solve_ik, inner step loop: `(data2**2).backward(retain_graph=True)`

**In the code:** `(data2**2).backward(retain_graph=True)` inside the per-step loop; graph is rebuilt fresh each iteration so retain_graph is unneeded.

**Why CI is still green:** retain_graph=True only affects whether autograd frees intermediate buffers after backward(); it has zero effect on the computed gradients, the optimizer step, or the final result, so every numeric assertion in the test suite is unaffected. There is no test that inspects memory usage or graph lifetime.

**The review comment to aim for:**
> backward(retain_graph=True) is called every iteration, but each step builds a fresh graph via forward_kinematics and nothing re-uses or backpropagates through the previous step's graph, so retain_graph is never needed here. Keeping it around means autograd holds onto every intermediate activation buffer for an extra step for no reason across all restarts x iterations, which is pure wasted memory (and a red flag to future readers that something reuses the graph when it doesn't). Drop the flag.

### `torch-4` — Per-step debug print forces a .item() host-device sync every iteration
**PyTorch** · `src/arm_kinematics/ik.py` · solve_ik, inner step loop: `print(f"[restart {restart_idx}] step {step}: error=...")` and `data2.item() <= tolerance`

**In the code:** print(f"[restart {restart_idx}] step {step}: error={data2.item():.6f}") plus `if data2.item() <= tolerance:` both call .item() every iteration.

**Why CI is still green:** The print goes to stdout, which pytest captures and discards by default unless a test explicitly asserts on captured output (none here does), and `.item()` returns a numerically-correct Python float so the convergence logic still behaves correctly -- the only cost is an extra host/device synchronization point per step, which no test measures.

**The review comment to aim for:**
> There's a print(...) left in the hot loop that calls error.item() on every single step of every restart (up to num_restarts * max_iterations calls per solve). Each .item() forces a synchronization point, which is wasted work today on CPU and would be a real bottleneck if this ever runs on GPU. Please remove the debug print before merging, and if a scalar is genuinely needed for the tolerance check, compute it once and reuse it rather than calling .item() again.

### `torch-5` — Constant link_lengths tensor rebuilt from NumPy (with requires_grad=True) inside the hot loop
**PyTorch** · `src/arm_kinematics/ik.py` · solve_ik, inner step loop: `link_lengths = torch.as_tensor(arm.link_lengths).requires_grad_(True)` re-derived every iteration

**In the code:** `link_lengths = torch.as_tensor(arm.link_lengths).requires_grad_(True)` sits inside the step loop, rebuilt from NumPy every iteration though it's constant across steps.

**Why CI is still green:** link_lengths is a constant with a correct value regardless of how many times it is rebuilt, and setting requires_grad=True on it only causes autograd to (uselessly) track and discard its gradient every step -- it never changes what gradient flows to q or what the optimizer does with q, so no assertion on IKResult is affected. No test inspects allocation counts or the autograd graph's leaf set.

**The review comment to aim for:**
> link_lengths is reconstructed from arm.link_lengths via torch.as_tensor(...) on every single optimization step instead of being hoisted out of both loops like lower/upper already are -- that's needless repeated NumPy->tensor conversion (and re-walking the URDF joint list under the hood) num_restarts * max_iterations times per solve. It's also marked requires_grad_(True), which makes no sense for a fixed physical constant that isn't part of the optimizer's parameter list -- autograd ends up tracking and discarding a gradient for it every step for nothing. Please compute link_lengths once, without requires_grad, before the loops.

### `numpy-3` — Hand-rolled Python-loop FK duplicates kinematics_np instead of reusing it
**NumPy** · `src/arm_kinematics/ik.py` · _fk_xy_check helper, used in solve_ik's restart-selection loop

**In the code:** _fk_xy_check hand-rolls a Python-loop FK (cumulative_angle, np.append in a for-loop) duplicating arm_kinematics.kinematics_np.forward_kinematics, which exists on main (confirmed via `git show main:src/arm_kinematics/kinematics_np.py`) and is never imported/reused.

**Why CI is still green:** The hand-rolled loop implements the exact same planar-chain convention as `kinematics_np.forward_kinematics` and `kinematics_torch.forward_kinematics`, so numerically it produces identical results today -- every convergence/limits/determinism test still passes. Nothing in the suite asserts that FK is computed via a single code path, so the duplication itself (and the risk that a future convention change to `kinematics_np`/`kinematics_torch` silently stops being mirrored here) is invisible to the tests.

**The review comment to aim for:**
> This reimplements forward kinematics from scratch with a Python loop and `math.cos`/`math.sin` instead of calling the already-tested, vectorized `kinematics_np.forward_kinematics` (or just reusing the torch `final_pose` tensor already computed a few lines above). Besides being slower and less numpy-idiomatic, it's a second, hand-maintained copy of the planar-chain FK convention -- if that convention ever changes (link ordering, rotation sign, etc.) this copy can silently drift out of sync with the source of truth. Please delete this helper and reuse the existing FK implementation/tensor instead.

### `numpy-5` — Redundant tensor-to-NumPy round trip recomputes the convergence check every iteration
**NumPy** · `src/arm_kinematics/ik.py` · solve_ik, inner step loop: `pose_np = tmp.detach().numpy(); ...; errors_np = np.linalg.norm(...)` duplicate of the torch-based check

**In the code:** Inside the step loop, `pose_np = tmp.detach().numpy(); ...; errors_np = np.linalg.norm(...)` duplicates the torch-based `data2.item() <= tolerance` check every single iteration via an extra tensor->NumPy round trip.

**Why CI is still green:** The NumPy-derived `errors_np` and the torch-derived `errors` are numerically identical (same formula, same data), so the convergence decision and iteration counts used by `test_reaches_target_within_tolerance` and `test_same_seed_gives_same_result` come out the same either way -- the tests only check the final result, not how many redundant array conversions happened per step of an up-to-200-iteration loop.

**The review comment to aim for:**
> This re-derives the same error tensor via a `.detach().numpy()` round trip and `np.linalg.norm` on every one of up to 200 gradient steps, purely to redo a check the torch `errors` tensor computed two lines above can already answer with `torch.all(errors <= tolerance)`. It's needless CPU<->NumPy churn in the hottest part of the solver for no behavioral benefit -- please drop the NumPy copy and use the existing torch tensor for the stopping condition.

### `numpy-6` — Published joint solution is silently downcast to float32 before publish
**NumPy** · `src/arm_kinematics/ros/ik_node.py` · _publish_solution: `msg.position = joint_angles.astype(np.float32).tolist()`

**In the code:** `msg.position = joint_angles.astype(np.float32).tolist()` in _publish_solution downcasts the float64 IKResult.joint_angles to float32 before publishing.

**Why CI is still green:** `test_publishes_solution_for_reachable_target` only asserts `np.testing.assert_allclose(achieved_xy, target, atol=1e-3)`; float32 rounding error (~1e-7 relative) is many orders of magnitude below that tolerance, so the published, precision-reduced values still pass. No test checks the dtype or bit-for-bit value of `msg.position` against `result.joint_angles`, so the silent downcast is invisible to the suite.

**The review comment to aim for:**
> `joint_angles.astype(np.float32)` throws away precision from the float64 result `solve_ik` worked to produce, for a bandwidth savings that isn't asked for anywhere else in this codebase (and doesn't actually shrink the wire format, since `JointState.position` is `float64[]` regardless). Please publish `joint_angles.tolist()` directly as before -- if message size is a real concern it should be a deliberate, documented tradeoff, not a quiet downcast buried in the publish helper.

### `ros2-3` — Constructor performs a full IK solve as a blocking 'warm-up' before the node finishes wiring
**ROS 2** · `src/arm_kinematics/ros/ik_node.py` · __init__: `solve_ik(self._arm, (0.0, 0.0), **self._solve_ik_kwargs)` before create_subscription

**In the code:** __init__ calls `solve_ik(self._arm, (0.0, 0.0), **self._solve_ik_kwargs)` (commented as a 'prime the optimizer' warm-up) before `create_subscription`, a blocking full IK solve during construction.

**Why CI is still green:** The tests only assert on messages published after the node is constructed and spinning; they don't measure construction latency or assert anything about node discovery timing. The warm-up target `(0.0, 0.0)` is well within reach for the fixture arm, so it neither raises nor changes any later result — it's pure wasted work that the assertions never observe.

**The review comment to aim for:**
> Running `solve_ik` synchronously in `__init__` means constructing the node now blocks for a full solve (hundreds of gradient steps) before ROS graph discovery even starts, which delays `rclpy.spin()` and any launch-time liveness checks for no functional benefit — nothing here depends on the warm-up result. Constructors should just wire up state, subscriptions, and publishers; if first-call latency is a real concern, address it in `solve_ik`/library warm-up paths with a benchmark backing the change, not by doing a live solve on node construction.

### `ros2-5` — Solver tunables are hardcoded module constants instead of declared ROS parameters
**ROS 2** · `src/arm_kinematics/ros/ik_node.py` · module scope `_DEFAULT_NUM_RESTARTS`/`_DEFAULT_MAX_ITERATIONS`/`_DEFAULT_TOLERANCE`, merged into `self._solve_ik_kwargs` in __init__

**In the code:** Module-level `_DEFAULT_NUM_RESTARTS`, `_DEFAULT_MAX_ITERATIONS`, `_DEFAULT_TOLERANCE` are merged into self._solve_ik_kwargs in __init__ instead of being declared as ROS parameters (no declare_parameter/get_parameter anywhere in the file).

**Why CI is still green:** `IKSolverNode(arm, seed=0)` in the tests only overrides `seed`; because dict-unpacking order puts `**solve_ik_kwargs` last, the merged values for `num_restarts`/`max_iterations`/`tolerance` are identical to the library defaults the tests already rely on, so every assertion still passes. Nothing in the test suite constructs the node via a launch file or checks `ros2 param list`, so the absence of declared parameters is invisible to pytest.

**The review comment to aim for:**
> `num_restarts`, `max_iterations`, and `tolerance` are exactly the kind of per-deployment tuning knobs that should be `declare_parameter`s (with these values as the defaults) rather than module constants — as written, changing them for a slower/faster arm or a looser tolerance in the field requires a code change and redeploy instead of a launch-file override or `ros2 param set`. Please declare them as node parameters and read them via `get_parameter(...).value` in `__init__`.

### `ros2-6` — print() used instead of self.get_logger() for the non-convergence warning
**ROS 2** · `src/arm_kinematics/ros/ik_node.py` · _on_target_pose, non-convergence branch: `print(f"IK did not converge...")`

**In the code:** Non-convergence branch in _on_target_pose uses `print(f"IK did not converge...")` instead of self.get_logger().warning(...).

**Why CI is still green:** `test_publishes_nothing_for_unreachable_target` only asserts that no `JointState` message was received; it never inspects stdout, `/rosout`, or the node's logger, so swapping the logging mechanism doesn't change any assertion outcome.

**The review comment to aim for:**
> Using `print()` here bypasses `rclpy`'s logging entirely — the message won't respect the node's configured log level, won't be tagged with the node name/severity, won't show up in `ros2 topic echo /rosout` or in log files captured by `ros2 launch`, and will interleave unpredictably with other node output. Use `self.get_logger().warning(...)` as the rest of this package does.

### `style-3` — Boolean-trap parameter on the limit-clamping helper
**Python** · `src/arm_kinematics/ik.py` · _clamp_to_limits(q, lower, upper, inplace: bool = True); called with bare positional `True`/`False` at both call sites

**In the code:** _clamp_to_limits(q, lower, upper, inplace: bool = True) is called as `_clamp_to_limits(initial, lower, upper, False)` and `_clamp_to_limits(q, lower, upper, True)` -- bare positional booleans at both call sites, a classic boolean trap.

**Why CI is still green:** Both call sites are exercised by existing convergence/limits tests and produce numerically identical results to the original single-behavior clamp, since the tests only assert on final joint angles and limit membership, never on the calling convention or on how many behaviors the helper has.

**The review comment to aim for:**
> `_clamp_to_limits(q, lower, upper, True)` / `(..., False)` is a boolean-trap call — at the call site there's no way to tell what `True`/`False` mean without opening the helper, and the helper itself does two genuinely different things (mutate in place vs. return a new tensor) gated by that flag. Split this into two clearly named functions (e.g. `_clamp_to_limits_` for the in-place variant and `_clamped_to_limits` for the pure one) or use a keyword-only argument so call sites read `inplace=True`.

### `style-5` — Copy-pasted docstring on _publish_solution describes fixed-rate publishing that doesn't happen
**Python** · `src/arm_kinematics/ros/ik_node.py` · _publish_solution docstring: "Publishes ... on joint_states at a fixed rate" (wrong topic, event-driven not timer-driven)

**In the code:** _publish_solution's docstring reads "Publishes ``sensor_msgs/JointState`` on ``joint_states`` at a fixed rate." but the code actually publishes on "ik_solution" and only in response to each subscription callback, not on a timer.

**Why CI is still green:** Docstrings are not executed and no test inspects `__doc__`; test_ik_node.py only checks the published message's `name`/`position` fields and topic behavior through actual pub/sub, so a factually wrong docstring has zero effect on any assertion.

**The review comment to aim for:**
> This docstring says publishing happens 'at a fixed rate' on `joint_states` — that's `JointStatePublisher`'s behavior, not this method's. `_publish_solution` here fires once per incoming `target_pose` that converges, on the `ik_solution` topic. Looks like a copy-paste from `joint_state_node.py` that wasn't updated; please rewrite it to describe what this method actually does so it doesn't mislead the next reader.


## Nit (style / polish) — 4 findings

### `numpy-7` — Pointless array/list round trip when building the target from the incoming message
**NumPy** · `src/arm_kinematics/ros/ik_node.py` · _on_target_pose: `target_xy = np.array([msg.pose.position.x, msg.pose.position.y]).tolist()`

**In the code:** `target_xy = np.array([msg.pose.position.x, msg.pose.position.y]).tolist()` builds a NumPy array purely to immediately convert it back to a list.

**Why CI is still green:** The resulting `target_xy` is still a length-2 sequence of the same two floats either way, and `solve_ik` accepts any array-like, so both `test_ik_node.py` tests behave identically regardless of whether this line goes through NumPy or not -- the tests only observe the published `JointState`, never how `target_xy` was assembled.

**The review comment to aim for:**
> `np.array([...]).tolist()` round-trips these two floats through NumPy for no reason -- it's equivalent to (and slower/noisier than) the original plain tuple `(msg.pose.position.x, msg.pose.position.y)`. Worth reverting to the simple tuple; introducing NumPy here doesn't buy anything and just adds a confusing extra conversion for readers to puzzle over.

### `ros2-7` — main() drops try/finally cleanup around spin
**ROS 2** · `src/arm_kinematics/ros/ik_node.py` · main(): unconditional `rclpy.spin(node)` then `node.destroy_node()`/`rclpy.shutdown()`, no KeyboardInterrupt/finally

**In the code:** main() is `rclpy.init(); node = IKSolverNode(...); rclpy.spin(node); node.destroy_node(); rclpy.shutdown()` with no try/except/finally, so a KeyboardInterrupt during spin skips cleanup.

**Why CI is still green:** `main()` is only invoked via `if __name__ == "__main__":`; the test suite never imports or calls it (it constructs `IKSolverNode` directly and manages its own executor/shutdown), so this code path has zero test coverage regardless of how it's written.

**The review comment to aim for:**
> If `rclpy.spin(node)` exits via `KeyboardInterrupt` or any other exception (e.g. a callback re-raising), `node.destroy_node()`/`rclpy.shutdown()` never run, leaking the node and its DDS context on Ctrl+C — exactly the ordinary shutdown path for a long-running node. Restore the `try/except KeyboardInterrupt: pass finally: node.destroy_node(); rclpy.shutdown()` pattern used by the sibling `joint_state_node.py` so Ctrl+C produces a clean exit instead of a leaked context.

### `style-6` — Lazy, misleading single-letter/tmp variable names throughout the solve loop
**Python** · `src/arm_kinematics/ik.py` · solve_ik: `tmp`, `data2`, `idx2`, `res` in the inner step loop and restart-selection loop

**In the code:** solve_ik uses `tmp` (FK output), `data2` (position error tensor), `idx2` (best restart index), and `res` (best error / IKResult name collision) as misleading/lazy identifiers throughout the step and restart-selection loops.

**Why CI is still green:** Local variable names have no effect on runtime behavior or any observable output, and pytest/ruff's default rule set does not flag non-descriptive names (no naming-convention linters like N-series or pep8-naming are enabled), so the code still passes every test and `ruff check` cleanly.

**The review comment to aim for:**
> `tmp`, `data2`, `res`, and `idx2` don't tell a reader anything about what they hold — this function already had good names (`pose`, `errors`, `final_errors`, `best_restart`) before; please restore descriptive names so the optimization loop is legible without re-deriving each variable's meaning from its usage.

### `style-7` — Commented-out dead Gauss-Newton block and a context-free TODO left in solve_ik
**Python** · `src/arm_kinematics/ik.py` · solve_ik, just above the Adam optimizer construction inside the restart loop

**In the code:** Just above `optimizer = torch.optim.Adam([q], lr=learning_rate)` sits a commented-out Gauss-Newton block (J = compute_jacobian(...), delta = torch.linalg.lstsq(...).solution, q = q + delta) plus a bare `# TODO: revisit` with no ticket/context.

**Why CI is still green:** Comments are not executed and have no effect on test outcomes or ruff's default rule set (commented-out code is not flagged by E/F rules without enabling ERA001), so the block can sit indefinitely without any automated signal.

**The review comment to aim for:**
> Please remove the commented-out Gauss-Newton attempt (or move it to a design note / linked issue if it's worth preserving context) — dead code in comments rots silently and confuses future readers about whether it's meant to be reinstated. Same for the bare `# TODO: revisit`: either file a ticket and reference it here, or drop the comment; as written it gives no one enough context to act on it.

## Bonus findings (expert tier)

These weren't "planted" — they emerged from an adversarial review of the
whole feature and are worth raising in a real review.

### `bonus-1` — No warm-starting between consecutive targets
**ROS 2 / robotics judgment** · `src/arm_kinematics/ros/ik_node.py`

The bad branch solves every incoming target from scratch with the same fixed
random restarts. For a redundant (or even just multi-solution) arm this means
a *smoothly moving target* can produce joint solutions that jump between IK
branches — multi-radian flips for millimeter target motions, which a real
actuator cannot follow. The reference branch tracks its last published
solution and warm-starts from it (falling back to random restarts when the
warm start fails), keeping motion continuous. No test exercises two nearby
sequential targets, so CI cannot see this. This is the single best
"robotics sense, not just code sense" finding in the exercise.

### `bonus-2` — `frame_id` on the incoming PoseStamped is silently ignored
**ROS 2** · both branches

Both implementations assume the target is expressed in the arm's base frame
and never check `msg.header.frame_id`. Real systems validate the frame (or
transform via tf2) and at minimum log when a target arrives in an unexpected
frame. A good discussion point rather than a required fix at this scale.

## How this was built (provenance)

The two branches were produced by an orchestrated multi-agent workflow
(Claude Code): a reference implementation was authored and gated on the full
test suite; four domain agents (PyTorch / NumPy / ROS 2 / Python style)
designed candidate defects that were required to be test-invisible,
lint-clean, diff-visible, and realistic; a composer agent rewrote the feature
from scratch planting 25 of them; independent verifier agents then re-ran
both suites twice, audited every planted defect against the actual diff, and
blind-reviewed the bad branch (rediscovering the catalog) and strict-reviewed
the good branch (its two real findings were fixed before publication — one
of them is `bonus-1` above).
