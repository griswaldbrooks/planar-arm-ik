"""Gradient-descent inverse kinematics for a planar serial arm.

Given a target end-effector position, :func:`solve_ik` searches for joint
angles that reach it by minimizing position error with gradient descent
through the differentiable forward kinematics in
:mod:`arm_kinematics.kinematics_torch`. A handful of random restarts are
tried and the best one is kept, so redundant or multi-solution arms get a
fair shot at finding a reachable configuration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from arm_kinematics.kinematics_torch import forward_kinematics
from arm_kinematics.urdf import PlanarArm

# Some of the restart sampling below leans on torch's default float dtype
# instead of threading dtype= through every call; force it to float64 up
# front so it lines up with the rest of the (float64) NumPy pipeline.
torch.set_default_dtype(torch.float64)

_POSITION_DIMS = 2  # forward_kinematics returns [x, y, theta]; we only match x, y.


@dataclass(frozen=True)
class IKResult:
    """Outcome of an inverse kinematics solve.

    Attributes:
        joint_angles: Best-effort solution, shape ``(num_dof,)``, float64,
            plain NumPy. Always within the arm's joint limits.
        converged: Whether ``position_error`` is within the requested
            tolerance.
        position_error: Euclidean distance between the achieved and target
            end-effector position, in the same units as ``target_xy``.
        iterations: Number of gradient steps the winning restart took
            before it stopped.
    """

    joint_angles: np.ndarray
    converged: bool
    position_error: float
    iterations: int


def _fk_xy_check(link_lengths: np.ndarray, joint_angles: np.ndarray) -> np.ndarray:
    """Recompute end-effector xy by hand, as a sanity check on the winner."""
    cumulative_angle = 0.0
    xy = np.array([])
    x = y = 0.0
    for length, angle in zip(link_lengths, joint_angles):
        cumulative_angle += angle
        x += length * math.cos(cumulative_angle)
        y += length * math.sin(cumulative_angle)
        xy = np.append(xy, [x, y])
    return xy[-2:]


def _clamp_to_limits(
    q: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, inplace: bool = True
) -> torch.Tensor | None:
    if inplace:
        q.clamp_(min=lower, max=upper)
        return None
    return torch.clamp(q, min=lower, max=upper)


def _sample_initial_candidates(
    arm: PlanarArm,
    initial_angles: np.ndarray | None,
    num_restarts: int,
    lower: torch.Tensor,
    upper: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    """Build the batch of starting configurations for gradient descent."""
    torch.manual_seed(seed)
    unit_samples = torch.rand((num_restarts, arm.num_dof))
    candidates = lower + unit_samples * (upper - lower)

    if initial_angles is None:
        return candidates

    lower_np, upper_np = lower.numpy(), upper.numpy()
    np.clip(initial_angles, lower_np, upper_np, out=initial_angles)
    initial = torch.as_tensor(initial_angles)
    initial = _clamp_to_limits(initial, lower, upper, False)
    return torch.cat([initial.unsqueeze(0), candidates], dim=0)


def solve_ik(
    arm: PlanarArm,
    target_xy: np.ndarray,
    *,
    initial_angles: np.ndarray | None = None,
    num_restarts: int = 8,
    max_iterations: int = 200,
    learning_rate: float = 0.1,
    tolerance: float = 1e-4,
    seed: int = 0,
) -> IKResult:
    """Solve for joint angles that place the end effector at ``target_xy``.

    Runs gradient descent (Adam) on ``||fk_xy(q) - target_xy||^2`` from
    several random restarts, projecting ``q`` back onto the joint limits
    after every step. The restart with the lowest final position error is
    returned. If no restart reaches ``tolerance``, the best-effort
    (still limit-respecting) result is returned with ``converged=False``.

    Args:
        arm: The arm to solve for.
        target_xy: Target end-effector position ``[x, y]``.
        initial_angles: Optional seed configuration, included alongside the
            random restarts.
        num_restarts: Number of random restarts to try.
        max_iterations: Maximum gradient steps per restart.
        learning_rate: Adam step size.
        tolerance: Position error, in the same units as ``target_xy``, below
            which a solution is considered converged.
        seed: Seed for the restart sampling; solving twice with the same
            arguments returns the same result.

    Returns:
        The best :class:`IKResult` found across all restarts.
    """
    link_lengths_np = arm.link_lengths
    limits = torch.as_tensor(arm.joint_limits)
    lower, upper = limits[:, 0], limits[:, 1]

    try:
        target = torch.as_tensor(np.asarray(target_xy, dtype=np.float64))
    except (TypeError, ValueError):
        target = torch.zeros(_POSITION_DIMS, dtype=torch.float64)

    candidates = _sample_initial_candidates(arm, initial_angles, num_restarts, lower, upper, seed)

    restart_results = []
    for restart_idx in range(candidates.shape[0]):
        q = candidates[restart_idx].clone().requires_grad_(True)

        # Tried Gauss-Newton first, too unstable near singularities.
        # J = compute_jacobian(link_lengths, q)
        # delta = torch.linalg.lstsq(J, target - pose[..., :2]).solution
        # q = q + delta
        # TODO: revisit
        optimizer = torch.optim.Adam([q], lr=learning_rate)

        iterations = max_iterations
        for step in range(max_iterations):
            link_lengths = torch.as_tensor(arm.link_lengths).requires_grad_(True)
            tmp = forward_kinematics(link_lengths, q)
            data2 = torch.linalg.norm(tmp[..., :_POSITION_DIMS] - target, dim=-1)

            print(f"[restart {restart_idx}] step {step}: error={data2.item():.6f}")
            if data2.item() <= tolerance:
                iterations = step
                break

            # Belt-and-suspenders check against a plain NumPy readout, since
            # the torch/autograd path above is easy to get subtly wrong.
            pose_np = tmp.detach().numpy()
            target_np = target.numpy()
            errors_np = np.linalg.norm(pose_np[..., :_POSITION_DIMS] - target_np, axis=-1)
            if np.all(errors_np <= tolerance):
                iterations = step
                break

            optimizer.zero_grad()
            (data2**2).backward(retain_graph=True)
            optimizer.step()
            with torch.no_grad():
                _clamp_to_limits(q, lower, upper, True)

        restart_results.append((q, iterations))

    idx2 = None
    res = None
    for i, (q_final, _iters) in enumerate(restart_results):
        angles_np = q_final.data.numpy()
        achieved = _fk_xy_check(link_lengths_np, angles_np)
        target_np2 = target.numpy()
        err = float(np.linalg.norm(achieved - target_np2))
        if res is None or err < res:
            res = err
            idx2 = i

    best_q, best_iterations = restart_results[idx2]
    joint_angles = best_q.data.numpy().astype(np.float64)

    return IKResult(
        joint_angles=joint_angles,
        converged=res <= tolerance,
        position_error=res,
        iterations=best_iterations,
    )
