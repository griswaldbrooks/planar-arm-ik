"""Gradient-descent inverse kinematics for a planar serial arm.

Given a target end-effector position, :func:`solve_ik` searches for joint
angles that reach it by minimizing position error with gradient descent
through the differentiable forward kinematics in
:mod:`arm_kinematics.kinematics_torch`. Multiple random restarts are
optimized as a single batch (no Python loop over restarts) so redundant or
multi-solution arms get a fair chance at finding a reachable configuration,
and the best restart is returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from arm_kinematics.kinematics_torch import forward_kinematics
from arm_kinematics.urdf import PlanarArm

_POSITION_DIMS = 2  # forward_kinematics returns [x, y, theta]; we only match x, y.


@dataclass(frozen=True)
class IKResult:
    """Outcome of an inverse kinematics solve.

    Attributes:
        joint_angles: Best-effort solution, shape ``(num_dof,)``, float64,
            plain NumPy (detached from the optimization graph). Always
            within the arm's joint limits.
        converged: Whether ``position_error`` is within the requested
            tolerance.
        position_error: Euclidean distance between the achieved and target
            end-effector position, in the same units as ``target_xy``.
        iterations: Number of gradient steps taken before the solve stopped —
            fewer than ``max_iterations`` when a restart reached ``tolerance``
            early.
    """

    joint_angles: np.ndarray
    converged: bool
    position_error: float
    iterations: int


def _sample_initial_candidates(
    arm: PlanarArm,
    initial_angles: np.ndarray | None,
    num_restarts: int,
    lower: torch.Tensor,
    upper: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    """Build the batch of starting configurations for gradient descent.

    ``num_restarts`` configurations are sampled uniformly within the joint
    limits using a local, seeded generator (so solving IK never perturbs
    global RNG state). If ``initial_angles`` is given it is included as one
    additional candidate, clamped to the limits.
    """
    generator = torch.Generator().manual_seed(seed)
    unit_samples = torch.rand((num_restarts, arm.num_dof), generator=generator, dtype=torch.float64)
    candidates = lower + unit_samples * (upper - lower)

    if initial_angles is None:
        return candidates

    initial = torch.as_tensor(np.asarray(initial_angles, dtype=np.float64))
    initial = torch.clamp(initial, min=lower, max=upper)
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
    several random restarts in parallel, projecting ``q`` back onto the
    joint limits after every step. The restart with the lowest final
    position error is returned. If no restart reaches ``tolerance``, the
    best-effort (still limit-respecting) result is returned with
    ``converged=False``.

    Args:
        arm: The arm to solve for.
        target_xy: Target end-effector position ``[x, y]``.
        initial_angles: Optional seed configuration, included alongside the
            random restarts.
        num_restarts: Number of random restarts to optimize in parallel.
        max_iterations: Maximum gradient steps per restart.
        learning_rate: Adam step size.
        tolerance: Position error, in the same units as ``target_xy``, below
            which a solution is considered converged.
        seed: Seed for the restart sampling; solving twice with the same
            arguments returns the same result.

    Returns:
        The best :class:`IKResult` found across all restarts.
    """
    link_lengths = torch.as_tensor(arm.link_lengths)
    limits = torch.as_tensor(arm.joint_limits)
    lower, upper = limits[:, 0], limits[:, 1]
    target = torch.as_tensor(np.asarray(target_xy, dtype=np.float64))

    q = _sample_initial_candidates(arm, initial_angles, num_restarts, lower, upper, seed)
    q = q.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([q], lr=learning_rate)

    iterations = max_iterations
    for step in range(max_iterations):
        pose = forward_kinematics(link_lengths, q)
        errors = torch.linalg.norm(pose[..., :_POSITION_DIMS] - target, dim=-1)
        if bool(torch.min(errors) <= tolerance):
            iterations = step
            break

        optimizer.zero_grad()
        torch.sum(errors**2).backward()
        optimizer.step()
        with torch.no_grad():
            q.clamp_(min=lower, max=upper)

    with torch.no_grad():
        final_pose = forward_kinematics(link_lengths, q)
        final_errors = torch.linalg.norm(final_pose[..., :_POSITION_DIMS] - target, dim=-1)
        best_restart = int(torch.argmin(final_errors))

    best_angles = q[best_restart].detach().numpy().astype(np.float64)
    best_error = float(final_errors[best_restart])

    return IKResult(
        joint_angles=best_angles,
        converged=best_error <= tolerance,
        position_error=best_error,
        iterations=iterations,
    )
