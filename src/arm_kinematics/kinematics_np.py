"""Analytic forward kinematics for a planar serial arm, in NumPy.

Conventions: joint ``i`` rotates about z; link ``i`` extends along the local
x axis with length ``link_lengths[i]``. The end-effector pose is ``(x, y,
theta)`` in the base frame, where ``theta`` is the accumulated rotation.
"""

from __future__ import annotations

import numpy as np


def _validate(link_lengths: np.ndarray, joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray(link_lengths, dtype=np.float64)
    q = np.asarray(joint_angles, dtype=np.float64)
    if lengths.ndim != 1 or q.ndim != 1:
        raise ValueError("link_lengths and joint_angles must be 1-D")
    if lengths.shape != q.shape:
        raise ValueError(
            f"link_lengths has {lengths.shape[0]} entries but joint_angles has {q.shape[0]}"
        )
    if lengths.shape[0] == 0:
        raise ValueError("arm must have at least one joint")
    return lengths, q


def forward_kinematics(link_lengths: np.ndarray, joint_angles: np.ndarray) -> np.ndarray:
    """End-effector pose ``[x, y, theta]`` for the given joint angles."""
    lengths, q = _validate(link_lengths, joint_angles)
    cumulative = np.cumsum(q)
    x = float(np.sum(lengths * np.cos(cumulative)))
    y = float(np.sum(lengths * np.sin(cumulative)))
    theta = float(cumulative[-1])
    return np.array([x, y, theta])


def link_positions(link_lengths: np.ndarray, joint_angles: np.ndarray) -> np.ndarray:
    """Positions of each joint and the tool tip, shape ``(num_dof + 1, 2)``.

    Row 0 is the base (always the origin); row ``i`` is the far end of
    link ``i``. Useful for plotting and collision checks.
    """
    lengths, q = _validate(link_lengths, joint_angles)
    cumulative = np.cumsum(q)
    steps = np.stack([lengths * np.cos(cumulative), lengths * np.sin(cumulative)], axis=1)
    positions = np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])
    return positions


def jacobian(link_lengths: np.ndarray, joint_angles: np.ndarray) -> np.ndarray:
    """Analytic position Jacobian, shape ``(2, num_dof)``.

    Row 0 is ``dx/dq``, row 1 is ``dy/dq``. Column ``j`` accounts for every
    link at or beyond joint ``j``, since rotating joint ``j`` moves all of
    them.
    """
    lengths, q = _validate(link_lengths, joint_angles)
    cumulative = np.cumsum(q)
    sin_terms = lengths * np.sin(cumulative)
    cos_terms = lengths * np.cos(cumulative)
    # Reverse-cumulative sums: column j sums contributions from joints >= j.
    dx = -np.cumsum(sin_terms[::-1])[::-1]
    dy = np.cumsum(cos_terms[::-1])[::-1]
    return np.stack([dx, dy])
