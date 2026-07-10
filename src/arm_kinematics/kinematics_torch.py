"""Differentiable forward kinematics for a planar serial arm, in PyTorch.

Mirrors :mod:`arm_kinematics.kinematics_np` but supports batching and
autograd: gradients of the end-effector pose flow back to the joint angles,
which is what enables gradient-based inverse kinematics.
"""

from __future__ import annotations

import torch


def forward_kinematics(link_lengths: torch.Tensor, joint_angles: torch.Tensor) -> torch.Tensor:
    """End-effector pose(s) ``[..., 3]`` -> ``[x, y, theta]``.

    Args:
        link_lengths: shape ``(num_dof,)``.
        joint_angles: shape ``(num_dof,)`` or batched ``(B, num_dof)``.

    Returns:
        Pose tensor of shape ``(3,)`` or ``(B, 3)`` matching the input batching.
    """
    if link_lengths.ndim != 1:
        raise ValueError("link_lengths must be 1-D")
    if joint_angles.shape[-1] != link_lengths.shape[0]:
        raise ValueError(
            f"expected {link_lengths.shape[0]} joint angles in the last dimension, "
            f"got {joint_angles.shape[-1]}"
        )
    cumulative = torch.cumsum(joint_angles, dim=-1)
    x = torch.sum(link_lengths * torch.cos(cumulative), dim=-1)
    y = torch.sum(link_lengths * torch.sin(cumulative), dim=-1)
    theta = cumulative[..., -1]
    return torch.stack([x, y, theta], dim=-1)
