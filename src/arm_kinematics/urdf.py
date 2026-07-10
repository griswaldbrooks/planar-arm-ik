"""Minimal URDF parsing for planar serial arms.

This is not a general URDF library: it supports the subset needed for a
planar chain of revolute joints about z, with each link extending along the
local x axis, terminated by an optional fixed tool joint.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Joint:
    """A single URDF joint, in chain order."""

    name: str
    type: str
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    lower: float | None = None
    upper: float | None = None


@dataclass(frozen=True)
class PlanarArm:
    """A planar serial arm parsed from a URDF file."""

    name: str
    joints: tuple[Joint, ...]

    @property
    def revolute_joints(self) -> tuple[Joint, ...]:
        return tuple(j for j in self.joints if j.type == "revolute")

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.revolute_joints)

    @property
    def num_dof(self) -> int:
        return len(self.revolute_joints)

    @property
    def link_lengths(self) -> np.ndarray:
        """Length of the link following each revolute joint.

        For this planar convention, the link driven by revolute joint ``i``
        extends along local x until the origin of the next joint in the
        chain, so its length is the x offset of that next joint's origin.
        """
        lengths = []
        for i, joint in enumerate(self.joints):
            if joint.type != "revolute":
                continue
            if i + 1 >= len(self.joints):
                raise ValueError(
                    f"revolute joint {joint.name!r} has no downstream joint to "
                    "define its link length; terminate the chain with a fixed joint"
                )
            lengths.append(self.joints[i + 1].origin_xyz[0])
        return np.asarray(lengths, dtype=np.float64)

    @property
    def joint_limits(self) -> np.ndarray:
        """Array of shape (num_dof, 2) with [lower, upper] per revolute joint."""
        limits = []
        for joint in self.revolute_joints:
            if joint.lower is None or joint.upper is None:
                raise ValueError(f"revolute joint {joint.name!r} is missing limits")
            limits.append((joint.lower, joint.upper))
        return np.asarray(limits, dtype=np.float64)

    def within_limits(self, joint_angles: np.ndarray) -> bool:
        """Return True if every angle lies inside its joint's limits."""
        q = np.asarray(joint_angles, dtype=np.float64)
        if q.shape != (self.num_dof,):
            raise ValueError(f"expected {self.num_dof} joint angles, got shape {q.shape}")
        limits = self.joint_limits
        return bool(np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1]))


def _parse_origin_xyz(joint_elem: ET.Element) -> tuple[float, float, float]:
    origin = joint_elem.find("origin")
    if origin is None:
        return (0.0, 0.0, 0.0)
    xyz = origin.get("xyz", "0 0 0").split()
    if len(xyz) != 3:
        raise ValueError(f"malformed origin xyz {origin.get('xyz')!r}")
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


def _parse_joint(joint_elem: ET.Element) -> Joint:
    name = joint_elem.get("name")
    jtype = joint_elem.get("type")
    if name is None or jtype is None:
        raise ValueError("joint element is missing a name or type attribute")

    parent = joint_elem.find("parent")
    child = joint_elem.find("child")
    if parent is None or child is None or parent.get("link") is None or child.get("link") is None:
        raise ValueError(f"joint {name!r} is missing parent/child links")

    lower = upper = None
    limit = joint_elem.find("limit")
    if limit is not None:
        lower_attr, upper_attr = limit.get("lower"), limit.get("upper")
        lower = float(lower_attr) if lower_attr is not None else None
        upper = float(upper_attr) if upper_attr is not None else None

    return Joint(
        name=name,
        type=jtype,
        parent=parent.get("link"),
        child=child.get("link"),
        origin_xyz=_parse_origin_xyz(joint_elem),
        lower=lower,
        upper=upper,
    )


def load_urdf(path: str | Path) -> PlanarArm:
    """Parse a planar-arm URDF into a :class:`PlanarArm`.

    Joints are ordered by walking the kinematic chain from the root link,
    not by their order of appearance in the file.
    """
    tree = ET.parse(path)
    robot = tree.getroot()
    if robot.tag != "robot":
        raise ValueError(f"expected <robot> root element, found <{robot.tag}>")
    name = robot.get("name", "unnamed")

    joints = [_parse_joint(elem) for elem in robot.findall("joint")]
    if not joints:
        raise ValueError("URDF contains no joints")

    by_parent = {j.parent: j for j in joints}
    if len(by_parent) != len(joints):
        raise ValueError("branching chains are not supported: duplicate parent links")

    children = {j.child for j in joints}
    roots = [j.parent for j in joints if j.parent not in children]
    if len(set(roots)) != 1:
        raise ValueError(f"expected exactly one root link, found {sorted(set(roots))}")

    ordered: list[Joint] = []
    link = roots[0]
    while link in by_parent:
        joint = by_parent[link]
        ordered.append(joint)
        link = joint.child

    return PlanarArm(name=name, joints=tuple(ordered))
