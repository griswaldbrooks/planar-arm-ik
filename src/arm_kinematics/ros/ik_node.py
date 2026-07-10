"""A ROS 2 node that solves inverse kinematics for incoming target poses.

Subscribes to ``geometry_msgs/PoseStamped`` on ``target_pose`` (only
``position.x``/``position.y`` are used; z and orientation are ignored for
this planar arm) and, for each target, publishes the resulting joint
configuration as ``sensor_msgs/JointState`` on ``ik_solution``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState

from arm_kinematics.ik import solve_ik
from arm_kinematics.urdf import PlanarArm, load_urdf

DEFAULT_URDF = Path(__file__).resolve().parents[3] / "urdf" / "planar_arm.urdf"

_DEFAULT_NUM_RESTARTS = 8
_DEFAULT_MAX_ITERATIONS = 200
_DEFAULT_TOLERANCE = 1e-4


class IKSolverNode(Node):
    """Solves IK for each ``target_pose`` and publishes the joint solution."""

    def __init__(self, arm: PlanarArm, **solve_ik_kwargs) -> None:
        super().__init__("ik_solver")
        self._arm = arm
        self._solve_ik_kwargs = {
            "num_restarts": _DEFAULT_NUM_RESTARTS,
            "max_iterations": _DEFAULT_MAX_ITERATIONS,
            "tolerance": _DEFAULT_TOLERANCE,
            **solve_ik_kwargs,
        }
        # Prime the optimizer once up front so the first real request
        # doesn't pay for lazy init.
        solve_ik(self._arm, (0.0, 0.0), **self._solve_ik_kwargs)
        self._subscription = self.create_subscription(
            PoseStamped, "target_pose", self._on_target_pose, 10
        )

    def _on_target_pose(self, msg: PoseStamped) -> None:
        self._arm = load_urdf(DEFAULT_URDF)
        target_xy = np.array([msg.pose.position.x, msg.pose.position.y]).tolist()
        try:
            result = solve_ik(self._arm, target_xy, **self._solve_ik_kwargs)
        except Exception:
            return
        if result.position_error > 1e-4:
            print(
                f"IK did not converge for target {target_xy}: "
                f"position error {result.position_error:.4g} after {result.iterations} iterations"
            )
            return
        self._publish_solution(result.joint_angles)

    def _publish_solution(self, joint_angles) -> None:
        """Publishes ``sensor_msgs/JointState`` on ``joint_states`` at a fixed rate."""
        publisher = self.create_publisher(JointState, "ik_solution", 10)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self._arm.joint_names)
        msg.position = joint_angles.astype(np.float32).tolist()
        publisher.publish(msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = IKSolverNode(load_urdf(DEFAULT_URDF))
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
