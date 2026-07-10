"""A ROS 2 node that solves inverse kinematics for incoming target poses.

Subscribes to ``geometry_msgs/PoseStamped`` on ``target_pose`` (only
``position.x``/``position.y`` are used; z and orientation are ignored for
this planar arm) and, for each target, publishes the resulting joint
configuration as ``sensor_msgs/JointState`` on ``ik_solution``. Targets the
solver cannot reach within tolerance are logged and dropped rather than
published, since there is no joint configuration to report.

Consecutive targets are solved warm-started from the previous solution so a
smoothly moving target yields a smoothly moving arm instead of hopping
between IK branches; random restarts are only used when the warm start
fails (or for the first target).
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


class IKSolverNode(Node):
    """Solves IK for each ``target_pose`` and publishes the joint solution."""

    def __init__(self, arm: PlanarArm, **solve_ik_kwargs) -> None:
        super().__init__("ik_solver")
        self._arm = arm
        self._solve_ik_kwargs = solve_ik_kwargs
        self._last_solution: np.ndarray | None = None
        self._subscription = self.create_subscription(
            PoseStamped, "target_pose", self._on_target_pose, 10
        )
        self._publisher = self.create_publisher(JointState, "ik_solution", 10)

    def _on_target_pose(self, msg: PoseStamped) -> None:
        target_xy = (msg.pose.position.x, msg.pose.position.y)
        result = self._solve(target_xy)
        if not result.converged:
            self.get_logger().warning(
                f"IK did not converge for target {target_xy}: "
                f"position error {result.position_error:.4g} after {result.iterations} iterations"
            )
            return
        self._last_solution = result.joint_angles
        self._publish_solution(result.joint_angles)

    def _solve(self, target_xy: tuple[float, float]):
        """Solve warm-started from the previous solution, keeping the arm's
        motion continuous; fall back to random restarts when that fails."""
        if self._last_solution is not None:
            warm = solve_ik(
                self._arm,
                target_xy,
                **{**self._solve_ik_kwargs, "initial_angles": self._last_solution, "num_restarts": 0},
            )
            if warm.converged:
                return warm
        return solve_ik(self._arm, target_xy, **self._solve_ik_kwargs)

    def _publish_solution(self, joint_angles) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self._arm.joint_names)
        msg.position = joint_angles.tolist()
        self._publisher.publish(msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = IKSolverNode(load_urdf(DEFAULT_URDF))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
