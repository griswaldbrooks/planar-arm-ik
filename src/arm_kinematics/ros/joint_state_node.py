"""A ROS 2 node that publishes the arm's joint states.

Publishes ``sensor_msgs/JointState`` on ``joint_states`` at a fixed rate.
The joint angles come from an internal setter (:meth:`set_joint_angles`) so
other code — an IK solver, a trajectory generator — can drive the arm.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from arm_kinematics.urdf import PlanarArm, load_urdf

DEFAULT_URDF = Path(__file__).resolve().parents[3] / "urdf" / "planar_arm.urdf"


class JointStatePublisher(Node):
    """Publishes the current joint angles of a :class:`PlanarArm`."""

    def __init__(self, arm: PlanarArm, publish_rate_hz: float = 10.0) -> None:
        super().__init__("joint_state_publisher")
        self._arm = arm
        self._joint_angles = np.zeros(arm.num_dof)
        self._publisher = self.create_publisher(JointState, "joint_states", 10)
        self._timer = self.create_timer(1.0 / publish_rate_hz, self._publish)

    def set_joint_angles(self, joint_angles: np.ndarray) -> None:
        """Update the angles that will be published, validating against limits."""
        q = np.asarray(joint_angles, dtype=np.float64)
        if not self._arm.within_limits(q):
            raise ValueError(f"joint angles {q.tolist()} violate limits for {self._arm.name!r}")
        self._joint_angles = q

    def _publish(self) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self._arm.joint_names)
        msg.position = self._joint_angles.tolist()
        self._publisher.publish(msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = JointStatePublisher(load_urdf(DEFAULT_URDF))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
