import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState

from arm_kinematics.kinematics_np import forward_kinematics
from arm_kinematics.ros.ik_node import IKSolverNode


@pytest.fixture
def ros_context():
    rclpy.init()
    yield
    rclpy.shutdown()


def _make_target_pose(x: float, y: float) -> PoseStamped:
    msg = PoseStamped()
    msg.pose.position.x = x
    msg.pose.position.y = y
    return msg


def _spin_for(node, publisher, capture, target_msg, timeout_sec: float) -> list[JointState]:
    """Publish ``target_msg`` and spin until a solution arrives or time runs out."""
    received: list[JointState] = []
    capture.create_subscription(JointState, "ik_solution", received.append, 10)

    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(publisher)
    executor.add_node(capture)
    try:
        deadline = capture.get_clock().now().nanoseconds + int(timeout_sec * 1e9)
        publisher_topic = publisher.create_publisher(PoseStamped, "target_pose", 10)
        # Give the subscription a moment to match before publishing.
        executor.spin_once(timeout_sec=0.1)
        publisher_topic.publish(target_msg)
        while not received and capture.get_clock().now().nanoseconds < deadline:
            executor.spin_once(timeout_sec=0.1)
    finally:
        executor.shutdown()
    return received


class TestIKSolverNode:
    def test_publishes_solution_for_reachable_target(self, ros_context, arm):
        node = IKSolverNode(arm, seed=0)
        publisher = rclpy.create_node("publisher")
        capture = rclpy.create_node("capture")
        try:
            target = (0.5, 0.2)
            received = _spin_for(node, publisher, capture, _make_target_pose(*target), timeout_sec=5.0)

            assert received, "no JointState message received before timeout"
            msg = received[0]
            assert list(msg.name) == list(arm.joint_names)
            achieved_xy = forward_kinematics(arm.link_lengths, np.array(msg.position))[:2]
            np.testing.assert_allclose(achieved_xy, target, atol=1e-3)
        finally:
            node.destroy_node()
            publisher.destroy_node()
            capture.destroy_node()

    def test_publishes_nothing_for_unreachable_target(self, ros_context, arm):
        node = IKSolverNode(arm, seed=0)
        publisher = rclpy.create_node("publisher")
        capture = rclpy.create_node("capture")
        try:
            received = _spin_for(
                node, publisher, capture, _make_target_pose(5.0, 5.0), timeout_sec=2.0
            )
            assert not received
        finally:
            node.destroy_node()
            publisher.destroy_node()
            capture.destroy_node()
