import numpy as np
import pytest
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from arm_kinematics.ros.joint_state_node import JointStatePublisher


@pytest.fixture
def ros_context():
    rclpy.init()
    yield
    rclpy.shutdown()


def _spin_until_message(publisher_node: Node, timeout_sec: float = 5.0) -> JointState:
    """Spin the publisher alongside a capture node until one message arrives."""
    received: list[JointState] = []
    capture = rclpy.create_node("capture")
    capture.create_subscription(JointState, "joint_states", received.append, 10)

    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(publisher_node)
    executor.add_node(capture)
    try:
        deadline = capture.get_clock().now().nanoseconds + int(timeout_sec * 1e9)
        while not received and capture.get_clock().now().nanoseconds < deadline:
            executor.spin_once(timeout_sec=0.1)
    finally:
        executor.shutdown()
        capture.destroy_node()

    if not received:
        pytest.fail("no JointState message received before timeout")
    return received[0]


class TestJointStatePublisher:
    def test_publishes_joint_names_from_urdf(self, ros_context, arm):
        node = JointStatePublisher(arm, publish_rate_hz=50.0)
        try:
            msg = _spin_until_message(node)
            assert msg.name == ["joint_1", "joint_2", "joint_3"]
        finally:
            node.destroy_node()

    def test_publishes_set_angles(self, ros_context, arm):
        node = JointStatePublisher(arm, publish_rate_hz=50.0)
        try:
            node.set_joint_angles(np.array([0.1, -0.2, 0.3]))
            msg = _spin_until_message(node)
            np.testing.assert_allclose(msg.position, [0.1, -0.2, 0.3])
        finally:
            node.destroy_node()

    def test_rejects_angles_outside_limits(self, ros_context, arm):
        node = JointStatePublisher(arm)
        try:
            with pytest.raises(ValueError, match="violate limits"):
                node.set_joint_angles(np.array([0.0, 3.0, 0.0]))
        finally:
            node.destroy_node()

    def test_message_is_stamped(self, ros_context, arm):
        node = JointStatePublisher(arm, publish_rate_hz=50.0)
        try:
            msg = _spin_until_message(node)
            assert msg.header.stamp.sec > 0 or msg.header.stamp.nanosec > 0
        finally:
            node.destroy_node()
