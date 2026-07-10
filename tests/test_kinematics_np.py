import numpy as np
import pytest

from arm_kinematics.kinematics_np import forward_kinematics, jacobian, link_positions

LENGTHS = np.array([0.4, 0.3, 0.2])


class TestForwardKinematics:
    def test_zero_config_reaches_full_extension(self):
        pose = forward_kinematics(LENGTHS, np.zeros(3))
        np.testing.assert_allclose(pose, [0.9, 0.0, 0.0], atol=1e-12)

    def test_first_joint_ninety_degrees(self):
        pose = forward_kinematics(LENGTHS, np.array([np.pi / 2, 0.0, 0.0]))
        np.testing.assert_allclose(pose, [0.0, 0.9, np.pi / 2], atol=1e-12)

    def test_elbow_fold_back(self):
        # Second joint folds the arm back on itself.
        pose = forward_kinematics(LENGTHS, np.array([0.0, np.pi, 0.0]))
        np.testing.assert_allclose(pose, [0.4 - 0.5, 0.0, np.pi], atol=1e-12)

    def test_theta_is_sum_of_angles(self):
        q = np.array([0.3, -0.5, 0.9])
        pose = forward_kinematics(LENGTHS, q)
        assert pose[2] == pytest.approx(q.sum())

    def test_single_link(self):
        pose = forward_kinematics(np.array([1.0]), np.array([np.pi / 4]))
        np.testing.assert_allclose(pose, [np.cos(np.pi / 4), np.sin(np.pi / 4), np.pi / 4])

    def test_mismatched_shapes_raise(self):
        with pytest.raises(ValueError, match="entries"):
            forward_kinematics(LENGTHS, np.zeros(2))

    def test_empty_arm_raises(self):
        with pytest.raises(ValueError, match="at least one joint"):
            forward_kinematics(np.array([]), np.array([]))

    def test_does_not_mutate_inputs(self):
        q = np.array([0.1, 0.2, 0.3])
        q_copy = q.copy()
        forward_kinematics(LENGTHS, q)
        np.testing.assert_array_equal(q, q_copy)


class TestLinkPositions:
    def test_shape(self):
        positions = link_positions(LENGTHS, np.zeros(3))
        assert positions.shape == (4, 2)

    def test_base_at_origin(self):
        positions = link_positions(LENGTHS, np.array([0.7, -0.2, 1.1]))
        np.testing.assert_array_equal(positions[0], [0.0, 0.0])

    def test_tip_matches_forward_kinematics(self):
        q = np.array([0.7, -0.2, 1.1])
        positions = link_positions(LENGTHS, q)
        pose = forward_kinematics(LENGTHS, q)
        np.testing.assert_allclose(positions[-1], pose[:2])

    def test_segment_lengths_preserved(self):
        q = np.array([0.5, 0.5, -1.0])
        positions = link_positions(LENGTHS, q)
        segment_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        np.testing.assert_allclose(segment_lengths, LENGTHS)


class TestJacobian:
    def test_shape(self):
        assert jacobian(LENGTHS, np.zeros(3)).shape == (2, 3)

    def test_zero_config_analytic_values(self):
        J = jacobian(LENGTHS, np.zeros(3))
        # At zero config all links lie along x: dx/dq = 0, dy/dq_j = reach beyond joint j.
        np.testing.assert_allclose(J[0], [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(J[1], [0.9, 0.5, 0.2], atol=1e-12)

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_matches_finite_differences(self, seed):
        rng = np.random.default_rng(seed)
        q = rng.uniform(-np.pi, np.pi, size=3)
        J = jacobian(LENGTHS, q)
        eps = 1e-7
        for j in range(3):
            dq = np.zeros(3)
            dq[j] = eps
            plus = forward_kinematics(LENGTHS, q + dq)[:2]
            minus = forward_kinematics(LENGTHS, q - dq)[:2]
            np.testing.assert_allclose(J[:, j], (plus - minus) / (2 * eps), atol=1e-6)
