from pathlib import Path

import numpy as np
import pytest

from arm_kinematics.ik import IKResult, solve_ik
from arm_kinematics.kinematics_np import forward_kinematics
from arm_kinematics.urdf import PlanarArm, load_urdf

URDF_4DOF_PATH = Path(__file__).resolve().parents[1] / "urdf" / "planar_arm_4dof.urdf"

# The 3-DOF fixture arm has link lengths [0.4, 0.3, 0.2] (total reach 0.9).
# Targets in this annulus are comfortably reachable without hugging a limit.
REACHABLE_TARGETS = [
    (0.5, 0.2),
    (-0.4, 0.4),
    (0.1, -0.6),
    (-0.6, -0.1),
]


@pytest.fixture(scope="module")
def arm_4dof() -> PlanarArm:
    return load_urdf(URDF_4DOF_PATH)


def _fk_xy(arm: PlanarArm, joint_angles: np.ndarray) -> np.ndarray:
    return forward_kinematics(arm.link_lengths, joint_angles)[:2]


class TestSolveIkConvergence:
    @pytest.mark.parametrize("target_xy", REACHABLE_TARGETS)
    def test_reaches_target_within_tolerance(self, arm, target_xy):
        result = solve_ik(arm, target_xy, seed=0)

        assert result.converged
        assert result.position_error <= 1e-3
        np.testing.assert_allclose(_fk_xy(arm, result.joint_angles), target_xy, atol=1e-3)

    @pytest.mark.parametrize("target_xy", REACHABLE_TARGETS)
    def test_solution_respects_joint_limits(self, arm, target_xy):
        result = solve_ik(arm, target_xy, seed=1)
        assert arm.within_limits(result.joint_angles)

    def test_unreachable_target_does_not_converge_but_stays_in_limits(self, arm):
        result = solve_ik(arm, (5.0, 5.0), seed=0)

        assert not result.converged
        assert arm.within_limits(result.joint_angles)
        assert result.position_error > 1e-3

    def test_accepts_initial_angles(self, arm):
        result = solve_ik(arm, (0.5, 0.2), initial_angles=np.zeros(arm.num_dof), seed=0)

        assert result.converged
        np.testing.assert_allclose(_fk_xy(arm, result.joint_angles), [0.5, 0.2], atol=1e-3)


class TestSolveIkDeterminism:
    def test_same_seed_gives_same_result(self, arm):
        first = solve_ik(arm, (0.5, 0.2), seed=7)
        second = solve_ik(arm, (0.5, 0.2), seed=7)

        np.testing.assert_array_equal(first.joint_angles, second.joint_angles)
        assert first.converged == second.converged
        assert first.position_error == second.position_error
        assert first.iterations == second.iterations


class TestIKResultShape:
    def test_field_types_and_shapes(self, arm):
        result = solve_ik(arm, (0.5, 0.2), seed=0)

        assert isinstance(result, IKResult)
        assert isinstance(result.joint_angles, np.ndarray)
        assert result.joint_angles.shape == (arm.num_dof,)
        assert result.joint_angles.dtype == np.float64
        assert isinstance(result.converged, bool)
        assert isinstance(result.position_error, float)
        assert isinstance(result.iterations, int)


class TestRedundantArm:
    def test_4dof_arm_reaches_target(self, arm_4dof):
        result = solve_ik(arm_4dof, (0.5, 0.3), seed=0)

        assert result.converged
        np.testing.assert_allclose(_fk_xy(arm_4dof, result.joint_angles), [0.5, 0.3], atol=1e-3)
        assert arm_4dof.within_limits(result.joint_angles)
