import textwrap

import numpy as np
import pytest

from arm_kinematics.urdf import PlanarArm, load_urdf


def _write_urdf(tmp_path, body: str):
    path = tmp_path / "robot.urdf"
    path.write_text(textwrap.dedent(body))
    return path


class TestLoadPlanarArm:
    def test_name_and_dof(self, arm: PlanarArm):
        assert arm.name == "planar_arm"
        assert arm.num_dof == 3

    def test_joint_names_in_chain_order(self, arm: PlanarArm):
        assert arm.joint_names == ("joint_1", "joint_2", "joint_3")

    def test_link_lengths(self, arm: PlanarArm):
        np.testing.assert_allclose(arm.link_lengths, [0.4, 0.3, 0.2])

    def test_joint_limits_shape_and_values(self, arm: PlanarArm):
        limits = arm.joint_limits
        assert limits.shape == (3, 2)
        np.testing.assert_allclose(limits[0], [-np.pi, np.pi], atol=1e-6)
        np.testing.assert_allclose(limits[1], [-2.61799388, 2.61799388])

    def test_fixed_joint_excluded_from_dof(self, arm: PlanarArm):
        assert len(arm.joints) == 4
        assert arm.joints[-1].type == "fixed"


class TestWithinLimits:
    def test_zero_config_is_valid(self, arm: PlanarArm):
        assert arm.within_limits(np.zeros(3))

    def test_boundary_is_inclusive(self, arm: PlanarArm):
        assert arm.within_limits(arm.joint_limits[:, 1])

    def test_violation_detected(self, arm: PlanarArm):
        assert not arm.within_limits(np.array([0.0, 3.0, 0.0]))

    def test_wrong_shape_raises(self, arm: PlanarArm):
        with pytest.raises(ValueError, match="expected 3 joint angles"):
            arm.within_limits(np.zeros(4))


class TestMalformedUrdf:
    def test_joints_ordered_by_chain_not_file_order(self, tmp_path):
        path = _write_urdf(
            tmp_path,
            """\
            <robot name="scrambled">
              <joint name="j2" type="revolute">
                <parent link="a"/><child link="b"/>
                <origin xyz="0.5 0 0"/><axis xyz="0 0 1"/>
                <limit lower="-1" upper="1"/>
              </joint>
              <joint name="j1" type="revolute">
                <parent link="base"/><child link="a"/>
                <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
                <limit lower="-1" upper="1"/>
              </joint>
              <joint name="tip" type="fixed">
                <parent link="b"/><child link="c"/>
                <origin xyz="0.25 0 0"/>
              </joint>
            </robot>
            """,
        )
        arm = load_urdf(path)
        assert arm.joint_names == ("j1", "j2")
        np.testing.assert_allclose(arm.link_lengths, [0.5, 0.25])

    def test_no_joints_raises(self, tmp_path):
        path = _write_urdf(tmp_path, '<robot name="empty"><link name="only"/></robot>')
        with pytest.raises(ValueError, match="no joints"):
            load_urdf(path)

    def test_missing_limits_raises(self, tmp_path):
        path = _write_urdf(
            tmp_path,
            """\
            <robot name="limitless">
              <joint name="j1" type="revolute">
                <parent link="base"/><child link="a"/>
                <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
              </joint>
              <joint name="tip" type="fixed">
                <parent link="a"/><child link="b"/>
                <origin xyz="0.1 0 0"/>
              </joint>
            </robot>
            """,
        )
        with pytest.raises(ValueError, match="missing limits"):
            load_urdf(path).joint_limits

    def test_unterminated_chain_raises_on_link_lengths(self, tmp_path):
        path = _write_urdf(
            tmp_path,
            """\
            <robot name="dangling">
              <joint name="j1" type="revolute">
                <parent link="base"/><child link="a"/>
                <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
                <limit lower="-1" upper="1"/>
              </joint>
            </robot>
            """,
        )
        with pytest.raises(ValueError, match="no downstream joint"):
            load_urdf(path).link_lengths

    def test_wrong_root_element_raises(self, tmp_path):
        path = _write_urdf(tmp_path, '<notarobot name="x"><joint/></notarobot>')
        with pytest.raises(ValueError, match="expected <robot>"):
            load_urdf(path)
