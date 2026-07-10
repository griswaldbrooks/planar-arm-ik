from pathlib import Path

import pytest

from arm_kinematics.urdf import PlanarArm, load_urdf

URDF_PATH = Path(__file__).resolve().parents[1] / "urdf" / "planar_arm.urdf"


@pytest.fixture(scope="session")
def arm() -> PlanarArm:
    return load_urdf(URDF_PATH)
