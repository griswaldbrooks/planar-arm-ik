import numpy as np
import pytest
import torch

from arm_kinematics import kinematics_np, kinematics_torch

LENGTHS = torch.tensor([0.4, 0.3, 0.2], dtype=torch.float64)


class TestForwardKinematicsTorch:
    def test_agrees_with_numpy_on_random_configs(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            q_np = rng.uniform(-np.pi, np.pi, size=3)
            pose_np = kinematics_np.forward_kinematics(LENGTHS.numpy(), q_np)
            pose_torch = kinematics_torch.forward_kinematics(
                LENGTHS, torch.from_numpy(q_np)
            )
            np.testing.assert_allclose(pose_torch.numpy(), pose_np, atol=1e-12)

    def test_batched_matches_unbatched(self):
        torch.manual_seed(7)
        batch = torch.rand(16, 3, dtype=torch.float64) * 2 - 1
        batched = kinematics_torch.forward_kinematics(LENGTHS, batch)
        assert batched.shape == (16, 3)
        for i in range(16):
            single = kinematics_torch.forward_kinematics(LENGTHS, batch[i])
            torch.testing.assert_close(batched[i], single)

    def test_gradient_matches_analytic_jacobian(self):
        q_values = [0.3, -0.7, 1.2]
        q = torch.tensor(q_values, dtype=torch.float64, requires_grad=True)
        pose = kinematics_torch.forward_kinematics(LENGTHS, q)

        J_analytic = kinematics_np.jacobian(LENGTHS.numpy(), np.array(q_values))
        J_autograd = torch.autograd.functional.jacobian(
            lambda angles: kinematics_torch.forward_kinematics(LENGTHS, angles), q
        )
        np.testing.assert_allclose(J_autograd[:2].numpy(), J_analytic, atol=1e-12)
        # d(theta)/dq is 1 for every joint.
        np.testing.assert_allclose(J_autograd[2].detach().numpy(), np.ones(3))
        assert pose.requires_grad

    def test_gradient_flows_through_loss(self):
        q = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        target = torch.tensor([0.5, 0.5], dtype=torch.float64)
        pose = kinematics_torch.forward_kinematics(LENGTHS, q)
        loss = torch.sum((pose[:2] - target) ** 2)
        loss.backward()
        assert q.grad is not None
        assert not torch.allclose(q.grad, torch.zeros(3, dtype=torch.float64))

    def test_wrong_last_dim_raises(self):
        with pytest.raises(ValueError, match="joint angles"):
            kinematics_torch.forward_kinematics(LENGTHS, torch.zeros(4, dtype=torch.float64))

    def test_multidim_lengths_raise(self):
        with pytest.raises(ValueError, match="1-D"):
            kinematics_torch.forward_kinematics(
                torch.zeros(2, 2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
            )
