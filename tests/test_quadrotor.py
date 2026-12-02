import torch

from quadnav.core.quadrotor import (
    QuadParams,
    Quadrotor,
    orthonormalize_state,
    quat_to_rot,
    sim_to_state,
    state_to_sim,
)


def run(quad, x, action, seconds):
    steps = round(seconds / quad.p.dt)
    for _ in range(steps):
        x = quad.step(x, action)
    return x


def test_hover_holds_altitude():
    quad = Quadrotor(QuadParams())
    x0 = quad.hover_state(1, torch.tensor([[0.0, 0.0, 2.0]]))
    a = torch.tensor([[quad.p.hover_action, 0.0, 0.0, 0.0]])
    x = run(quad, x0, a, 5.0)
    assert (x[:, 0:3] - x0[:, 0:3]).abs().max() < 0.01


def test_free_fall():
    quad = Quadrotor(QuadParams(drag=0.0))
    x0 = quad.hover_state(1, torch.tensor([[0.0, 0.0, 10.0]]))
    x = run(quad, x0, torch.tensor([[-1.0, 0.0, 0.0, 0.0]]), 1.0)
    expected = 10.0 - 0.5 * 9.81
    assert abs(x[0, 2].item() - expected) < 0.05


def test_rate_tracking_and_unit_quaternion():
    quad = Quadrotor(QuadParams())
    x = quad.hover_state(3)
    a = torch.tensor([[0.0, 0.5, 0.0, 0.0], [0.0, 0.0, -0.5, 0.0], [0.0, 0.0, 0.0, 1.0]])
    x = run(quad, x, a, 0.5)
    expected = torch.tensor([[3.0, 0, 0], [0, -3.0, 0], [0, 0, 3.0]])
    assert torch.allclose(x[:, 10:13], expected, atol=0.05)
    x = run(quad, x, a, 3.0)
    assert torch.allclose(x[:, 6:10].norm(dim=-1), torch.ones(3), atol=1e-5)


def test_state_roundtrip():
    quad = Quadrotor(QuadParams())
    torch.manual_seed(0)
    x = quad.hover_state(64, torch.randn(64, 3))
    x = run(quad, x, torch.rand(64, 4) * 2 - 1, 0.5)
    s = sim_to_state(x)
    assert s.shape == (64, 15)
    x2 = state_to_sim(s)
    assert torch.allclose(quat_to_rot(x2[:, 6:10]), quat_to_rot(x[:, 6:10]), atol=1e-5)
    assert torch.allclose(x2[:, :6], x[:, :6]) and torch.allclose(x2[:, 10:], x[:, 10:])

    noisy = s.clone()
    noisy[:, 6:12] += 0.05 * torch.randn(64, 6)
    fixed = orthonormalize_state(noisy)
    c1, c2 = fixed[:, 6:9], fixed[:, 9:12]
    assert torch.allclose(c1.norm(dim=-1), torch.ones(64), atol=1e-5)
    assert (c1 * c2).sum(-1).abs().max() < 1e-5
