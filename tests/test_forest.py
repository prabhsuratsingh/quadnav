import numpy as np
import torch

from quadnav.core import geometry as geo
from quadnav.core.forest import ForestConfig, ForestGenerator, MapBank

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MIXED = {"cylinder": 0.4, "box": 0.2, "sphere": 0.2, "ellipsoid": 0.1, "capsule": 0.1}


def test_generate_deterministic():
    gen = ForestGenerator(ForestConfig(shape_mix=MIXED))
    a = gen.generate(5)
    b = gen.generate(5)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_map_bank_feasible_mix_and_density(tmp_path):
    cfg = ForestConfig(shape_mix=MIXED)
    bank = MapBank.generate(cfg, 40, seed=1, device=DEVICE)
    assert len(bank) == 40

    counts = bank.shape_counts()
    total = sum(counts.values())
    for name, p in MIXED.items():
        assert abs(counts[name] / total - p) < 0.08, (name, counts)

    area = (cfg.x_range[1] - cfg.x_range[0] - 1.0) * (cfg.y_range[1] - cfg.y_range[0])
    per_map = total / len(bank)
    assert 0.5 * cfg.density * area < per_map <= cfg.max_obstacles

    # Start and goal are clear of obstacles.
    for pts in (bank.starts, bank.goals):
        d = geo.sdf(pts[:, None, :], bank.obstacles)[:, 0]
        assert (d > 0.5).all()

    gen = ForestGenerator(cfg)
    for i in range(5):
        assert gen.feasible(bank.obstacles[i].cpu().numpy(), bank.starts[i].cpu(), bank.goals[i].cpu(), DEVICE)

    path = tmp_path / "bank.npz"
    bank.save(path)
    again = MapBank.load(path)
    assert torch.equal(again.obstacles, bank.obstacles.cpu())


def test_blocked_map_is_infeasible():
    cfg = ForestConfig()
    gen = ForestGenerator(cfg)
    wall = geo.make_obstacle("box", [10.0, 0.0, 2.0], [0.3, 6.0, 2.5])
    obs = geo.pad_obstacles([wall], cfg.max_obstacles)
    assert not gen.feasible(obs, np.array([1.0, 0, 2]), np.array([19.0, 0, 2]), DEVICE)
    assert gen.feasible(geo.pad_obstacles([], cfg.max_obstacles), np.array([1.0, 0, 2]), np.array([19.0, 0, 2]), DEVICE)
