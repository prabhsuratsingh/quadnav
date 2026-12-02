import numpy as np
import torch

from quadnav.core.forest import ForestConfig, MapBank
from quadnav.core.quad_env import VecQuadEnv
from quadnav.core.quadrotor import QuadParams, Quadrotor, sim_to_state
from quadnav.eval import run_episodes

from baselines.common.model_diagnostics import kstep_error, prediction_fans
from baselines.common.replay_buffer import ReplayBuffer
from baselines.dynamics.ensemble import EnsembleDynamics
from baselines.mbpo.mbpo import MBPO, MBPOConfig
from baselines.sac.sac import SAC

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fake_batch(n, start=0):
    i = torch.arange(start, start + n, device=DEVICE, dtype=torch.float32)
    return dict(
        state=i[:, None].expand(n, 15), action=torch.zeros(n, 4, device=DEVICE), reward=i,
        next_state=i[:, None].expand(n, 15) + 1, done=torch.zeros(n, device=DEVICE),
        map_id=i.long(), goal=torch.zeros(n, 3, device=DEVICE),
    )


def test_buffer_ring_and_window():
    buf = ReplayBuffer(10, DEVICE)
    buf.add_batch(**fake_batch(7))
    assert set(buf.sample(2000)["reward"].tolist()) == set(range(7))
    buf.add_batch(**fake_batch(6, start=7))
    assert len(buf) == 10
    assert buf.all()["reward"].tolist() == list(range(3, 13))
    assert set(buf.sample(2000)["reward"].tolist()) == set(range(3, 13))
    buf.set_window(4)
    assert len(buf) == 4
    assert set(buf.sample(2000)["reward"].tolist()) == {9, 10, 11, 12}
    buf.add_batch(**fake_batch(2, start=13))
    assert set(buf.sample(2000)["reward"].tolist()) == {11, 12, 13, 14}
    assert buf.sample(5)["map_id"].dtype == torch.long


def quad_transitions(n, seed=0):
    torch.manual_seed(seed)
    quad = Quadrotor(QuadParams(), DEVICE)
    x = quad.hover_state(n, torch.randn(n, 3, device=DEVICE) * 5)
    x[:, 3:6] = torch.randn(n, 3, device=DEVICE) * 2
    x[:, 10:13] = torch.randn(n, 3, device=DEVICE) * 2
    q = torch.randn(n, 4, device=DEVICE) * torch.tensor([4.0, 1, 1, 1], device=DEVICE)
    x[:, 6:10] = q / q.norm(dim=-1, keepdim=True)
    a = torch.rand(n, 4, device=DEVICE) * 2 - 1
    return sim_to_state(x), a, sim_to_state(quad.step(x, a))


def test_ensemble_learns_quadrotor_dynamics():
    s, a, s2 = quad_transitions(30_000)
    dyn = EnsembleDynamics(device=DEVICE)
    logs = dyn.train(s, a, s2, max_epochs=40)
    assert logs["model_epochs"] >= 1

    ts, ta, ts2 = quad_transitions(2000, seed=1)
    pred = dyn.step(ts, ta, deterministic=True)
    err = (pred - ts2).abs().mean(0)
    naive = (ts - ts2).abs().mean(0)
    # Far better than predicting "no change" on every dimension group.
    assert (err[:3].mean() < 0.2 * naive[:3].mean()), (err, naive)
    assert (err[3:6].mean() < 0.2 * naive[3:6].mean()), (err, naive)
    assert (err[12:].mean() < 0.3 * naive[12:].mean()), (err, naive)

    # Translation invariance: shifting the position does not change the predicted Δs.
    ts_shift = ts.clone()
    ts_shift[:, :3] += torch.tensor([3.0, -2.0, 1.0], device=DEVICE)
    mean_a, _ = dyn.predict_all(ts, ta)
    mean_b, _ = dyn.predict_all(ts_shift, ta)
    assert torch.allclose(mean_a, mean_b, atol=1e-5)

    # Epistemic uncertainty grows off-distribution (extreme body rates).
    ood = ts.clone()
    ood[:, 12:15] *= 8
    assert dyn.disagreement(ood, ta).mean() > 2 * dyn.disagreement(ts, ta).mean()


def test_mbpo_smoke():
    bank = MapBank.generate(ForestConfig(), 4, seed=0, device=DEVICE)
    env = VecQuadEnv(bank, 32, seed=0)
    obs = env.reset()
    sac = SAC(env.obs_dim, 4, -np.ones(4), np.ones(4), device=DEVICE, hidden_dim=64)
    dyn = EnsembleDynamics(device=DEVICE, hidden_dim=64)
    cfg = MBPOConfig(batch_size=64, utd=0.1, rollout_batch_size=2000, rollout_chunk=512)
    mbpo = MBPO(env.task, dyn, sac, ReplayBuffer(20_000, DEVICE, env.obs_dim),
                ReplayBuffer(cfg.model_buffer_capacity(), DEVICE, env.obs_dim), cfg)

    for _ in range(40):
        out = env.step(sac.act(obs))
        obs = out["obs"]
        mbpo.env_buffer.add_batch(
            state=out["state"], action=out["action"], reward=out["reward"], next_state=out["next_state"],
            done=out["terminated"].float(), map_id=out["map_id"], goal=out["goal"],
            obs=out["obs_before"], next_obs=out["next_obs"],
        )
    logs = mbpo.train_dynamics()
    assert logs["model_n"] == 1280
    roll = mbpo.generate_model_data(3)
    assert roll["rollout_added"] > 2000
    assert len(mbpo.model_buffer) == min(roll["rollout_added"], 2000 * 3 * cfg.model_retain_generations)
    before = [p.detach().clone() for p in sac.actor.parameters()]
    logs = mbpo.train_policy(32)  # CUDA-graphed on GPU
    assert logs is not None and np.isfinite(list(logs.values())).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, sac.actor.parameters()))
    target_before = [p.detach().clone() for p in sac.critic1_target.parameters()]
    mbpo.train_policy(32)
    assert any(not torch.equal(a, b) for a, b in zip(target_before, sac.critic1_target.parameters()))

    # Model rewards come from the exact task functions, and cached observations
    # match recomputed ones (float16 storage) for both buffers.
    b = mbpo.model_buffer.sample(256)
    r, term, _ = env.task.outcome(b["state"], b["action"], b["next_state"], b["goal"], b["map_id"])
    assert torch.allclose(r, b["reward"]) and torch.equal(term.float(), b["done"])
    for buf in (mbpo.model_buffer, mbpo.env_buffer):
        b = buf.sample(256)
        for key, skey in (("obs", "state"), ("next_obs", "next_state")):
            fresh = env.task.obs(b[skey], b["goal"], b["map_id"])
            assert (fresh - b[key]).abs().max() < 5e-3

    eval_env = VecQuadEnv(bank, 4, max_steps=20)
    eps = run_episodes(eval_env, lambda o, e: sac.act(o, deterministic=True), torch.arange(4))
    fans = prediction_fans(dyn, eps[0]["states"], eps[0]["actions"], k=5)
    assert fans.shape == (len(eps[0]["actions"]), dyn.num_elites, 5, 3)
    errs = kstep_error(dyn, eps, k=5)
    assert len(errs) == 5 and all(np.isfinite(errs))
