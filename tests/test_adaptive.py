"""The adaptive SAC baseline: histories, the identifier, and the three training variants."""

import json

import pytest
import torch

import quadnav
from quadnav import EmbodimentConfig, VecQuadEnv, get_suite
from baselines import train_adaptive
from baselines.adaptive.history import TOKEN_DIM, DroneIdentifier, HistoryReplayBuffer, HistoryTracker


def fly_and_store(n=6, steps=60, horizon=5, max_steps=13):
    """Random flight with many episode ends; returns the buffer and the histories the tracker saw."""
    suite = get_suite("CrossEmbodiment")
    env = VecQuadEnv(suite.load_split("in_dist"), n, suite.task, max_steps=max_steps, seed=0, episode_schedule=True,
                     embodiment=EmbodimentConfig())
    buf = HistoryReplayBuffer(n * steps, n, horizon, "cpu", obs_dim=env.obs_dim)
    tracker, seen, obs, g = HistoryTracker(horizon), [], env.reset(), torch.Generator().manual_seed(0)
    for _ in range(steps):
        seen.append(tracker.observe(obs, env.steps).clone())
        action = torch.rand(n, 4, generator=g) * 0.6 - 0.5
        tracker.record(action)
        out = env.step(action)
        buf.add_batch(state=out["state"], action=out["action"], reward=out["reward"], next_state=out["next_state"],
                      done=out["terminated"].float(), map_id=out["map_id"], goal=out["goal"], t=out["t"],
                      obs=out["obs_before"], next_obs=out["next_obs"])
        obs = out["obs"]
    return env, buf, torch.cat(seen)


def test_replayed_histories_match_the_ones_seen_in_flight():
    """What the policy is trained on is what it sees when flying (up to the buffer's float16)."""
    env, buf, seen = fly_and_store()
    idx, t = torch.arange(len(buf)), buf.data["t"]
    assert (t == 0).sum() > env.n  # episodes really ended
    h = buf.history(idx, t, 1)
    assert h.shape == (len(buf), 5, TOKEN_DIM) and torch.allclose(h, seen, atol=2e-2)
    assert torch.equal(h[..., -1].sum(1), t.clamp(max=5))  # one valid token per earlier step of this episode
    assert (h[t == 0] == 0).all()
    # the history of next_obs is the current transition followed by the history of obs
    nxt = buf.history(idx, t, 0)
    assert (nxt[:, 0, -1] == 1).all() and torch.allclose(nxt[:, 1:], h[:, :-1])


def test_history_buffer_refuses_to_wrap():
    _, buf, _ = fly_and_store(steps=4)
    row = {k: v[:6] for k, v in buf.data.items()}
    with pytest.raises(ValueError):
        buf.add_batch(**row)


def test_identifier_learns_from_motion_only():
    _, buf, _ = fly_and_store()
    torch.manual_seed(0)
    ident = DroneIdentifier(5, slice(80, 84), code_dim=4, lr=3e-3)
    ident.set_scale(buf.data["obs"].float(), buf.data["next_obs"].float())
    first = float(ident.update(buf.sample(256)))
    for _ in range(150):
        last = float(ident.update(buf.sample(256)))
    assert last < 0.5 * first
    assert ident.code(buf.sample(8)["history"]).shape == (8, 4)


@pytest.mark.parametrize("variant,track,extra", [("plain", "standard", 0), ("oracle", "privileged", 9), ("adaptive", "standard", 8)])
def test_every_variant_trains_scores_and_reloads(tmp_path, monkeypatch, variant, track, extra):
    monkeypatch.setattr(train_adaptive, "load_maps",
                        lambda f, n, s, d, m=None: get_suite("CrossEmbodiment").load_split("in_dist", d))
    args = ["--variant", variant, "--device", "cpu", "--run-dir", str(tmp_path), "--total-steps", "192", "--warmup-steps", "96",
            "--num-envs", "8", "--batch-size", "16", "--sac-hidden", "16", "--code-dim", "8", "--horizon", "4", "--utd", "0.1",
            "--eval-every", "1000", "--eval-episodes", "2", "--protocol-episodes", "2", "--train-payload", "1.0", "1.3"]
    r = train_adaptive.main(train_adaptive.parse_args(args))
    assert r["track"] == track and r["algorithm"] == train_adaptive.ALGORITHM[variant] and r["train_payload"] == [1.0, 1.3]
    ckpt = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert ckpt["agent"]["sac"]["actor"]["net.0.weight"].shape[1] == 84 + extra
    again = train_adaptive.main(train_adaptive.parse_args(["--score", str(tmp_path), "--device", "cpu", "--protocol-episodes", "2"]))
    assert again["splits"] == r["splits"] == json.load(open(tmp_path / "protocol.json"))["splits"]
