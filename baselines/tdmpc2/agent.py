"""
TD-MPC2 agent: the object train_tdmpc2.py and the evaluation code interact with.

Owns WorldModel + Planner. It's stateful because of the planner's warm-start
mean per env.

Interface used by the rest of the project (same as dreamerv3/agent.py, so the
training and eval code can treat both alike):
    agent.reset(mask=None)                    # None = all envs. Clears warm-start plans.
    agent.act(obs, deterministic=False)       # -> [N, 4] tensor in [-1, 1], via Planner.plan
    agent.update(batch) -> dict of floats     # one WorldModel.update on a window from SequenceBuffer
    agent.state_dict() / load_state_dict(d)

Acting cost: planning is about 6 iterations x 512 samples x 3 steps per env step,
which is much heavier than SAC/MBPO's single actor forward pass. train_tdmpc2.py
logs the wall-clock cost per env step (`act_ms`).
`cfg.act_with_prior=True` acts with pi(z) only (no planning), the paper's ablation.

Evaluation with the existing tools:
    agent.reset(torch.ones(env.n, dtype=torch.bool))
    episodes = eval.rollout.run_episodes(env, lambda o, e: agent.act(o, deterministic=True), map_ids)
The planner keeps a warm-start mean per env-set size, so eval sets don't clobber
the training envs' plans unless they have the same N.
"""

import torch

from baselines.tdmpc2.planner import Planner
from baselines.tdmpc2.world_model import WorldModel


class TDMPC2Agent:
    def __init__(self, obs_dim, action_dim, num_envs, cfg, device="cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = WorldModel(obs_dim, action_dim, cfg, self.device)
        self.planner = Planner(self.model, action_dim, num_envs, cfg)

    def reset(self, mask=None):
        self.planner.reset(mask)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        self.model.eval()
        if self.cfg.act_with_prior:
            action, _, mean = self.model.pi(self.model.encode(obs))
            return mean if deterministic else action
        return self.planner.plan(obs, deterministic)

    def update_tensors(self, batch):
        """update() without the host sync: returns detached 0-d tensors (CUDA-graph capturable)."""
        return self.model.update(batch)

    def update(self, batch):
        metrics = self.update_tensors(batch)
        values = torch.stack([v.float() for v in metrics.values()]).tolist()  # one device sync
        return dict(zip(metrics.keys(), values))

    def state_dict(self):
        return {
            "model": self.model.state_dict(),
            "optim": self.model.optim.state_dict(),
            "pi_optim": self.model.pi_optim.state_dict(),
        }

    def load_state_dict(self, d):
        self.model.load_state_dict(d["model"])
        self.model.optim.load_state_dict(d["optim"])
        self.model.pi_optim.load_state_dict(d["pi_optim"])
