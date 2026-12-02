"""
DreamerV3 agent: the object train_dreamerv3.py and the evaluation code interact with.

Owns WorldModel + ActorCritic + per-env recurrent latent state for acting.

Acting (stateful!)
    The agent keeps, for each of the N envs, the previous RSSM state and previous action.
    act(obs [N, 80], deterministic) does:
        embed = encoder(symlog(obs))
        post  = rssm.obs_step(prev_state, prev_action, embed, is_first)
        a     = actor(feat(post))
        store post and a as the new previous state and action
    reset(mask [N] bool) marks those envs as is_first for the next act() call.
    This MUST be called for every env that `VecQuadEnv.step()` auto-reset
    (done = terminated | truncated), otherwise the latent state carries over
    across episodes. Deterministic acting also uses the posterior mode, so it is
    fully reproducible.

Acting state is kept per env-set size N (allocated lazily from obs.shape[0]), so
the training envs and an eval set of a different size don't share latents.
reset(mask) applies to the set of size len(mask); reset(None) resets every set.

Interface used by the rest of the project:
    agent.reset(mask=None)                    # None = all envs
    agent.act(obs, deterministic=False)       # -> [N, 4] tensor in [-1, 1]
    agent.update(batch) -> dict of floats     # one world-model step + one actor-critic step
    agent.state_dict() / load_state_dict(d)   # checkpointing (train_mbpo.py style)
"""

import torch

from baselines.dreamerv3.actor_critic import ActorCritic
from baselines.dreamerv3.world_model import WorldModel


class DreamerV3Agent:
    def __init__(self, obs_dim, action_dim, num_envs, cfg, device="cuda"):
        self.cfg = cfg
        self.action_dim = action_dim
        self.device = torch.device(device)
        self.wm = WorldModel(obs_dim, action_dim, cfg, self.device)
        self.ac = ActorCritic(self.wm.rssm.feat_dim, action_dim, cfg, self.device)
        self._acting = {}  # N -> {"state", "action", "first"}
        self._new_slot(num_envs)

    def _new_slot(self, n):
        with torch.no_grad():
            state = self.wm.rssm.initial(n)
        self._acting[n] = {
            "state": {k: v.clone() for k, v in state.items()},
            "action": torch.zeros(n, self.action_dim, device=self.device),
            "first": torch.ones(n, dtype=torch.bool, device=self.device),
        }

    def reset(self, mask=None):
        if mask is None:
            for slot in self._acting.values():
                slot["first"].fill_(True)
            return
        slot = self._acting.get(mask.shape[0])
        if slot is not None:
            slot["first"] |= mask.to(self.device)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        n = obs.shape[0]
        if n not in self._acting:
            self._new_slot(n)
        slot = self._acting[n]
        post, _ = self.wm.rssm.obs_step(slot["state"], slot["action"], self.wm.embed(obs), slot["first"],
                                        sample=not deterministic)
        action = self.ac.act(self.wm.rssm.feat(post), deterministic)
        slot["state"], slot["action"] = post, action
        slot["first"].fill_(False)
        return action

    def update_tensors(self, batch):
        """update() without the host sync: returns detached 0-d tensors (CUDA-graph capturable)."""
        posts, wm_metrics = self.wm.train_step(batch)
        return {**wm_metrics, **self.ac.update(self.wm, posts)}

    def update(self, batch):
        metrics = self.update_tensors(batch)
        values = torch.stack([v.float() for v in metrics.values()]).tolist()  # one device sync
        return dict(zip(metrics.keys(), values))

    def state_dict(self):
        return {
            "wm": self.wm.state_dict(),
            "ac": self.ac.state_dict(),
            "wm_optim": self.wm.optim.state_dict(),
            "actor_optim": self.ac.actor_optim.state_dict(),
            "critic_optim": self.ac.critic_optim.state_dict(),
        }

    def load_state_dict(self, d):
        # Load before the first CUDA-graphed update: optimizer state is replaced, not copied in place.
        self.wm.load_state_dict(d["wm"])
        self.ac.load_state_dict(d["ac"])
        self.wm.optim.load_state_dict(d["wm_optim"])
        self.ac.actor_optim.load_state_dict(d["actor_optim"])
        self.ac.critic_optim.load_state_dict(d["critic_optim"])
