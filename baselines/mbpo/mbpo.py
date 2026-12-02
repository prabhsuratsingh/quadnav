"""
MBPO (Janner et al. 2019) for the vectorized, hybrid quadrotor task.

Real env -> env buffer -> ensemble learns Δs.
Branched k-step rollouts from real states: policy(obs) -> ensemble -> exact
task.outcome on the sample's own map -> model buffer.
SAC trains on a mix of real (real_ratio) and model transitions. Observations
are rebuilt from raw states at sampling time.

With model_free=True this reduces to plain SAC on the same env (the baseline).
"""

from dataclasses import dataclass

import torch


@dataclass
class MBPOConfig:
    model_free: bool = False
    batch_size: int = 256
    utd: float = 1.0  # SAC updates per real transition
    real_ratio: float = 0.05

    model_train_freq: int = 1000  # real transitions between model training/rollouts
    model_max_epochs: int = 50
    model_batch_size: int = 256
    model_max_data: int = 400_000  # train the ensemble on the most recent transitions

    rollout_batch_size: int = 20_000  # branch points per model generation
    rollout_chunk: int = 4096
    # Rollout length rises linearly from k_min to k_max between these real-step counts.
    rollout_schedule: tuple = (20_000, 150_000, 1, 15)
    model_retain_generations: int = 4
    cuda_graph: bool = True  # capture the SAC update (sampling + obs + update) in a CUDA graph
    # Moving obstacles in model rollouts: "exact" uses their true future poses (privileged,
    # the hybrid design), "frozen" keeps them where they were at the branch point.
    rollout_motion: str = "exact"

    def model_buffer_capacity(self):
        return self.rollout_batch_size * self.rollout_schedule[3] * self.model_retain_generations


class MBPO:
    def __init__(self, task, dynamics, sac, env_buffer, model_buffer, cfg: MBPOConfig):
        self.task = task
        self.dynamics = dynamics
        self.sac = sac
        self.env_buffer = env_buffer
        self.model_buffer = model_buffer
        self.cfg = cfg
        self.device = env_buffer.device
        self._update_credit = 0.0
        self._graphs = {}

    # ------------------------------------------------------------------
    def rollout_length(self, real_steps):
        s0, s1, k0, k1 = self.cfg.rollout_schedule
        frac = min(max((real_steps - s0) / max(s1 - s0, 1), 0.0), 1.0)
        return int(round(k0 + frac * (k1 - k0)))

    def train_dynamics(self):
        d = self.env_buffer.all()
        n = self.cfg.model_max_data
        return self.dynamics.train(
            d["state"][-n:], d["action"][-n:], d["next_state"][-n:],
            batch_size=self.cfg.model_batch_size, max_epochs=self.cfg.model_max_epochs,
        )

    @torch.no_grad()
    def generate_model_data(self, k):
        """Branched rollouts of length k from real states. Returns stats."""
        cfg = self.cfg
        self.model_buffer.set_window(cfg.rollout_batch_size * k * cfg.model_retain_generations)
        start = self.env_buffer.sample(cfg.rollout_batch_size)

        probe = {k: v[:256] for k, v in start.items()}
        a_probe = self.sac.act(self.task.obs(probe["state"], probe["goal"], probe["map_id"], probe["t"]))
        disagreement = float(self.dynamics.disagreement(probe["state"], a_probe).mean())

        # Moving obstacles: "exact" poses them at each imagined step's true time,
        # "frozen" keeps them where they were at the branch point.
        advance = 1.0 if cfg.rollout_motion == "exact" else 0.0
        added, rew_sum, term_sum = 0, 0.0, 0
        for c in range(0, cfg.rollout_batch_size, cfg.rollout_chunk):
            s = start["state"][c : c + cfg.rollout_chunk]
            g = start["goal"][c : c + cfg.rollout_chunk]
            m = start["map_id"][c : c + cfg.rollout_chunk]
            t = start["t"][c : c + cfg.rollout_chunk]
            o = self.task.obs(s, g, m, t)
            for _ in range(k):
                a = self.sac.act(o)
                s2 = self.dynamics.step(s, a)
                r, term, _ = self.task.outcome(s, a, s2, g, m, t, freeze_time=not advance)
                t2 = t + advance
                o2 = self.task.obs(s2, g, m, t2)
                self.model_buffer.add_batch(
                    state=s, action=a, reward=r, next_state=s2, done=term.float(), map_id=m, goal=g, t=t,
                    obs=o, next_obs=o2,
                )
                added += s.shape[0]
                rew_sum += r.sum().item()
                term_sum += int(term.sum())
                keep = ~term
                if not keep.any():
                    break
                s, g, m, t, o = s2[keep], g[keep], m[keep], t2[keep], o2[keep]

        return {
            "rollout_k": k,
            "rollout_added": added,
            "rollout_reward": rew_sum / max(added, 1),
            "rollout_term_frac": term_sum / max(added, 1),
            "model_disagreement": disagreement,
            "model_buffer": len(self.model_buffer),
        }

    # ------------------------------------------------------------------
    def _mode(self):
        return "real" if self.cfg.model_free or self.model_buffer.size == 0 else "mixed"

    def _batch(self, mode):
        cfg = self.cfg
        if mode == "real":
            return self.env_buffer.sample(cfg.batch_size)
        n_real = int(round(cfg.batch_size * cfg.real_ratio))
        real = self.env_buffer.sample(n_real)
        model = self.model_buffer.sample(cfg.batch_size - n_real)
        return {k: torch.cat([real[k], model[k]]) for k in real}

    def _to_sac(self, b):
        return b["obs"], b["action"], b["reward"], b["next_obs"], b["done"]

    def _update_once(self, mode):
        return self.sac.update(*self._to_sac(self._batch(mode)))

    def _graphed(self, mode):
        """Capture one full update (sample -> obs -> SAC step) as a CUDA graph."""
        if mode not in self._graphs:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):  # warm-up updates are real updates
                    self._update_once(mode)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._update_once(mode)
            self._graphs[mode] = (graph, out)
        return self._graphs[mode]

    def train_policy(self, new_transitions):
        """Run utd * new_transitions SAC updates (fractional credit carried over)."""
        self._update_credit += self.cfg.utd * new_transitions
        n = int(self._update_credit)
        self._update_credit -= n
        if n == 0:
            return None
        mode = self._mode()
        graph = None
        if self.cfg.cuda_graph and self.device.type == "cuda":
            try:
                graph, out = self._graphed(mode)
            except RuntimeError as e:  # e.g. an autograd graph on the parameters kept alive elsewhere
                print(f"CUDA graph capture failed, using eager updates: {str(e).splitlines()[0]}")
                self.cfg.cuda_graph = False
        for _ in range(n):
            if graph is not None:
                graph.replay()
            else:
                out = self._update_once(mode)
        return {k: float(v) for k, v in out.items()}
