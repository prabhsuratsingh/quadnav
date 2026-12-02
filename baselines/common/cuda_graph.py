"""
Capture a full training update (buffer sampling + forward + backward + optimizer
steps) as one CUDA graph, the same pattern as MBPO._graphed for SAC.

The world-model updates are sequential loops of small kernels (a 64-step RSSM
filter, a 15-step imagination, a 3-step latent rollout), so eager mode is bound
by per-op launch overhead, not by the GPU. Replaying a graph removes that.

The captured function must take no arguments, read all inputs from tensors whose
storage stays fixed (e.g. sample from a pre-allocated buffer), avoid host syncs,
and return a dict of tensors. Warm-up calls are real updates.
"""

import torch


class GraphedStep:
    def __init__(self, fn, enabled=True, warmup=3):
        self.fn = fn
        self.enabled = enabled and torch.cuda.is_available()
        self.warmup = warmup
        self.graph = None
        self.out = None

    def _capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(self.warmup):
                self.fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.out = self.fn()
        self.graph = graph

    def __call__(self):
        """Run one update; returns the dict of output tensors (overwritten by the next call)."""
        if self.enabled and self.graph is None:
            try:
                self._capture()
            except RuntimeError as e:
                print(f"CUDA graph capture failed, using eager updates: {str(e).splitlines()[0]}")
                self.enabled = False
        if self.graph is not None:
            self.graph.replay()
            return self.out
        return self.fn()
