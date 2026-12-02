import torch

FIELDS = {
    "state": 15,
    "action": 4,
    "reward": 0,
    "next_state": 15,
    "done": 0,
    "map_id": -1,
    "goal": 3,
    "t": 0,  # episode step of `state` (obstacles may move)
}


class ReplayBuffer:
    """
    Ring buffer of raw transitions, stored on the training device.

    Observations are cached in float16 when obs_dim is given: they are computed
    anyway when a transition is created (env step / model rollout), and
    re-casting rays for every SAC batch would dominate training time.

    Sampling draws uniformly from the newest `window` transitions (all of them
    by default). MBPO's model buffer uses the window to keep only the latest
    rollout generations without reallocating. Sampling is CUDA-graph safe: it
    reads the size and pointer from device tensors.
    """

    def __init__(self, capacity, device="cuda", obs_dim=None):
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.obs_dim = obs_dim
        self.fields = dict(FIELDS)
        if obs_dim:
            self.fields.update(obs=obs_dim, next_obs=obs_dim)
        self.data = {}
        for name, dim in self.fields.items():
            if dim == -1:
                self.data[name] = torch.zeros(self.capacity, dtype=torch.long, device=self.device)
            elif dim == 0:
                self.data[name] = torch.zeros(self.capacity, device=self.device)
            elif name in ("obs", "next_obs"):
                self.data[name] = torch.zeros(self.capacity, dim, dtype=torch.float16, device=self.device)
            else:
                self.data[name] = torch.zeros(self.capacity, dim, device=self.device)
        self.ptr = 0
        self.size = 0
        self.window = self.capacity
        self._ptr_t = torch.zeros((), dtype=torch.long, device=self.device)
        self._window_t = torch.zeros((), dtype=torch.long, device=self.device)

    def _sync(self):
        self._ptr_t.fill_(self.ptr)
        self._window_t.fill_(max(1, min(self.size, self.window)))

    def add_batch(self, **batch):
        n = batch["state"].shape[0]
        if n == 0:
            return
        if n > self.capacity:
            batch = {k: v[-self.capacity :] for k, v in batch.items()}
            n = self.capacity
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.capacity
        for name in self.fields:
            v = batch.get(name, 0) if name == "t" else batch[name]  # static-map callers may omit t
            dtype = self.data[name].dtype
            self.data[name][idx] = v.to(dtype) if torch.is_tensor(v) else torch.as_tensor(v, dtype=dtype, device=self.device)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)
        self._sync()

    def set_window(self, window):
        """Sample only from the newest `window` transitions."""
        self.window = int(min(window, self.capacity))
        self._sync()

    def sample(self, batch_size):
        back = (torch.rand(batch_size, device=self.device) * self._window_t).long()
        back = torch.minimum(back, self._window_t - 1)  # float rounding at large windows
        idx = (self._ptr_t - 1 - back) % self.capacity
        return {k: (v[idx].float() if v.dtype == torch.float16 else v[idx]) for k, v in self.data.items()}

    def all(self):
        """All stored transitions, oldest first (ignores the window)."""
        if self.size < self.capacity:
            return {k: v[: self.size] for k, v in self.data.items()}
        order = (torch.arange(self.capacity, device=self.device) + self.ptr) % self.capacity
        return {k: v[order] for k, v in self.data.items()}

    def __len__(self):
        return min(self.size, self.window)
