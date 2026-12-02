"""
How good is the learned model on real trajectories?

  prediction_fans: open-loop k-step predictions from every step, one per elite,
                   replaying the actions that were actually taken -> replay overlay
  kstep_error:     mean position error of those predictions vs horizon
"""

import numpy as np
import torch


@torch.no_grad()
def prediction_fans(dynamics, states, actions, k=10):
    """
    states [T+1, 15], actions [T, 4] (numpy or tensors)
    returns predicted positions [T, num_elites, k, 3] (NaN past the episode end)
    """
    dev = dynamics.device
    s = torch.as_tensor(states, dtype=torch.float32, device=dev)
    a = torch.as_tensor(actions, dtype=torch.float32, device=dev)
    t_len = a.shape[0]
    e = dynamics.ensemble_size

    cur = s[:-1][None].expand(e, -1, -1).contiguous()  # every member starts from every real state
    out = torch.full((e, t_len, k, 3), float("nan"), device=dev)
    starts = torch.arange(t_len, device=dev)
    for j in range(k):
        idx = starts + j
        valid = idx < t_len
        act = a[idx.clamp(max=t_len - 1)][None].expand(e, -1, -1)
        cur = dynamics.predict_members(cur, act)
        out[:, :, j] = torch.where(valid[None, :, None], cur[..., :3], out[:, :, j])

    return out[dynamics.elites].permute(1, 0, 2, 3).cpu().numpy()


@torch.no_grad()
def kstep_error(dynamics, episodes, k=15):
    """Mean ||p_hat - p|| for horizons 1..k over all start points of the given episodes."""
    errs = [[] for _ in range(k)]
    for ep in episodes:
        fans = prediction_fans(dynamics, ep["states"], ep["actions"], k)  # [T, E, k, 3]
        pos = ep["states"][:, :3]
        t_len = fans.shape[0]
        for j in range(k):
            idx = np.arange(t_len) + j + 1
            ok = idx < len(pos)
            if ok.any():
                errs[j].append(np.linalg.norm(fans[ok, :, j] - pos[idx[ok]][:, None], axis=-1).reshape(-1))
    return [float(np.mean(np.concatenate(e))) if e else float("nan") for e in errs]
