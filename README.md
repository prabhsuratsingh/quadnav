# QuadNav

A GPU-batched quadrotor navigation benchmark in pure PyTorch. Drones fly through procedurally generated 3D obstacle fields, and the train and test splits differ in obstacle shape, density and motion, to test generalization.

**Status:** pre-release. The environment is packaged as `quadnav`, and the task suites are not frozen yet. See [docs/PLAN.md](docs/PLAN.md) for the roadmap and [docs/original-design.md](docs/original-design.md) for the design rationale.

```bash
uv sync --all-extras
uv run pytest
uv run python -m scripts.bench_env --num-envs 4096     # env throughput
```

```python
import torch
import quadnav

env = quadnav.make("QuadNav-Forest-v1", num_envs=1024, device="cuda")   # native torch vector env
obs = env.reset()
out = env.step(torch.zeros(1024, 4, device="cuda"))  # dict: obs, reward, terminated, truncated, info, episode, ...

from quadnav.wrappers import make_vec, make_env       # gymnasium adapters (needs the `gym` extra)
envs = make_vec("QuadNav-Forest-v1", num_envs=64)     # gymnasium.vector.VectorEnv
```

Reference agents live in `baselines/` (not part of the package) and run from the repo root:

```bash
uv run python -m baselines.train_mbpo --stage stage3_cylinders              # MBPO (--model-free for SAC)
uv run python -m baselines.train_tdmpc2 --stage stage3_cylinders
uv run python -m baselines.run_experiments --profile smoke                   # sweep from baselines/configs/experiments.yaml
```
