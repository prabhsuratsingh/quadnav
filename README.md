# QuadNav

A GPU-batched quadrotor navigation benchmark in pure PyTorch. Drones fly through procedurally generated 3D obstacle fields, and the train and test splits differ in obstacle shape, density and motion, to test generalization.

**Status:** pre-release. The environment is packaged as `quadnav`, and the v1 task suites, test maps and evaluation protocol are defined ([docs/PROTOCOL.md](docs/PROTOCOL.md)); the freeze becomes final at the first release. See [docs/PLAN.md](docs/PLAN.md) for the roadmap and [docs/original-design.md](docs/original-design.md) for the design rationale.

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

Six suites (`Open`, `Forest`, `Mixed`, `ShapeOOD`, `DensityOOD`, `Dynamic`) each train on one obstacle distribution and test on frozen splits that ship with the package. To evaluate a trained policy and aggregate over seeds:

```python
from quadnav.eval import evaluate_suite, save_result
result = evaluate_suite(policy, "ShapeOOD", device="cuda", track="standard",
                        budget="sample_efficiency", env_steps=100_000, seed=0, algorithm="my-agent")
save_result(result, "results/my-agent/ShapeOOD/s0.json")
```

```bash
uv run python -m quadnav.eval.aggregate "results/**/*.json"     # IQM + 95% bootstrap CIs over seeds
```

The dynamics are the v1 default unless you ask for more: physical presets (Crazyflie 2.x, a 5-inch FPV quad), a motor model with per-motor actions, domain randomization, sensor noise, action latency and wind ([docs/DYNAMICS.md](docs/DYNAMICS.md)):

```python
env = quadnav.make("QuadNav-Forest-v1", num_envs=1024, device="cuda", dynamics="crazyflie-realistic")
```

Policies observe 64 range rays by default, or a body-mounted depth image, or (privileged track) the nearest obstacles' geometry ([docs/OBSERVATIONS.md](docs/OBSERVATIONS.md)):

```python
env = quadnav.make("QuadNav-Forest-v1", num_envs=1024, device="cuda", obs_mode="depth")   # or "state+map"
```

```bash
uv run python -m scripts.demo_scripted --suite Forest --maps 8 --out runs/demo   # fly episodes, save .npz + videos
uv run python -m quadnav.viz.replay runs/demo/episode_000.npz --rays             # MuJoCo viewer
uv run python -m scripts.show_obs --suite Forest --obs-mode depth --out runs/obs.png   # what the policy sees
```

Reference agents live in `baselines/` (not part of the package) and run from the repo root:

```bash
uv run python -m baselines.train_mbpo --suite Forest --total-steps 100000   # MBPO (--model-free for SAC), then the protocol
uv run python -m baselines.train_tdmpc2 --suite Forest --total-steps 100000
uv run python -m baselines.train_mbpo --stage stage3_cylinders              # research stages still work
uv run python -m baselines.run_experiments --profile smoke                   # sweep from baselines/configs/experiments.yaml
```
