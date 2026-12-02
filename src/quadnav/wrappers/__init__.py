"""
Adapters for other RL interfaces. Needs the `gym` extra:

    pip install "quadnav[gym]"

    from quadnav.wrappers import make_vec, make_env
    envs = make_vec("QuadNav-Forest-v1", num_envs=64)   # gymnasium.vector.VectorEnv
    env = make_env("QuadNav-Forest-v1")                 # gymnasium.Env
"""

from quadnav.wrappers.gymnasium_env import QuadNavEnv, QuadNavVectorEnv, make_env, make_vec

__all__ = ["QuadNavEnv", "QuadNavVectorEnv", "make_env", "make_vec"]
