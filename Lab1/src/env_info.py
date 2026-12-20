"""Thông số của môi trường CartPole và MountainCar (mục 2)."""
import sys

import gymnasium as gym
import numpy as np

ENV_NAMES = ("CartPole-v1", "MountainCar-v0")


def _termination(env):
    """Điều kiện kết thúc (terminated), đọc từ thuộc tính của môi trường."""
    e = env.unwrapped
    if hasattr(e, "x_threshold"):
        deg = np.degrees(e.theta_threshold_radians)
        return f"|x| > {e.x_threshold} hoặc |θ| > {deg:.0f}° ({e.theta_threshold_radians:.4f} rad)"
    if hasattr(e, "goal_position"):
        return f"vị trí >= {e.goal_position} và vận tốc >= {e.goal_velocity}"
    raise ValueError(f"Chưa hỗ trợ môi trường {env.spec.id}")


def get_env_info(name):
    """Trả về dict thông số của môi trường `name`."""
    env = gym.make(name)
    try:
        env.reset(seed=0)
        _, reward, *_ = env.step(0)
        obs_space, act_space = env.observation_space, env.action_space
        return {
            "name": name,
            "observation_space": str(obs_space),
            "obs_dim": int(obs_space.shape[0]),
            "state_type": "liên tục" if isinstance(obs_space, gym.spaces.Box) else "rời rạc",
            "action_space": str(act_space),
            "n_actions": int(act_space.n),
            "action_type": "rời rạc" if isinstance(act_space, gym.spaces.Discrete) else "liên tục",
            "reward_per_step": float(reward),
            "terminated_when": _termination(env),
            "max_episode_steps": env.spec.max_episode_steps,  # mặc định của Gymnasium, đủ số bước này thì truncated
        }
    finally:
        env.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows có thể mặc định cp1252, không in được tiếng Việt
    for env_name in ENV_NAMES:
        for key, value in get_env_info(env_name).items():
            print(f"{key:18}: {value}")
        print()
