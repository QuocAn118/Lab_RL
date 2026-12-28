"""Chạy policy trên CartPole thật và vẽ biểu đồ so sánh reward (mục 4e)."""
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discretize import discretize


def evaluate(policy, bins=10, episodes=100, seed=1000000):
    """Chạy `policy` trên CartPole-v1.

    Input: policy là mảng bins**4 phần tử (mỗi phần tử là action 0 hoặc 1).
    Output: mảng tổng reward của từng episode.
    """
    if episodes < 1:
        raise ValueError("episodes must be >= 1")

    env = gym.make("CartPole-v1")
    rewards = np.zeros(episodes)

    try:
        for ep in range(episodes):
            # Mỗi episode một seed riêng để chạy lại vẫn ra cùng kết quả
            obs, _ = env.reset(seed=seed + ep)
            done = False

            while not done:
                # discretize nhận mảng (N, 4) nên bọc obs thành 1 hàng
                states = discretize([obs], bins)
                state = states[0]
                action = int(policy[state])

                obs, reward, terminated, truncated, _ = env.step(action)
                rewards[ep] = rewards[ep] + reward
                done = terminated or truncated
    finally:
        env.close()

    return rewards


def plot_rewards(rewards, path):
    """Vẽ boxplot reward.

    Input: rewards là dict {tên: mảng reward}, path là đường dẫn file PNG.
    Output: không trả về gì, ghi ra file.
    """
    names = list(rewards.keys())
    data = []
    for name in names:
        data.append(rewards[name])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names)
    ax.set_ylabel("Reward per episode")
    ax.set_title("CartPole-v1: reward comparison")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
