    
from dataclasses import dataclass
from pathlib import Path

from flask import json
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from discretize import discretize


@dataclass
class Model:
        n_states: int
        visited: np.ndarray
        n_sa: np.ndarray
        R: np.ndarray
        P_sa: np.ndarray
        P_next: np.ndarray
        P_prob: np.ndarray

def collect_transitions(episodes, seed=0):
        if episodes < 1:
            raise ValueError("episodes must be >= 1")

        env = gym.make("CartPole-v1")
        env.action_space.seed(seed)

        transitions = {
            "obs": [],
            "action": [],
            "reward": [],
            "next_obs": [],
            "terminated": [],
            "episode": []
        }

        try:
            for ep in range(episodes):
                obs, _ = env.reset(seed=seed * 100000 + ep)
                done = False

                while not done:
                    action = env.action_space.sample()

                    next_obs, reward, terminated, truncated, _ = env.step(action)

                    transitions["obs"].append(obs.copy())
                    transitions["action"].append(action)
                    transitions["reward"].append(reward)
                    transitions["next_obs"].append(next_obs.copy())
                    transitions["terminated"].append(terminated)
                    transitions["episode"].append(ep)

                    obs = next_obs
                    done = terminated or truncated
        finally:
            env.close()

        return {
            key: np.asarray(value)
            for key, value in transitions.items()
        }
def build_model(transitions, bins=10):
        
        states = discretize(transitions["obs"], bins)
        next_states = discretize(transitions["next_obs"], bins)

        n_states = bins ** 4

        actions = transitions["action"]
        rewards = transitions["reward"]
        terminated = transitions["terminated"]

        # Gán trạng thái thất bại
        next_states[terminated] = n_states

        # Mã hóa cặp (state, action)
        sa = states * 2 + actions

        # Đếm số lần xuất hiện của từng cặp (s, a)
        n_sa = np.bincount(
            sa,
            minlength=n_states * 2
        ).reshape(n_states, 2)

        visited = n_sa > 0

        # Tính tổng reward của mỗi cặp (s, a)
        reward_sum = np.bincount(
            sa,
            weights=rewards,
            minlength=n_states * 2
        ).reshape(n_states, 2)

        # Tính reward trung bình
        R = np.zeros((n_states, 2))
        R[visited] = reward_sum[visited] / n_sa[visited]

        # Đếm các bộ (s, a, s') đã xuất hiện
        pairs = np.column_stack((sa, next_states))

        unique_pairs, counts = np.unique(
            pairs,
            axis=0,
            return_counts=True
        )

        # Biểu diễn transition probability dạng thưa
        P_sa = unique_pairs[:, 0]
        P_next = unique_pairs[:, 1]
        P_prob = counts / n_sa.ravel()[P_sa]

        return Model(
            n_states=n_states,
            visited=visited,
            n_sa=n_sa,
            R=R,
            P_sa=P_sa,
            P_next=P_next,
            P_prob=P_prob
        )
def q_values(model, V, gamma=0.99):
        V = np.asarray(V, dtype=float)

        if V.shape != (model.n_states + 1,):
            raise ValueError("Invalid V shape")

        # Tính tổng P(s'|s,a) * V(s')
        expected_values = np.bincount(
            model.P_sa,
            weights=model.P_prob * V[model.P_next],
            minlength=model.n_states * 2
        ).reshape(model.n_states, 2)

        # Tính Q(s,a)
        Q = model.R + gamma * expected_values

        # Cặp (s,a) chưa từng xuất hiện có Q = 0
        Q[~model.visited] = 0.0

        return Q
def plot_reward_by_samples(results, path):
        groups = {}

        for row in results["grid"]:
            if row["bins"] != 10:
                continue

            episodes = row["episodes"]

            groups.setdefault(episodes, []).append([
                row["reward_mean"],
                row["sa_visited_pct"]
            ])

        if not groups:
            raise ValueError("No results for 10 bins")

        episodes = sorted(groups)

        means = np.array([
            np.mean(groups[ep], axis=0)
            for ep in episodes
        ])

        stds = np.array([
            np.std(groups[ep], axis=0)
            for ep in episodes
        ])

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        labels = [
            "Mean evaluation reward",
            "Visited state-action pairs (%)"
        ]

        for i, ax in enumerate(axes):
            ax.errorbar(
                episodes,
                means[:, i],
                yerr=stds[:, i],
                marker="o",
                capsize=4
            )

            ax.set_xscale("log")
            ax.set_xticks(episodes)
            ax.set_xticklabels(episodes)
            ax.set_xlabel("Sample episodes")
            ax.set_ylabel(labels[i])
            ax.set_title(labels[i])
            ax.grid(True, alpha=0.3)

        fig.suptitle("CartPole - Effect of Sample Size (10 bins)")
        fig.tight_layout()

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)

if __name__ == "__main__":
                
            root = Path(__file__).resolve().parents[1]
            results_path = root / "results" / "results.json"
            output_path = root / "results" / "reward_by_samples.png"
    
            if results_path.exists():
                with open(results_path, encoding="utf-8") as f:
                    results = json.load(f)
    
                plot_reward_by_samples(results, output_path)
                print("Saved:", output_path)
            else:
                print("Waiting for turn 7 experiment results.")   