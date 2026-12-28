"""Chạy toàn bộ thí nghiệm của Lab 1 và ghi kết quả vào results/."""
import json
import sys
from pathlib import Path

import numpy as np

from env_info import ENV_NAMES, get_env_info
from evaluate import evaluate, plot_rewards
from model import build_model, collect_transitions
from policy_iteration import policy_iteration
from random_agent import run_random
from value_iteration import value_iteration

SEEDS = [0, 1, 2, 3, 4]
BINS_LIST = [5, 10, 15]
SAMPLE_LIST = [100, 500, 1000, 10000]
GAMMA = 0.99
TOL = 1e-6
COMPARE_BINS = 10
COMPARE_EPISODES = 10000
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def take_first_episodes(transitions, episodes):
    """Lấy các transition thuộc `episodes` episode đầu tiên. Trả về dict mới."""
    keep = transitions["episode"] < episodes
    subset = {}
    for key in transitions:
        subset[key] = transitions[key][keep]
    return subset


def summarize(rewards):
    """Nhận mảng reward, trả về dict mean, std, min, max."""
    return {
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards)),
        "min": float(np.min(rewards)),
        "max": float(np.max(rewards)),
    }


def remove_deltas(info):
    """Bỏ danh sách deltas (rất dài) trước khi ghi file JSON."""
    short_info = {}
    for key in info:
        if key != "deltas":
            short_info[key] = info[key]
    return short_info


def run_random_experiment():
    """Chạy Random Agent. Trả về (dict thống kê, reward CartPole của 5 seed)."""
    stats = {}
    cartpole_rewards = None

    for name in ENV_NAMES:
        all_rewards = []
        for seed in SEEDS:
            rewards = run_random(name, episodes=100, seed=seed)
            all_rewards.append(rewards)

        # Gộp reward của 5 seed thành một mảng để tính thống kê
        joined = np.concatenate(all_rewards)
        stats[name] = summarize(joined)

        if name == "CartPole-v1":
            cartpole_rewards = joined

    return stats, cartpole_rewards


def run_configuration(transitions, bins, episodes, seed):
    """Dựng model, giải bằng VI rồi đánh giá một cấu hình.

    Output: (model, reward, info của VI, một dòng của bảng grid).
    """
    model = build_model(transitions, bins)
    policy, V, info = value_iteration(model, gamma=GAMMA, tol=TOL)
    rewards = evaluate(policy, bins=bins, episodes=100)

    row = {
        "bins": bins,
        "episodes": episodes,
        "seed": seed,
        "transitions": int(len(transitions["action"])),
        "sa_visited_pct": float(model.visited.mean() * 100),
        "iters": int(info["iters"]),
        "sec": float(info["sec"]),
        "reward_mean": float(rewards.mean()),
        "reward_std": float(rewards.std()),
    }
    return model, rewards, info, row


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    env_info = {}
    for name in ENV_NAMES:
        env_info[name] = get_env_info(name)

    random_stats, random_rewards = run_random_experiment()

    grid = []
    vi_rewards = []
    pi_rewards = []
    vi_infos = []
    pi_infos = []

    for seed in SEEDS:
        # Thu 10.000 episode một lần, các mức nhỏ hơn lấy phần đầu
        all_transitions = collect_transitions(max(SAMPLE_LIST), seed=seed)

        for episodes in SAMPLE_LIST:
            transitions = take_first_episodes(all_transitions, episodes)

            for bins in BINS_LIST:
                print(f"seed={seed} episodes={episodes} bins={bins}", flush=True)
                model, rewards, info, row = run_configuration(transitions, bins, episodes, seed)
                grid.append(row)

                # So sánh VI với PI ở đúng một cấu hình, dùng chung model
                if bins == COMPARE_BINS and episodes == COMPARE_EPISODES:
                    vi_rewards.append(rewards)
                    vi_infos.append(remove_deltas(info))

                    pi_policy, pi_V, pi_info = policy_iteration(model, gamma=GAMMA, tol=TOL)
                    pi_rewards.append(evaluate(pi_policy, bins=bins, episodes=100))
                    pi_infos.append(pi_info)

    plot_data = {
        "Random": random_rewards,
        "VI": np.concatenate(vi_rewards),
        "PI": np.concatenate(pi_rewards),
    }
    plot_rewards(plot_data, RESULTS_DIR / "reward_comparison.png")

    results = {
        "env_info": env_info,
        "random": random_stats,
        "grid": grid,
        "compare": {
            "info": {"vi": vi_infos, "pi": pi_infos},
            "vi_rewards": [rewards.tolist() for rewards in vi_rewards],
            "pi_rewards": [rewards.tolist() for rewards in pi_rewards],
        },
    }
    with open(RESULTS_DIR / "results.json", "w", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
    print("Đã ghi", RESULTS_DIR / "results.json")


if __name__ == "__main__":
    main()
