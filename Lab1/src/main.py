"""Chạy toàn bộ thí nghiệm của Lab 1 và ghi kết quả vào results/."""
import json
from pathlib import Path

import numpy as np

from env_info import ENV_NAMES, get_env_info
from evaluate import evaluate, plot_rewards
from model import build_model, collect_transitions
from random_agent import plot_learning_curve, run_random
from value_iteration import plot_convergence, value_iteration

# policy_iteration là phần của lượt 6, có thể chưa được gộp vào
try:
    import policy_iteration
except ModuleNotFoundError as error:
    if error.name != "policy_iteration":
        raise
    policy_iteration = None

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
    curves = {}
    cartpole_rewards = []

    for name in ENV_NAMES:
        all_rewards = []
        for seed in SEEDS:
            rewards = run_random(name, episodes=100, seed=seed)
            all_rewards.append(rewards)

        stats[name] = summarize(np.concatenate(all_rewards))
        curves[name] = all_rewards[0]  # learning curve vẽ cho seed 0

        if name == "CartPole-v1":
            cartpole_rewards = np.concatenate(all_rewards)

    plot_learning_curve(curves, RESULTS_DIR / "random_learning_curve.png")
    return stats, cartpole_rewards


def main():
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

                model = build_model(transitions, bins)
                policy, V, info = value_iteration(model, gamma=GAMMA, tol=TOL)
                rewards = evaluate(policy, bins=bins, episodes=100)

                grid.append({
                    "bins": bins,
                    "episodes": episodes,
                    "seed": seed,
                    "transitions": int(len(transitions["action"])),
                    "sa_visited_pct": float(model.visited.mean() * 100),
                    "iters": int(info["iters"]),
                    "sec": float(info["sec"]),
                    "reward_mean": float(rewards.mean()),
                    "reward_std": float(rewards.std()),
                })

                # So sánh VI với PI ở đúng một cấu hình
                if bins == COMPARE_BINS and episodes == COMPARE_EPISODES:
                    vi_rewards.append(rewards)
                    vi_infos.append(remove_deltas(info))

                    if seed == SEEDS[0]:
                        plot_convergence(info, RESULTS_DIR / "vi_convergence.png", tol=TOL)

                    if policy_iteration is not None:
                        pi_policy, pi_V, pi_info = policy_iteration.policy_iteration(
                            model, gamma=GAMMA, tol=TOL)
                        pi_rewards.append(evaluate(pi_policy, bins=bins, episodes=100))
                        pi_infos.append(remove_deltas(pi_info))

    plot_data = {"Random": random_rewards, "VI": np.concatenate(vi_rewards)}
    compare = {
        "info": {"vi": vi_infos, "pi": pi_infos},
        "vi_rewards": [r.tolist() for r in vi_rewards],
        "pi_rewards": [r.tolist() for r in pi_rewards],
    }
    if policy_iteration is None:
        print("CHƯA có policy_iteration.py: bỏ qua phần so sánh PI.")
    else:
        plot_data["PI"] = np.concatenate(pi_rewards)

    plot_rewards(plot_data, RESULTS_DIR / "reward_comparison.png")

    results = {
        "env_info": env_info,
        "random": random_stats,
        "grid": grid,
        "compare": compare,
    }
    with open(RESULTS_DIR / "results.json", "w", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
    print("Đã ghi", RESULTS_DIR / "results.json")


if __name__ == "__main__":
    main()
