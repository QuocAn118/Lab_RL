"""Policy Iteration trên MDP rời rạc ước lượng (mục 4d)."""

from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import Model, build_model, collect_transitions, q_values
from value_iteration import value_iteration


def policy_iteration(model: Model, gamma: float = 0.99, tol: float = 1e-6):
    """Giải MDP rời rạc bằng Policy Iteration (Evaluation + Improvement).

    Trả về `(policy, V, info)` với:
    - `policy`: mảng `n_states` phần tử 0/1 (kiểu int).
    - `V`: mảng `n_states + 1` phần tử float, phần tử cuối (thất bại) luôn bằng 0.
    - `info`: `{"iters": số lần cải thiện policy, "eval_sweeps": tổng lượt quét đánh giá, "sec": thời gian (giây)}`.
    """
    if not (0.0 <= gamma < 1.0) or tol <= 0.0:
        raise ValueError("gamma must be in [0, 1) and tol must be > 0")

    n_states = model.n_states
    policy = np.zeros(n_states, dtype=np.int64)
    V = np.zeros(n_states + 1, dtype=np.float64)

    states_idx = np.arange(n_states)
    p_states = model.P_sa >> 1
    p_actions = model.P_sa & 1

    iters = 0
    eval_sweeps = 0
    start = time.perf_counter()

    while True:
        # 1. Policy Evaluation (warm-start từ V của vòng trước)
        mask = p_actions == policy[p_states]
        s_pi = p_states[mask]
        next_pi = model.P_next[mask]
        prob_pi = model.P_prob[mask]

        visited_pi = model.visited[states_idx, policy]
        r_pi = np.where(visited_pi, model.R[states_idx, policy], 0.0)

        while True:
            expected = np.bincount(s_pi, weights=prob_pi * V[next_pi], minlength=n_states)
            v_new = r_pi + gamma * expected
            v_new[~visited_pi] = 0.0
            delta = float(np.max(np.abs(v_new - V[:n_states]))) if n_states > 0 else 0.0
            V[:n_states] = v_new
            V[n_states] = 0.0
            eval_sweeps += 1
            if delta < tol:
                break

        # 2. Policy Improvement (chỉ đổi hành động nếu Q tăng rõ rệt, tránh lặp do sai số số học)
        iters += 1
        Q = q_values(model, V, gamma=gamma)
        best_actions = np.argmax(Q, axis=1).astype(np.int64)
        best_q = Q[states_idx, best_actions]
        current_q = Q[states_idx, policy]
        improved = (best_q - current_q) > 1e-12
        new_policy = np.where(improved, best_actions, policy)

        if np.array_equal(new_policy, policy):
            break
        policy = new_policy

    elapsed = time.perf_counter() - start
    info = {
        "iters": int(iters),
        "eval_sweeps": int(eval_sweeps),
        "sec": float(elapsed),
    }
    return policy, V, info


def plot_cost(vi_info, pi_info, path):
    """Vẽ 2 biểu đồ cột cạnh nhau so sánh chi phí giữa VI và PI."""
    methods = ["Value Iteration", "Policy Iteration"]
    colors = ["#4C78A8", "#F58518"]
    sweeps = [vi_info["iters"], pi_info["eval_sweeps"]]
    times = [vi_info["sec"], pi_info["sec"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # Trái: Tổng số lượt quét (VI: iters, PI: eval_sweeps)
    bars_sweeps = axes[0].bar(methods, sweeps, color=colors, width=0.55)
    axes[0].set_title("Tổng số lượt quét")
    axes[0].set_ylabel("Số lượt quét (sweeps)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_axisbelow(True)
    for bar, val in zip(bars_sweeps, sweeps):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(sweeps) * 1.18 if max(sweeps) > 0 else 1)

    # Phải: Thời gian chạy (giây)
    bars_time = axes[1].bar(methods, times, color=colors, width=0.55)
    axes[1].set_title("Thời gian chạy")
    axes[1].set_ylabel("Thời gian (giây)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_axisbelow(True)
    for bar, val in zip(bars_time, times):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.4f} s",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[1].set_ylim(0, max(times) * 1.18 if max(times) > 0 else 1)

    fig.suptitle("So sánh chi phí Value Iteration vs Policy Iteration", fontsize=12, fontweight="bold")
    fig.tight_layout()

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(__file__).resolve().parents[1] / "results" / "vi_vs_pi_cost.png"

    transitions = collect_transitions(episodes=10_000, seed=0)
    model = build_model(transitions, bins=10)

    vi_policy, vi_V, vi_info = value_iteration(model, gamma=0.99, tol=1e-6)
    pi_policy, pi_V, pi_info = policy_iteration(model, gamma=0.99, tol=1e-6)

    max_v_diff = float(np.max(np.abs(vi_V - pi_V)))
    visited_states = np.any(model.visited, axis=1)
    visited_count = int(visited_states.sum())
    agree_all = float(np.mean(vi_policy == pi_policy)) * 100.0
    agree_visited = float(np.mean(vi_policy[visited_states] == pi_policy[visited_states])) * 100.0

    vi_summary = {k: v for k, v in vi_info.items() if k != "deltas"}
    print(f"Model: bins=10, episodes=10000, seed=0, transitions={len(transitions['action'])}, visited_states={visited_count}")
    print(f"VI info: {vi_summary} | V_max={vi_V[:-1].max():.2f}")
    print(f"PI info: {pi_info} | V_max={pi_V[:-1].max():.2f}")
    print(f"max |V_vi - V_pi| = {max_v_diff:.3e}")
    print(f"Policy agreement: all={agree_all:.2f}%, visited={agree_visited:.2f}%")

    plot_cost(vi_info, pi_info, out)
    print(f"Saved: {out}")
