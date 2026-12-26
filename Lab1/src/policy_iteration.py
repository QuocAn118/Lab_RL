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
    """Giải MDP rời rạc bằng thuật toán Policy Iteration (Evaluation + Improvement).

    Đầu vào:
    - `model`: mô hình MDP thưa từ `build_model` (hoặc tạo tay trong test).
    - `gamma`: hệ số chiết khấu trong [0, 1).
    - `tol`: ngưỡng hội tụ cho bước đánh giá policy (> 0).

    Đầu ra `(policy, V, info)`:
    - `policy`: mảng `n_states` phần tử 0/1 (hành động tốt nhất ở mỗi state).
    - `V`: mảng `n_states + 1` phần tử float; phần tử cuối (state thất bại) luôn bằng 0.
    - `info`: `{"iters": số lần cải thiện policy, "eval_sweeps": tổng lượt quét đánh giá, "sec": thời gian (giây)}`.
    """
    # Kiểm tra tham số hợp lệ (gamma < 1 để đảm bảo hội tụ)
    if not (0.0 <= gamma < 1.0) or tol <= 0.0:
        raise ValueError("gamma must be in [0, 1) and tol must be > 0")

    # Khởi tạo policy toàn hành động 0 và V = 0 cho mọi state
    n_states = model.n_states
    policy = np.zeros(n_states, dtype=np.int64)
    V = np.zeros(n_states + 1, dtype=np.float64)

    # Tách chỉ số state và action từ P_sa (vì model mã hóa P_sa = s * 2 + a)
    states_idx = np.arange(n_states)
    p_states = model.P_sa >> 1
    p_actions = model.P_sa & 1

    iters = 0
    eval_sweeps = 0
    start = time.perf_counter()

    while True:
        # 1. Policy Evaluation (warm-start từ V của vòng trước để hội tụ nhanh hơn)
        # Chỉ giữ các chuyển trạng thái khớp với hành động hiện tại của policy
        mask = p_actions == policy[p_states]
        s_pi = p_states[mask]
        next_pi = model.P_next[mask]
        prob_pi = model.P_prob[mask]

        # Cặp (s, π(s)) chưa từng thấy sẽ có reward và V bằng 0
        visited_pi = model.visited[states_idx, policy]
        r_pi = np.where(visited_pi, model.R[states_idx, policy], 0.0)

        while True:
            # Tính kỳ vọng Σ P(s'|s, π(s)) * V(s') bằng bincount trên dữ liệu thưa
            expected = np.bincount(s_pi, weights=prob_pi * V[next_pi], minlength=n_states)
            v_new = r_pi + gamma * expected
            v_new[~visited_pi] = 0.0
            delta = float(np.max(np.abs(v_new - V[:n_states]))) if n_states > 0 else 0.0
            # Cập nhật V và luôn giữ state thất bại bằng 0
            V[:n_states] = v_new
            V[n_states] = 0.0
            eval_sweeps += 1
            if delta < tol:
                break

        # 2. Policy Improvement: tính Q(s, a) từ V vừa đánh giá để chọn hành động tốt hơn
        iters += 1
        Q = q_values(model, V, gamma=gamma)
        best_actions = np.argmax(Q, axis=1).astype(np.int64)
        best_q = Q[states_idx, best_actions]
        current_q = Q[states_idx, policy]
        # Chỉ đổi hành động khi Q tăng rõ rệt (> 1e-12) để tránh lặp vô hạn khi 2 hành động hòa nhau
        improved = (best_q - current_q) > 1e-12
        new_policy = np.where(improved, best_actions, policy)

        # Dừng khi policy không còn thay đổi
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
    """Vẽ 2 biểu đồ cột cạnh nhau so sánh chi phí giữa VI và PI.

    Đầu vào:
    - `vi_info`: dict info trả về từ `value_iteration` (dùng `iters`, `sec`, tùy chọn `secs`).
    - `pi_info`: dict info trả về từ `policy_iteration` (dùng `eval_sweeps`, `sec`, tùy chọn `secs`).
    - `path`: đường dẫn file PNG cần lưu.
    """
    methods = ["Value Iteration", "Policy Iteration"]
    colors = ["#4C78A8", "#F58518"]
    sweeps = [vi_info["iters"], pi_info["eval_sweeps"]]

    # Nếu có danh sách `secs` của cả 2 phương pháp thì vẽ trung vị + khoảng min–max + từng điểm đo
    vi_secs = vi_info.get("secs")
    pi_secs = pi_info.get("secs")
    multi_run = bool(vi_secs) and bool(pi_secs)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))

    # Biểu đồ trái: Tổng số lượt quét (VI: iters, PI: eval_sweeps)
    bars_sweeps = axes[0].bar(methods, sweeps, color=colors, width=0.55)
    if multi_run:
        n_runs = len(vi_secs)
        axes[0].set_title(f"Tổng số lượt quét (ổn định qua {n_runs} lần)")
    else:
        axes[0].set_title("Tổng số lượt quét")
    axes[0].set_ylabel("Số lượt quét (sweeps)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_axisbelow(True)
    # Gắn số liệu trực tiếp lên đỉnh từng cột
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

    # Biểu đồ phải: Thời gian chạy thực tế (giây)
    axes[1].set_ylabel("Thời gian (giây)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_axisbelow(True)

    if multi_run:
        runs = [np.asarray(vi_secs, dtype=float), np.asarray(pi_secs, dtype=float)]
        medians = [float(np.median(r)) for r in runs]
        mins = [float(np.min(r)) for r in runs]
        maxs = [float(np.max(r)) for r in runs]
        yerr = [
            [med - mn for med, mn in zip(medians, mins)],
            [mx - med for med, mx in zip(medians, maxs)],
        ]

        bars_time = axes[1].bar(
            methods,
            medians,
            color=colors,
            width=0.55,
            yerr=yerr,
            capsize=6,
            error_kw={"ecolor": "#222222", "elinewidth": 1.4, "capthick": 1.4, "zorder": 3},
        )
        # Chấm từng lần chạy thực tế với độ lệch ngang nhẹ để dễ nhìn phân bố
        for idx, (bar, arr) in enumerate(zip(bars_time, runs)):
            cx = bar.get_x() + bar.get_width() / 2
            offsets = np.linspace(-0.09, 0.09, len(arr)) if len(arr) > 1 else np.array([0.0])
            axes[1].scatter(
                cx + offsets,
                arr,
                color="white",
                edgecolor="#111111",
                linewidth=1.0,
                s=28,
                zorder=4,
                label=f"{len(arr)} lần chạy xen kẽ" if idx == 0 else None,
            )

        top = max(maxs) if max(maxs) > 0 else 1.0
        axes[1].set_ylim(0, top * 1.32)
        for bar, med, mn, mx in zip(bars_time, medians, mins, maxs):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                mx + top * 0.03,
                f"{med:.4f} s\n[{mn:.3f}–{mx:.3f}]",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        axes[1].set_title(f"Thời gian chạy (trung vị, {len(runs[0])} lần xen kẽ)")
        axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)
    else:
        times = [vi_info["sec"], pi_info["sec"]]
        bars_time = axes[1].bar(methods, times, color=colors, width=0.55)
        axes[1].set_title("Thời gian chạy")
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

    # Tạo thư mục cha nếu chưa có rồi lưu ảnh PNG
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    # Đảm bảo in được tiếng Việt trên console Windows
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(__file__).resolve().parents[1] / "results" / "vi_vs_pi_cost.png"

    # Tạo model thật từ 10.000 episodes (seed 0), rời rạc hóa 10 bins
    transitions = collect_transitions(episodes=10_000, seed=0)
    model = build_model(transitions, bins=10)

    # Chạy 8 lần xen kẽ (lượt chẵn: VI -> PI; lượt lẻ: PI -> VI) để giảm sai lệch do tải máy
    n_runs = 8
    vi_secs = []
    pi_secs = []
    vi_iters_list = []
    pi_iters_list = []
    pi_sweeps_list = []
    vi_policy = vi_V = vi_info = None
    pi_policy = pi_V = pi_info = None

    for i in range(n_runs):
        if i % 2 == 0:
            vi_policy, vi_V, vi_info = value_iteration(model, gamma=0.99, tol=1e-6)
            pi_policy, pi_V, pi_info = policy_iteration(model, gamma=0.99, tol=1e-6)
        else:
            pi_policy, pi_V, pi_info = policy_iteration(model, gamma=0.99, tol=1e-6)
            vi_policy, vi_V, vi_info = value_iteration(model, gamma=0.99, tol=1e-6)

        vi_secs.append(vi_info["sec"])
        pi_secs.append(pi_info["sec"])
        vi_iters_list.append(vi_info["iters"])
        pi_iters_list.append(pi_info["iters"])
        pi_sweeps_list.append(pi_info["eval_sweeps"])

    # Kiểm tra số vòng và số lượt quét ổn định giữa các lần chạy
    assert len(set(vi_iters_list)) == 1, f"VI iters changed across runs: {vi_iters_list}"
    assert len(set(pi_iters_list)) == 1, f"PI iters changed across runs: {pi_iters_list}"
    assert len(set(pi_sweeps_list)) == 1, f"PI eval_sweeps changed across runs: {pi_sweeps_list}"

    # Đo độ lệch V và tỷ lệ trùng khớp policy (trên toàn bộ state và các state đã quan sát)
    max_v_diff = float(np.max(np.abs(vi_V - pi_V)))
    visited_states = np.any(model.visited, axis=1)
    visited_count = int(visited_states.sum())
    agree_all = float(np.mean(vi_policy == pi_policy)) * 100.0
    agree_visited = float(np.mean(vi_policy[visited_states] == pi_policy[visited_states])) * 100.0

    # Đóng gói trung vị và toàn bộ 8 lần đo để vẽ biểu đồ trực quan
    vi_med = float(np.median(vi_secs))
    pi_med = float(np.median(pi_secs))
    vi_plot_info = {**vi_info, "sec": vi_med, "secs": vi_secs}
    pi_plot_info = {**pi_info, "sec": pi_med, "secs": pi_secs}

    print(f"Model: bins=10, episodes=10000, seed=0, transitions={len(transitions['action'])}, visited_states={visited_count}")
    print(f"Runs: {n_runs} interleaved (even: VI->PI, odd: PI->VI)")
    print(
        f"VI: iters={vi_info['iters']} (stable) | V_max={vi_V[:-1].max():.2f} | "
        f"median={vi_med:.4f}s, min={min(vi_secs):.4f}s, max={max(vi_secs):.4f}s | "
        f"secs={[round(x, 4) for x in vi_secs]}"
    )
    print(
        f"PI: iters={pi_info['iters']} (stable), eval_sweeps={pi_info['eval_sweeps']} (stable) | "
        f"V_max={pi_V[:-1].max():.2f} | "
        f"median={pi_med:.4f}s, min={min(pi_secs):.4f}s, max={max(pi_secs):.4f}s | "
        f"secs={[round(x, 4) for x in pi_secs]}"
    )
    print(f"max |V_vi - V_pi| = {max_v_diff:.3e}")
    print(f"Policy agreement: all={agree_all:.2f}%, visited={agree_visited:.2f}%")

    plot_cost(vi_plot_info, pi_plot_info, out)
    print(f"Saved: {out}")
