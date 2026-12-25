from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

from model import build_model, collect_transitions, q_values


def value_iteration(model, gamma=0.99, tol=1e-6):
    # Kiểm tra tham số hợp lệ (gamma < 1 để đảm bảo hội tụ)
    if not (0.0 <= gamma < 1.0) or tol <= 0.0:
        raise ValueError("gamma must be in [0, 1) and tol must be > 0")

    # Khởi tạo V = 0; phần tử cuối (n_states) là state thất bại
    V = np.zeros(model.n_states + 1, dtype=float)
    deltas = []
    start = time.perf_counter()

    while True:
        # Tính Q(s, a) rồi lấy max theo hành động theo phương trình Bellman tối ưu
        Q = q_values(model, V, gamma=gamma)
        V_next = np.max(Q, axis=1)
        # Mức thay đổi lớn nhất của V trong vòng lặp này
        delta = float(np.max(np.abs(V_next - V[: model.n_states]))) if model.n_states else 0.0
        deltas.append(delta)

        # Cập nhật V và luôn giữ state thất bại bằng 0
        V[: model.n_states] = V_next
        V[model.n_states] = 0.0
        # Dừng khi V đã hội tụ (độ lệch < tol)
        if delta < tol:
            break

    # Trích xuất policy tối ưu (0 hoặc 1) từ V sau khi hội tụ
    policy = np.argmax(q_values(model, V, gamma=gamma), axis=1).astype(int)
    info = {"iters": len(deltas), "sec": time.perf_counter() - start, "deltas": deltas}
    return policy, V, info


def plot_convergence(info, path, tol=1e-6):
    # Trục ngang là số vòng lặp (1..iters), trục dọc là deltas
    deltas = np.asarray(info["deltas"], dtype=float)
    iters = np.arange(1, deltas.size + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    # Đường xanh: độ lệch lớn nhất của V ở mỗi vòng
    ax.plot(iters, deltas, label="Max |V_{k+1} - V_k|")
    # Đường đỏ nét đứt: ngưỡng dừng tol
    ax.axhline(tol, color="red", linestyle="--", label=f"tol = {tol:.0e}")
    # Dùng thang log để thấy rõ tốc độ giảm theo cấp số nhân
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max value change (delta)")
    ax.set_title("Value Iteration Convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    # Chạy trên model thật: 10 bins, 10.000 episodes, seed 0
    out = Path(__file__).resolve().parents[1] / "results" / "vi_convergence.png"
    model = build_model(collect_transitions(episodes=10_000, seed=0), bins=10)
    policy, V, info = value_iteration(model, gamma=0.99, tol=1e-6)
    plot_convergence(info, out, tol=1e-6)
    print(f"Saved: {out} | iters={info['iters']} | sec={info['sec']:.4f}s | V_max={V[:-1].max():.2f}")
