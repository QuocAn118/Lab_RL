"""Q-learning (off-policy TD control) cho FrozenLake, kèm biểu đồ hội tụ và policy."""
import sys
import time
from pathlib import Path

import numpy as np

import config
from env_info import make_env
from policy import epsilon_greedy, epsilon_schedule

ARROWS = "←↓→↑"  # Thứ tự khớp số action của Gymnasium: 0 trái, 1 xuống, 2 phải, 3 lên


def train_q_learning(env, epsilons, alpha, gamma, seed):
    """Huấn luyện Q-learning bằng Q-table.

    Input: env FrozenLake; epsilons là mảng ε của từng episode (độ dài = số episode);
        alpha thuộc (0, 1]; gamma thuộc [0, 1]; seed cho cả agent và môi trường.
    Output: (Q, history). Q có dạng (số state, số action). history là dict 4 mảng, mỗi episode
        một phần tử: reward, fell (rơi hố), steps, delta (mức thay đổi lớn nhất của một ô Q).
    """
    # Chặn tham số sai ngay từ đầu, tránh train xong mới phát hiện kết quả vô nghĩa
    if len(epsilons) < 1:
        raise ValueError("epsilons phải có ít nhất 1 episode")
    if not 0 < alpha <= 1:
        raise ValueError("alpha phải thuộc (0, 1]")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma phải thuộc [0, 1]")

    episodes = len(epsilons)
    # Một rng cho cả lần train, để cùng seed thì ra cùng chuỗi action
    rng = np.random.default_rng(seed)
    # Bước 1 của đề: Q-table toàn 0, kích thước lấy từ môi trường nên chạy được cả 4x4 và 8x8
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    # Chuẩn bị sẵn chỗ ghi lại diễn biến của từng episode
    history = {
        "reward": np.zeros(episodes),
        "fell": np.zeros(episodes, dtype=bool),
        "steps": np.zeros(episodes, dtype=int),
        "delta": np.zeros(episodes),
    }

    for ep, epsilon in enumerate(epsilons):
        # Chỉ đặt seed ở episode đầu; đặt lại mỗi episode sẽ lặp đi lặp lại cùng một chuỗi trượt
        state, _ = env.reset(seed=seed if ep == 0 else None)
        done = False
        while not done:
            # Hành động thật sự đi: ε-greedy, đôi khi chọn ngẫu nhiên để khám phá
            action = epsilon_greedy(Q, state, epsilon, rng)
            # Đi một bước, băng trơn nên có thể trượt sang hướng khác
            next_state, reward, terminated, truncated, _ = env.step(action)
            # Tới đích hoặc rơi hố thì không còn tương lai, target chỉ là reward.
            # Ngược lại dùng max: giả định bước sau đi tốt nhất, dù agent có thể khám phá (off-policy).
            # Hết giờ (truncated) vẫn dùng max, vì ô đang đứng không phải trạng thái kết thúc.
            target = reward if terminated else reward + gamma * Q[next_state].max()
            # Kéo Q(s,a) về phía target một đoạn bằng alpha
            change = alpha * (target - Q[state, action])
            Q[state, action] += change
            # Giữ lại mức thay đổi lớn nhất trong episode để theo dõi hội tụ
            history["delta"][ep] = max(history["delta"][ep], abs(change))
            history["steps"][ep] += 1
            state = next_state
            # Dừng khi tới đích, rơi hố hoặc hết số bước cho phép
            done = terminated or truncated
        # FrozenLake chỉ thưởng ở bước cuối, nên reward của bước cuối là tổng reward của episode
        history["reward"][ep] = reward
        # Kết thúc thật mà không có thưởng nghĩa là rơi hố
        history["fell"][ep] = terminated and reward == 0
    return Q, history


def plot_convergence(history, path):
    """Vẽ mức thay đổi của Q-table theo episode (trung bình trượt).

    Input: history của một lần train; path là đường dẫn PNG. Output: ghi file PNG.
    """
    import matplotlib.pyplot as plt

    # Lần train ngắn hơn cửa sổ thì thu cửa sổ lại cho vừa
    window = min(config.WINDOW, len(history["delta"]))
    # Trung bình trượt làm mượt nhiễu; mode="valid" bỏ đoạn đầu chưa đủ cửa sổ
    smooth = np.convolve(history["delta"], np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(9, 5))
    # Điểm đầu tiên là trung bình của các episode 1..window nên đặt tại episode thứ window
    ax.plot(np.arange(window, len(history["delta"]) + 1), smooth, linewidth=2)
    ax.set(title="Q-learning: Q-table change per episode", xlabel="Episode",
           ylabel=f"Largest |ΔQ| in an episode ({window}-episode mean)")
    # Trục dọc bắt đầu từ 0 để thấy đúng delta còn cách 0 bao xa
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    _save(fig, path)


def plot_policy(Q, env, path):
    """Vẽ lưới map: màu và số là Q lớn nhất của ô, mũi tên là hành động tốt nhất.

    Input: bảng Q; env để đọc bản đồ (4x4 hoặc 8x8); path là đường dẫn PNG. Output: ghi file PNG.
    """
    import matplotlib.pyplot as plt

    # Bản đồ của Gymnasium lưu dạng byte, đổi sang chuỗi để so sánh với "H", "G"
    tiles = env.unwrapped.desc.astype(str)
    rows, cols = tiles.shape
    # Giá trị tốt nhất của từng ô, xếp lại đúng hình bản đồ
    values = Q.max(axis=1).reshape(rows, cols)
    fig, ax = plt.subplots(figsize=(cols * 0.8 + 2, rows * 0.8 + 1))
    # Một màu từ nhạt tới đậm: càng đậm thì cơ hội tới đích từ ô đó càng cao
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
    for state, tile in enumerate(tiles.flat):
        # Đổi số state thành vị trí hàng, cột trên lưới
        row, col = divmod(state, cols)
        if tile in "HG":
            # Hố và đích là ô kết thúc, agent không chọn hành động ở đó nên chỉ ghi tên ô
            ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, color="#444444" if tile == "H" else "#1a7f37"))
            ax.text(col, row, "HOLE" if tile == "H" else "GOAL", ha="center", va="center", color="white", fontsize=9)
            continue
        # Lấy mọi hành động cùng tốt nhất; Q toàn 0 nghĩa là chưa học được gì nên không vẽ mũi tên
        best = np.flatnonzero(Q[state] == Q[state].max()) if Q[state].any() else []
        label = "".join(ARROWS[a] for a in best) or "?"
        # Nền đậm thì dùng chữ trắng cho dễ đọc
        color = "white" if values[row, col] > 0.65 else "black"
        ax.text(col, row - 0.12, label, ha="center", va="center", color=color, fontsize=16)
        ax.text(col, row + 0.28, f"{values[row, col]:.2f}", ha="center", va="center", color=color, fontsize=9)
        if tile == "S":
            # Đánh dấu ô xuất phát ở góc trên
            ax.text(col, row - 0.4, "START", ha="center", va="center", color=color, fontsize=7)
    # Kẻ đường trắng giữa các ô cho dễ phân biệt, bỏ số trên trục vì không cần
    ax.set_xticks(np.arange(cols + 1) - 0.5, labels=[])
    ax.set_yticks(np.arange(rows + 1) - 0.5, labels=[])
    ax.grid(color="white", linewidth=2)
    ax.tick_params(length=0)
    ax.set_title(f"Learned policy, {rows}x{cols}")
    fig.colorbar(image, ax=ax, label="Max Q-value")
    _save(fig, path)


def _save(fig, path):
    """Lưu hình ra PNG rồi đóng lại. Input: hình matplotlib, đường dẫn. Output: ghi file PNG."""
    import matplotlib.pyplot as plt

    # Tự tạo thư mục results/ nếu chưa có
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    # Đóng hình để không tốn bộ nhớ khi vẽ nhiều lần
    plt.close(fig)


if __name__ == "__main__":
    # Windows có thể không in được tiếng Việt nếu không đặt UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    seed = config.SEEDS[0]
    env = make_env("4x4", is_slippery=True)
    epsilons = epsilon_schedule(config.EPISODES, config.EPS_START, config.EPS_END, config.EPS_DECAY)

    # Đo thời gian train để cả nhóm ước lượng được thí nghiệm lớn
    start = time.perf_counter()
    Q, history = train_q_learning(env, epsilons, config.ALPHA, config.GAMMA, seed)
    print(f"Train {config.EPISODES} episode, seed {seed}: {time.perf_counter() - start:.1f} giây")

    # Chia quá trình train thành 10 đoạn để thấy tỉ lệ thắng tăng dần
    size = config.EPISODES // 10
    for i in range(0, config.EPISODES, size):
        part = {key: values[i:i + size].mean() for key, values in history.items()}
        print(f"Episode {i + 1:6}-{i + size:6}: thắng {part['reward']:6.1%}, rơi hố {part['fell']:6.1%}, "
              f"{part['steps']:5.1f} bước, delta {part['delta']:.4f}")
    print("Q-table (cột: trái, xuống, phải, lên):")
    print(np.round(Q, 3))

    # Vẽ hai biểu đồ của phần này vào results/
    results = Path(__file__).resolve().parents[1] / "results"
    plot_convergence(history, results / "q_convergence.png")
    plot_policy(Q, env, results / "policy_q_learning.png")
    env.close()
