"""Đánh giá policy đã học, so sánh Q-learning với SARSA trên map 4x4 và 8x8, kèm learning curve."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from numbers import Integral
from pathlib import Path

import numpy as np

import config
from env_info import make_env
from policy import epsilon_greedy, epsilon_schedule
from q_learning import train_q_learning
from sarsa import train_sarsa


def evaluate(Q, env, episodes, seed):
    """Input: Q-table, môi trường, số episode đánh giá và seed.
    Output: dict gồm win, fall, timeout và mean_steps.
    """

    # Kiểm tra số episode để tránh phép chia cho 0
    if isinstance(episodes, (bool, np.bool_)) or not isinstance(
        episodes, Integral
    ) or episodes <= 0:
        raise ValueError("episodes phải là số nguyên dương")

    # Tạo bộ sinh số ngẫu nhiên để tái lập việc chọn action
    rng = np.random.default_rng(seed)

    # Đếm số episode theo từng loại kết quả
    win = 0
    fall = 0
    timeout = 0
    total_steps = 0

    for episode in range(episodes):
        # Chỉ đặt seed ở episode đầu để không lặp chuỗi trượt
        state, _ = env.reset(seed=seed if episode == 0 else None)

        # Theo dõi trạng thái kết thúc của episode
        done = False

        while not done:
            # Epsilon bằng 0 để chỉ khai thác policy đã học
            action = epsilon_greedy(Q, state, 0.0, rng)

            # Thực hiện action mà không cập nhật Q-table
            state, reward, terminated, truncated, _ = env.step(action)

            # Cộng thêm một bước vào tổng số bước đánh giá
            total_steps += 1

            # Episode dừng khi đến đích, rơi hố hoặc hết giờ
            done = terminated or truncated

        # Phân loại kết quả, ưu tiên trạng thái kết thúc thật
        if terminated and reward > 0:
            win += 1
        elif terminated:
            fall += 1
        elif truncated:
            timeout += 1

    # Chia số lần xuất hiện cho tổng episode để tính tỉ lệ
    return {
        "win": win / episodes,
        "fall": fall / episodes,
        "timeout": timeout / episodes,
        "mean_steps": total_steps / episodes,
    }


def run_one(algo, decay, seed, map_name="4x4", is_slippery=True):
    """Input: tên thuật toán, epsilon decay, seed, map và chế độ trơn.
    Output: dict chứa thông tin thí nghiệm, Q-table, history và eval.
    """

    # Ánh xạ tên thuật toán với hàm huấn luyện tương ứng
    algorithms = {
        "q_learning": train_q_learning,
        "sarsa": train_sarsa,
    }

    # Báo lỗi sớm nếu tên thuật toán không hợp lệ
    if algo not in algorithms:
        raise ValueError(f"Thuật toán không hợp lệ: {algo}")

    # Tạo môi trường theo cấu hình của thí nghiệm
    env = make_env(map_name=map_name, is_slippery=is_slippery)

    try:
        # Tạo lịch giảm epsilon từ siêu tham số dùng chung
        epsilons = epsilon_schedule(
            config.EPISODES,
            config.EPS_START,
            config.EPS_END,
            decay,
        )

        # Huấn luyện bằng thuật toán đã chọn
        Q, history = algorithms[algo](
            env,
            epsilons,
            config.ALPHA,
            config.GAMMA,
            seed,
        )

        # Đánh giá bằng seed khác với seed huấn luyện
        evaluation = evaluate(
            Q,
            env,
            config.EVAL_EPISODES,
            seed + 1000,
        )

        # Lưu đầy đủ thông tin để các lượt sau có thể sử dụng
        return {
            "algo": algo,
            "decay": decay,
            "seed": seed,
            "map_name": map_name,
            "Q": Q,
            "history": history,
            "eval": evaluation,
        }

    finally:
        # Luôn giải phóng tài nguyên môi trường
        env.close()


def run_many(jobs):
    """Input: danh sách tuple tham số của run_one.
    Output: danh sách kết quả theo đúng thứ tự của jobs.
    """

    # Chuyển jobs thành list để xác định số lượng thí nghiệm
    jobs = list(jobs)

    # Không tạo tiến trình nếu danh sách thí nghiệm rỗng
    if not jobs:
        return []

    # Giới hạn số tiến trình để tránh quá tải máy
    workers = min(len(jobs), os.cpu_count() or 1, 4)

    # Chuẩn bị danh sách kết quả theo thứ tự ban đầu
    results = [None] * len(jobs)

    # Chạy nhiều thí nghiệm song song bằng các tiến trình riêng
    with ProcessPoolExecutor(max_workers=workers) as executor:

        # Gắn mỗi future với vị trí tương ứng trong jobs
        futures = {
            executor.submit(run_one, *job): index
            for index, job in enumerate(jobs)
        }

        # Nhận kết quả ngay khi từng tiến trình hoàn thành
        for completed, future in enumerate(as_completed(futures), start=1):

            # Đưa kết quả về đúng vị trí ban đầu
            index = futures[future]
            results[index] = future.result()

            # In tiến độ để theo dõi quá trình chạy thí nghiệm
            print(
                f"[{completed}/{len(jobs)}] Hoàn thành: {jobs[index]}",
                flush=True,
            )

    return results


def optimal_win_rate(env):
    """Input: môi trường FrozenLake.
    Output: xác suất thắng tối đa trong số bước cho phép.
    """

    # Lấy số trạng thái và số hành động từ môi trường
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    # Lấy mô hình chuyển trạng thái và giới hạn số bước
    transitions = env.unwrapped.P
    max_steps = env.spec.max_episode_steps

    # Khởi tạo giá trị khi không còn bước để thực hiện
    V = np.zeros(n_states)

    # Quy hoạch động theo số bước còn lại
    for _ in range(max_steps):

        # Tạo bảng mới để không sử dụng nhầm giá trị đang cập nhật
        new_V = np.zeros(n_states)

        for state in range(n_states):

            # Lưu giá trị kỳ vọng của từng hành động
            action_values = np.zeros(n_actions)

            for action in range(n_actions):

                # Tính kỳ vọng trên tất cả trạng thái có thể chuyển tới
                for probability, next_state, reward, terminated in (
                    transitions[state][action]
                ):

                    # Nếu đã kết thúc thì không còn giá trị tương lai
                    future_value = 0 if terminated else V[next_state]

                    # Cộng giá trị kỳ vọng của khả năng chuyển trạng thái
                    action_values[action] += probability * (
                        reward + future_value
                    )

            # Chọn hành động có xác suất tới đích cao nhất
            new_V[state] = np.max(action_values)

        # Sử dụng kết quả vừa tính cho lần lặp tiếp theo
        V = new_V

    # Ô số 0 là vị trí xuất phát của FrozenLake
    return float(V[0])


def moving_average(x, window):
    """Input: mảng một chiều và kích thước cửa sổ.
    Output: mảng trung bình trượt dài len(x) - window + 1.
    """

    # Chuyển dữ liệu đầu vào thành mảng số
    x = np.asarray(x, dtype=float)

    # Kiểm tra dữ liệu có đúng dạng một chiều hay không
    if x.ndim != 1:
        raise ValueError("x phải là mảng một chiều")

    # Kiểm tra cửa sổ có kích thước hợp lệ
    if (
        isinstance(window, (bool, np.bool_))
        or not isinstance(window, Integral)
        or not 1 <= window <= len(x)
    ):
        raise ValueError("window phải nằm trong [1, len(x)]")

    # Tạo trọng số bằng nhau cho mọi phần tử trong cửa sổ
    weights = np.ones(window) / window

    # Chỉ lấy các vị trí có đủ số phần tử trong cửa sổ
    return np.convolve(x, weights, mode="valid")


def _plot_curves(ax, histories):
    """Input: trục matplotlib và dict {thuật toán: list history}.
    Output: vẽ trung bình và dải độ lệch chuẩn trên trục được cấp.
    """

    # Thiết lập tên và màu nhất quán giữa hai biểu đồ
    labels = {
        "q_learning": "Q-learning",
        "sarsa": "SARSA",
    }

    colors = {
        "q_learning": "#2563eb",
        "sarsa": "#ea580c",
    }

    for algo, algo_histories in histories.items():

        # Tính trung bình trượt reward riêng cho từng seed
        curves = np.stack([
            moving_average(history["reward"], config.WINDOW)
            for history in algo_histories
        ])

        # Tính trung bình và độ lệch chuẩn giữa các seed
        mean = curves.mean(axis=0)
        std = curves.std(axis=0)

        # Điểm đầu tiên nằm tại episode thứ WINDOW
        episodes = np.arange(
            config.WINDOW,
            config.WINDOW + len(mean),
        )

        # Vẽ đường trung bình tỉ lệ thắng
        line, = ax.plot(
            episodes,
            mean,
            label=labels.get(algo, algo),
            color=colors.get(algo),
            linewidth=1.8,
        )

        # Giới hạn dải độ lệch chuẩn trong miền xác suất
        lower = np.clip(mean - std, 0, 1)
        upper = np.clip(mean + std, 0, 1)

        # Vẽ vùng mờ thể hiện biến động giữa các seed
        ax.fill_between(
            episodes,
            lower,
            upper,
            color=line.get_color(),
            alpha=0.18,
        )

    # Thống nhất nhãn trục và khoảng giá trị tỉ lệ thắng
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Win rate ({config.WINDOW}-episode mean)")
    ax.set_ylim(0, 1)

    # Thêm lưới để dễ so sánh các đường học
    ax.grid(True, alpha=0.25)


def plot_learning_curves(histories, path):
    """Input: dict {thuật toán: list history}, đường dẫn PNG.
    Output: file PNG so sánh learning curve.
    """

    import matplotlib.pyplot as plt

    # Tạo hình chứa hai đường learning curve
    fig, ax = plt.subplots(figsize=(10, 5.5))

    try:
        # Vẽ trung bình và độ lệch chuẩn qua các seed
        _plot_curves(ax, histories)

        # Thêm tiêu đề và chú thích thuật toán
        ax.set_title("FrozenLake 4x4: Q-learning vs SARSA")
        ax.legend()

        # Tạo thư mục đích nếu chưa tồn tại
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Căn chỉnh và lưu hình
        fig.tight_layout()
        fig.savefig(path, dpi=150)

    finally:
        # Đóng hình để tránh tích lũy bộ nhớ
        plt.close(fig)


def plot_map_comparison(results, ceilings, path):
    """Input: dict {(map, thuật toán): list kết quả run_one},
    dict {map: mức trần}, đường dẫn PNG.
    Output: biểu đồ so sánh hai map.
    """

    import matplotlib.pyplot as plt

    # Tạo hai khung cạnh nhau với cùng giới hạn trục dọc
    fig, axes = plt.subplots(
        1,
        len(config.MAPS),
        figsize=(14, 5.5),
        sharey=True,
    )

    try:
        for ax, map_name in zip(axes, config.MAPS):

            # Lấy history của hai thuật toán trên cùng một map
            histories = {
                algo: [
                    result["history"]
                    for result in results[(map_name, algo)]
                ]
                for algo in ("q_learning", "sarsa")
            }

            # Vẽ learning curve theo cùng phương pháp
            _plot_curves(ax, histories)

            # Thêm đường ngang biểu diễn mức trần lý thuyết
            ax.axhline(
                ceilings[map_name],
                color="gray",
                linestyle="--",
                linewidth=1.5,
                label=f"Optimal: {ceilings[map_name]:.1%}",
            )

            # Đặt tên map và hiển thị chú thích
            ax.set_title(f"FrozenLake {map_name}")
            ax.legend()

        # Thêm tiêu đề chung cho hai khung
        fig.suptitle("Learning curves: 4x4 vs 8x8")

        # Chuẩn bị thư mục lưu biểu đồ
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Căn chỉnh và lưu biểu đồ
        fig.tight_layout()
        fig.savefig(path, dpi=150)

    finally:
        # Giải phóng tài nguyên sau khi vẽ
        plt.close(fig)


def main():
    """Input: siêu tham số trong config.py.
    Output: bảng kết quả và hai biểu đồ PNG.
    """

    # Tạo 20 thí nghiệm: hai map, hai thuật toán, năm seed
    jobs = [
        (algo, config.EPS_DECAY, seed, map_name, True)
        for map_name in config.MAPS
        for algo in ("q_learning", "sarsa")
        for seed in config.SEEDS
    ]

    # Thông báo tổng số thí nghiệm trước khi chạy
    print(f"Bắt đầu chạy {len(jobs)} thí nghiệm...")

    # Huấn luyện và đánh giá song song
    runs = run_many(jobs)

    # Nhóm kết quả theo map và thuật toán
    results = {}

    for result in runs:

        # Tạo khóa để nhóm các kết quả khác seed
        key = (result["map_name"], result["algo"])

        # Thêm kết quả vào nhóm tương ứng
        results.setdefault(key, []).append(result)

    # Tính mức trần cho từng map
    ceilings = {}

    for map_name in config.MAPS:

        # Tạo môi trường có băng trơn để tính mức trần
        env = make_env(map_name, is_slippery=True)

        try:
            # Tính xác suất thắng tối đa theo giới hạn bước
            ceilings[map_name] = optimal_win_rate(env)
        finally:
            env.close()

    print("\n=== MỨC TRẦN LÝ THUYẾT ===")

    for map_name, ceiling in ceilings.items():
        print(f"{map_name}: {ceiling:.2%}")

    print("\n=== KẾT QUẢ ĐÁNH GIÁ Q-LEARNING VÀ SARSA ===")

    for (map_name, algo), group in results.items():

        # Tổng hợp các chỉ số đánh giá qua năm seed
        win = np.array([r["eval"]["win"] for r in group])
        fall = np.array([r["eval"]["fall"] for r in group])
        timeout = np.array([r["eval"]["timeout"] for r in group])
        steps = np.array([r["eval"]["mean_steps"] for r in group])

        # Tính tỉ lệ thắng trong WINDOW episode cuối khi train
        train_end = np.array([
            r["history"]["reward"][-config.WINDOW:].mean()
            for r in group
        ])

        # Tính khoảng cách đến mức trần theo điểm phần trăm
        gap = ceilings[map_name] - win.mean()

        print(f"\nMap: {map_name} | Algorithm: {algo}")
        print(f"Win:        {win.mean():.2%} ± {win.std():.2%}")
        print(f"Fall:       {fall.mean():.2%} ± {fall.std():.2%}")
        print(f"Timeout:    {timeout.mean():.2%} ± {timeout.std():.2%}")
        print(f"Mean steps: {steps.mean():.2f} ± {steps.std():.2f}")
        print(f"Train end:  {train_end.mean():.2%} ± {train_end.std():.2%}")
        print(f"Ceiling:    {ceilings[map_name]:.2%}")
        print(f"Gap:        {gap * 100:.2f} điểm phần trăm")

        # Cảnh báo nếu map chính không đạt yêu cầu của nhóm
        if map_name == "4x4" and win.mean() < 0.70:
            print("CẢNH BÁO: Chưa đạt ngưỡng 70%, cần báo An.")

    # Lấy các history thuộc map 4x4 để vẽ learning curve
    histories_4x4 = {
        algo: [
            result["history"]
            for result in results[("4x4", algo)]
        ]
        for algo in ("q_learning", "sarsa")
    }

    # Xác định thư mục results của Lab2
    output_dir = Path(__file__).resolve().parents[1] / "results"

    # Vẽ biểu đồ so sánh hai thuật toán trên map chính
    plot_learning_curves(
        histories_4x4,
        output_dir / "learning_curve.png",
    )

    # Vẽ biểu đồ so sánh hai kích thước map
    plot_map_comparison(
        results,
        ceilings,
        output_dir / "map_comparison.png",
    )

    print("\nĐã tạo hai biểu đồ trong thư mục results/.")


# Bảo vệ khối chạy chính để multiprocessing hoạt động trên Windows
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()