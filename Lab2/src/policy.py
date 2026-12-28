"""ε-greedy và lịch giảm ε dùng chung cho Q-learning, SARSA."""

from numbers import Integral, Real
from pathlib import Path

import numpy as np

import config


def epsilon_greedy(Q, state, epsilon, rng):
    """Input: Q (state, action) hữu hạn, state hợp lệ, ε ∈ [0,1], rng.
    Output: action kiểu int; chọn đều khi khám phá hoặc khi các Q cực đại hòa.
    """
    if not isinstance(epsilon, Real) or not 0 <= epsilon <= 1:  # Loại cả NaN và vô cực.
        raise ValueError("epsilon must be a number in [0, 1]")  # Không âm thầm dùng ε sai.
    if rng.random() < epsilon:  # Chỉ dùng rng được cấp để tái lập cả chuỗi theo seed.
        return int(rng.integers(Q.shape[1]))  # Khám phá gồm cả action đang tốt nhất.
    values = Q[state]  # Chỉ đọc hàng hiện tại, không sửa hoặc quét cả Q-table.
    best = np.flatnonzero(values == values.max())  # Giữ mọi cực đại, tránh thiên lệch argmax.
    return int(best[rng.integers(len(best))])  # Chọn đều trong nhóm tốt nhất, tránh rng.choice.


def epsilon_schedule(episodes, start, end, decay):
    """Input: episodes nguyên dương; 0 ≤ end ≤ start ≤ 1; decay ∈ [0,1].
    Output: mảng ε[k] = max(end, start * decay**k), k bắt đầu từ 0.
    """
    if isinstance(episodes, (bool, np.bool_)) or not isinstance(episodes, Integral) or episodes < 1:  # Cần lịch không rỗng.
        raise ValueError("episodes must be a positive integer")  # Không ép float/bool thành số episode.
    for name, value in (("start", start), ("end", end), ("decay", decay)):  # Kiểm tra chung miền xác suất.
        if not isinstance(value, Real) or not 0 <= value <= 1:  # Đồng thời từ chối NaN/vô cực.
            raise ValueError(f"{name} must be a number in [0, 1]")  # Chỉ rõ tham số cần sửa.
    if start < end:  # Sàn cao hơn mức đầu sẽ làm sai yêu cầu lịch giảm.
        raise ValueError("start must be greater than or equal to end")  # Giữ episode đầu đúng start.
    indices = np.arange(episodes, dtype=np.int64)  # k=0 để không giảm ε sớm một episode.
    return np.maximum(end, float(start) * np.power(float(decay), indices))  # Giữ ε không dưới sàn.


def plot_schedules(schedules, path):
    """Input: dict {tên: mảng ε 1D không rỗng trong [0,1]}, đường dẫn PNG.
    Output: ghi PNG, trả None; dữ liệu sai báo ValueError, luôn đóng hình.
    """
    import matplotlib.pyplot as plt

    if not schedules:  # Không xuất biểu đồ thiếu dữ liệu.
        raise ValueError("schedules must contain at least one schedule")  # Báo lỗi trước khi mở hình.
    curves = {name: np.asarray(values, dtype=float) for name, values in schedules.items()}  # Nhận cả list và mảng.
    for name, curve in curves.items():  # Kiểm tra từng đường trước khi tạo tài nguyên vẽ.
        if curve.ndim != 1 or curve.size == 0 or not np.all((0 <= curve) & (curve <= 1)):  # Chỉ vẽ xác suất hợp lệ.
            raise ValueError(f"schedule {name!r} must be a nonempty 1D array in [0, 1]")  # Ghi tên đường sai.
    fig, ax = plt.subplots(figsize=(9, 5))  # Đủ chỗ cho chú thích ba mức decay.
    try:  # finally đóng hình cả khi không ghi được file.
        for name, curve in curves.items():  # Mỗi lịch một đường, cho phép độ dài khác nhau.
            ax.plot(np.arange(curve.size), curve, label=name)  # Trục x bắt đầu từ episode 0.
        ax.set(xlabel="Episode index k (starting at 0)", ylabel="Exploration probability (epsilon)",
               ylim=(0, 1.05), title="Epsilon-greedy exploration schedules")  # Nhãn và miền ε thống nhất.
        ax.grid(True, alpha=0.3)  # Lưới nhạt giúp đọc thời điểm ε hạ thấp.
        ax.legend(title="Multiplicative decay per episode")  # Phân biệt các lịch.
        fig.tight_layout()  # Không cắt nhãn khi đưa ảnh vào báo cáo.
        output = Path(path)  # Nhận cả chuỗi lẫn Path.
        output.parent.mkdir(parents=True, exist_ok=True)  # Tự tạo results nếu chưa có.
        fig.savefig(output, dpi=150)  # Giữ độ phân giải ảnh đã bàn giao.
    finally:
        plt.close(fig)  # Không tích lũy hình khi được gọi nhiều lần.


def _main():
    """Input: CLI --output tùy chọn. Output: PNG của các lịch lấy từ config.py."""
    import argparse

    root = Path(__file__).resolve().parents[1]  # Đường dẫn không phụ thuộc cwd.
    parser = argparse.ArgumentParser(description="Plot epsilon schedules from config.py")  # Giữ CLI dùng lại.
    parser.add_argument("--output", type=Path, default=root / "results" / "epsilon_schedules.png")  # Đích mặc định.
    args = parser.parse_args()  # Chỉ tùy chọn nơi lưu; không ghi lại siêu tham số.
    schedules = {  # Đọc toàn bộ cấu hình chung để hai thuật toán dùng cùng lịch.
        f"decay = {decay:g}": epsilon_schedule(config.EPISODES, config.EPS_START, config.EPS_END, decay)
        for decay in config.DECAYS
    }
    plot_schedules(schedules, args.output)  # Dùng hàm vẽ công khai để tạo lại ảnh.
    print(f"Saved {args.output}")  # Thông báo ASCII hợp terminal Windows.


if __name__ == "__main__":  # Import policy không tự tạo biểu đồ.
    _main()  # Chỉ vẽ khi chạy trực tiếp.
