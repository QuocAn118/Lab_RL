"""Chọn action ε-greedy và tạo lịch giảm ε dùng chung cho Q-learning, SARSA."""

from numbers import Integral, Real
from pathlib import Path

import numpy as np

import config


def epsilon_greedy(Q, state, epsilon, rng):
    """Chọn một action theo ε-greedy, không sửa bảng Q.

    Input:
        Q: mảng NumPy (số state, số action), có ít nhất một action và Q hữu hạn.
        state: chỉ số hàng hợp lệ trong Q.
        epsilon: xác suất khám phá thuộc [0, 1].
        rng: np.random.Generator được tạo một lần cho cả lần train/đánh giá.
    Output:
        int: action ngẫu nhiên đều khi khám phá; nếu khai thác, chọn đều giữa
        các action cùng có Q lớn nhất. ε không hợp lệ gây ValueError.
    """
    # Từ chối cả NaN và vô cực vì chúng không biểu diễn xác suất hợp lệ.
    if not isinstance(epsilon, Real) or not 0 <= epsilon <= 1:
        # Báo lỗi ngay tại policy để không âm thầm chọn sai nhánh khám phá.
        raise ValueError("epsilon must be a number in [0, 1]")
    # Dùng riêng rng truyền vào để mọi quyết định được tái lập từ seed của lần train.
    if rng.random() < epsilon:
        # Khám phá đều trên mọi action, kể cả action hiện đang có Q lớn nhất.
        return int(rng.integers(Q.shape[1]))
    # Chỉ đọc hàng hiện tại; không quét toàn bảng vì hàm được gọi ở mỗi bước.
    values = Q[state]
    # Giữ toàn bộ action tốt nhất, tránh thiên lệch sang action đầu khi Q bằng nhau.
    best = np.flatnonzero(values == values.max())
    # Chọn chỉ số ngẫu nhiên bằng integers, tránh chi phí của rng.choice trong vòng lặp.
    return int(best[rng.integers(len(best))])


def epsilon_schedule(episodes, start, end, decay):
    """Tạo lịch ε giảm theo episode, episode đầu mang chỉ số k=0.

    Input:
        episodes: số nguyên dương, độ dài lịch.
        start, end: ε đầu/cuối thuộc [0, 1], với start >= end.
        decay: hệ số nhân thuộc [0, 1]; 0 giảm ngay, 1 giữ nguyên start.
    Output:
        np.ndarray float64 (episodes,): phần tử k = max(end, start * decay**k).
        Tham số không hợp lệ gây ValueError.
    """
    # Không nhận số thực hoặc bool làm số episode dù chúng có thể ép thành int.
    if isinstance(episodes, (bool, np.bool_)) or not isinstance(episodes, Integral):
        # Giữ lỗi thống nhất cho mọi trường hợp sai kiểu của số episode.
        raise ValueError("episodes must be a positive integer")
    # Lịch rỗng không thể cung cấp ε cho episode huấn luyện đầu tiên.
    if episodes < 1:
        # Không tự sửa tham số để tránh che lỗi cấu hình của bên gọi.
        raise ValueError("episodes must be a positive integer")
    # Kiểm tra cả hệ số decay để lịch thực sự không tăng và không sinh NaN.
    for name, value in (("start", start), ("end", end), ("decay", decay)):
        # Điều kiện khoảng đồng thời loại các giá trị NaN, vô cực và kiểu không phải số.
        if not isinstance(value, Real) or not 0 <= value <= 1:
            # Ghi rõ tên tham số để người dùng tìm đúng cấu hình cần sửa.
            raise ValueError(f"{name} must be a number in [0, 1]")
    # Nếu end lớn hơn start thì episode đầu không còn bắt đầu ở start như giao diện yêu cầu.
    if start < end:
        # Từ chối lịch tăng thay vì âm thầm thay đổi công thức chung.
        raise ValueError("start must be greater than or equal to end")
    # k bắt đầu từ 0 nên không giảm ε sớm một episode; dùng float64 khi tính lũy thừa.
    indices = np.arange(episodes, dtype=np.int64)
    # Chặn dưới bằng end để cuối quá trình vẫn còn khám phá theo cấu hình chung.
    return np.maximum(end, float(start) * np.power(float(decay), indices))


def plot_schedules(schedules, path):
    """Vẽ mỗi lịch ε thành một đường và đóng hình sau khi lưu.

    Input:
        schedules: dict {tên lịch: mảng ε một chiều, không rỗng, thuộc [0, 1]}.
        path: đường dẫn file PNG, tự tạo thư mục cha nếu cần.
    Output:
        None; ghi biểu đồ PNG tại path. Dữ liệu lịch không hợp lệ gây ValueError.
    """
    import matplotlib.pyplot as plt

    # Không tạo biểu đồ trống vì nó không mô tả lịch nào để đối chiếu.
    if not schedules:
        # Báo rõ dữ liệu thiếu thay vì lưu một file ảnh gây hiểu nhầm.
        raise ValueError("schedules must contain at least one schedule")
    # Chuẩn hóa và kiểm tra trước khi mở hình để lỗi dữ liệu không gây rò tài nguyên.
    curves = {}
    # Mỗi lịch có thể dài khác nhau nên xử lý riêng mảng của từng tên.
    for name, values in schedules.items():
        # Chuyển list hoặc mảng số sang float để kiểm tra và vẽ nhất quán.
        curve = np.asarray(values, dtype=np.float64)
        # Từ chối mảng sai chiều, rỗng, NaN hoặc nằm ngoài miền xác suất.
        if curve.ndim != 1 or curve.size == 0 or not np.all((0 <= curve) & (curve <= 1)):
            # Tên lịch giúp xác định ngay đường dữ liệu bị sai.
            raise ValueError(f"schedule {name!r} must be a nonempty 1D array in [0, 1]")
        # Lưu bản chuẩn hóa để không phải chuyển đổi lại khi vẽ.
        curves[name] = curve
    # Kích thước hình đủ để đọc chú thích của ba mức decay trong báo cáo.
    fig, ax = plt.subplots(figsize=(9, 5))
    # Dù ghi file thất bại, finally vẫn đóng hình để các lần gọi sau không tích lũy bộ nhớ.
    try:
        # Mỗi tên lịch tương ứng một đường và một mục trong chú thích.
        for name, curve in curves.items():
            # Dùng episode từ 0 để khớp đúng công thức epsilon_schedule.
            ax.plot(np.arange(curve.size), curve, label=name)
        # Trục ngang ghi rõ chỉ số episode, không nhầm với bước trong môi trường.
        ax.set_xlabel("Episode index k (starting at 0)")
        # ε là xác suất không có đơn vị, luôn nằm trong đoạn [0, 1].
        ax.set_ylabel("Exploration probability (epsilon)")
        # Cố định thang dọc để người đọc so sánh ba lịch trên cùng miền xác suất.
        ax.set_ylim(0, 1.05)
        # Tiêu đề nêu đúng đây là lịch khám phá, không phải đường reward khi học.
        ax.set_title("Epsilon-greedy exploration schedules")
        # Lưới nhạt giúp đọc thời điểm ε hạ thấp mà không che các đường.
        ax.grid(True, alpha=0.3)
        # Chú thích phân biệt hệ số decay của từng lịch.
        ax.legend(title="Multiplicative decay per episode")
        # Căn lề để nhãn và chú thích không bị cắt khi đưa ảnh vào báo cáo.
        fig.tight_layout()
        # Chuẩn hóa đường dẫn để nhận cả chuỗi lẫn Path.
        output = Path(path)
        # Cho phép vẽ ngay cả khi thư mục results chưa tồn tại ở lượt trước.
        output.parent.mkdir(parents=True, exist_ok=True)
        # Lưu đủ độ phân giải để đọc trục và chú thích trong báo cáo.
        fig.savefig(output, dpi=150)
    finally:
        # Luôn giải phóng hình, kể cả khi đường dẫn không ghi được.
        plt.close(fig)


def _main():
    """Input: tùy chọn CLI --output. Output: PNG của các lịch trong config.py."""
    import argparse

    # Tính thư mục Lab2 từ file để chạy được cả khi terminal đứng ngoài Lab2.
    root = Path(__file__).resolve().parents[1]
    # CLI chỉ điều khiển nơi lưu ảnh; siêu tham số luôn lấy từ config.py.
    parser = argparse.ArgumentParser(description="Plot epsilon schedules from config.py")
    # Đường dẫn mặc định khớp tên biểu đồ được giao trong thiết kế chung.
    parser.add_argument("--output", type=Path, default=root / "results" / "epsilon_schedules.png")
    # Đọc tùy chọn từ dòng lệnh trước khi tạo các lịch.
    args = parser.parse_args()
    # Lấy toàn bộ số episode, ε đầu/cuối và các mức decay từ cấu hình, không ghi lại số.
    schedules = {
        f"decay = {decay:g}": epsilon_schedule(config.EPISODES, config.EPS_START, config.EPS_END, decay)
        for decay in config.DECAYS
    }
    # Dùng cùng hàm vẽ mà các module khác có thể gọi lại để tạo đúng một nguồn biểu đồ.
    plot_schedules(schedules, args.output)
    # In đường dẫn để người chạy biết ảnh đã được lưu ở đâu, dùng ASCII để hợp terminal Windows.
    print(f"Saved {args.output}")


# Chỉ chạy CLI khi gọi trực tiếp, không tự vẽ lúc Q-learning hoặc SARSA import policy.
if __name__ == "__main__":
    # Tạo biểu đồ từ cấu hình hiện hành của nhóm.
    _main()
