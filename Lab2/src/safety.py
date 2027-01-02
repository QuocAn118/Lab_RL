"""Đo tỉ lệ rơi hố khi huấn luyện và vẽ biểu đồ so sánh độ an toàn."""

from numbers import Integral
from pathlib import Path

import numpy as np

# Ánh xạ khóa thuật toán sang tên hiển thị gọn đẹp trên biểu đồ
_ALGO_LABELS = {
    "q_learning": "Q-learning",
    "sarsa": "SARSA",
}

# Thứ tự ba giai đoạn so sánh cùng nhãn chú thích và màu sắc nhất quán với Lab2
_PHASES = (
    ("all", "Train (all)", "#60a5fa"),
    ("last", "Train (last 1000)", "#2563eb"),
    ("eval", "Eval (epsilon = 0)", "#ea580c"),
)


def fall_rates(history, last):
    """Tính tỉ lệ rơi hố trên toàn bộ quá trình train và trên các episode cuối.

    Input: history là dict chứa khóa "fell" (mảng hoặc chuỗi 1D không rỗng gồm
        bool hoặc 0/1 biểu thị mỗi episode có rơi hố hay không); last là số
        nguyên nằm trong đoạn [1, len(fell)].
    Output: dict gồm "all" (tỉ lệ rơi hố cả quá trình) và "last" (tỉ lệ rơi hố
        trong last episode cuối), cả hai đều thuộc [0, 1].
    """
    # Chặn history không phải dict hoặc thiếu khóa "fell" ngay từ đầu
    if not isinstance(history, dict) or "fell" not in history:
        raise ValueError('history phải là dict và chứa khóa "fell"')

    # Chuyển chuỗi rơi hố sang mảng NumPy để kiểm tra chiều và độ dài
    fell_raw = np.asarray(history["fell"])
    # Từ chối mảng rỗng hoặc khác một chiều vì mỗi phần tử ứng với một episode
    if fell_raw.ndim != 1 or fell_raw.size == 0:
        raise ValueError('history["fell"] phải là mảng 1D không rỗng')

    # Chặn giá trị bool/np.bool_ (vì bool là lớp con của int) và các kiểu không nguyên
    if isinstance(last, (bool, np.bool_)) or not isinstance(last, Integral):
        raise ValueError("last phải là số nguyên")
    # Ép sang int chuẩn để dùng an toàn trong phép cắt mảng
    last_count = int(last)
    # Bảo đảm số episode cuối không vượt quá tổng số episode và lớn hơn 0
    if not 1 <= last_count <= fell_raw.size:
        raise ValueError(f"last phải nằm trong [1, {fell_raw.size}]")

    # Đổi sang float để tính trung bình giống nhau cho cả bool lẫn 0/1
    fell = fell_raw.astype(float)
    # Tỉ lệ rơi hố bằng trung bình của mảng chỉ báo 0/1
    all_rate = float(fell.mean())
    # Cắt đúng last_count episode cuối cùng rồi lấy trung bình
    last_rate = float(fell[-last_count:].mean())
    return {"all": all_rate, "last": last_rate}


def _validate_rates(rates):
    """Kiểm tra và chuẩn hóa dữ liệu tỉ lệ rơi hố trước khi vẽ biểu đồ.

    Input: rates là dict {tên thuật toán: {"all": [...], "last": [...], "eval": [...]}}.
    Output: dict chuẩn hóa cùng cấu trúc, mỗi giá trị là mảng float 1D trong [0, 1].
    """
    # Từ chối đầu vào rỗng hoặc không đúng kiểu dict
    if not isinstance(rates, dict) or not rates:
        raise ValueError("rates phải là dict không rỗng")

    # Lưu bản sao mảng float đã kiểm tra hợp lệ cho từng thuật toán
    cleaned = {}
    # Danh sách khóa giai đoạn bắt buộc phải có ở mỗi thuật toán
    required_keys = [phase_key for phase_key, _, _ in _PHASES]

    for algo, entry in rates.items():
        # Mỗi thuật toán phải ánh xạ tới một dict chứa đủ ba giai đoạn
        if not isinstance(entry, dict):
            raise ValueError(f"Dữ liệu của {algo!r} phải là dict")
        # Lưu các mảng đã chuẩn hóa cho thuật toán hiện tại
        cleaned_entry = {}
        for key in required_keys:
            # Báo lỗi rõ ràng nếu thiếu bất kỳ giai đoạn nào
            if key not in entry:
                raise ValueError(f"Thuật toán {algo!r} thiếu khóa {key!r}")
            try:
                # Chuyển sang mảng float để tính toán và kiểm tra tính hữu hạn
                values = np.asarray(entry[key], dtype=float)
            except (TypeError, ValueError) as exc:
                # Chuyển lỗi ép kiểu sang ValueError thống nhất theo quy ước dự án
                raise ValueError(
                    f"rates[{algo!r}][{key!r}] phải chứa các số thực"
                ) from exc
            # Chỉ chấp nhận mảng 1D không rỗng để tính mean và std theo seed
            if values.ndim != 1 or values.size == 0:
                raise ValueError(
                    f"rates[{algo!r}][{key!r}] phải là mảng 1D không rỗng"
                )
            # Từ chối NaN, vô cực và các giá trị nằm ngoài miền xác suất [0, 1]
            if not np.all(np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
                raise ValueError(
                    f"rates[{algo!r}][{key!r}] phải nằm trong đoạn [0, 1]"
                )
            # Lưu lại mảng đã hợp lệ hóa
            cleaned_entry[key] = values
        # Gắn dữ liệu sạch của thuật toán vào dict kết quả
        cleaned[algo] = cleaned_entry

    return cleaned


def plot_safety(rates, path):
    """Vẽ biểu đồ cột có thanh độ lệch chuẩn so sánh tỉ lệ rơi hố giữa các thuật toán.

    Input: rates là dict {tên thuật toán: {"all": [...], "last": [...], "eval": [...]}},
        mỗi list chứa tỉ lệ rơi hố trong [0, 1] cho từng seed; path là đường dẫn PNG.
    Output: ghi file ảnh PNG vào path và không trả về giá trị (luôn đóng figure).
    """
    import matplotlib.pyplot as plt

    # Kiểm tra dữ liệu trước khi tạo figure để tránh rò rỉ tài nguyên nếu lỗi
    cleaned = _validate_rates(rates)
    # Giữ nguyên thứ tự thuật toán như trong dict đầu vào
    algos = list(cleaned.keys())
    # Đổi khóa chuẩn sang tên đẹp hơn, giữ nguyên các khóa tùy chỉnh khác
    algo_labels = [_ALGO_LABELS.get(algo, str(algo)) for algo in algos]

    # Tạo mảng vị trí nhóm cột cho từng thuật toán trên trục hoành
    x = np.arange(len(algos), dtype=float)
    # Tổng bề rộng ba cột chiếm khoảng 0.72 khoảng cách giữa hai nhóm
    bar_width = 0.24
    # Độ lệch ngang tương ứng để ba cột đứng cân đối quanh tâm nhóm
    offsets = (np.arange(len(_PHASES)) - (len(_PHASES) - 1) / 2.0) * bar_width

    # Khởi tạo khung hình kích thước chuẩn học thuật giống các biểu đồ khác của Lab2
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    try:
        # Theo dõi đỉnh cao nhất (cột + thanh lỗi) để canh giới hạn trục tung thoáng đẹp
        max_top = 0.0
        # Lưu các cụm cột đã vẽ để gán nhãn phần trăm sau khi biết giới hạn trục tung
        bar_groups = []

        for offset, (phase_key, phase_label, color) in zip(offsets, _PHASES):
            # Tính trung bình theo phần trăm qua các seed cho từng thuật toán
            means = np.array([cleaned[algo][phase_key].mean() * 100.0 for algo in algos])
            # Tính độ lệch chuẩn quần thể (ddof=0) theo phần trăm qua các seed
            stds = np.array([cleaned[algo][phase_key].std(ddof=0) * 100.0 for algo in algos])
            # Vẽ cột kèm thanh sai số độ lệch chuẩn và viền nhẹ cho sắc nét
            bars = ax.bar(
                x + offset,
                means,
                width=bar_width,
                yerr=stds,
                capsize=4,
                label=phase_label,
                color=color,
                edgecolor="#1e293b",
                linewidth=0.6,
                error_kw={"ecolor": "#334155", "elinewidth": 1.1},
                zorder=3,
            )
            # Cập nhật đỉnh cao nhất bao gồm cả thanh độ lệch chuẩn
            max_top = max(max_top, float(np.max(means + stds)))
            # Lưu lại thông tin cột để đặt nhãn chữ không bị chồng
            bar_groups.append((bars, means, stds))

        # Mở rộng trục tung thêm khoảng trống cho nhãn phần trăm và hộp chú thích
        y_upper = max(10.0, max_top * 1.24 + 2.0)
        # Khoảng đệm nhỏ phía trên đầu thanh lỗi để chữ không dính sát vạch cap
        label_pad = y_upper * 0.018

        for bars, means, stds in bar_groups:
            for bar, mean_val, std_val in zip(bars, means, stds):
                # Đặt nhãn ngay phía trên thanh sai số để không đè lên cột hay cap
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    mean_val + std_val + label_pad,
                    f"{mean_val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#0f172a",
                )

        # Gắn tên thuật toán cho từng nhóm cột trên trục hoành
        ax.set_xticks(x)
        ax.set_xticklabels(algo_labels, fontsize=10)
        # Đặt nhãn hai trục có kèm đơn vị phần trăm và tiêu đề rõ ràng
        ax.set_xlabel("Algorithm")
        ax.set_ylabel("Fall rate (%)")
        ax.set_title("Fall rate during training and evaluation (mean ± SD across seeds)")
        # Đặt giới hạn trục tung bắt đầu từ 0 để so sánh tỉ lệ trực quan không gây hiểu nhầm
        ax.set_ylim(0.0, y_upper)
        # Bật lưới ngang nhạt nằm phía sau cột để dễ gióng số liệu
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.set_axisbelow(True)
        # Ẩn hai viền trên và phải theo phong cách biểu đồ học thuật gọn gàng
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Đặt chú thích phía trên trong một hàng để không che nhãn phần trăm
        ax.legend(frameon=False, ncol=len(_PHASES), loc="upper center")

        # Chuyển đổi đường dẫn sang Path để hỗ trợ cả chuỗi và Path object
        output = Path(path)
        # Tự tạo thư mục cha (ví dụ results/) nếu chưa tồn tại
        output.parent.mkdir(parents=True, exist_ok=True)
        # Tự căn chỉnh lề để không cắt chữ khi chèn ảnh vào báo cáo
        fig.tight_layout()
        # Lưu ảnh độ phân giải 150 DPI đồng bộ với toàn bộ biểu đồ trong Lab2
        fig.savefig(output, dpi=150)
    finally:
        # Luôn đóng figure kể cả khi xảy ra lỗi ghi file nhằm tránh rò rỉ bộ nhớ
        plt.close(fig)
