"""Kiểm thử module safety đo tỉ lệ rơi hố và vẽ biểu đồ độ an toàn."""

import numpy as np
import pytest

from safety import fall_rates, plot_safety


def test_fall_rates_hand_crafted():
    """Kiểm tra fall_rates trên history nhỏ tự tính tay (bool và 0/1).

    Input: không có (history 5 episode có 2 lần rơi hố, xét last=2).
    Output: không trả về; báo lỗi nếu tỉ lệ "all" hoặc "last" sai giá trị.
    """
    # Tạo history gồm đúng 5 episode, rơi hố ở vị trí 0 và 4 (tổng 2/5 = 0.4)
    history = {"fell": [True, False, False, False, True]}
    # Tính tỉ lệ rơi hố trên toàn bộ và 2 episode cuối (1/2 = 0.5)
    result = fall_rates(history, last=2)
    # Đối chiếu chính xác hai khóa đầu ra
    assert result["all"] == pytest.approx(0.4)
    assert result["last"] == pytest.approx(0.5)
    assert set(result.keys()) == {"all", "last"}

    # Kiểm tra tương đương khi dữ liệu rơi hố là dãy 0/1 thay vì bool
    numeric_history = {"fell": [1, 0, 0, 0, 1]}
    # Hai dạng biểu diễn phải cho cùng kết quả số thực
    numeric_result = fall_rates(numeric_history, last=2)
    assert numeric_result["all"] == pytest.approx(0.4)
    assert numeric_result["last"] == pytest.approx(0.5)


def test_fall_rates_boundaries():
    """Kiểm tra hai giá trị biên hợp lệ của last là 1 và len(fell).

    Input: không có (mảng 4 episode với phần tử cuối là rơi hố).
    Output: không trả về; báo lỗi nếu kết quả tại hai biên sai.
    """
    # Mảng 4 episode, rơi hố ở index 0 và 3 nên tổng tỉ lệ là 0.5
    history = {"fell": np.array([True, False, False, True])}
    # Khi last=1, chỉ xét episode cuối cùng nên tỉ lệ rơi hố là 1.0
    one_result = fall_rates(history, last=1)
    assert one_result["all"] == pytest.approx(0.5)
    assert one_result["last"] == pytest.approx(1.0)

    # Khi last=len(fell), tỉ lệ cuối phải trùng khớp tỉ lệ toàn quá trình
    full_result = fall_rates(history, last=len(history["fell"]))
    assert full_result["all"] == pytest.approx(0.5)
    assert full_result["last"] == pytest.approx(0.5)


@pytest.mark.parametrize("bad_last", [0, -5, 5, 1.5, True, np.bool_(True)])
def test_fall_rates_invalid_last(bad_last):
    """Kiểm tra các giá trị last không hợp lệ đều ném ValueError.

    Input: bad_last thuộc tập giá trị biên sai hoặc sai kiểu (0, -5, len+1, float, bool).
    Output: không trả về; báo lỗi nếu fall_rates không ném ValueError.
    """
    # Dùng history hợp lệ dài 4 để chỉ cô lập lỗi từ tham số last
    history = {"fell": [False, True, False, False]}
    # Xác nhận mọi trường hợp last sai đều bị từ chối bằng ValueError
    with pytest.raises(ValueError):
        fall_rates(history, last=bad_last)


@pytest.mark.parametrize(
    "bad_history",
    [
        {"reward": [0, 1]},
        {"fell": []},
        {"fell": [[True, False], [False, True]]},
    ],
)
def test_fall_rates_invalid_history(bad_history):
    """Kiểm tra history thiếu khóa, rỗng hoặc sai số chiều đều ném ValueError.

    Input: bad_history là các dict history sai định dạng.
    Output: không trả về; báo lỗi nếu fall_rates không ném ValueError.
    """
    # Xác nhận dữ liệu đầu vào bất hợp lệ bị chặn trước khi tính toán
    with pytest.raises(ValueError):
        fall_rates(bad_history, last=1)


def test_plot_safety_creates_png(tmp_path):
    """Kiểm tra plot_safety tạo được file PNG không rỗng cho cả khóa chuẩn và tùy chỉnh.

    Input: tmp_path là thư mục tạm do pytest cấp.
    Output: không trả về; báo lỗi nếu không tạo file PNG hoặc file rỗng.
    """
    # Chuẩn bị dữ liệu giả lập cho hai thuật toán chuẩn của Lab2
    standard_rates = {
        "q_learning": {
            "all": [0.78, 0.80, 0.79],
            "last": [0.18, 0.20, 0.19],
            "eval": [0.15, 0.17, 0.16],
        },
        "sarsa": {
            "all": [0.76, 0.77, 0.75],
            "last": [0.17, 0.19, 0.18],
            "eval": [0.14, 0.16, 0.15],
        },
    }
    # Lưu vào thư mục con chưa tồn tại để kiểm tra luôn việc tự tạo thư mục
    standard_path = tmp_path / "charts" / "safety.png"
    plot_safety(standard_rates, standard_path)
    # Xác nhận file PNG được ghi ra đĩa và có dung lượng lớn hơn 0
    assert standard_path.exists()
    assert standard_path.stat().st_size > 0

    # Kiểm tra thêm trường hợp khóa thuật toán tùy chỉnh được giữ nguyên
    custom_rates = {
        "CustomAlgo": {
            "all": [0.5, 0.6],
            "last": [0.2, 0.25],
            "eval": [0.1, 0.12],
        }
    }
    # Xuất biểu đồ với khóa tùy chỉnh ra đường dẫn thứ hai
    custom_path = tmp_path / "custom_safety.png"
    plot_safety(custom_rates, custom_path)
    # Xác nhận file thứ hai cũng được tạo thành công và không rỗng
    assert custom_path.exists()
    assert custom_path.stat().st_size > 0


@pytest.mark.parametrize(
    "bad_rates",
    [
        {},
        {"q_learning": {"all": [0.2], "last": [0.1]}},
        {"q_learning": {"all": [], "last": [0.1], "eval": [0.1]}},
        {"q_learning": {"all": [1.2], "last": [0.1], "eval": [0.1]}},
        {"q_learning": {"all": [-0.1], "last": [0.1], "eval": [0.1]}},
        {"q_learning": {"all": [float("nan")], "last": [0.1], "eval": [0.1]}},
    ],
)
def test_plot_safety_invalid_rates(bad_rates, tmp_path):
    """Kiểm tra plot_safety báo ValueError khi dữ liệu tỉ lệ rơi hố sai.

    Input: bad_rates là các dict rates vi phạm điều kiện; tmp_path là thư mục tạm.
    Output: không trả về; báo lỗi nếu plot_safety không ném ValueError.
    """
    # Định nghĩa đường dẫn đầu ra tạm thời (file không được phép tạo khi dữ liệu lỗi)
    output_path = tmp_path / "bad_safety.png"
    # Xác nhận mọi trường hợp dữ liệu không hợp lệ đều bị chặn sớm
    with pytest.raises(ValueError):
        plot_safety(bad_rates, output_path)
    # Đảm bảo không sinh file rác khi hàm báo lỗi
    assert not output_path.exists()
