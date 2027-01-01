"""Kiểm thử chức năng đánh giá policy trên FrozenLake."""

import numpy as np
import pytest

from env_info import make_env
from evaluate import evaluate, moving_average, optimal_win_rate, run_one


@pytest.fixture
def env():
    """Input: không có. Output: môi trường 4x4 không trơn."""

    # Tạo môi trường tất định để biết trước kết quả mỗi action
    environment = make_env("4x4", is_slippery=False)

    # Cấp môi trường cho từng bài kiểm thử
    yield environment

    # Giải phóng môi trường sau khi kiểm thử
    environment.close()


def test_evaluate_win(env):
    """Kiểm tra policy chắc chắn tới đích sau sáu bước.

    Input: env là môi trường 4x4 không trơn.
    Output: không trả về; báo lỗi nếu không thắng mọi episode hoặc số bước khác 6.
    """

    # Khởi tạo Q-table với 16 trạng thái và 4 hành động
    Q = np.zeros((16, 4))

    # Thiết lập đường đi 0 → 4 → 8 → 9 → 13 → 14 → 15
    Q[0, 1] = 1
    Q[4, 1] = 1
    Q[8, 2] = 1
    Q[9, 1] = 1
    Q[13, 2] = 1
    Q[14, 2] = 1

    # Đánh giá policy trong môi trường tất định
    result = evaluate(Q, env, episodes=10, seed=0)

    # Kiểm tra toàn bộ episode thắng và đi đúng sáu bước
    assert result["win"] == 1
    assert result["fall"] == 0
    assert result["timeout"] == 0
    assert result["mean_steps"] == 6


def test_evaluate_fall(env):
    """Kiểm tra policy chắc chắn rơi hố.

    Input: env là môi trường 4x4 không trơn.
    Output: không trả về; báo lỗi nếu có episode không rơi hố hoặc số bước khác 2.
    """

    # Tạo policy đi theo đường 0 → 1 → 5
    Q = np.zeros((16, 4))
    Q[0, 2] = 1
    Q[1, 1] = 1

    # Đánh giá policy rơi hố sau hai bước
    result = evaluate(Q, env, episodes=10, seed=0)

    # Kiểm tra kết quả chỉ thuộc nhóm rơi hố
    assert result["win"] == 0
    assert result["fall"] == 1
    assert result["timeout"] == 0
    assert result["mean_steps"] == 2


def test_evaluate_timeout(env):
    """Kiểm tra policy luôn đi trái dẫn tới hết giờ.

    Input: env là môi trường 4x4 không trơn.
    Output: không trả về; báo lỗi nếu có episode không hết giờ hoặc không đi đủ số bước tối đa.
    """

    # Gán action trái là hành động tốt nhất tại mọi state
    Q = np.zeros((16, 4))
    Q[:, 0] = 1

    # Đánh giá policy không rời khỏi ô xuất phát
    result = evaluate(Q, env, episodes=10, seed=0)

    # Kiểm tra episode chỉ kết thúc vì vượt giới hạn bước
    assert result["win"] == 0
    assert result["fall"] == 0
    assert result["timeout"] == 1
    assert result["mean_steps"] == env.spec.max_episode_steps


def test_evaluate_rates_sum_to_one(env):
    """Kiểm tra tổng ba tỉ lệ luôn bằng một.

    Input: env là môi trường 4x4 không trơn.
    Output: không trả về; báo lỗi nếu win + fall + timeout khác 1.
    """

    # Dùng Q-table chưa học để có nhiều action hòa cực đại
    Q = np.zeros((16, 4))

    # Đánh giá policy trên nhiều episode
    result = evaluate(Q, env, episodes=100, seed=0)

    # Tổng xác suất của ba kết quả phải bằng một
    assert result["win"] + result["fall"] + result["timeout"] == (
        pytest.approx(1.0)
    )


def test_evaluate_does_not_modify_q(env):
    """Kiểm tra đánh giá không làm thay đổi Q-table.

    Input: env là môi trường 4x4 không trơn.
    Output: không trả về; báo lỗi nếu có phần tử của Q bị đổi sau khi đánh giá.
    """

    # Tạo Q-table và giữ bản sao trước khi đánh giá
    rng = np.random.default_rng(0)
    Q = rng.random((16, 4))
    original_Q = Q.copy()

    # Đánh giá policy nhưng không huấn luyện
    evaluate(Q, env, episodes=10, seed=0)

    # So sánh từng phần tử trước và sau khi đánh giá
    np.testing.assert_array_equal(Q, original_Q)


def test_evaluate_invalid_episodes(env):
    """Kiểm tra episodes bằng 0 phải báo lỗi.

    Input: env là môi trường 4x4 không trơn.
    Output: không trả về; báo lỗi nếu evaluate không ném ValueError.
    """

    # Chuẩn bị Q-table hợp lệ
    Q = np.zeros((16, 4))

    # Xác nhận hàm từ chối số episode bằng 0
    with pytest.raises(ValueError):
        evaluate(Q, env, episodes=0, seed=0)


@pytest.mark.parametrize("map_name", ["4x4", "8x8"])
def test_optimal_win_rate_non_slippery(map_name):
    """Kiểm tra mức trần bằng một khi băng không trơn.

    Input: map_name là "4x4" hoặc "8x8".
    Output: không trả về; báo lỗi nếu mức trần khác 1.
    """

    # Tạo môi trường tất định theo từng map
    environment = make_env(map_name, is_slippery=False)

    try:
        # Khi đi đúng đường, agent chắc chắn có thể tới đích
        assert optimal_win_rate(environment) == pytest.approx(1.0)

    finally:
        environment.close()


@pytest.mark.parametrize(
    "map_name, expected",
    [
        ("4x4", 0.744),
        ("8x8", 0.913),
    ],
)
def test_optimal_win_rate_slippery(map_name, expected):
    """Kiểm tra mức trần khi băng trơn trên hai map.

    Input: map_name và expected là mức trần gần đúng của map đó.
    Output: không trả về; báo lỗi nếu mức trần lệch expected quá 0,01.
    """

    # Tạo môi trường có xác suất trượt
    environment = make_env(map_name, is_slippery=True)

    try:
        # Tính mức trần và so sánh với giá trị gần đúng trong tài liệu
        result = optimal_win_rate(environment)
        assert result == pytest.approx(expected, abs=0.01)

    finally:
        environment.close()


def test_moving_average():
    """Kiểm tra trung bình trượt bằng dữ liệu tính tay.

    Input: không có (mảng 1..5, cửa sổ 3).
    Output: không trả về; báo lỗi nếu sai giá trị hoặc sai độ dài kết quả.
    """

    # Mảng có trung bình từng cửa sổ ba phần tử là 2, 3, 4
    x = np.array([1, 2, 3, 4, 5])

    # Tính trung bình trượt với cửa sổ bằng ba
    result = moving_average(x, 3)

    # Kiểm tra cả giá trị và số phần tử đầu ra
    np.testing.assert_allclose(result, [2, 3, 4])
    assert len(result) == len(x) - 3 + 1


def test_moving_average_invalid_window():
    """Kiểm tra kích thước cửa sổ không hợp lệ.

    Input: không có (mảng 3 phần tử, cửa sổ 4).
    Output: không trả về; báo lỗi nếu moving_average không ném ValueError.
    """

    # Xác nhận cửa sổ lớn hơn mảng sẽ báo lỗi
    with pytest.raises(ValueError):
        moving_average([1, 2, 3], 4)


def test_run_one_invalid_algorithm():
    """Kiểm tra tên thuật toán không hợp lệ.

    Input: không có (tên thuật toán "invalid").
    Output: không trả về; báo lỗi nếu run_one không ném ValueError.
    """

    # Xác nhận hàm báo lỗi mà không bắt đầu huấn luyện
    with pytest.raises(ValueError):
        run_one("invalid", 0.9995, 0)