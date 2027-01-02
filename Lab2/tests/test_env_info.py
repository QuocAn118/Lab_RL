"""Kiểm thử module khởi tạo và đọc thông số môi trường FrozenLake."""
import pytest

from env_info import get_env_info, make_env


def test_env_info_4x4():
    """Kiểm tra thông số chuẩn của bản đồ 4x4.

    Input: không có (map 4x4 trơn).
    Output: không trả về; báo lỗi nếu sai số state, số action, giới hạn bước, ô hố hoặc ô đích.
    """
    # Lấy thông số từ môi trường 4x4 mặc định (trơn)
    info = get_env_info("4x4", is_slippery=True)
    # Kiểm tra số state, số action và giới hạn bước tối đa
    assert info["n_states"] == 16
    assert info["n_actions"] == 4
    assert info["max_episode_steps"] == 100
    # Kiểm tra đúng vị trí 4 ô hố và ô đích của map 4x4
    assert info["holes"] == [5, 7, 11, 12]
    assert info["goal"] == 15
    assert len(info["map"]) == 4


def test_env_info_8x8():
    """Kiểm tra thông số chuẩn của bản đồ 8x8 (dùng FrozenLake8x8-v1).

    Input: không có (map 8x8 trơn).
    Output: không trả về; báo lỗi nếu sai số state, số action, giới hạn 200 bước, số hố hoặc ô đích.
    """
    # Lấy thông số từ môi trường 8x8
    info = get_env_info("8x8", is_slippery=True)
    # Map 8x8 phải có 64 state, 4 action và 200 bước (không phải 100 bước của v1)
    assert info["n_states"] == 64
    assert info["n_actions"] == 4
    assert info["max_episode_steps"] == 200
    # Kiểm tra đủ 10 ô hố và đích nằm ở ô cuối cùng (63)
    assert len(info["holes"]) == 10
    assert info["goal"] == 63
    assert len(info["map"]) == 8


def test_non_slippery_transitions_deterministic():
    """Khi is_slippery=False, mỗi cặp (state, action) chỉ có đúng 1 kết quả.

    Input: không có (map 4x4 không trơn).
    Output: không trả về; báo lỗi nếu có cặp (state, action) nhiều hơn 1 kết quả hoặc xác suất khác 1.
    """
    # Tạo bản đồ 4x4 không trơn và đóng môi trường sau khi đọc xong
    env = make_env("4x4", is_slippery=False)
    try:
        # Duyệt qua tất cả các trạng thái và hành động trong bảng xác suất chuyển P
        P = env.unwrapped.P
        for state in range(env.observation_space.n):
            for action in range(env.action_space.n):
                # Chế độ không trơn phải cho đúng 1 kết quả với xác suất bằng 1
                assert len(P[state][action]) == 1
                assert P[state][action][0][0] == pytest.approx(1.0)
    finally:
        env.close()


def test_slippery_transitions_from_start_right():
    """Khi is_slippery=True, đi phải từ ô 0 có 3 kết quả, mỗi kết quả xác suất 1/3.

    Input: không có (map 4x4 trơn).
    Output: không trả về; báo lỗi nếu không đủ 3 kết quả hoặc xác suất khác 1/3.
    """
    # Tạo bản đồ 4x4 trơn để kiểm tra phân phối xác suất của hành động đi phải (2)
    env = make_env("4x4", is_slippery=True)
    try:
        # Đọc danh sách chuyển trạng thái tại ô START (0) với action phải (2)
        outcomes = env.unwrapped.P[0][2]
        assert len(outcomes) == 3
        # Mỗi hướng trượt (đúng hướng + 2 hướng vuông góc) đều có xác suất 1/3
        for prob, *_ in outcomes:
            assert prob == pytest.approx(1 / 3)
    finally:
        env.close()


@pytest.mark.parametrize("bad_map", ["5x5", "16x16", "", "invalid"])
def test_invalid_map_name_raises_value_error(bad_map):
    """Tên map không hỗ trợ phải báo ValueError ở cả make_env và get_env_info.

    Input: bad_map là tên map không được hỗ trợ.
    Output: không trả về; báo lỗi nếu một trong hai hàm không ném ValueError.
    """
    # Kiểm tra make_env từ chối tên map lạ
    with pytest.raises(ValueError):
        make_env(bad_map)
    # Kiểm tra get_env_info cũng báo lỗi tương ứng
    with pytest.raises(ValueError):
        get_env_info(bad_map)
