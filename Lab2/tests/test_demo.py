"""Kiểm thử video demo; tự bỏ qua nếu máy chưa cài thư viện quay video."""
import json

import numpy as np
import pytest

import config
import demo
from env_info import make_env
from evaluate import evaluate

pytest.importorskip("pygame")  # Cần để vẽ bản đồ
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")  # Cần để ghi MP4


def shortest_path_q():
    """Tạo bảng Q đặt tay để biết trước đường đi.

    Input: không có.
    Output: bảng Q (16, 4), đi đúng 6 bước tới đích trên map 4x4 không trơn.
    """
    Q = np.zeros((16, 4))  # 16 ô, 4 hướng, ban đầu chưa biết gì
    for state, action in {0: 1, 4: 1, 8: 2, 9: 1, 13: 2, 14: 2}.items():  # {ô: hướng đi}, 1 là xuống, 2 là phải
        Q[state, action] = 1  # Hành động đúng có Q cao nhất
    return Q


def test_play_counts_steps_and_wins():
    """Đường đi 6 bước thì trạng thái cuối phải ghi bước 6, thắng đủ 2 ván.

    Input: không có (bảng Q đặt tay, map 4x4 không trơn, 2 ván).
    Output: không trả về; báo lỗi nếu sai dòng trạng thái, kết quả hoặc số khung hình.
    """
    # Lấy hết khung hình của 2 ván, khung cuối chứa tổng kết
    frames = list(demo.play(shortest_path_q(), 0.0, "4x4", False, episodes=2, hold=1))
    _, status, result = frames[-1]
    assert result == "TỚI ĐÍCH"
    assert "Ván 2/2   Bước 6   Thắng 2   Rơi hố 0" in status
    # Mỗi ván: 6 khung trước khi tới đích, rồi 1 giây dừng hình
    assert len(frames) == 2 * (6 + demo.FPS)


def test_play_marks_the_hole():
    """Rơi hố ở ô 5 (hàng 1, cột 1) thì đúng ô đó được viền đỏ, ô bên cạnh thì không.

    Input: không có (bảng Q đặt tay dẫn vào hố ở ô 5, 1 ván).
    Output: không trả về; báo lỗi nếu ô 5 không có viền đỏ hoặc ô 6 bị viền nhầm.
    """
    Q = np.zeros((16, 4))
    Q[0, 2] = Q[1, 1] = 1  # Đi phải rồi đi xuống là rơi vào hố ở ô 5
    # Khung cuối là lúc vừa rơi hố
    board, status, result = list(demo.play(Q, 0.0, "4x4", False, episodes=1, hold=1))[-1]
    cell = len(board) // 4  # Cạnh một ô tính bằng pixel
    assert result == "RƠI HỐ" and "Rơi hố 1" in status
    # Góc trên trái của ô 5 phải có màu đỏ, góc của ô 6 bên cạnh thì không
    assert tuple(board[cell, cell]) == (185, 28, 28)
    assert tuple(board[cell, 2 * cell]) != (185, 28, 28)


def test_play_shows_the_evaluation_episodes():
    """Các ván trên video phải trùng với các ván đầu của evaluate, không phải ván được chọn riêng.

    Input: không có (bảng Q đặt tay, map 4x4 trơn, 20 ván, cùng seed đánh giá).
    Output: không trả về; báo lỗi nếu số ván thắng, rơi hố, hết giờ khác với evaluate.
    """
    Q, episodes = shortest_path_q(), 20
    # Kết quả chuẩn lấy từ evaluate với cùng seed đánh giá
    env = make_env("4x4", is_slippery=True)
    expected = evaluate(Q, env, episodes, config.SEEDS[0] + 1000)
    env.close()
    # Dòng trạng thái ở khung cuối của video
    status = list(demo.play(Q, 0.0, "4x4", True, episodes, hold=1))[-1][1]
    # Đổi tỉ lệ của evaluate thành số ván để so với bộ đếm trên video
    wins, falls, timeouts = (round(expected[key] * episodes) for key in ("win", "fall", "timeout"))
    assert f"Thắng {wins}   Rơi hố {falls}   Hết giờ {timeouts}" in status


def test_load_rates_uses_main_decay_only(tmp_path):
    """Tỉ lệ ghi lên video phải tính đúng từ results.json và chỉ lấy mức decay chính.

    Input: tmp_path là thư mục tạm của pytest.
    Output: không trả về; báo lỗi nếu sai trung bình, độ lệch chuẩn hoặc lẫn mức decay khác.
    """
    # Mỗi nhóm có 2 seed thắng 70% và 80%, thêm một lần chạy ở decay khác để làm nhiễu
    runs = [{"map_name": map_name, "algo": algo, "decay": decay, "win": win}
            for map_name in config.MAPS for algo in demo.NAMES
            for decay, win in ((config.EPS_DECAY, 0.7), (config.EPS_DECAY, 0.8), (0.5, 0.0))]
    path = tmp_path / "results.json"  # File giả, không đụng results.json thật
    path.write_text(json.dumps({"runs": runs}), encoding="utf-8")
    # Trung bình của 70% và 80% là 75%, độ lệch chuẩn là 5%
    expected = {"Q-learning": "75,00% ± 5,00%", "SARSA": "75,00% ± 5,00%"}
    assert demo.load_rates(path) == {"4x4": expected, "8x8": expected}


def test_make_video_writes_mp4(tmp_path):
    """Quay hai cảnh ngắn và đọc lại được file MP4 đúng kích thước.

    Input: tmp_path là thư mục tạm của pytest.
    Output: không trả về; báo lỗi nếu không đọc lại được video hoặc sai kích thước.
    """
    # Hai bên dùng chung bảng Q đặt tay để khỏi phải train
    policies = {("4x4", False): {"Q-learning": shortest_path_q(), "SARSA": shortest_path_q()}}
    scene = ("4x4", False, 1, 1, "Cảnh thử", "Ghi chú")  # 1 ván, mỗi bước 1 khung hình cho nhanh
    path = tmp_path / "demo.mp4"  # Lưu vào thư mục tạm, không đè video thật
    demo.make_video(policies, path, [scene, scene])  # Cảnh đầu là agent chưa học, cảnh sau chia đôi màn hình
    reader = imageio_ffmpeg.read_frames(str(path))  # Đọc lại file vừa ghi, phần tử đầu là thông tin video
    assert next(reader)["size"] == demo.SIZE
    reader.close()
