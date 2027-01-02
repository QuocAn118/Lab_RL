"""Kiểm thử nhanh chức năng xuất GIF của src/demo.py."""

import numpy as np

from demo import save_comparison_gif


def test_save_comparison_gif_creates_file(tmp_path):
    """Kiểm tra save_comparison_gif xuất được file GIF hợp lệ với policy nhỏ tự đặt.

    Input: tmp_path là thư mục tạm của pytest.
    Output: không trả về giá trị; assert lỗi nếu thiếu file GIF hoặc kết quả sai.
    """
    # Dùng bins=2 (2^4 = 16 state) và policy toàn 0 để test chạy nhanh, không cần train
    tiny_policy = np.zeros(2**4, dtype=int)
    agents = [("Random Agent", None), ("Tiny Policy", tiny_policy)]
    out_path = tmp_path / "demo_test.gif"

    # Xuất GIF vào thư mục tạm với stride lớn để giảm số khung hình khi test
    scores = save_comparison_gif(agents, bins=2, out_path=out_path, eval_seed=0, action_seed=0, frame_stride=5, fps=10)

    assert out_path.is_file()  # Phải tạo được file GIF ở đường dẫn đích
    assert out_path.stat().st_size > 0  # File GIF không được rỗng
    assert set(scores.keys()) == {"Random Agent", "Tiny Policy"}  # Đủ điểm của các agent truyền vào
    assert all(1 <= val <= 500 for val in scores.values())  # Số bước CartPole phải nằm trong [1, 500]
