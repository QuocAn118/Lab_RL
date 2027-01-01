"""Khởi tạo và đọc thông số môi trường FrozenLake (map 4x4 và 8x8)."""
import sys

import gymnasium as gym

from config import MAPS


def make_env(map_name="4x4", is_slippery=True, render_mode=None):
    """Tạo môi trường FrozenLake theo tên map và trạng thái mặt băng trơn.

    Input:
        map_name (str): "4x4" (map chính) hoặc "8x8" (map phụ).
        is_slippery (bool): True nếu mặt băng trơn (ngẫu nhiên), False nếu tất định.
        render_mode (str | None): None khi train; "rgb_array" để lấy ảnh bản đồ (demo.py).
    Output:
        gym.Env: Môi trường FrozenLake đã khởi tạo.
    """
    # Map 4x4 dùng FrozenLake-v1 (giới hạn mặc định 100 bước)
    if map_name == "4x4":
        return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=is_slippery, render_mode=render_mode)
    # Map 8x8 phải dùng FrozenLake8x8-v1 để có đủ 200 bước (tránh bị giới hạn 100 bước của v1)
    if map_name == "8x8":
        return gym.make("FrozenLake8x8-v1", is_slippery=is_slippery, render_mode=render_mode)
    # Báo lỗi sớm nếu truyền tên map không được hỗ trợ
    raise ValueError(f"Map không hợp lệ: {map_name!r}. Chỉ hỗ trợ {MAPS}.")


def get_env_info(map_name="4x4", is_slippery=True):
    """Đọc các thông số chính trực tiếp từ môi trường FrozenLake.

    Input:
        map_name (str): "4x4" hoặc "8x8".
        is_slippery (bool): True nếu mặt băng trơn, False nếu không trơn.
    Output:
        dict: Thông số gồm map_name, n_states, n_actions, map, holes, goal,
              max_episode_steps và is_slippery.
    """
    # Tạo môi trường rồi đóng lại trong finally để không rò rỉ tài nguyên
    env = make_env(map_name=map_name, is_slippery=is_slippery)
    try:
        # Đọc mô tả bản đồ 2D dạng byte từ môi trường gốc và giải mã sang chuỗi từng hàng
        desc = env.unwrapped.desc
        map_rows = ["".join(cell.decode("utf-8") for cell in row) for row in desc]

        # Trải phẳng bản đồ theo thứ tự hàng * số_cột + cột để khớp chỉ số state của Gymnasium
        flat_map = "".join(map_rows)
        # Tìm toàn bộ chỉ số ô hố ("H") mà rơi vào sẽ thua ngay
        holes = [idx for idx, tile in enumerate(flat_map) if tile == "H"]
        # Tìm chỉ số ô đích ("G") mà chạm tới sẽ nhận reward +1 và kết thúc
        goal = flat_map.index("G")

        # Gom các thông số đọc trực tiếp từ env (không ghi cứng trong code)
        return {
            "map_name": map_name,
            "n_states": int(env.observation_space.n),
            "n_actions": int(env.action_space.n),
            "map": map_rows,
            "holes": holes,
            "goal": goal,
            "max_episode_steps": env.spec.max_episode_steps,
            "is_slippery": is_slippery,
        }
    finally:
        # Luôn đóng môi trường kể cả khi có lỗi xảy ra
        env.close()


if __name__ == "__main__":
    # Đảm bảo Windows in đúng tiếng Việt UTF-8 trên terminal
    sys.stdout.reconfigure(encoding="utf-8")

    # In thông số của cả hai map cho hai chế độ trơn và không trơn
    for map_name in MAPS:
        for is_slippery in (True, False):
            # Lấy thông số từ chính môi trường hiện tại
            info = get_env_info(map_name=map_name, is_slippery=is_slippery)
            print(f"=== FrozenLake {map_name} (is_slippery={is_slippery}) ===")
            for key, value in info.items():
                print(f"{key:18}: {value}")
            print()

    # In ví dụ xác suất chuyển P[0][2] (ô START, hành động phải) để đối chiếu vào báo cáo
    for is_slippery in (True, False):
        env = make_env(map_name="4x4", is_slippery=is_slippery)
        try:
            # Lấy danh sách các kết quả (xác suất, state mới, reward, terminated)
            transitions = env.unwrapped.P[0][2]
            print(f"P[0][2] (4x4, đi phải, is_slippery={is_slippery}): {transitions}")
        finally:
            env.close()
