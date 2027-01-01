"""Kiểm tra Q-learning bằng cách tính lại độc lập, băng không trơn và tham số sai."""
import gymnasium as gym
import matplotlib

matplotlib.use("Agg")  # Vẽ ra file, không cần cửa sổ
import numpy as np
import pytest

from env_info import make_env
from policy import epsilon_schedule
from q_learning import plot_convergence, plot_policy, train_q_learning


class Recorder(gym.Wrapper):
    """Bọc môi trường để ghi lại từng bước đi."""

    def __init__(self, env):
        """Input: môi trường gốc. Output: môi trường có thêm danh sách log."""
        super().__init__(env)
        self.log = []

    def reset(self, **kwargs):
        """Input/Output như reset gốc; nhớ lại state xuất phát."""
        self.state, info = self.env.reset(**kwargs)
        return self.state, info

    def step(self, action):
        """Input/Output như step gốc; ghi (s, a, r, s', terminated, truncated)."""
        result = self.env.step(action)
        # Ghi trước khi chuyển sang state mới
        self.log.append((self.state, action, result[1], result[0], result[2], result[3]))
        self.state = result[0]
        return result


def replay(log, alpha, gamma, stop_on_truncated=False):
    """Tính lại Q từ bản ghi, viết tách biệt với code chính.

    Input: bản ghi, alpha, gamma; stop_on_truncated=True là cách SAI (coi hết giờ như kết thúc).
    Output: bảng Q (16, 4).
    """
    Q = np.zeros((16, 4))
    for s, a, r, s2, terminated, truncated in log:
        # Chỉ cộng giá trị tương lai khi episode chưa kết thúc thật
        ended = terminated or (stop_on_truncated and truncated)
        future = 0 if ended else max(Q[s2])
        Q[s, a] = (1 - alpha) * Q[s, a] + alpha * (r + gamma * future)
    return Q


def test_update_matches_independent_replay():
    """Q trả về phải khớp bản tính lại, kể cả ở bước bị hết giờ.

    Input: không có (tự tạo map 4x4 không trơn giới hạn 8 bước, 5000 episode, ε = 1).
    Output: không trả về; báo lỗi nếu Q lệch bản tính lại hoặc agent chưa từng tới đích.
    """
    # Giới hạn 8 bước để có nhiều episode hết giờ
    env = Recorder(gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False, max_episode_steps=8))
    Q, history = train_q_learning(env, np.ones(5000), 0.1, 0.99, seed=0)
    # Phải có lần tới đích, nếu không Q toàn 0 và test không kiểm tra được gì
    assert history["reward"].sum() > 0
    np.testing.assert_allclose(Q, replay(env.log, 0.1, 0.99))
    # Coi hết giờ như kết thúc phải ra Q khác, chứng tỏ test bắt được lỗi này
    assert not np.allclose(Q, replay(env.log, 0.1, 0.99, stop_on_truncated=True))


def test_not_slippery_reaches_goal_in_six_steps():
    """Băng không trơn: đi theo Q lớn nhất phải tới đích bằng đường ngắn nhất.

    Input: không có (tự tạo map 4x4 không trơn, 3000 episode).
    Output: không trả về; báo lỗi nếu sau đúng 6 bước agent không đứng ở ô đích.
    """
    env = make_env("4x4", is_slippery=False)
    Q, _ = train_q_learning(env, epsilon_schedule(3000, 1.0, 0.01, 0.998), 0.1, 0.99, seed=0)
    state, _ = env.reset()
    # Đi đúng 6 bước, bước cuối phải nhận reward 1
    for _ in range(6):
        state, reward, terminated, _, _ = env.step(int(Q[state].argmax()))
    assert (state, reward, terminated) == (15, 1, True)


def test_history_is_consistent():
    """history đủ độ dài và không có episode nào vừa thắng vừa rơi hố.

    Input: không có (map 4x4 trơn, 300 episode, ε = 1).
    Output: không trả về; báo lỗi nếu history sai độ dài, mâu thuẫn hoặc số bước ngoài 1..100.
    """
    _, history = train_q_learning(make_env(), np.ones(300), 0.1, 0.99, seed=0)
    assert all(len(values) == 300 for values in history.values())
    assert not np.any(history["fell"] & (history["reward"] == 1))
    # Mọi episode đi từ 1 tới 100 bước
    assert history["steps"].min() >= 1 and history["steps"].max() <= 100


def test_same_seed_same_result():
    """Cùng seed ra cùng Q, khác seed ra khác.

    Input: không có (map 4x4 trơn, 1500 episode, seed 0, 0 và 1).
    Output: không trả về; báo lỗi nếu hai lần seed 0 ra Q khác nhau, hoặc seed 1 ra Q giống seed 0.
    """
    # ε thấp dần để cả nhánh khám phá và khai thác đều chạy
    epsilons = epsilon_schedule(1500, 1.0, 0.01, 0.998)
    first, second, other = (train_q_learning(make_env(), epsilons, 0.1, 0.99, seed)[0] for seed in (0, 0, 1))
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("epsilons, alpha, gamma", [
    ([], 0.1, 0.99), ([1.5], 0.1, 0.99), ([1.0], 0, 0.99), ([1.0], 1.1, 0.99), ([1.0], 0.1, -0.1), ([1.0], 0.1, 1.1),
])
def test_invalid_parameters(epsilons, alpha, gamma):
    """Tham số ngoài miền cho phép phải báo ValueError.

    Input: epsilons rỗng hoặc ngoài [0, 1], alpha ngoài (0, 1], gamma ngoài [0, 1]; mỗi ca sai một tham số.
    Output: không trả về; báo lỗi nếu train_q_learning không ném ValueError.
    """
    with pytest.raises(ValueError):
        train_q_learning(make_env(), epsilons, alpha, gamma, seed=0)


@pytest.mark.parametrize("map_name", ["4x4", "8x8"])
def test_plots_create_png(map_name, tmp_path):
    """Hai hàm vẽ ghi được file PNG với cả hai map, tự tạo thư mục.

    Input: map_name là "4x4" hoặc "8x8"; tmp_path là thư mục tạm của pytest.
    Output: không trả về; báo lỗi nếu thiếu file hoặc file không phải PNG.
    """
    env = make_env(map_name)
    Q, history = train_q_learning(env, np.ones(20), 0.1, 0.99, seed=0)
    plot_convergence(history, tmp_path / "new" / "convergence.png")
    plot_policy(Q, env, tmp_path / "new" / "policy.png")
    # Mọi file PNG đều bắt đầu bằng chuỗi byte này
    for file in (tmp_path / "new").iterdir():
        assert file.read_bytes().startswith(b"\x89PNG")
    assert len(list((tmp_path / "new").iterdir())) == 2
