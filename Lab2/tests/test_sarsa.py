"""Test cho src/sarsa.py."""
import numpy as np
import pytest

from env_info import make_env
from policy import epsilon_greedy, epsilon_schedule
from sarsa import train_sarsa


class RecordingEnv:
    """Bọc môi trường thật và ghi lại từng bước (s, a, r, s', terminated, truncated)."""

    def __init__(self, env):
        """Khởi tạo wrapper ghi log quanh môi trường FrozenLake.

        Input: env là môi trường FrozenLake cần bọc.
        Output: không trả về giá trị (lưu sẵn không gian state/action và list episodes rỗng).
        """
        self.env = env  # Môi trường thật
        self.observation_space = env.observation_space  # train_sarsa cần số ô
        self.action_space = env.action_space  # train_sarsa cần số action
        self.episodes = []  # Mỗi phần tử là danh sách các bước của một episode
        self.state = None  # Ô hiện tại

    def reset(self, **kwargs):
        """Đưa môi trường về trạng thái đầu và bắt đầu một bản ghi episode mới.

        Input: kwargs truyền thẳng cho env.reset (ví dụ seed).
        Output: (state, info) từ môi trường thật.
        """
        self.state, info = self.env.reset(**kwargs)  # Reset môi trường thật
        self.episodes.append([])  # Mở một episode mới trong bản ghi
        return self.state, info

    def step(self, action):
        """Thực hiện một bước và lưu lại transition (s, a, r, s', terminated, truncated).

        Input: action (int) là hướng đi cần thực hiện.
        Output: (next_state, reward, terminated, truncated, info) từ môi trường thật.
        """
        next_state, reward, terminated, truncated, info = self.env.step(action)  # Đi một bước thật
        # Ghi lại bước vừa đi để sau đó tự tính lại Q đối chiếu
        self.episodes[-1].append((self.state, action, reward, next_state, terminated, truncated))
        self.state = next_state  # Cập nhật ô hiện tại
        return next_state, reward, terminated, truncated, info


def test_q_matches_hand_computation():
    """Kiểm tra Q từ train_sarsa khớp hoàn toàn với phép cập nhật SARSA tính lại từ log.

    Input: không có (tự tạo RecordingEnv 4x4 không trơn, epsilons = 1, seed = 0).
    Output: không trả về; assert lỗi nếu Q lệch hoặc chưa từng tới đích.
    """
    env = RecordingEnv(make_env("4x4", is_slippery=False))  # Băng không trơn để đường đi xác định
    epsilons = np.ones(1000)  # epsilon = 1: đi hoàn toàn ngẫu nhiên để thăm nhiều cặp (s, a)
    Q, history = train_sarsa(env, epsilons, alpha=0.1, gamma=0.99, seed=0)  # Train và ghi lại mọi bước

    expected = np.zeros_like(Q)  # Tự tính lại Q từ bản ghi, bắt đầu từ bảng toàn 0
    for steps in env.episodes:  # Lặp từng episode đã ghi lại
        for i in range(len(steps)):  # Lặp từng bước trong episode
            # Tách dữ liệu của bước thứ i từ bản ghi
            state, action, reward, next_state, terminated, truncated = steps[i]
            assert not truncated  # Bị cắt thì không biết a' cuối, seed này không được có
            target = reward  # Bước kết thúc: target = r
            if not terminated:  # Chưa kết thúc thì a' là action của bước kế tiếp
                next_action = steps[i + 1][1]  # Lấy đúng action đã đi ở bước sau (on-policy)
                target = reward + 0.99 * expected[next_state, next_action]  # Công thức target SARSA
            expected[state, action] += 0.1 * (target - expected[state, action])  # Công thức SARSA

    assert history["reward"].sum() > 0  # Phải có lần tới đích, nếu không Q toàn 0
    np.testing.assert_allclose(Q, expected)  # Q của code phải khớp Q tính lại


def test_learns_shortest_path_without_slipping():
    """Kiểm tra SARSA học được đường ngắn nhất (6 bước) trên map 4x4 không trơn.

    Input: không có (tự tạo map 4x4 is_slippery=False, 3000 episode).
    Output: không trả về; assert lỗi nếu đi theo Q với epsilon = 0 không tới đích trong 6 bước.
    """
    env = make_env("4x4", is_slippery=False)  # Tắt trượt để kiểm tra khả năng học đường tối ưu
    epsilons = epsilon_schedule(3000, 1.0, 0.01, 0.998)  # Giảm epsilon nhanh vì map không trơn dễ học
    Q, _ = train_sarsa(env, epsilons, alpha=0.1, gamma=0.99, seed=0)  # Huấn luyện SARSA lấy bảng Q

    rng = np.random.default_rng(0)  # Bộ sinh số ngẫu nhiên dùng khi các Q lớn nhất hòa nhau
    state, _ = env.reset(seed=0)  # Đưa agent về ô START để chạy kiểm tra
    for step in range(6):  # Đường ngắn nhất từ START tới GOAL dài 6 bước
        action = epsilon_greedy(Q, state, 0.0, rng)  # epsilon = 0: chỉ khai thác action tốt nhất
        state, reward, terminated, truncated, _ = env.step(action)  # Đi một bước trên môi trường thật
        if terminated:  # Dừng sớm nếu đã tới đích hoặc rơi hố trước khi hết 6 bước
            break
    assert reward == 1  # Phải tới đích


def test_same_seed_same_q():
    """Kiểm tra tính tái lập: chạy hai lần cùng seed phải cho ra cùng bảng Q.

    Input: không có (map 4x4, 200 episode, epsilon = 0.5, seed = 3).
    Output: không trả về; assert lỗi nếu hai bảng Q khác nhau dù chỉ một ô.
    """
    epsilons = np.full(200, 0.5)  # Giữ epsilon = 0.5 để có cả khám phá lẫn khai thác
    first, _ = train_sarsa(make_env("4x4"), epsilons, 0.1, 0.99, seed=3)  # Lần chạy thứ nhất với seed 3
    second, _ = train_sarsa(make_env("4x4"), epsilons, 0.1, 0.99, seed=3)  # Lần chạy thứ hai cùng seed 3
    np.testing.assert_array_equal(first, second)  # Hai bảng Q phải giống nhau từng phần tử


def test_history_and_shape_on_8x8():
    """Kiểm tra train_sarsa hỗ trợ map 8x8 và trả về đủ độ dài history.

    Input: không có (map 8x8, 5 episode ngẫu nhiên, seed = 0).
    Output: không trả về; assert lỗi nếu kích thước Q khác (64, 4) hoặc mảng history sai độ dài.
    """
    Q, history = train_sarsa(make_env("8x8"), np.ones(5), 0.1, 0.99, seed=0)  # Train thử 5 episode trên 8x8
    assert Q.shape == (64, 4)  # Map 8x8 có 64 ô và 4 hành động, không được gán cứng 16 ô
    for name in ("reward", "fell", "steps", "delta"):  # Kiểm tra đủ 4 khóa nhật ký huấn luyện
        assert len(history[name]) == 5  # Mỗi khóa phải có đúng 1 phần tử cho mỗi episode


@pytest.mark.parametrize("alpha, gamma, epsilons", [
    (0.0, 0.99, [1.0]),
    (1.5, 0.99, [1.0]),
    (0.1, -0.1, [1.0]),
    (0.1, 1.1, [1.0]),
    (0.1, 0.99, []),
])
def test_invalid_arguments(alpha, gamma, epsilons):
    """Kiểm tra train_sarsa báo ValueError khi nhận siêu tham số không hợp lệ.

    Input: alpha ngoài (0, 1], gamma ngoài [0, 1], hoặc mảng epsilons rỗng.
    Output: không trả về; assert lỗi nếu hàm không ném ValueError.
    """
    with pytest.raises(ValueError):  # Kỳ vọng hàm chặn tham số sai ngay từ đầu
        train_sarsa(make_env("4x4"), np.array(epsilons), alpha, gamma, seed=0)  # Gọi thử với bộ tham số sai
