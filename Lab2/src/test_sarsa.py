"""Test cho src/sarsa.py."""
import numpy as np
import pytest

from env_info import make_env
from policy import epsilon_greedy, epsilon_schedule
from sarsa import train_sarsa


class RecordingEnv:
    """Bọc môi trường thật và ghi lại từng bước (s, a, r, s', terminated, truncated)."""

    def __init__(self, env):
        self.env = env  # Môi trường thật
        self.observation_space = env.observation_space  # train_sarsa cần số ô
        self.action_space = env.action_space  # train_sarsa cần số action
        self.episodes = []  # Mỗi phần tử là danh sách các bước của một episode
        self.state = None  # Ô hiện tại

    def reset(self, **kwargs):
        self.state, info = self.env.reset(**kwargs)  # Reset môi trường thật
        self.episodes.append([])  # Mở một episode mới trong bản ghi
        return self.state, info

    def step(self, action):
        next_state, reward, terminated, truncated, info = self.env.step(action)  # Đi một bước thật
        # Ghi lại bước vừa đi
        self.episodes[-1].append((self.state, action, reward, next_state, terminated, truncated))
        self.state = next_state  # Cập nhật ô hiện tại
        return next_state, reward, terminated, truncated, info


def test_q_matches_hand_computation():
    env = RecordingEnv(make_env("4x4", is_slippery=False))  # Băng không trơn
    epsilons = np.ones(1000)  # epsilon = 1: đi hoàn toàn ngẫu nhiên
    Q, history = train_sarsa(env, epsilons, alpha=0.1, gamma=0.99, seed=0)

    expected = np.zeros_like(Q)  # Tự tính lại Q từ bản ghi
    for steps in env.episodes:  # Lặp từng episode
        for i in range(len(steps)):  # Lặp từng bước trong episode
            state, action, reward, next_state, terminated, truncated = steps[i]
            assert not truncated  # Bị cắt thì không biết a' cuối, seed này không được có
            target = reward  # Bước kết thúc: target = r
            if not terminated:  # Chưa kết thúc thì a' là action của bước kế tiếp
                next_action = steps[i + 1][1]
                target = reward + 0.99 * expected[next_state, next_action]
            expected[state, action] += 0.1 * (target - expected[state, action])  # Công thức SARSA

    assert history["reward"].sum() > 0  # Phải có lần tới đích, nếu không Q toàn 0
    np.testing.assert_allclose(Q, expected)  # Q của code phải khớp Q tính lại


def test_learns_shortest_path_without_slipping():
    env = make_env("4x4", is_slippery=False)
    epsilons = epsilon_schedule(3000, 1.0, 0.01, 0.998)
    Q, _ = train_sarsa(env, epsilons, alpha=0.1, gamma=0.99, seed=0)

    rng = np.random.default_rng(0)
    state, _ = env.reset(seed=0)
    for step in range(6):  # Đường ngắn nhất từ START tới GOAL dài 6 bước
        action = epsilon_greedy(Q, state, 0.0, rng)  # epsilon = 0: chỉ khai thác
        state, reward, terminated, truncated, _ = env.step(action)
        if terminated:
            break
    assert reward == 1  # Phải tới đích


def test_same_seed_same_q():
    epsilons = np.full(200, 0.5)
    first, _ = train_sarsa(make_env("4x4"), epsilons, 0.1, 0.99, seed=3)
    second, _ = train_sarsa(make_env("4x4"), epsilons, 0.1, 0.99, seed=3)
    np.testing.assert_array_equal(first, second)


def test_history_and_shape_on_8x8():
    Q, history = train_sarsa(make_env("8x8"), np.ones(5), 0.1, 0.99, seed=0)
    assert Q.shape == (64, 4)
    for name in ("reward", "fell", "steps", "delta"):
        assert len(history[name]) == 5


@pytest.mark.parametrize("alpha, gamma, epsilons", [
    (0.0, 0.99, [1.0]),
    (1.5, 0.99, [1.0]),
    (0.1, -0.1, [1.0]),
    (0.1, 1.1, [1.0]),
    (0.1, 0.99, []),
])
def test_invalid_arguments(alpha, gamma, epsilons):
    with pytest.raises(ValueError):
        train_sarsa(make_env("4x4"), np.array(epsilons), alpha, gamma, seed=0)
