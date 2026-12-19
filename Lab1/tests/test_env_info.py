import gymnasium as gym
import numpy as np
import pytest

from env_info import get_env_info


@pytest.mark.parametrize(
    "name, obs_dim, n_actions, reward, max_steps",
    [("CartPole-v1", 4, 2, 1.0, 500), ("MountainCar-v0", 2, 3, -1.0, 200)],
)
def test_env_info(name, obs_dim, n_actions, reward, max_steps):
    info = get_env_info(name)
    assert info["obs_dim"] == obs_dim
    assert info["n_actions"] == n_actions
    assert info["reward_per_step"] == reward
    assert info["max_episode_steps"] == max_steps
    assert (info["state_type"], info["action_type"]) == ("liên tục", "rời rạc")


# Đặt môi trường sát ngưỡng rồi bước một bước, để kiểm chứng điều kiện kết thúc ghi trong báo cáo.
@pytest.mark.parametrize(
    "name, state, reward, terminated",
    [
        ("CartPole-v1", [0.0, 0.0, 0.0, 0.0], 1.0, False),
        ("CartPole-v1", [2.39, 3.0, 0.0, 0.0], 1.0, True),  # xe ra khỏi 2.4
        ("CartPole-v1", [0.0, 0.0, 0.20, 3.0], 1.0, True),  # cột nghiêng quá 12 độ
        ("MountainCar-v0", [-0.5, 0.0], -1.0, False),
        ("MountainCar-v0", [0.49, 0.05], -1.0, True),  # tới đích
    ],
)
def test_termination(name, state, reward, terminated):
    env = gym.make(name)
    env.reset(seed=0)
    env.unwrapped.state = np.array(state)
    _, r, term, _, _ = env.step(0)
    env.close()
    assert (r, term) == (reward, terminated)


def test_unsupported_env():
    with pytest.raises(ValueError):
        get_env_info("Acrobot-v1")
