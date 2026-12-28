import numpy as np
import pytest

from evaluate import evaluate, plot_rewards


def test_evaluate_shape_and_range():
    policy = np.zeros(10**4, dtype=int)
    rewards = evaluate(policy, bins=10, episodes=3)
    assert rewards.shape == (3,)
    assert np.all(rewards >= 1)
    assert np.all(rewards <= 500)


def test_evaluate_same_seed_same_result():
    policy = np.zeros(10**4, dtype=int)
    first = evaluate(policy, episodes=3, seed=7)
    second = evaluate(policy, episodes=3, seed=7)
    np.testing.assert_array_equal(first, second)


def test_evaluate_rejects_zero_episodes():
    with pytest.raises(ValueError):
        evaluate(np.zeros(10**4, dtype=int), episodes=0)


def test_plot_rewards_writes_file(tmp_path):
    path = tmp_path / "reward_comparison.png"
    plot_rewards({"Random": [10, 20], "VI": [30, 40], "PI": [30, 50]}, path)
    assert path.is_file()
