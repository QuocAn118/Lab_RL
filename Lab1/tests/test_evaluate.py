import numpy as np
import pytest

from evaluate import evaluate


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
