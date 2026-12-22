import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from random_agent import run_random


def test_so_phan_tu():
    assert len(run_random("CartPole-v1", episodes=5)) == 5


def test_cung_seed_cung_ket_qua():
    a = run_random("CartPole-v1", episodes=5, seed=1)
    b = run_random("CartPole-v1", episodes=5, seed=1)
    assert np.array_equal(a, b)


def test_episodes_bang_0_bao_loi():
    with pytest.raises(ValueError):
        run_random("CartPole-v1", episodes=0)


@pytest.mark.parametrize("name, low, high", [
    ("CartPole-v1", 1, 500),
    ("MountainCar-v0", -200, -1),
])
def test_khoang_reward(name, low, high):
    rewards = run_random(name, episodes=5)
    assert np.all((rewards >= low) & (rewards <= high))