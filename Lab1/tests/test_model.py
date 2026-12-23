import numpy as np
import pytest

from model import collect_transitions, build_model, q_values


# Test 1: Kiểm tra cấu trúc transitions
def test_collect_transitions():
    data = collect_transitions(5, seed=0)
    n = len(data["action"])

    assert n > 0
    assert data["obs"].shape == (n, 4)
    assert data["next_obs"].shape == (n, 4)
    assert data["reward"].shape == (n,)
    assert data["terminated"].dtype == bool
    assert len(np.unique(data["episode"])) == 5


# Test 2: Kiểm tra số episode không hợp lệ
def test_invalid_episodes():
    with pytest.raises(ValueError):
        collect_transitions(0)


# Test 3: Cùng seed phải cho cùng kết quả
def test_same_seed():
    a = collect_transitions(5, seed=1)
    b = collect_transitions(5, seed=1)

    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


# Test 4: Tổng xác suất của mỗi cặp (s,a) bằng 1
def test_transition_probabilities():
    model = build_model(collect_transitions(100))

    sums = np.bincount(
        model.P_sa,
        weights=model.P_prob,
        minlength=model.n_states * 2
    )

    np.testing.assert_allclose(
        sums[model.visited.ravel()],
        1.0
    )


# Dữ liệu giả lập để kiểm thử bằng tính toán tay
@pytest.fixture
def small_model():
    transitions = {
        "obs": np.zeros((3, 4)),
        "action": np.array([0, 0, 0]),
        "reward": np.array([1.0, 2.0, 3.0]),
        "next_obs": np.zeros((3, 4)),
        "terminated": np.array([False, False, True]),
        "episode": np.array([0, 0, 0])
    }

    return build_model(transitions, bins=1)


# Test 5: Kiểm tra xác suất và reward tính tay
def test_model_estimation(small_model):
    model = small_model

    assert model.n_sa[0, 0] == 3
    assert model.R[0, 0] == pytest.approx(2.0)

    np.testing.assert_array_equal(model.P_next, [0, 1])

    np.testing.assert_allclose(
        model.P_prob,
        [2 / 3, 1 / 3]
    )


# Test 6: Terminated phải chuyển về state thất bại
def test_terminal_state(small_model):
    assert small_model.n_states in small_model.P_next


# Test 7: Kiểm tra Q-value tính tay
def test_q_values(small_model):
    V = np.array([3.0, 0.0])

    Q = q_values(small_model, V, gamma=0.9)

    assert Q.shape == (1, 2)
    assert Q[0, 0] == pytest.approx(3.8)
    assert Q[0, 1] == 0.0