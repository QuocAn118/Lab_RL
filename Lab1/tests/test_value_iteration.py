import numpy as np
import pytest

from model import Model
from value_iteration import value_iteration


@pytest.fixture
def two_state_model():
    # (0,0)->1 (R=1), (0,1)->0 (R=1), (1,0)->fail(2) (R=0), (1,1)->1 (R=2)
    # Với gamma=0.5: V*(1)=2/(1-0.5)=4, V*(0)=1+0.5*4=3, V*(2)=0; policy*=[0, 1]
    return Model(
        n_states=2,
        visited=np.ones((2, 2), dtype=bool),
        n_sa=np.ones((2, 2), dtype=int),
        R=np.array([[1.0, 1.0], [0.0, 2.0]], dtype=float),
        P_sa=np.array([0, 1, 2, 3], dtype=int),
        P_next=np.array([1, 0, 2, 1], dtype=int),
        P_prob=np.array([1.0, 1.0, 1.0, 1.0], dtype=float),
    )


def test_two_state_mdp(two_state_model):
    tol = 1e-9
    policy, V, info = value_iteration(two_state_model, gamma=0.5, tol=tol)

    assert policy.shape == (2,)
    assert V.shape == (3,)
    np.testing.assert_array_equal(policy, [0, 1])
    np.testing.assert_allclose(V, [3.0, 4.0, 0.0], atol=1e-6)
    assert V[two_state_model.n_states] == 0.0
    assert len(info["deltas"]) == info["iters"]
    assert info["deltas"][-1] < tol


def test_positive_loop_high_gamma(two_state_model):
    # Với gamma=0.99: V*(1)=2/(1-0.99)=200, V*(0)=1+0.99*200=199, V*(2)=0
    tol = 1e-6
    policy, V, info = value_iteration(two_state_model, gamma=0.99, tol=tol)

    np.testing.assert_array_equal(policy, [0, 1])
    np.testing.assert_allclose(V, [199.0, 200.0, 0.0], atol=1e-3)
    assert V[2] == 0.0
    assert len(info["deltas"]) == info["iters"]
    assert info["deltas"][-1] < tol
