import numpy as np
import pytest

from model import Model, build_model, collect_transitions, q_values
from policy_iteration import plot_cost, policy_iteration
from value_iteration import value_iteration


@pytest.fixture
def two_state_model():
    # MDP 2 state tự tạo (state 2 là thất bại), mã hóa cặp sa = s * 2 + a:
    # (0,0)->1 (R=1), (0,1)->0 (R=1), (1,0)->fail(2) (R=0), (1,1)->1 (R=2)
    # Nghiệm tính tay:
    # - gamma=0.5: V*=[3, 4, 0], policy*=[0, 1]
    # - gamma=0.99: V*=[199, 200, 0], policy*=[0, 1]
    return Model(
        n_states=2,
        visited=np.ones((2, 2), dtype=bool),
        n_sa=np.ones((2, 2), dtype=int),
        R=np.array([[1.0, 1.0], [0.0, 2.0]], dtype=float),
        P_sa=np.array([0, 1, 2, 3], dtype=int),
        P_next=np.array([1, 0, 2, 1], dtype=int),
        P_prob=np.array([1.0, 1.0, 1.0, 1.0], dtype=float),
    )


# Test 1: Đối chiếu policy và V của PI với VI và nghiệm tính tay (gamma=0.5)
def test_two_state_mdp_matches_vi_and_hand_solution(two_state_model):
    tol = 1e-9
    vi_policy, vi_V, _ = value_iteration(two_state_model, gamma=0.5, tol=tol)
    pi_policy, pi_V, pi_info = policy_iteration(two_state_model, gamma=0.5, tol=tol)

    assert pi_policy.shape == (2,)
    assert pi_V.shape == (3,)
    np.testing.assert_array_equal(pi_policy, [0, 1])
    np.testing.assert_array_equal(pi_policy, vi_policy)
    np.testing.assert_allclose(pi_V, [3.0, 4.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pi_V, vi_V, atol=1e-6)
    assert pi_V[two_state_model.n_states] == 0.0
    assert pi_info["iters"] >= 1
    assert pi_info["eval_sweeps"] >= 1
    assert pi_info["sec"] >= 0.0


# Test 2: Kiểm tra vòng lặp có reward dương với gamma=0.99 cho giá trị lớn khớp VI
def test_positive_loop_high_gamma(two_state_model):
    vi_policy, vi_V, _ = value_iteration(two_state_model, gamma=0.99, tol=1e-6)
    pi_policy, pi_V, _ = policy_iteration(two_state_model, gamma=0.99, tol=1e-6)

    np.testing.assert_array_equal(pi_policy, vi_policy)
    np.testing.assert_allclose(pi_V, [199.0, 200.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(pi_V, vi_V, atol=1e-3)
    assert pi_V[2] == 0.0


# Test 3: State chưa quan sát giữ action 0, V=0; 2 hành động hòa nhau không lặp vô hạn
def test_unvisited_states_and_tie_handling():
    # State 0: hai hành động cho kết quả giống hệt nhau (tie)
    # State 1: chưa từng được quan sát
    model = Model(
        n_states=2,
        visited=np.array([[True, True], [False, False]], dtype=bool),
        n_sa=np.array([[1, 1], [0, 0]], dtype=int),
        R=np.array([[1.0, 1.0], [0.0, 0.0]], dtype=float),
        P_sa=np.array([0, 1], dtype=int),
        P_next=np.array([0, 0], dtype=int),
        P_prob=np.array([1.0, 1.0], dtype=float),
    )
    policy, V, info = policy_iteration(model, gamma=0.9, tol=1e-6)

    np.testing.assert_array_equal(policy, [0, 0])
    np.testing.assert_allclose(V, [10.0, 0.0, 0.0], atol=1e-4)
    assert info["iters"] == 1


# Test 4: Kiểm tra dict info trả về đúng khóa, kiểu dữ liệu và giá trị hợp lệ
def test_info_dict_format(two_state_model):
    _, _, info = policy_iteration(two_state_model, gamma=0.9, tol=1e-6)

    assert set(info.keys()) == {"iters", "eval_sweeps", "sec"}
    assert isinstance(info["iters"], int) and info["iters"] >= 1
    assert isinstance(info["eval_sweeps"], int) and info["eval_sweeps"] >= 1
    assert isinstance(info["sec"], float) and info["sec"] >= 0.0


# Test 5: Kiểm thử tích hợp trên model CartPole nhỏ (50 episodes, 3 bins) khớp VI
def test_small_real_cartpole_model_matches_vi():
    model = build_model(collect_transitions(50, seed=0), bins=3)
    vi_policy, vi_V, _ = value_iteration(model, gamma=0.99, tol=1e-6)
    pi_policy, pi_V, _ = policy_iteration(model, gamma=0.99, tol=1e-6)

    np.testing.assert_allclose(pi_V, vi_V, atol=1e-3)
    Q = q_values(model, vi_V, gamma=0.99)
    strict = np.abs(Q[:, 0] - Q[:, 1]) > 1e-3
    assert np.any(strict)
    np.testing.assert_array_equal(pi_policy[strict], vi_policy[strict])


# Test 6: Kiểm tra báo ValueError khi gamma hoặc tol không hợp lệ
@pytest.mark.parametrize("gamma,tol", [(-0.1, 1e-6), (1.0, 1e-6), (0.99, 0.0), (0.99, -1e-6)])
def test_invalid_parameters(two_state_model, gamma, tol):
    with pytest.raises(ValueError):
        policy_iteration(two_state_model, gamma=gamma, tol=tol)


# Test 7: Kiểm tra hàm plot_cost tạo được file ảnh PNG khác rỗng (đo 1 lần)
def test_plot_cost_creates_png(tmp_path):
    vi_info = {"iters": 1376, "sec": 1.05, "deltas": [1.0, 0.1]}
    pi_info = {"iters": 12, "eval_sweeps": 1500, "sec": 0.65}
    out = tmp_path / "vi_vs_pi_cost.png"

    plot_cost(vi_info, pi_info, out)

    assert out.is_file()
    assert out.stat().st_size > 0


# Test 8: Kiểm tra plot_cost hỗ trợ vẽ trung vị + min-max + điểm đo khi truyền danh sách secs
def test_plot_cost_with_repeated_runs_creates_png(tmp_path):
    vi_secs = [0.31, 0.32, 0.33, 0.34, 0.32, 0.33, 0.35, 0.31]
    pi_secs = [0.22, 0.23, 0.24, 0.22, 0.25, 0.23, 0.22, 0.24]
    vi_info = {"iters": 1376, "sec": 0.325, "secs": vi_secs, "deltas": [1.0, 0.1]}
    pi_info = {"iters": 9, "eval_sweeps": 9061, "sec": 0.23, "secs": pi_secs}
    out = tmp_path / "vi_vs_pi_cost_multi.png"

    plot_cost(vi_info, pi_info, out)

    assert out.is_file()
    assert out.stat().st_size > 0
