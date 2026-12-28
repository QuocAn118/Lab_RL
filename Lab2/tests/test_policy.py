"""Kiểm chứng ε-greedy, lịch giảm ε và biểu đồ bằng seed cố định."""

import runpy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Test không cần cửa sổ đồ họa.
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pytest

import config
import policy
from policy import epsilon_greedy, epsilon_schedule, plot_schedules


@pytest.mark.parametrize("state, expected", [(0, 1), (1, 2)])
def test_greedy_uses_current_state_and_preserves_q(state, expected):
    """Input: Q hai hàng, ε=0. Output: int tối ưu ở đúng state, Q không đổi."""
    Q = np.array([[1., 4., 2., -1.], [-5., -3., -1., -2.]])  # Có hàng toàn âm để bắt lỗi chọn mặc định.
    original = Q.copy()  # Q chỉ được cập nhật tại thuật toán học.
    rng = np.random.default_rng(config.SEEDS[0])  # Cùng nguồn seed với cấu hình chung.
    actions = [epsilon_greedy(Q, state, 0, rng) for _ in range(128)]  # Không được lẫn khám phá khi ε=0.
    assert all(type(a) is int and a == expected for a in actions)  # Giữ hợp đồng action kiểu int.
    np.testing.assert_array_equal(Q, original)  # Policy không được sửa Q.


@pytest.mark.parametrize("values, epsilon, expected", [
    ([1, 4, 2, -1], 1, [0.25, 0.25, 0.25, 0.25]),
    ([0, 0, 0, 0], 0, [0.25, 0.25, 0.25, 0.25]),
    ([7, -1, 7, -2], 0, [0.5, 0, 0.5, 0]),
    ([1, 4, 2, -1], 0.4, [0.1, 0.7, 0.1, 0.1]),
])
def test_action_distribution(values, epsilon, expected):
    """Input: khám phá, hòa Q hoặc ε trung gian. Output: tần suất khớp xác suất lý thuyết."""
    Q = np.array([values], dtype=float)  # Ví dụ kiểm thử, không phải Q học từ môi trường.
    rng = np.random.default_rng(config.SEEDS[0])  # Cố định seed tránh test thống kê thất thường.
    actions = [epsilon_greedy(Q, 0, epsilon, rng) for _ in range(16_000)]  # Giữ số lượt đo cũ.
    frequencies = np.bincount(actions, minlength=Q.shape[1]) / len(actions)  # Không bỏ sót action vắng mặt.
    assert set(actions) == set(np.flatnonzero(expected))  # ε=0 chỉ được chọn trong nhóm cực đại.
    np.testing.assert_allclose(frequencies, expected, atol=0.02, rtol=0)  # Cho phép sai số lấy mẫu 2 điểm %.


def test_same_seed_reproduces_actions():
    """Input: hai rng cùng seed, Q hòa. Output: cùng chuỗi action."""
    Q = np.zeros((1, 4))  # Buộc cả nhánh khai thác xử lý hòa ngẫu nhiên.
    first = np.random.default_rng(config.SEEDS[0])  # Khởi tạo một lần cho cả chuỗi.
    second = np.random.default_rng(config.SEEDS[0])  # Chuỗi độc lập dùng cùng seed.
    a = [epsilon_greedy(Q, 0, config.EPS_END, first) for _ in range(256)]  # Dùng ε thật từ config.
    b = [epsilon_greedy(Q, 0, config.EPS_END, second) for _ in range(256)]  # Cùng input, cùng số bước.
    assert a == b  # Tái lập nguyên chuỗi, không chỉ phân phối.


def test_no_global_rng_or_internal_reseeding(monkeypatch):
    """Input: khóa RNG toàn cục. Output: hai nhánh vẫn chạy bằng rng được cấp."""
    rng = np.random.default_rng(config.SEEDS[0])  # Tạo trước khi chặn API toàn cục.
    Q = np.zeros((1, 4))  # Nhánh khai thác cũng phải dùng rng để phá hòa.

    def forbidden(*args, **kwargs):
        """Input: lời gọi RNG ngoài hợp đồng. Output: lỗi để test phát hiện."""
        raise AssertionError("Policy must use only the supplied rng")  # Cấm tự tạo lại seed/generator.

    for name in ("default_rng", "random", "rand", "randint", "choice", "seed"):  # Bao phủ API thông dụng.
        monkeypatch.setattr(np.random, name, forbidden)  # Tự khôi phục sau test.
    for epsilon in (0, 1):  # Kiểm tra cả khám phá lẫn phá hòa.
        assert epsilon_greedy(Q, 0, epsilon, rng) in range(Q.shape[1])  # Action hợp lệ mà không dùng RNG ngoài.


@pytest.mark.parametrize("epsilon", [-0.1, 1.1, np.nan, np.inf, -np.inf, None, "0.5"])
def test_invalid_epsilon(epsilon):
    """Input: ε sai kiểu/miền. Output: ValueError trước khi chọn action."""
    rng = np.random.default_rng(config.SEEDS[0])  # Giữ rng hợp lệ để cô lập lỗi ε.
    with pytest.raises(ValueError, match="epsilon"):  # Không để NaN âm thầm thành luôn khai thác.
        epsilon_greedy(np.zeros((1, 4)), 0, epsilon, rng)  # Mọi ca phải có cùng loại lỗi.


def test_schedule_matches_hand_calculation():
    """Input: lịch ngắn tính tay. Output: đúng mức đầu, mức sàn và float64."""
    actual = epsilon_schedule(5, 0.8, 0.2, 0.5)  # Số mẫu cho test, không thay config.
    np.testing.assert_allclose(actual, [0.8, 0.4, 0.2, 0.2, 0.2])  # Không giảm sớm episode đầu.
    assert actual.dtype == np.float64  # Dùng trực tiếp trong tính toán Q.


@pytest.mark.parametrize("decay", config.DECAYS)
def test_config_schedules_are_nonincreasing_and_bounded(decay):
    """Input: ba decay thật. Output: lịch đúng độ dài, không tăng và không dưới sàn."""
    values = epsilon_schedule(config.EPISODES, config.EPS_START, config.EPS_END, decay)  # Dùng cấu hình chung.
    assert values.shape == (config.EPISODES,) and values[0] == config.EPS_START  # Đủ lịch từ episode 0.
    assert np.all(np.diff(values) <= 0)  # Không tăng ε ngoài thiết kế.
    assert np.all((config.EPS_END <= values) & (values <= config.EPS_START))  # Giữ miền cả lịch.


@pytest.mark.parametrize("decay, expected", [(0, [0.8, 0.2, 0.2]), (1, [0.8, 0.8, 0.8])])
def test_schedule_decay_endpoints(decay, expected):
    """Input: decay=0/1. Output: giảm ngay sau episode đầu hoặc giữ nguyên."""
    np.testing.assert_allclose(epsilon_schedule(3, 0.8, 0.2, decay), expected)  # Kiểm tra cả 0**0=1.


def test_one_episode_and_equal_limits():
    """Input: một episode hoặc start=end. Output: lịch hợp lệ ở hai trường hợp biên."""
    np.testing.assert_array_equal(epsilon_schedule(np.int64(1), 0.8, 0.2, 0.5), [0.8])  # Nhận int NumPy.
    np.testing.assert_array_equal(epsilon_schedule(3, 0.2, 0.2, 0.5), [0.2, 0.2, 0.2])  # Giữ lịch hằng.


@pytest.mark.parametrize("episodes", [0, -1, 1.5, True, None])
def test_invalid_episode_count(episodes):
    """Input: số episode sai. Output: ValueError, không tạo lịch rỗng/sai kiểu."""
    with pytest.raises(ValueError, match="episodes"):  # Giữ nguyên các siêu tham số khác.
        epsilon_schedule(episodes, config.EPS_START, config.EPS_END, config.EPS_DECAY)  # Cô lập số episode.


@pytest.mark.parametrize("name", ["start", "end", "decay"])
@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf, None])
def test_invalid_schedule_parameters(name, value):
    """Input: một tham số lịch sai. Output: ValueError ghi đúng tên tham số."""
    args = dict(episodes=3, start=config.EPS_START, end=config.EPS_END, decay=config.EPS_DECAY)  # Lấy nền hợp lệ.
    args[name] = value  # Mỗi ca chỉ làm sai một tham số.
    with pytest.raises(ValueError, match=name):  # Không truyền mảng NaN vào train.
        epsilon_schedule(**args)  # Dùng đúng giao diện công khai.


def test_schedule_rejects_end_above_start():
    """Input: end>start. Output: ValueError vì không phải lịch giảm."""
    with pytest.raises(ValueError, match="start"):  # Hai mức riêng lẻ vẫn trong [0,1].
        epsilon_schedule(3, 0.2, 0.8, config.EPS_DECAY)  # Bắt quan hệ sai giữa mức đầu và sàn.


def test_plot_has_one_correctly_labelled_line_per_schedule(tmp_path, monkeypatch):
    """Input: hai lịch khác độ dài. Output: đúng tọa độ, chú thích, PNG và đóng hình."""
    schedules = {"fast": [1, 0.5, 0.1], "slow": [1, 0.9]}  # Dữ liệu tự tạo cho test.
    captured = []  # Lưu dữ liệu vẽ, không kiểm tra ảnh bằng mắt.
    original = Axes.plot  # Vẫn xuất PNG bằng hàm vẽ thật.

    def capture(self, x, y, *args, **kwargs):
        """Input: tọa độ plot. Output: ghi nhận dữ liệu rồi vẽ thật."""
        captured.append((np.array(x), np.array(y), kwargs["label"]))  # Giữ dữ liệu sau khi đóng hình.
        return original(self, x, y, *args, **kwargs)  # Không đổi hành vi Matplotlib.

    monkeypatch.setattr(Axes, "plot", capture)  # Theo dõi dữ liệu vẫn tạo ảnh thật.
    existing = plt.get_fignums()  # Không được đóng nhầm hình của bên gọi.
    output = tmp_path / "nested" / "schedules.png"  # Thư mục con ban đầu chưa có.
    plot_schedules(schedules, output)  # Kiểm tra cả việc tạo thư mục và lưu ảnh.
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")  # File đúng định dạng PNG.
    assert [line[2] for line in captured] == list(schedules)  # Mỗi lịch đúng một đường có tên.
    for (x, y, _), values in zip(captured, schedules.values()):  # Kiểm tra cả hai độ dài.
        np.testing.assert_array_equal(x, np.arange(len(values)))  # Chỉ số phải bắt đầu từ 0.
        np.testing.assert_array_equal(y, values)  # Không biến đổi ε khi vẽ.
    assert plt.get_fignums() == existing  # Không rò tài nguyên hình.


@pytest.mark.parametrize("schedules", [{}, {"bad": []}, {"bad": [[0.5]]}, {"bad": [np.nan]}, {"bad": [1.1]}])
def test_plot_rejects_invalid_data(schedules, tmp_path):
    """Input: dữ liệu lịch sai. Output: ValueError trước khi ghi ảnh."""
    with pytest.raises(ValueError):  # Không xuất hình gây hiểu nhầm.
        plot_schedules(schedules, tmp_path / "invalid.png")  # Không chạm ảnh báo cáo.


def test_main_reads_hyperparameters_from_config(monkeypatch, tmp_path):
    """Input: config giả và --output. Output: CLI dùng đúng cấu hình mới, không ghi cứng."""
    for name, value in dict(EPISODES=4, EPS_START=0.8, EPS_END=0.2, DECAYS=(0.5, 1.)).items():  # Chỉ thay trong test.
        monkeypatch.setattr(config, name, value)  # Tự khôi phục sau test.
    output = tmp_path / "configured.png"  # Đích giả để kiểm tra chuyển tiếp tham số.
    monkeypatch.setattr(sys, "argv", ["policy.py", "--output", str(output)])  # Loại argv của pytest.
    captured = {}  # Chỉ chặn xuất ảnh, vẫn chạy thật lịch và parser.

    def capture(schedules, path):
        """Input: lịch và path CLI tạo. Output: ghi nhận để đối chiếu."""
        captured.update(schedules=schedules, path=path)  # Kiểm tra cả dữ liệu và nơi lưu.

    monkeypatch.setattr(policy, "plot_schedules", capture)  # Không cần vẽ thêm ảnh cho test config.
    policy._main()  # Gọi cùng entry point như chạy trực tiếp.
    assert list(captured["schedules"]) == ["decay = 0.5", "decay = 1"]  # Đọc đúng DECAYS giả.
    np.testing.assert_allclose(captured["schedules"]["decay = 0.5"], [0.8, 0.4, 0.2, 0.2])  # Đúng ba tham số còn lại.
    np.testing.assert_allclose(captured["schedules"]["decay = 1"], [0.8] * 4)  # Decay=1 giữ mức đầu.
    assert captured["path"] == output  # Không bỏ qua --output.


def test_cli_can_run_outside_lab_directory(tmp_path, monkeypatch, capsys):
    """Input: entry point từ cwd khác. Output: PNG và thông báo thành công."""
    script = Path(__file__).resolve().parents[1] / "src" / "policy.py"  # Đường tuyệt đối không phụ thuộc cwd.
    output = tmp_path / "epsilon_schedules.png"  # Không ghi đè biểu đồ báo cáo.
    monkeypatch.chdir(tmp_path)  # Thay cwd thật để kiểm tra đường dẫn.
    monkeypatch.setattr(sys, "argv", [str(script), "--output", str(output)])  # Dùng parser thật.
    runpy.run_path(str(script), run_name="__main__")  # Không cần quyền mở tiến trình con trên Windows.
    assert "Saved" in capsys.readouterr().out  # CLI thông báo ghi file thành công.
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")  # Ảnh được tạo thật từ config.
