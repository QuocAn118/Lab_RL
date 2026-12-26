"""Kiểm tra policy bằng ví dụ tính tay, phân phối action và cấu hình dùng chung."""

import runpy
import sys
from pathlib import Path

import matplotlib

# Dùng backend không mở cửa sổ để test chạy được cả trên máy không có màn hình.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pytest

import config
import policy
from policy import epsilon_greedy, epsilon_schedule, plot_schedules


@pytest.mark.parametrize("state, expected", [(0, 1), (1, 2)])
def test_greedy_uses_current_state_and_preserves_q(state, expected):
    """Input: hai hàng Q khác nhau, ε=0. Output: action tối ưu, Q không đổi."""
    # Hàng thứ hai toàn số âm để bắt lỗi mặc định chọn action có giá trị 0.
    Q = np.array([[1.0, 4.0, 2.0, -1.0], [-5.0, -3.0, -1.0, -2.0]])
    # Giữ bảng ban đầu để phát hiện policy vô tình cập nhật giá trị Q.
    original = Q.copy()
    # Seed lấy từ cấu hình chung; số lần gọi dưới đây chỉ là kích thước kiểm thử.
    rng = np.random.default_rng(config.SEEDS[0])
    # Lặp đủ để phát hiện nhánh khám phá bị chạy khi ε bằng 0.
    actions = [epsilon_greedy(Q, state, 0, rng) for _ in range(128)]
    # Mọi lần đều phải chọn đúng hàng hiện tại và trả về int Python.
    assert all(type(action) is int and action == expected for action in actions)
    # Việc chọn hành động phải độc lập với cập nhật Q của các thuật toán học.
    np.testing.assert_array_equal(Q, original)


def test_full_exploration_is_uniform_over_all_actions():
    """Input: Q không đều, ε=1. Output: cả bốn action có tần suất gần 1/4."""
    # Q có một cực đại rõ ràng để phát hiện khám phá vẫn bị phụ thuộc vào Q.
    Q = np.array([[1.0, 4.0, 2.0, -1.0]])
    # Cố định seed để kiểm định thống kê không ngẫu nhiên đạt/trượt giữa các lần chạy.
    rng = np.random.default_rng(config.SEEDS[0])
    # Dùng 16.000 lượt chọn, không phải số episode huấn luyện của thí nghiệm.
    actions = [epsilon_greedy(Q, 0, 1, rng) for _ in range(16_000)]
    # Đếm đủ mọi action để phát hiện cả trường hợp action nào đó không được chọn.
    frequencies = np.bincount(actions, minlength=Q.shape[1]) / len(actions)
    # Sai số 2 điểm phần trăm rộng hơn nhiều độ lệch chuẩn lấy mẫu ở kích thước này.
    np.testing.assert_allclose(frequencies, np.full(Q.shape[1], 1 / Q.shape[1]), atol=0.02, rtol=0)


@pytest.mark.parametrize("values, best", [([0, 0, 0, 0], [0, 1, 2, 3]), ([7, -1, 7, -2], [0, 2])])
def test_ties_are_broken_uniformly_among_best_actions(values, best):
    """Input: hàng Q có hòa cực đại, ε=0. Output: chỉ các action tốt nhất, chia đều."""
    # Bao gồm cả Q khởi tạo toàn 0 và trường hợp chỉ hai action tốt nhất không liền nhau.
    Q = np.array([values], dtype=float)
    # Một rng duy nhất mô phỏng đúng cách bên train sẽ gọi policy nhiều lần.
    rng = np.random.default_rng(config.SEEDS[0])
    # Đủ lượt chọn để bắt được thiên lệch luôn lấy action cực đại đầu tiên.
    actions = [epsilon_greedy(Q, 0, 0, rng) for _ in range(16_000)]
    # Không được chọn action dưới cực đại, cũng không được bỏ sót action cùng cực đại.
    assert set(actions) == set(best)
    # Kiểm tra phân phối giữa các action tốt nhất, không chỉ sự xuất hiện của chúng.
    frequencies = np.bincount(actions, minlength=Q.shape[1])[best] / len(actions)
    # Cùng ngưỡng thống kê với kiểm tra khám phá toàn phần.
    np.testing.assert_allclose(frequencies, np.full(len(best), 1 / len(best)), atol=0.02, rtol=0)


def test_partial_exploration_matches_mixture_probability():
    """Input: ε=0,4, một action tốt nhất. Output: xác suất xấp xỉ (0,1; 0,7; 0,1; 0,1)."""
    # Giá trị 0,4 chỉ là ví dụ kiểm thử phép trộn, không thay cấu hình huấn luyện.
    Q = np.array([[1.0, 4.0, 2.0, -1.0]])
    # Cố định seed để sai lệch phân phối có thể tái lập và kiểm tra lại.
    rng = np.random.default_rng(config.SEEDS[0])
    # Action tối ưu vẫn có thể được chọn trong cả nhánh khám phá lẫn khai thác.
    actions = [epsilon_greedy(Q, 0, 0.4, rng) for _ in range(16_000)]
    # Tần suất đúng phải cộng thêm ε/4 cho chính action tối ưu.
    frequencies = np.bincount(actions, minlength=Q.shape[1]) / len(actions)
    # Bắt lỗi nhánh khám phá chỉ chọn các action không tối ưu hoặc dùng sai xác suất ε.
    np.testing.assert_allclose(frequencies, [0.1, 0.7, 0.1, 0.1], atol=0.02, rtol=0)


def test_same_seed_reproduces_actions():
    """Input: hai rng cùng seed và Q hòa. Output: hai chuỗi hành động giống nhau."""
    # Q toàn 0 buộc nhánh khai thác cũng dùng ngẫu nhiên, không chỉ nhánh khám phá.
    Q = np.zeros((1, 4))
    # Hai generator độc lập được khởi tạo từ cùng seed cấu hình.
    first = np.random.default_rng(config.SEEDS[0])
    # Không tái tạo rng bên trong vòng lặp vì cần so sánh cả chuỗi ngẫu nhiên.
    second = np.random.default_rng(config.SEEDS[0])
    # Dùng ε cuối từ cấu hình để phần lớn lượt chọn kiểm tra xử lý hòa cực đại.
    actions_first = [epsilon_greedy(Q, 0, config.EPS_END, first) for _ in range(256)]
    # Lặp cùng số bước và cùng input trên generator thứ hai.
    actions_second = [epsilon_greedy(Q, 0, config.EPS_END, second) for _ in range(256)]
    # Cùng seed phải tái lập nguyên chuỗi, không chỉ cùng phân phối.
    assert actions_first == actions_second


def test_no_global_rng_or_internal_reseeding(monkeypatch):
    """Input: chỉ cho phép rng truyền vào. Output: policy chạy được ở cả ε=0 và ε=1."""
    # Tạo rng trước khi khóa các hàm sinh số toàn cục.
    rng = np.random.default_rng(config.SEEDS[0])
    # Q hòa bảo đảm nhánh khai thác thực sự phải chọn ngẫu nhiên.
    Q = np.zeros((1, 4))

    def forbidden(*args, **kwargs):
        """Input: mọi lời gọi RNG ngoài rng đã cấp. Output: lỗi để test phát hiện."""
        # Mọi lời gọi ở đây đều vi phạm hợp đồng chỉ dùng rng truyền vào.
        raise AssertionError("Policy must use only the supplied rng")

    # Chặn cả cách tạo generator mới lẫn các API ngẫu nhiên toàn cục thông dụng.
    for name in ("default_rng", "random", "rand", "randint", "choice", "seed"):
        # monkeypatch tự khôi phục các hàm sau test để không ảnh hưởng test khác.
        monkeypatch.setattr(np.random, name, forbidden)
    # Cả khám phá và phá hòa phải lấy ngẫu nhiên từ rng đã cấp.
    for epsilon in (0, 1):
        # Kết quả phải là action hợp lệ mà không chạm vào các API bị khóa.
        assert epsilon_greedy(Q, 0, epsilon, rng) in range(Q.shape[1])


@pytest.mark.parametrize("epsilon", [-0.1, 1.1, np.nan, np.inf, -np.inf, None, "0.5"])
def test_invalid_epsilon(epsilon):
    """Input: ε ngoài miền hoặc sai kiểu. Output: ValueError trước khi chọn action."""
    # Giữ Q và rng hợp lệ để lỗi chỉ đến từ tham số ε.
    Q = np.zeros((1, 4))
    # Seed hợp lệ từ cấu hình cho trường hợp hàm vô tình đi tới nhánh sinh số.
    rng = np.random.default_rng(config.SEEDS[0])
    # Không để NaN âm thầm biến thành chế độ luôn khai thác.
    with pytest.raises(ValueError, match="epsilon"):
        # Mọi giá trị trong bộ tham số phải bị từ chối cùng loại lỗi.
        epsilon_greedy(Q, 0, epsilon, rng)


def test_schedule_matches_hand_calculation():
    """Input: lịch ngắn tính tay. Output: ε bắt đầu đúng và chặn dưới đúng episode."""
    # Các số nhỏ phục vụ ví dụ toán học, không thay giá trị config cho biểu đồ thật.
    actual = epsilon_schedule(5, start=0.8, end=0.2, decay=0.5)
    # Episode 0 không giảm sớm; từ episode 2 trở đi giữ đúng mức sàn.
    np.testing.assert_allclose(actual, [0.8, 0.4, 0.2, 0.2, 0.2])
    # Lịch được dùng trực tiếp trong tính toán nên cần kiểu số thực nhất quán.
    assert actual.dtype == np.float64


@pytest.mark.parametrize("decay", config.DECAYS)
def test_config_schedules_are_nonincreasing_and_bounded(decay):
    """Input: từng decay của nhóm. Output: lịch dài EPISODES, bắt đầu EPS_START, không tăng."""
    # Dùng trực tiếp nguồn siêu tham số chung để phát hiện sai lệch với người tích hợp.
    values = epsilon_schedule(config.EPISODES, config.EPS_START, config.EPS_END, decay)
    # Số phần tử phải khớp số episode để Q-learning và SARSA truy cập cùng chỉ số k.
    assert values.shape == (config.EPISODES,)
    # Không nhân decay trước episode đầu tiên.
    assert values[0] == config.EPS_START
    # Lịch giảm hoặc giữ nguyên, không có bước tăng ε ngoài thiết kế.
    assert np.all(np.diff(values) <= 0)
    # Mức sàn và mức đầu phải chặn toàn bộ lịch.
    assert np.all((config.EPS_END <= values) & (values <= config.EPS_START))


@pytest.mark.parametrize("decay, expected", [(0, [0.8, 0.2, 0.2]), (1, [0.8, 0.8, 0.8])])
def test_schedule_decay_endpoints(decay, expected):
    """Input: decay bằng 0 hoặc 1. Output: giảm ngay sau episode đầu hoặc giữ nguyên."""
    # Kiểm tra cả quy ước 0**0=1 để ε của episode 0 vẫn là start.
    np.testing.assert_allclose(epsilon_schedule(3, 0.8, 0.2, decay), expected)


def test_one_episode_and_equal_limits():
    """Input: một episode hoặc start=end. Output: lịch hợp lệ, không lệch chỉ số đầu."""
    # Nhận cả số nguyên NumPy vì số episode có thể được đọc từ mảng cấu hình.
    np.testing.assert_array_equal(epsilon_schedule(np.int64(1), 0.8, 0.2, 0.5), [0.8])
    # Khi sàn bằng mức đầu thì decay không được làm lịch thấp hơn mức đó.
    np.testing.assert_array_equal(epsilon_schedule(3, 0.2, 0.2, 0.5), [0.2, 0.2, 0.2])


@pytest.mark.parametrize("episodes", [0, -1, 1.5, True, None])
def test_invalid_episode_count(episodes):
    """Input: số episode không hợp lệ. Output: ValueError thay vì lịch rỗng/sai kiểu."""
    # Chỉ thay số episode, giữ ba tham số còn lại theo cấu hình chung.
    with pytest.raises(ValueError, match="episodes"):
        # Hàm phải kiểm tra số episode trước khi tạo mảng chỉ số.
        epsilon_schedule(episodes, config.EPS_START, config.EPS_END, config.EPS_DECAY)


@pytest.mark.parametrize("name", ["start", "end", "decay"])
@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf, None])
def test_invalid_schedule_parameters(name, value):
    """Input: một tham số lịch sai. Output: ValueError ghi đúng tên tham số."""
    # Lấy cấu hình hợp lệ trước để mỗi ca chỉ làm sai một tham số.
    parameters = dict(episodes=3, start=config.EPS_START, end=config.EPS_END, decay=config.EPS_DECAY)
    # Thay đúng biến đang xét để thông báo lỗi có thể kiểm tra độc lập.
    parameters[name] = value
    # Không để một tham số NaN sinh ra cả mảng NaN rồi mới lỗi khi train.
    with pytest.raises(ValueError, match=name):
        # Khởi tạo lịch bằng cùng giao diện mà hai thuật toán sẽ sử dụng.
        epsilon_schedule(**parameters)


def test_schedule_rejects_end_above_start():
    """Input: end lớn hơn start. Output: ValueError vì đó không phải lịch giảm."""
    # Đây là trường hợp mọi xác suất riêng lẻ hợp lệ nhưng quan hệ đầu/cuối sai.
    with pytest.raises(ValueError, match="start"):
        # Không chấp nhận lịch có phần tử đầu lớn hơn start do phép max với end.
        epsilon_schedule(3, 0.2, 0.8, config.EPS_DECAY)


def test_plot_has_one_correctly_labelled_line_per_schedule(tmp_path, monkeypatch):
    """Input: hai lịch khác độ dài. Output: hai đường đúng chỉ số và file PNG hợp lệ."""
    # Lịch ngắn tự tạo giúp kiểm tra tọa độ đường vẽ mà không dùng ảnh làm đáp án.
    schedules = {"fast": [1, 0.5, 0.1], "slow": [1, 0.9]}
    # Giữ dữ liệu đưa vào Axes.plot để kiểm tra đường nào gắn với chú thích nào.
    captured = []
    # Vẫn gọi hàm vẽ thật để xác minh cả đường ghi file PNG.
    original = Axes.plot

    def capture(self, x, y, *args, **kwargs):
        """Input: tọa độ plot. Output: ghi lại dữ liệu rồi trả các đường vẽ thật."""
        # Sao chép dữ liệu để kết quả không phụ thuộc vòng đời của hình Matplotlib.
        captured.append((np.array(x), np.array(y), kwargs["label"]))
        # Chuyển tiếp toàn bộ tùy chọn, không thay đổi hành vi xuất ảnh.
        return original(self, x, y, *args, **kwargs)

    # Theo dõi dữ liệu nhưng vẫn xuất ảnh bằng Matplotlib thật.
    monkeypatch.setattr(Axes, "plot", capture)
    # Không đóng các hình do bên ngoài test mở trước đó.
    existing = plt.get_fignums()
    # Thư mục con chưa có để kiểm tra hàm tự tạo nơi lưu.
    output = tmp_path / "nested" / "schedules.png"
    # Vẽ cả hai lịch trên một biểu đồ dùng đúng hàm bàn giao.
    plot_schedules(schedules, output)
    # PNG phải được tạo thật, không chỉ có tên file trong thư mục.
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    # Mỗi lịch đúng một đường, giữ đúng tên chú thích để người đọc phân biệt.
    assert [line[2] for line in captured] == list(schedules)
    # Không bỏ episode đầu hay đánh số từ 1 ở trục ngang.
    np.testing.assert_array_equal(captured[0][0], [0, 1, 2])
    # Đường thứ hai được vẽ theo chính độ dài của nó.
    np.testing.assert_array_equal(captured[1][0], [0, 1])
    # Dữ liệu ε không bị xử lý thành reward hoặc nhân phần trăm ngoài ý muốn.
    np.testing.assert_array_equal(captured[0][1], schedules["fast"])
    # Đối chiếu cả đường còn lại để không bỏ sót dữ liệu trong dict.
    np.testing.assert_array_equal(captured[1][1], schedules["slow"])
    # Hàm phải giải phóng hình sau khi ghi, tránh tích lũy khi main gọi nhiều lần.
    assert plt.get_fignums() == existing


@pytest.mark.parametrize("schedules", [{}, {"bad": []}, {"bad": [[0.5]]}, {"bad": [np.nan]}, {"bad": [1.1]}])
def test_plot_rejects_invalid_data(schedules, tmp_path):
    """Input: thiếu hoặc sai dữ liệu lịch. Output: ValueError, không xuất ảnh gây hiểu nhầm."""
    # Dữ liệu sai phải bị từ chối trước khi tạo hình.
    with pytest.raises(ValueError):
        # Lưu vào thư mục tạm để không chạm biểu đồ báo cáo thật.
        plot_schedules(schedules, tmp_path / "invalid.png")


def test_main_reads_hyperparameters_from_config(monkeypatch, tmp_path):
    """Input: thay config bằng cấu hình nhỏ. Output: CLI dùng đúng các giá trị mới."""
    # Thay số episode bằng giá trị không trùng cấu hình thật để phát hiện ghi cứng 20.000.
    monkeypatch.setattr(config, "EPISODES", 4)
    # Các tham số giả chỉ sống trong test; monkeypatch sẽ phục hồi cấu hình sau đó.
    monkeypatch.setattr(config, "EPS_START", 0.8)
    # Dùng mức sàn khác để phát hiện ghi cứng EPS_END trong module policy.
    monkeypatch.setattr(config, "EPS_END", 0.2)
    # Thay cả danh sách decay để phát hiện ghi cứng ba mức hoặc bỏ sót một mức.
    monkeypatch.setattr(config, "DECAYS", (0.5, 1.0))
    # Đích ghi tạm được truyền qua giao diện CLI thật.
    output = tmp_path / "configured.png"
    # Đặt argv không chứa tùy chọn của pytest để gọi được parser của policy.
    monkeypatch.setattr(sys, "argv", ["policy.py", "--output", str(output)])
    # Ghi lại các lịch đã tạo mà không cần xuất thêm ảnh trong test cấu hình.
    captured = {}

    def capture(schedules, path):
        """Input: lịch và đường dẫn do CLI tạo. Output: ghi nhận để kiểm tra cấu hình."""
        # Lưu cả đích xuất ảnh để kiểm tra tham số --output được chuyển tiếp.
        captured.update(schedules=schedules, path=path)

    # Chỉ thay bước xuất hình; logic CLI và epsilon_schedule vẫn chạy thật.
    monkeypatch.setattr(policy, "plot_schedules", capture)
    # Khởi chạy cùng entry point được dùng khi gọi python src/policy.py.
    policy._main()
    # Mọi lịch phải phản ánh danh sách decay vừa thay trong cấu hình.
    assert list(captured["schedules"]) == ["decay = 0.5", "decay = 1"]
    # Giá trị tính tay đồng thời kiểm tra EPISODES, EPS_START và EPS_END đều được đọc.
    np.testing.assert_allclose(captured["schedules"]["decay = 0.5"], [0.8, 0.4, 0.2, 0.2])
    # Decay bằng 1 phải giữ nguyên ε đầu của cấu hình giả.
    np.testing.assert_allclose(captured["schedules"]["decay = 1"], [0.8, 0.8, 0.8, 0.8])
    # Không bỏ qua nơi lưu do người chạy truyền vào.
    assert captured["path"] == output


def test_cli_can_run_outside_lab_directory(tmp_path, monkeypatch, capsys):
    """Input: entry point từ thư mục khác. Output: tạo PNG đúng đích và thông báo thành công."""
    # Dùng đường dẫn script tuyệt đối để kiểm tra không phụ thuộc cwd của terminal.
    script = Path(__file__).resolve().parents[1] / "src" / "policy.py"
    # Ghi vào thư mục tạm, tránh làm thay đổi file ảnh thật đang chuẩn bị commit.
    output = tmp_path / "epsilon_schedules.png"
    # Đổi cwd thật trong test để phát hiện đường dẫn phụ thuộc thư mục đang đứng.
    monkeypatch.chdir(tmp_path)
    # Chạy cùng tham số như lệnh python src/policy.py --output, không mang argv của pytest.
    monkeypatch.setattr(sys, "argv", [str(script), "--output", str(output)])
    # runpy chạy nhánh __main__ thật mà không cần quyền tạo tiến trình con trên Windows.
    runpy.run_path(str(script), run_name="__main__")
    # CLI cần báo file đã ghi để người dùng biết lệnh thành công.
    assert "Saved" in capsys.readouterr().out
    # Đường xuất ảnh hoạt động thật cả khi config được import từ vị trí script.
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
