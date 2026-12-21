"""Kiểm chứng rời rạc hóa, thứ tự chỉ số và biểu đồ từ dữ liệu mẫu."""

import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pytest

from discretize import discretize, plot_reward_by_bins


@pytest.mark.parametrize("bins, expected", [(5, 312), (10, 5555), (15, 25312)])
def test_midpoint(bins, expected):
    np.testing.assert_array_equal(discretize([[0, 0, 0, 0]], bins), [expected])


def test_default_bins():
    np.testing.assert_array_equal(discretize([[0, 0, 0, 0]]), [5555])


def test_bounds_and_outside_are_clipped():
    observations = [
        [-2.4, -3, -0.21, -3.5],
        [2.4, 3, 0.21, 3.5],
        [-100, -100, -100, -100],
        [100, 100, 100, 100],
        [100, -100, 100, -100],
        [-np.inf, np.inf, -np.inf, np.inf],
    ]
    np.testing.assert_array_equal(discretize(observations, bins=2), [0, 15, 0, 15, 10, 5])


def test_internal_boundary_belongs_to_right_bin():
    boundary = np.array([-1.2, -1.5, -0.105, -1.75])
    observations = np.vstack([np.nextafter(boundary, -np.inf), boundary])
    np.testing.assert_array_equal(discretize(observations, bins=4), [0, 85])


def test_all_bin_centres_have_expected_order():
    # Mỗi chiều lần lượt duyệt 2 tâm bin; theta_dot phải đổi nhanh nhất.
    observations = np.array([
        [x, velocity, theta, angular_velocity]
        for x in [-1.2, 1.2]
        for velocity in [-1.5, 1.5]
        for theta in [-0.105, 0.105]
        for angular_velocity in [-1.75, 1.75]
    ])
    actual = discretize(observations, bins=2)
    np.testing.assert_array_equal(actual, np.arange(16))
    assert actual.shape == (16,)
    assert actual.dtype == np.int64


def test_single_bin_and_numpy_integer():
    observations = [[-100, 100, 0, 3], [4, 2, -5, 8]]
    np.testing.assert_array_equal(discretize(observations, np.int64(1)), [0, 0])


def test_empty_batch():
    actual = discretize(np.empty((0, 4)))
    assert actual.shape == (0,)
    assert actual.dtype == np.int64


@pytest.mark.parametrize("bins", [0, -1, -10, 1.5, 10.0, True, np.bool_(False), "10", None, 100000])
def test_invalid_bins(bins):
    with pytest.raises(ValueError, match="bins"):
        discretize([[0, 0, 0, 0]], bins)


@pytest.mark.parametrize("obs", [[0, 0, 0, 0], [[0, 0, 0]], np.zeros((2, 4, 1)), [[0, np.nan, 0, 0]]])
def test_invalid_observations(obs):
    with pytest.raises(ValueError, match="obs"):
        discretize(obs)


@pytest.fixture
def sample_results():
    # Dữ liệu tự tạo chỉ dùng cho test, không phải số liệu thí nghiệm.
    return {"grid": [
        {"bins": bins, "episodes": episodes, "seed": seed,
         "reward_mean": bins + episodes / 100 + 2 * seed, "reward_std": 999}
        for episodes in [500, 100]
        for bins in [15, 5, 10]
        for seed in range(5)
    ]}


def test_plot_aggregates_seed_means_and_saves_png(sample_results, tmp_path, monkeypatch):
    captured = []
    original = Axes.errorbar

    def capture(self, x, y, *args, **kwargs):
        captured.append((x, y, kwargs["yerr"], kwargs["label"]))
        return original(self, x, y, *args, **kwargs)

    monkeypatch.setattr(Axes, "errorbar", capture)
    existing_figures = plt.get_fignums()
    output = tmp_path / "nested" / "reward_by_bins.png"
    plot_reward_by_bins(sample_results, output)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert len(captured) == 2
    np.testing.assert_array_equal(captured[0][0], [5, 10, 15])
    np.testing.assert_allclose(captured[0][1], [10, 15, 20])
    np.testing.assert_allclose(captured[1][1], [14, 19, 24])
    np.testing.assert_allclose(captured[0][2], np.sqrt(8))
    np.testing.assert_allclose(captured[1][2], np.sqrt(8))
    assert captured[0][3] == "100 sample episodes"
    assert captured[1][3] == "500 sample episodes"
    assert plt.get_fignums() == existing_figures


def test_plot_rejects_empty_results(tmp_path):
    with pytest.raises(ValueError, match="grid"):
        plot_reward_by_bins({"grid": []}, tmp_path / "empty.png")


def test_plot_command_from_another_directory(sample_results, tmp_path):
    source = tmp_path / "results.json"
    source.write_text(json.dumps(sample_results), encoding="utf-8")
    output = tmp_path / "reward_by_bins.png"
    script = Path(__file__).resolve().parents[1] / "src" / "discretize.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--results", str(source), "--output", str(output)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert "Saved" in completed.stdout
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_plot_command_missing_results(tmp_path):
    script = Path(__file__).resolve().parents[1] / "src" / "discretize.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--results", str(tmp_path / "missing.json")],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert completed.returncode == 1
    assert "waiting for turn 7" in completed.stderr
    assert not (tmp_path / "reward_by_bins.png").exists()
