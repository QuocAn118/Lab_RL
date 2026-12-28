"""Kiểm tra rời rạc hóa, biểu đồ và entry point bằng dữ liệu tự tạo."""

import json
import runpy
import sys
from itertools import product
from pathlib import Path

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
    observations = [[-2.4, -3, -0.21, -3.5], [2.4, 3, 0.21, 3.5],
                    [-100] * 4, [100] * 4, [100, -100, 100, -100], [-np.inf, np.inf, -np.inf, np.inf]]
    np.testing.assert_array_equal(discretize(observations, bins=2), [0, 15, 0, 15, 10, 5])


def test_internal_boundary_belongs_to_right_bin():
    boundary = np.array([-1.2, -1.5, -0.105, -1.75])
    observations = np.vstack([np.nextafter(boundary, -np.inf), boundary])
    np.testing.assert_array_equal(discretize(observations, bins=4), [0, 85])


def test_all_bin_centres_have_expected_order():
    observations = np.array(list(product([-1.2, 1.2], [-1.5, 1.5], [-0.105, 0.105], [-1.75, 1.75])))
    actual = discretize(observations, bins=2)
    np.testing.assert_array_equal(actual, np.arange(16))  # Chiều theta_dot đổi nhanh nhất.
    assert actual.shape == (16,) and actual.dtype == np.int64


def test_single_bin_and_numpy_integer():
    np.testing.assert_array_equal(discretize([[-100, 100, 0, 3], [4, 2, -5, 8]], np.int64(1)), [0, 0])


def test_empty_batch():
    actual = discretize(np.empty((0, 4)))
    assert actual.shape == (0,) and actual.dtype == np.int64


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
    # Dữ liệu mẫu chỉ cho test, không dùng làm kết quả thực nghiệm.
    return {"grid": [{"bins": b, "episodes": ep, "seed": seed,
                      "reward_mean": b + ep / 100 + 2 * seed, "reward_std": 999}
                     for ep in [500, 100] for b in [15, 5, 10] for seed in range(5)]}


def test_plot_aggregates_seed_means_and_saves_png(sample_results, tmp_path, monkeypatch):
    captured = []
    original = Axes.errorbar

    def capture(self, x, y, *args, **kwargs):
        captured.append((x, y, kwargs["yerr"], kwargs["label"]))
        return original(self, x, y, *args, **kwargs)

    monkeypatch.setattr(Axes, "errorbar", capture)
    existing = plt.get_fignums()
    output = tmp_path / "nested" / "reward_by_bins.png"
    plot_reward_by_bins(sample_results, output)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert len(captured) == 2
    for (x, y, std, label), means, episodes in zip(captured, [[10, 15, 20], [14, 19, 24]], [100, 500]):
        np.testing.assert_array_equal(x, [5, 10, 15])
        np.testing.assert_allclose(y, means)
        np.testing.assert_allclose(std, np.sqrt(8))  # Std giữa seed, không dùng reward_std=999.
        assert label == f"{episodes:,} sample episodes"
    assert plt.get_fignums() == existing


def test_plot_rejects_empty_results(tmp_path):
    with pytest.raises(ValueError, match="grid"):
        plot_reward_by_bins({"grid": []}, tmp_path / "empty.png")


def test_plot_command_from_another_directory(sample_results, tmp_path, monkeypatch, capsys):
    source = tmp_path / "results.json"
    source.write_text(json.dumps(sample_results), encoding="utf-8")
    output = tmp_path / "reward_by_bins.png"
    script = Path(__file__).resolve().parents[1] / "src" / "discretize.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--results", str(source), "--output", str(output)])
    runpy.run_path(str(script), run_name="__main__")  # Chạy CLI thật mà không mở tiến trình con.
    assert "Saved" in capsys.readouterr().out
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_plot_command_missing_results(tmp_path, monkeypatch, capsys):
    script = Path(__file__).resolve().parents[1] / "src" / "discretize.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--results", str(tmp_path / "missing.json")])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script), run_name="__main__")
    assert error.value.code == 1
    assert "waiting for turn 7" in capsys.readouterr().err
    assert not (tmp_path / "reward_by_bins.png").exists()
