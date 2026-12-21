"""Rời rạc hóa CartPole và vẽ reward theo số bins (mục 4a, 4b)."""

from numbers import Integral
from pathlib import Path

import numpy as np


# Thứ tự: vị trí xe, vận tốc xe, góc cột (rad), vận tốc góc (rad/s).
OBS_LOW = np.array([-2.4, -3.0, -0.21, -3.5])
OBS_HIGH = np.array([2.4, 3.0, 0.21, 3.5])


def discretize(obs, bins=10):
    """Đổi observation (N, 4) thành mảng int64 (N,) trong [0, bins**4).

    Mỗi chiều được chia đều thành ``bins`` khoảng. Biên trong thuộc bin
    bên phải; giá trị ngoài khoảng (kể cả +/-inf) dồn vào bin biên.
    Ghép chỉ số theo thứ tự (x, x_dot, theta, theta_dot), chiều cuối thay
    đổi nhanh nhất. Không tự gán state thất bại: module model xử lý
    ``terminated`` và dùng chỉ số ``bins**4`` riêng.
    """
    if isinstance(bins, (bool, np.bool_)) or not isinstance(bins, Integral):
        raise ValueError("bins must be a positive integer")
    bins = int(bins)
    if bins < 1 or bins**4 - 1 > np.iinfo(np.int64).max:
        raise ValueError("bins must be positive and state indices must fit int64")

    observations = np.asarray(obs, dtype=np.float64)
    if observations.ndim != 2 or observations.shape[1] != 4:
        raise ValueError("obs must have shape (N, 4)")
    if np.isnan(observations).any():
        raise ValueError("obs must not contain NaN")

    states = np.zeros(observations.shape[0], dtype=np.int64)
    for dimension in range(4):
        edges = np.linspace(OBS_LOW[dimension], OBS_HIGH[dimension], bins + 1)
        indices = np.searchsorted(edges[1:-1], observations[:, dimension], side="right")
        states = states * bins + indices
    return states


def plot_reward_by_bins(results, path):
    """Vẽ từ results['grid']: mean +/- std của reward_mean giữa các seed.

    Mỗi mức episodes thu samples là một đường; độ lệch chuẩn dùng ddof=0.
    Không lấy trung bình các reward_std (độ lệch chuẩn trong từng seed).
    """
    import matplotlib.pyplot as plt

    rows = results["grid"]
    if not rows:
        raise ValueError("results['grid'] must contain experiment results")

    groups = {}
    for row in rows:
        reward = float(row["reward_mean"])
        if not np.isfinite(reward):
            raise ValueError("reward_mean must be finite")
        groups.setdefault(row["episodes"], {}).setdefault(row["bins"], []).append(reward)

    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        for episodes, by_bins in sorted(groups.items()):
            bin_counts = sorted(by_bins)
            means = [np.mean(by_bins[count]) for count in bin_counts]
            stds = [np.std(by_bins[count], ddof=0) for count in bin_counts]
            ax.errorbar(
                bin_counts, means, yerr=stds, marker="o", capsize=4,
                label=f"{episodes:,} sample episodes",
            )
        ax.set_xticks(sorted({row["bins"] for row in rows}))
        ax.set_xlabel("Bins per state dimension")
        ax.set_ylabel("Evaluation return (reward / episode)")
        ax.set_title("CartPole: mean return +/- std across seeds")
        ax.grid(True, alpha=0.3)
        ax.legend(title="Data collection")
        fig.tight_layout()
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def _main():
    import argparse
    import json

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Plot CartPole reward by number of bins")
    parser.add_argument("--results", type=Path, default=root / "results" / "results.json")
    parser.add_argument("--output", type=Path, default=root / "results" / "reward_by_bins.png")
    args = parser.parse_args()
    if not args.results.is_file():
        parser.exit(1, f"Missing {args.results}; waiting for turn 7 experiment results.\n")
    with args.results.open(encoding="utf-8") as stream:
        results = json.load(stream)
    plot_reward_by_bins(results, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    _main()
