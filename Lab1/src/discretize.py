"""Rời rạc hóa CartPole và vẽ reward theo số bins."""

from numbers import Integral
from pathlib import Path

import numpy as np

# Thứ tự: vị trí xe, vận tốc xe, góc cột, vận tốc góc.
OBS_LOW = np.array([-2.4, -3.0, -0.21, -3.5])
OBS_HIGH = np.array([2.4, 3.0, 0.21, 3.5])


def discretize(obs, bins=10):
    """Input: obs (N,4), bins nguyên dương. Output: int64 (N,) trong [0, bins**4).
    Biên trong thuộc bin phải; ngoài khoảng dồn về biên. Model tự gán state thất bại.
    """
    if isinstance(bins, (bool, np.bool_)) or not isinstance(bins, Integral) or bins < 1:
        raise ValueError("bins must be a positive integer")
    bins = int(bins)
    if bins**4 - 1 > np.iinfo(np.int64).max:
        raise ValueError("state indices for bins must fit int64")
    observations = np.asarray(obs, dtype=np.float64)
    if observations.ndim != 2 or observations.shape[1] != 4 or np.isnan(observations).any():
        raise ValueError("obs must have shape (N, 4) and contain no NaN")
    states = np.zeros(len(observations), dtype=np.int64)
    for dimension, (low, high) in enumerate(zip(OBS_LOW, OBS_HIGH)):
        edges = np.linspace(low, high, bins + 1)[1:-1]
        # Chỉ xét biên trong nên +/-inf cũng về bin biên; chiều cuối đổi nhanh nhất.
        indices = np.searchsorted(edges, observations[:, dimension], side="right")
        states = states * bins + indices
    return states


def plot_reward_by_bins(results, path):
    """Input: results['grid'], đường dẫn PNG. Output: ghi mean ± std giữa các seed.
    Mỗi mức episodes một đường; std dùng ddof=0 của reward_mean, không phải reward_std.
    """
    import matplotlib.pyplot as plt

    if not results["grid"]:
        raise ValueError("results['grid'] must contain experiment results")
    groups = {}
    for row in results["grid"]:
        reward = float(row["reward_mean"])
        if not np.isfinite(reward):
            raise ValueError("reward_mean must be finite")
        groups.setdefault(row["episodes"], {}).setdefault(row["bins"], []).append(reward)
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        for episodes, by_bins in sorted(groups.items()):
            counts = sorted(by_bins)
            means = [np.mean(by_bins[b]) for b in counts]
            stds = [np.std(by_bins[b], ddof=0) for b in counts]
            ax.errorbar(counts, means, yerr=stds, marker="o", capsize=4, label=f"{episodes:,} sample episodes")
        ax.set(xticks=sorted({row["bins"] for row in results["grid"]}), xlabel="Bins per state dimension",
               ylabel="Evaluation return (reward / episode)", title="CartPole: mean return +/- std across seeds")
        ax.grid(True, alpha=0.3)
        ax.legend(title="Data collection")
        fig.tight_layout()
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def _main():
    """Input: CLI --results/--output. Output: PNG; thiếu dữ liệu lượt 7 thì thoát mã 1."""
    import argparse
    import json

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Plot CartPole reward by number of bins")
    parser.add_argument("--results", type=Path, default=root / "results" / "results.json")
    parser.add_argument("--output", type=Path, default=root / "results" / "reward_by_bins.png")
    args = parser.parse_args()
    if not args.results.is_file():
        parser.exit(1, f"Missing {args.results}; waiting for turn 7 experiment results.\n")
    plot_reward_by_bins(json.loads(args.results.read_text(encoding="utf-8")), args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    _main()
