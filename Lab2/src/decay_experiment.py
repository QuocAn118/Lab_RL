import config
import evaluate
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import sys

def run_decay(decays, seeds):
    """Input: các mức decay, các seed.
    Output: dict {(thuật toán, decay): list kết quả}.
    """
    jobs = []
    for algo in ["q_learning", "sarsa"]:
        for decay in decays:
            for seed in seeds:
                jobs.append((algo, decay, seed))

    runs = evaluate.run_many(jobs)

    results = {}
    for result in runs:
        key = (result["algo"], result["decay"])
        results.setdefault(key, []).append(result)

    return results

def plot_decay(results, path):
    """Input: dict của run_decay, đường dẫn PNG.
    Output: file PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    decays = sorted({key[1] for key in results})

    for ax, algo in zip(axes, ["q_learning", "sarsa"]):
        for decay in decays:
            curves = []
            for result in results[(algo, decay)]:
                reward = result["history"]["reward"]
                curves.append(evaluate.moving_average(reward, config.WINDOW))

            mean = np.mean(curves, axis=0)
            episodes = np.arange(len(mean)) + config.WINDOW
            ax.plot(episodes, mean, label=f"decay={decay}")

        ax.set_title(algo)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Win rate")
        ax.legend()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    # 1. Train 30 lần
    results = run_decay(config.DECAYS, config.SEEDS)

    # 2. In bảng: mỗi ngăn một dòng
    for (algo, decay), group in results.items():
        train = np.array([r["history"]["reward"][-config.WINDOW:].mean() for r in group])
        win = np.array([r["eval"]["win"] for r in group])
        print(f"{algo} | decay={decay} | train: {train.mean():.2%} ± {train.std():.2%}"
              f" | eval: {win.mean():.2%} ± {win.std():.2%}")

    # 3. Vẽ hình
    output = Path(__file__).resolve().parents[1] / "results" / "epsilon_decay.png"
    plot_decay(results, output)