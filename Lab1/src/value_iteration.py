from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

from model import build_model, collect_transitions, q_values


def value_iteration(model, gamma=0.99, tol=1e-6):
    if not (0.0 <= gamma < 1.0) or tol <= 0.0:
        raise ValueError("gamma must be in [0, 1) and tol must be > 0")

    V = np.zeros(model.n_states + 1, dtype=float)
    deltas = []
    start = time.perf_counter()

    while True:
        Q = q_values(model, V, gamma=gamma)
        V_next = np.max(Q, axis=1)
        delta = float(np.max(np.abs(V_next - V[: model.n_states]))) if model.n_states else 0.0
        deltas.append(delta)

        V[: model.n_states] = V_next
        V[model.n_states] = 0.0
        if delta < tol:
            break

    policy = np.argmax(q_values(model, V, gamma=gamma), axis=1).astype(int)
    info = {"iters": len(deltas), "sec": time.perf_counter() - start, "deltas": deltas}
    return policy, V, info


def plot_convergence(info, path, tol=1e-6):
    deltas = np.asarray(info["deltas"], dtype=float)
    iters = np.arange(1, deltas.size + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(iters, deltas, label="Max |V_{k+1} - V_k|")
    ax.axhline(tol, color="red", linestyle="--", label=f"tol = {tol:.0e}")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max value change (delta)")
    ax.set_title("Value Iteration Convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results" / "vi_convergence.png"
    model = build_model(collect_transitions(episodes=10_000, seed=0), bins=10)
    policy, V, info = value_iteration(model, gamma=0.99, tol=1e-6)
    plot_convergence(info, out, tol=1e-6)
    print(f"Saved: {out} | iters={info['iters']} | sec={info['sec']:.4f}s | V_max={V[:-1].max():.2f}")
