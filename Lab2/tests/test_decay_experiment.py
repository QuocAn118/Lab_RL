import decay_experiment
import evaluate
import config

def fake_run_many(jobs):
    return [{"algo": a, "decay": d, "seed": s} for a, d, s in jobs]


def test_run_decay(monkeypatch):
    monkeypatch.setattr(evaluate, "run_many", fake_run_many)

    results = decay_experiment.run_decay([1, 2], [1, 2])

    assert len(results) == 4
    seeds = []
    for r in results[("sarsa", 2)]:
        seeds.append(r["seed"])

    assert seeds == [1, 2]

def test_plot_decay(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WINDOW", 2)

    fake = {"history": {"reward": [0, 1, 1, 0]}}
    results = {
        ("q_learning", 1): [fake],
        ("sarsa", 1): [fake],
    }
    path = tmp_path / "decay.png"

    decay_experiment.plot_decay(results, path)

    assert path.exists()

