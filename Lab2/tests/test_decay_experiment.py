import decay_experiment
import evaluate
import config


def fake_run_many(jobs):
    # Trả kết quả giả, không train thật
    return [{"algo": a, "decay": d, "seed": s} for a, d, s in jobs]

def test_run_decay(monkeypatch):
    monkeypatch.setattr(evaluate, "run_many", fake_run_many)  # Thay run_many bằng hàm giả

    results = decay_experiment.run_decay([1, 2], [1, 2])  # 2 mức decay, 2 seed

    assert len(results) == 4  # 2 algo × 2 decay = 4 nhóm

    seeds = []  # Chứa seed của nhóm SARSA
    for r in results[("sarsa", 2)]:  # Duyệt từng kết quả trong nhóm
        seeds.append(r["seed"])  # Lấy số seed
    assert seeds == [1, 2]  # Đủ seed và đúng thứ tự

    seeds = []  # Chứa seed của nhóm Q-learning
    for r in results[("q_learning", 2)]:  # Duyệt từng kết quả trong nhóm
        seeds.append(r["seed"])  # Lấy số seed
    assert seeds == [1, 2]  # Đủ seed và đúng thứ tự


def test_plot_decay(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WINDOW", 2)  # Thu nhỏ cửa sổ cho vừa dữ liệu giả

    fake = {"history": {"reward": [0, 1, 1, 0]}}  # Kết quả giả của một seed
    
    # Mỗi thuật toán một nhóm
    results = { ("q_learning", 1): [fake],
               ("sarsa", 1): [fake],}
    
    path = tmp_path / "decay.png"  # Lưu vào thư mục tạm, không đè hình thật

    decay_experiment.plot_decay(results, path)  # Vẽ hình

    assert path.exists()  # File PNG phải được tạo ra