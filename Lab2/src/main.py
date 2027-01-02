"""Chạy toàn bộ thí nghiệm Lab 2 (FrozenLake), vẽ đủ 10 biểu đồ và ghi results/results.json."""
import json
import sys
from pathlib import Path

import numpy as np

import config
import decay_experiment
import env_info
import evaluate
import policy
import q_learning
import safety

ALGOS = ("q_learning", "sarsa")  # Hai thuật toán cần so sánh trong toàn bộ Lab 2
SAFETY_LAST = 1000  # Số episode cuối dùng để đo tỉ lệ rơi hố ở giai đoạn ổn định
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"  # Thư mục lưu toàn bộ ảnh và JSON


def summarize_run(result, map_name, last=SAFETY_LAST):
    """Tóm tắt một kết quả run_one thành dict thuần JSON (không kèm Q và history).

    Input:
        result (dict): Kết quả trả về từ evaluate.run_one.
        map_name (str): Tên bản đồ của lần chạy ("4x4" hoặc "8x8").
        last (int): Số episode cuối để tính tỉ lệ rơi hố lúc train.
    Output:
        dict: Bản tóm tắt gồm map_name, algo, decay, seed, win, fall, timeout,
              mean_steps, train_fall_all và train_fall_last.
    """
    rates = safety.fall_rates(result["history"], last)  # Tính tỉ lệ rơi hố cả quá trình và đoạn cuối
    ev = result["eval"]  # Lấy các chỉ số đánh giá với epsilon = 0
    return {  # Ép về kiểu Python cơ bản để json.dump không lỗi với kiểu NumPy
        "map_name": str(map_name),
        "algo": str(result["algo"]),
        "decay": float(result["decay"]),
        "seed": int(result["seed"]),
        "win": float(ev["win"]),
        "fall": float(ev["fall"]),
        "timeout": float(ev["timeout"]),
        "mean_steps": float(ev["mean_steps"]),
        "train_fall_all": float(rates["all"]),
        "train_fall_last": float(rates["last"]),
    }


def find_seed_run(runs, seed):
    """Tìm phần tử có seed tương ứng trong danh sách kết quả.

    Input:
        runs (list[dict]): Danh sách kết quả run_one.
        seed (int): Giá trị seed cần lấy.
    Output:
        dict: Kết quả đầu tiên có r["seed"] == seed; báo ValueError nếu không thấy.
    """
    for run in runs:  # Duyệt tuần tự vì mỗi nhóm chỉ có ít seed
        if run["seed"] == seed:  # Trả ngay khi gặp đúng seed yêu cầu
            return run
    raise ValueError(f"Không tìm thấy kết quả cho seed={seed}")  # Báo lỗi rõ thay vì lấy nhầm seed


def _print_group_stats(label, summaries, ceiling):
    """In trung bình và độ lệch chuẩn của một nhóm lần chạy cùng khoảng cách tới mức trần.

    Input:
        label (str): Tên nhóm hiển thị trên tiêu đề dòng.
        summaries (list[dict]): Các bản tóm tắt cùng map và thuật toán.
        ceiling (float): Xác suất thắng tối đa lý thuyết của map.
    Output:
        None: In trực tiếp bảng tóm tắt ra màn hình.
    """
    win = np.array([row["win"] for row in summaries], dtype=float)  # Tỉ lệ thắng khi đánh giá
    fall = np.array([row["fall"] for row in summaries], dtype=float)  # Tỉ lệ rơi hố khi đánh giá
    timeout = np.array([row["timeout"] for row in summaries], dtype=float)  # Tỉ lệ hết bước khi đánh giá
    steps = np.array([row["mean_steps"] for row in summaries], dtype=float)  # Số bước trung bình mỗi ván
    gap_pp = (ceiling - win.mean()) * 100.0  # Khoảng cách tới mức trần theo điểm phần trăm
    print(  # In gọn một dòng cho mỗi thuật toán để dễ chép vào báo cáo
        f"  {label:12s} | win {win.mean():6.2%} ± {win.std():5.2%} "
        f"| fall {fall.mean():6.2%} ± {fall.std():5.2%} "
        f"| timeout {timeout.mean():6.2%} ± {timeout.std():5.2%} "
        f"| steps {steps.mean():5.2f} ± {steps.std():4.2f} "
        f"| gap {gap_pp:5.2f} pp"
    )


def main():
    """Chạy toàn bộ pipeline thí nghiệm Lab 2, tạo đủ 10 ảnh PNG và file results.json.

    Input:
        Không có; đọc toàn bộ siêu tham số từ config.py.
    Output:
        None: Lưu 10 file PNG, results.json trong Lab2/results/ và in bảng tóm tắt.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)  # Đảm bảo thư mục results/ luôn tồn tại
    seed0 = config.SEEDS[0]  # Seed đại diện dùng để vẽ biểu đồ hội tụ, policy và kiểm tra không trơn

    # Bước 1: Chạy thí nghiệm epsilon decay 30 lần trên map 4x4 (chỉ train đúng một lần)
    print("=== Bước 1/5: Chạy thí nghiệm epsilon decay trên 4x4 (30 lần) ===", flush=True)
    decay_results = decay_experiment.run_decay(config.DECAYS, config.SEEDS)  # 2 algo × 3 decay × 5 seed
    main_4x4 = {  # Tái sử dụng kết quả tại EPS_DECAY và xếp theo seed để bảng/ảnh luôn ổn định
        algo: sorted(decay_results[(algo, config.EPS_DECAY)], key=lambda r: r["seed"])
        for algo in ALGOS
    }

    # Bước 2: Chạy thêm 10 lần trên map 8x8 ở mức EPS_DECAY
    print("\n=== Bước 2/5: Chạy so sánh trên 8x8 (10 lần) ===", flush=True)
    jobs_8x8 = [  # Tạo danh sách 2 algo × 5 seed trên map 8x8 băng trơn
        (algo, config.EPS_DECAY, seed, "8x8", True)
        for algo in ALGOS
        for seed in config.SEEDS
    ]
    raw_8x8 = evaluate.run_many(jobs_8x8)  # Chạy song song 10 thí nghiệm trên 8x8
    runs_8x8 = {  # Gom nhóm kết quả 8x8 theo thuật toán và xếp tăng dần theo seed
        algo: sorted([r for r in raw_8x8 if r["algo"] == algo], key=lambda r: r["seed"])
        for algo in ALGOS
    }

    # Bước 3: Chạy kiểm tra 2 lần không trơn (4x4, is_slippery=False, seed 0)
    print("\n=== Bước 3/5: Chạy kiểm chứng 4x4 không trơn (2 lần) ===", flush=True)
    not_slippery_runs = [  # Môi trường tất định dùng để kiểm tra cả hai thuật toán tìm đúng đường ngắn nhất
        evaluate.run_one(algo, config.EPS_DECAY, seed0, map_name="4x4", is_slippery=False)
        for algo in ALGOS
    ]

    # Thu thập thông số môi trường và mức trần lý thuyết cho hai bản đồ băng trơn
    maps_info = {}  # Lưu kết quả get_env_info theo tên bản đồ
    ceilings = {}  # Lưu xác suất thắng tối đa lý thuyết theo tên bản đồ
    for map_name in config.MAPS:
        maps_info[map_name] = env_info.get_env_info(map_name, is_slippery=True)  # Đọc thông số trực tiếp từ env
        env = env_info.make_env(map_name, is_slippery=True)  # Mở env để tính mức trần quy hoạch động
        try:
            ceilings[map_name] = float(evaluate.optimal_win_rate(env))  # Tính xác suất thắng tối đa
        finally:
            env.close()  # Luôn đóng env để tránh rò rỉ tài nguyên

    # Tóm tắt dữ liệu trước để dùng chung cho biểu đồ safety và file results.json
    decay_summaries = []  # Lưu 30 bản tóm tắt của map 4x4 theo thứ tự (algo, decay, seed)
    for algo in ALGOS:
        for decay in sorted(config.DECAYS):
            for run in sorted(decay_results[(algo, decay)], key=lambda r: r["seed"]):
                decay_summaries.append(summarize_run(run, "4x4", last=SAFETY_LAST))  # Bỏ Q và history

    summaries_8x8 = []  # Lưu 10 bản tóm tắt của map 8x8 theo thứ tự (algo, seed)
    for algo in ALGOS:
        for run in runs_8x8[algo]:
            summaries_8x8.append(summarize_run(run, "8x8", last=SAFETY_LAST))  # Bỏ Q và history

    not_slippery_summaries = [  # Lưu 2 bản tóm tắt của lần chạy không trơn
        summarize_run(run, "4x4", last=SAFETY_LAST)
        for run in not_slippery_runs
    ]

    # Bước 4: Vẽ lại đủ 7 biểu đồ (10 file PNG) vào results/
    print("\n=== Bước 4/5: Vẽ đủ 10 biểu đồ PNG vào results/ ===", flush=True)
    schedules = {  # Dựng lịch epsilon cho cả 3 mức decay dùng chung hai thuật toán
        f"decay = {decay:g}": policy.epsilon_schedule(
            config.EPISODES, config.EPS_START, config.EPS_END, decay
        )
        for decay in config.DECAYS
    }
    policy.plot_schedules(schedules, RESULTS_DIR / "epsilon_schedules.png")  # Ảnh 1: lịch giảm epsilon

    q_4x4_s0 = find_seed_run(main_4x4["q_learning"], seed0)  # Kết quả Q-learning 4x4 seed 0
    sarsa_4x4_s0 = find_seed_run(main_4x4["sarsa"], seed0)  # Kết quả SARSA 4x4 seed 0
    q_8x8_s0 = find_seed_run(runs_8x8["q_learning"], seed0)  # Kết quả Q-learning 8x8 seed 0
    sarsa_8x8_s0 = find_seed_run(runs_8x8["sarsa"], seed0)  # Kết quả SARSA 8x8 seed 0

    q_learning.plot_convergence(q_4x4_s0["history"], RESULTS_DIR / "q_convergence.png")  # Ảnh 2: hội tụ delta Q

    env_4x4 = env_info.make_env("4x4", is_slippery=True)  # Tạo env 4x4 để đọc lưới vẽ policy
    try:
        q_learning.plot_policy(q_4x4_s0["Q"], env_4x4, RESULTS_DIR / "policy_q_learning.png")  # Ảnh 3: policy Q 4x4
        q_learning.plot_policy(sarsa_4x4_s0["Q"], env_4x4, RESULTS_DIR / "policy_sarsa.png")  # Ảnh 4: policy SARSA 4x4
    finally:
        env_4x4.close()  # Đóng env 4x4 sau khi vẽ xong

    env_8x8 = env_info.make_env("8x8", is_slippery=True)  # Tạo env 8x8 để đọc lưới vẽ policy
    try:
        q_learning.plot_policy(q_8x8_s0["Q"], env_8x8, RESULTS_DIR / "policy_q_learning_8x8.png")  # Ảnh 5: policy Q 8x8
        q_learning.plot_policy(sarsa_8x8_s0["Q"], env_8x8, RESULTS_DIR / "policy_sarsa_8x8.png")  # Ảnh 6: policy SARSA 8x8
    finally:
        env_8x8.close()  # Đóng env 8x8 sau khi vẽ xong

    histories_4x4 = {  # Gom history 5 seed ở EPS_DECAY để vẽ learning curve chính
        algo: [run["history"] for run in main_4x4[algo]]
        for algo in ALGOS
    }
    evaluate.plot_learning_curves(histories_4x4, RESULTS_DIR / "learning_curve.png")  # Ảnh 7: learning curve 4x4

    decay_experiment.plot_decay(decay_results, RESULTS_DIR / "epsilon_decay.png")  # Ảnh 8: so sánh decay

    main_4x4_summaries = {  # Lọc đúng 10 bản tóm tắt ở EPS_DECAY để vẽ biểu đồ độ an toàn
        algo: [
            row for row in decay_summaries
            if row["algo"] == algo and row["decay"] == float(config.EPS_DECAY)
        ]
        for algo in ALGOS
    }
    safety_rates = {  # Gom tỉ lệ rơi hố toàn quá trình, đoạn cuối và khi đánh giá theo từng seed
        algo: {
            "all": [row["train_fall_all"] for row in main_4x4_summaries[algo]],
            "last": [row["train_fall_last"] for row in main_4x4_summaries[algo]],
            "eval": [row["fall"] for row in main_4x4_summaries[algo]],
        }
        for algo in ALGOS
    }
    safety.plot_safety(safety_rates, RESULTS_DIR / "safety.png")  # Ảnh 9: biểu đồ độ an toàn

    map_results = {  # Ghép kết quả 4x4 từ bước 1 và 8x8 từ bước 2 cho biểu đồ so sánh map
        **{("4x4", algo): main_4x4[algo] for algo in ALGOS},
        **{("8x8", algo): runs_8x8[algo] for algo in ALGOS},
    }
    evaluate.plot_map_comparison(map_results, ceilings, RESULTS_DIR / "map_comparison.png")  # Ảnh 10: 4x4 vs 8x8

    # Bước 5: Ghi toàn bộ siêu tham số, thông số env, mức trần và 42 bản tóm tắt ra results.json
    print("\n=== Bước 5/5: Ghi results/results.json ===", flush=True)
    payload = {  # Chỉ ghi dữ liệu nhẹ, không lưu Q-table hay mảng history
        "config": {
            "MAPS": list(config.MAPS),
            "ALPHA": float(config.ALPHA),
            "GAMMA": float(config.GAMMA),
            "EPS_START": float(config.EPS_START),
            "EPS_END": float(config.EPS_END),
            "EPS_DECAY": float(config.EPS_DECAY),
            "DECAYS": [float(d) for d in config.DECAYS],
            "EPISODES": int(config.EPISODES),
            "SEEDS": [int(s) for s in config.SEEDS],
            "EVAL_EPISODES": int(config.EVAL_EPISODES),
            "WINDOW": int(config.WINDOW),
            "SAFETY_LAST": int(SAFETY_LAST),
        },
        "env_info": maps_info,
        "ceilings": ceilings,
        "runs": decay_summaries + summaries_8x8,
        "not_slippery": not_slippery_summaries,
    }
    results_path = RESULTS_DIR / "results.json"  # Đường dẫn đầu ra chuẩn của Lab 2
    with results_path.open("w", encoding="utf-8") as handle:  # Ghi UTF-8 giữ nguyên tiếng Việt nếu có
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    # In bảng tóm tắt cuối cùng để đối chiếu nhanh ngay sau khi chạy xong
    print(f"\n=== SO SÁNH CHÍNH 4x4 (decay={config.EPS_DECAY}, optimal={ceilings['4x4']:.2%}) ===")
    for algo in ALGOS:
        _print_group_stats(algo, main_4x4_summaries[algo], ceilings["4x4"])

    print(f"\n=== ĐỘ AN TOÀN 4x4 (tỉ lệ rơi hố, last={SAFETY_LAST}) ===")
    for algo in ALGOS:
        all_arr = np.array(safety_rates[algo]["all"], dtype=float)  # Rơi hố toàn bộ quá trình train
        last_arr = np.array(safety_rates[algo]["last"], dtype=float)  # Rơi hố trong 1000 episode cuối
        eval_arr = np.array(safety_rates[algo]["eval"], dtype=float)  # Rơi hố khi đánh giá epsilon = 0
        print(
            f"  {algo:12s} | all {all_arr.mean():6.2%} ± {all_arr.std():5.2%} "
            f"| last {last_arr.mean():6.2%} ± {last_arr.std():5.2%} "
            f"| eval {eval_arr.mean():6.2%} ± {eval_arr.std():5.2%}"
        )

    summaries_8x8_by_algo = {  # Tách bản tóm tắt 8x8 theo từng thuật toán để in bảng
        algo: [row for row in summaries_8x8 if row["algo"] == algo]
        for algo in ALGOS
    }
    print(f"\n=== SO SÁNH 8x8 (decay={config.EPS_DECAY}, optimal={ceilings['8x8']:.2%}) ===")
    for algo in ALGOS:
        _print_group_stats(algo, summaries_8x8_by_algo[algo], ceilings["8x8"])

    print(f"\n=== KIỂM CHỨNG 4x4 KHÔNG TRƠN (seed={seed0}) ===")
    for row in not_slippery_summaries:
        print(
            f"  {row['algo']:12s} | win {row['win']:6.2%} "
            f"| fall {row['fall']:6.2%} | timeout {row['timeout']:6.2%} "
            f"| mean_steps {row['mean_steps']:.2f}"
        )
        if row["mean_steps"] != 6 or row["win"] != 1.0:  # Cảnh báo ngay nếu chưa đạt đường tối ưu 6 bước
            print(
                f"  CẢNH BÁO: {row['algo']} không trơn chưa đạt tối ưu "
                f"(mong đợi win=100%, mean_steps=6; thực tế win={row['win']:.2%}, "
                f"mean_steps={row['mean_steps']:.2f})."
            )

    print(f"\nHoàn tất: đã ghi 10 ảnh PNG và {results_path}.")


if __name__ == "__main__":  # Bắt buộc trên Windows để ProcessPoolExecutor không chạy lại main()
    sys.stdout.reconfigure(encoding="utf-8")  # Đảm bảo terminal Windows hiển thị đúng tiếng Việt và ký tự ±
    main()  # Chỉ thực thi toàn bộ thí nghiệm khi chạy trực tiếp file này
