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
    jobs = [] # Danh sách các lần train cần chạy 
    # Duyệt từng thuật toán, mức decay, seed
    for algo in ["q_learning", "sarsa"]:
        for decay in decays:
            for seed in seeds:
                jobs.append((algo, decay, seed)) #  Thêm một lần train (thuật toán, decay, seed) vào danh sách

    runs = evaluate.run_many(jobs) # Sử dụng hàm run_many của evaluate.py để huấn luyện và đánh giá song song 

    results = {} # Dict lưu các kết quả chạy 
    
    # Duyệt kết quả từng lần train
    for result in runs: 
        key = (result["algo"], result["decay"]) # Tạo key gồm (thuật toán, decay)
        results.setdefault(key, []).append(result) # Thêm kết quả vào nhóm tương ứng

    return results  

def plot_decay(results, path):
    """Input: dict của run_decay, đường dẫn PNG.
    Output: file PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)  # Tạo 2 khung chung trục dọc
    decays = sorted({key[1] for key in results})  # Lấy các mức decay, bỏ trùng, xếp tăng dần

    for ax, algo in zip(axes, ["q_learning", "sarsa"]):  # Mỗi thuật toán một khung
        for decay in decays:  # Mỗi mức decay một đường
            curves = []  # Chứa đường đã làm mượt của từng seed
            for result in results[(algo, decay)]:  # Duyệt kết quả từng seed
                reward = result["history"]["reward"]  # Reward từng episode (thắng 1, thua 0)
                curves.append(evaluate.moving_average(reward, config.WINDOW))  # Làm mượt rồi lưu lại

            mean = np.mean(curves, axis=0)  # Trung bình các seed tại từng episode
            episodes = np.arange(len(mean)) + config.WINDOW  # Trục ngang bắt đầu từ episode WINDOW
            ax.plot(episodes, mean, label=f"decay={decay}")  # Vẽ đường

        ax.set_title(algo)  # Tên khung
        ax.set_xlabel("Episode")  # Tên trục ngang
        ax.set_ylabel("Win rate")  # Tên trục dọc
        ax.legend()  # Bảng chú thích màu

    path = Path(path)  # Đổi đường dẫn sang kiểu Path
    path.parent.mkdir(parents=True, exist_ok=True)  # Tạo thư mục nếu chưa có
    fig.tight_layout()  # Chỉnh bố cục cho chữ không đè nhau
    fig.savefig(path, dpi=150)  # Lưu hình ra PNG
    plt.close(fig)  # Đóng hình để giải phóng bộ nhớ

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8") # In được tiếng Việt và ký tự ±

    # 1. Train 30 lần
    results = run_decay(config.DECAYS, config.SEEDS) # Chạy đủ 2 algo x 3 decay x 5 seed

    # 2. In bảng: mỗi ngăn một dòng
    for (algo, decay), group in results.items(): # Duyệt từng nhóm (algo, decay)
        train_rates = []  # Tỉ lệ thắng lúc train của từng seed
        eval_rates = []  # Tỉ lệ thắng lúc đánh giá của từng seed

        for r in group:  # Duyệt kết quả từng seed
            last_rewards = r["history"]["reward"][-config.WINDOW:]  # Lấy reward của 500 episode cuối
            train_rates.append(last_rewards.mean())  # Trung bình reward chính là tỉ lệ thắng
            eval_rates.append(r["eval"]["win"])  # Lấy tỉ lệ thắng khi ε = 0

        train = np.array(train_rates)  # Đổi sang mảng để tính mean, std
        win = np.array(eval_rates)  # Đổi sang mảng để tính mean, std

        # In trung bình, độ lệch chuẩn lúc train và lúc đánh giá
        print(f"{algo} | decay={decay} | train: {train.mean():.2%} ± {train.std():.2%}"
              f" | eval: {win.mean():.2%} ± {win.std():.2%}")

    # 3. Vẽ hình
    output = Path(__file__).resolve().parents[1] / "results" / "epsilon_decay.png" # Đường dẫn hình 
    plot_decay(results, output) # Vẽ và lưu hình 