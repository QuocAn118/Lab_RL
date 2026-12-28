"""Bài 2: thuật toán SARSA trên FrozenLake.

Công thức cập nhật:
    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * Q(s', a') - Q(s, a) ]

Trong đó: s là ô đang đứng, a là hướng đi, r là phần thưởng nhận được,
s' là ô mới, a' là hướng SẼ đi ở ô mới.
"""
import sys

import numpy as np

import config
from env_info import make_env
from policy import epsilon_greedy, epsilon_schedule


def train_sarsa(env, epsilons, alpha, gamma, seed):
    """Huấn luyện SARSA.

    Được gọi ở: khối chạy trực tiếp cuối file này, tests/test_sarsa.py,
    và evaluate.run_one (lượt 5).

    Input:
        env: môi trường FrozenLake.
        epsilons: mảng epsilon, mỗi phần tử dùng cho một episode.
        alpha: tốc độ học, trong (0, 1].
        gamma: hệ số chiết khấu, trong [0, 1].
        seed: số dùng để chạy lại ra cùng kết quả.
    Output:
        (Q, history)
        Q: bảng (số ô, số action), Q[s, a] là giá trị của việc đi hướng a ở ô s.
        history: dict gồm 4 mảng reward, fell, steps, delta (mỗi episode một giá trị).
    """
    if not 0 < alpha <= 1:  # alpha = 0 thì không học được, lớn hơn 1 thì cập nhật quá đà
        raise ValueError("alpha phải nằm trong (0, 1]")  # Dừng ngay và báo tham số sai
    if not 0 <= gamma <= 1:  # gamma là mức coi trọng phần thưởng tương lai
        raise ValueError("gamma phải nằm trong [0, 1]")  # Dừng ngay và báo tham số sai
    if len(epsilons) == 0:  # Không có epsilon nào nghĩa là không có episode nào
        raise ValueError("epsilons không được rỗng")  # Dừng ngay và báo tham số sai

    n_states = env.observation_space.n  # Số ô của bản đồ (16 hoặc 64), là số hàng của Q
    n_actions = env.action_space.n  # Số hướng đi (4), là số cột của Q
    Q = np.zeros((n_states, n_actions))  # Bảng Q ban đầu toàn 0 vì chưa biết gì
    rng = np.random.default_rng(seed)  # Bộ sinh số ngẫu nhiên, dùng khi chọn action

    n_episodes = len(epsilons)  # Số episode cần train
    history = {  # Nhật ký huấn luyện, lượt 5 và 7 dùng để vẽ biểu đồ
        "reward": np.zeros(n_episodes),  # 1 nếu episode đó tới đích, 0 nếu không
        "fell": np.zeros(n_episodes, dtype=bool),  # True nếu episode đó rơi hố
        "steps": np.zeros(n_episodes, dtype=int),  # Số bước đã đi trong episode
        "delta": np.zeros(n_episodes),  # Lần thay đổi lớn nhất của một ô Q trong episode
    }

    for episode in range(n_episodes):  # Lặp qua từng episode (một lượt chơi từ START)
        epsilon = epsilons[episode]  # Xác suất đi ngẫu nhiên của episode này

        if episode == 0:  # Chỉ episode đầu mới đặt seed cho môi trường
            state, info = env.reset(seed=seed)  # Đưa agent về START, trả về ô hiện tại s
        else:  # Đặt lại seed mỗi lần sẽ làm băng trượt y hệt nhau
            state, info = env.reset()  # Đưa agent về START, giữ chuỗi ngẫu nhiên đang chạy

        # Chọn action a đầu tiên TRƯỚC vòng lặp; đầu ra là số 0..3
        action = epsilon_greedy(Q, state, epsilon, rng)

        done = False  # Cờ báo episode đã kết thúc hay chưa
        while not done:  # Lặp từng bước đi cho tới khi rơi hố, tới đích hoặc hết bước
            # Đi action a; nhận ô mới s', phần thưởng r và hai cờ kết thúc
            next_state, reward, terminated, truncated, info = env.step(action)

            if terminated:  # Rơi hố hoặc tới đích: không còn bước sau
                next_action = None  # Không cần chọn a'
                target = reward  # target = r
            else:  # Chưa kết thúc thật (kể cả khi hết số bước)
                # Chọn a' bằng chính chính sách epsilon-greedy đang đi (on-policy)
                next_action = epsilon_greedy(Q, next_state, epsilon, rng)
                # target = r + gamma * Q(s', a')
                target = reward + gamma * Q[next_state, next_action]

            td_error = target - Q[state, action]  # Sai số: target trừ giá trị đang đoán
            change = alpha * td_error  # Lượng cần cộng vào Q(s, a)
            Q[state, action] = Q[state, action] + change  # Cập nhật Q theo công thức SARSA

            if abs(change) > history["delta"][episode]:  # Lần đổi này lớn hơn các lần trước
                history["delta"][episode] = abs(change)  # Ghi lại mức đổi lớn nhất
            history["steps"][episode] += 1  # Đếm thêm một bước

            done = terminated or truncated  # Kết thúc nếu một trong hai cờ bật
            if not done:  # Còn đi tiếp thì chuyển sang bước sau
                state = next_state  # s <- s'
                action = next_action  # a <- a', phải đi ĐÚNG a' đã dùng để cập nhật

        history["reward"][episode] = reward  # Reward bước cuối: 1 chỉ khi tới đích
        history["fell"][episode] = terminated and reward == 0  # Kết thúc mà không được thưởng là rơi hố

    return Q, history


if __name__ == "__main__":  # Chỉ chạy khi gõ: python src/sarsa.py
    sys.stdout.reconfigure(encoding="utf-8")  # Để Windows in được tiếng Việt

    env = make_env("4x4", is_slippery=True)  # Tạo map 4x4 có băng trơn
    # Tạo mảng epsilon giảm dần từ EPS_START xuống EPS_END
    epsilons = epsilon_schedule(config.EPISODES, config.EPS_START, config.EPS_END, config.EPS_DECAY)
    # Train một lần với seed đầu tiên trong config
    Q, history = train_sarsa(env, epsilons, config.ALPHA, config.GAMMA, config.SEEDS[0])
    env.close()  # Giải phóng môi trường

    win_rate = history["reward"][-1000:].mean()  # Trung bình 1000 episode cuối = tỉ lệ thắng
    print("Q-table (hàng = state, cột = trái, xuống, phải, lên):")  # Tiêu đề bảng
    print(np.round(Q, 4))  # In Q làm tròn 4 chữ số cho dễ đọc
    print(f"Tỉ lệ thắng 1000 episode cuối: {win_rate:.1%}")  # In dạng phần trăm
