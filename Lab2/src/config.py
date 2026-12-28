"""Siêu tham số dùng chung cho toàn bộ Lab 2 (FrozenLake: Q-learning và SARSA)."""

MAPS = ("4x4", "8x8")  # Hai kích thước bản đồ: 4x4 là map chính, 8x8 để khảo sát khi tăng số state
ALPHA = 0.1  # Tốc độ học (learning rate): mức kéo Q(s, a) về phía target sau mỗi bước
GAMMA = 0.99  # Hệ số chiết khấu (discount factor): ưu tiên phần thưởng ở tương lai nhưng vẫn < 1
EPS_START = 1.0  # Xác suất khám phá ban đầu (100% chọn ngẫu nhiên ở episode đầu)
EPS_END = 0.01  # Xác suất khám phá tối thiểu để cuối quá trình vẫn giữ chút khám phá
EPS_DECAY = 0.9995  # Hệ số giảm epsilon mặc định sau mỗi episode (chạm 0.01 khoảng episode 9.200)
DECAYS = (0.99, 0.9995, 0.9999)  # Ba mức decay nhanh / vừa / chậm cho thí nghiệm epsilon decay
EPISODES = 20_000  # Số episode huấn luyện mỗi seed để còn đủ thời gian ổn định sau khi epsilon giảm thấp
SEEDS = (0, 1, 2, 3, 4)  # 5 seed cố định để chạy lặp và báo cáo trung bình cùng độ lệch chuẩn
EVAL_EPISODES = 1_000  # Số episode đánh giá (epsilon = 0) cho mỗi seed nhằm giảm sai số ngẫu nhiên
WINDOW = 500  # Kích thước cửa sổ trung bình trượt khi vẽ learning curve
