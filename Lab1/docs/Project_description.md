# Lab 1 — Nền tảng Reinforcement Learning

## 1. Define

### Bài toán
Làm quen mô hình Agent–Environment bằng Gymnasium, đo mức nền của Random Agent, sau đó mô hình hóa CartPole thành MDP rời rạc (ước lượng từ samples) và giải bằng Dynamic Programming. Đề bài: [Đề_Lab1.md](../Đề_Lab1.md).

### Người dùng
Nhóm 7 thành viên thực hiện; giảng viên chấm bài.

### Input / Output
- **Input:** môi trường `CartPole-v1`, `MountainCar-v0`.
- **Output:** thông số môi trường, learning curve, số liệu thí nghiệm, báo cáo trả lời câu hỏi của đề (tiếng Việt).

### Phạm vi
| Mục đề | Nội dung | CartPole | MountainCar |
| --- | --- | --- | --- |
| 2 | Thông số môi trường | Có | Có |
| 3 | Random Agent, learning curve | Có | Có |
| 4 | MDP, rời rạc hóa, model, VI, PI, đánh giá | Có | Không (đề không yêu cầu) |
| 5 | Câu hỏi phân tích | Có | — |

**Ngoài phạm vi:** Q-learning, DQN, tối ưu siêu tham số.

### Thí nghiệm
- Số bins mỗi chiều: 5, 10, 15 (tương ứng 625, 10.000, 50.625 state).
- Số episodes thu samples: 100, 500, 1.000, 10.000.
- 5 seed cho mỗi cấu hình; báo trung bình ± độ lệch chuẩn giữa các seed.

### Ràng buộc
Python 3.13; `gymnasium`, `numpy`, `matplotlib`; chạy bằng CPU. Code tách module trong `src/`, test trong `tests/`, kết quả trong `results/`, tài liệu trong `docs/`.

### Tiêu chí đánh giá
- Random Agent chạy ít nhất 100 episodes trên cả hai môi trường và có biểu đồ learning curve.
- Policy từ DP có reward trung bình (100 episodes) cao hơn Random Agent trên CartPole.
- Có số liệu đo cho câu hỏi về số bins và số samples.
- Mỗi câu hỏi trong đề có câu trả lời.
- Test chạy đạt; lệnh chạy trong README dùng được.

### Giả định
- Hệ số chiết khấu γ = 0,99.

### Phân công dự kiến
Mỗi thành viên viết code, test và phần báo cáo của module mình.

| Thành viên | Code | Báo cáo / tài liệu |
| --- | --- | --- |
| Nguyễn Quốc An | `env_info` | Mục 2; `README.md`, `AI_Usage.md` |
| Nguyễn Thị Vân Anh | `random_agent`, learning curve | Mục 3 |
| Nguyễn Thanh Bình | `discretize`, thí nghiệm số bins | Mục 4a, 4b |
| Huỳnh Công Xuân Bảo | `model` (P̂, R̂), thí nghiệm số samples | Mục 4c |
| Hồ Hữu An | Value Iteration | Mục 4d (VI) |
| Nguyễn Hoàng Đăng | Policy Iteration | Mục 4d (PI, so sánh với VI) |
| Phạm Hải Đăng | `evaluate`, file chạy chính | Mục 4e, 5 |
