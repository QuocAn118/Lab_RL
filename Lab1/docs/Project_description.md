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

## 2. Design

### Kiến trúc và thư mục
```
Lab1/
  Đề_Lab1.md
  pytest.ini             # cho test import được src/
  src/
    env_info.py          # thông số môi trường (mục 2)
    random_agent.py      # Random Agent, learning curve (mục 3)
    discretize.py        # state liên tục -> chỉ số state (4b)
    model.py             # thu samples, ước lượng P̂, R̂, tính Q (4c)
    value_iteration.py   # 4d
    policy_iteration.py  # 4d
    evaluate.py          # chạy policy trên môi trường thật (4e)
    main.py              # chạy toàn bộ thí nghiệm, ghi results/
  tests/                 # test_<module>.py
  results/               # results.json, biểu đồ
  docs/                  # tài liệu nộp
```

### Models (dữ liệu)
| Đối tượng | Nội dung |
| --- | --- |
| Transitions | `obs`, `action`, `reward`, `next_obs`, `terminated`, `episode`; lưu observation liên tục, chưa rời rạc hóa |
| State | chỉ số `0..bins⁴−1`, thêm một state **thất bại** `bins⁴` có V = 0 |
| Model | P̂ lưu thưa (chỉ các bộ (s,a,s') đã thấy), R̂(s,a), số mẫu của (s,a) |
| Policy | mảng `bins⁴` phần tử, mỗi phần tử là action 0 hoặc 1 |

### Data flow
```
random rollouts -> Transitions -> discretize(bins) -> Model (P̂, R̂)
                -> Value / Policy Iteration -> Policy
                -> evaluate trên CartPole-v1 -> results/ -> docs/BAO_CAO.md
```

### Interfaces
| Hàm | Input → Output |
| --- | --- |
| `env_info.get_env_info(name)` | tên env → dict thông số |
| `random_agent.run_random(name, episodes, seed)` | → mảng reward theo episode |
| `random_agent.plot_learning_curve(curves, path)` | → file PNG |
| `discretize.discretize(obs, bins)` | mảng `(N,4)` → mảng chỉ số state |
| `model.collect_transitions(episodes, seed)` | → Transitions |
| `model.build_model(transitions, bins)` | → Model |
| `model.q_values(model, V, gamma)` | → bảng Q `(bins⁴, 2)` |
| `value_iteration.value_iteration(model, gamma, tol)` | → policy, V, thông tin (số vòng, thời gian) |
| `policy_iteration.policy_iteration(model, gamma, tol)` | → như trên, thêm số sweep đánh giá |
| `evaluate.evaluate(policy, bins, episodes, seed)` | → mảng reward |

`bins` không hợp lệ (< 1) hoặc số episodes < 1 thì báo `ValueError`.

### Quyết định và lý do
| Quyết định | Lý do |
| --- | --- |
| Khoảng chia bin: x ±2,4; ẋ ±3; θ ±0,21 rad; θ̇ ±3,5; giá trị ngoài khoảng dồn vào bin biên | x và θ lấy theo ngưỡng kết thúc của CartPole; hai vận tốc không bị chặn nên chọn khoảng hữu hạn (giả định) |
| `terminated` → state thất bại; `truncated` (500 bước) không tính | hết giờ không phải thất bại, gộp vào sẽ ước lượng sai |
| (s,a) chưa từng thấy → Q = 0 | tránh chọn hành động không có dữ liệu; state chưa thấy cả hai action thì lấy action 0 |
| Samples chỉ thu bằng Random Agent | đúng theo đề |
| Mỗi seed thu 10.000 episodes một lần; mức 100/500/1.000 lấy các episode đầu; dùng chung cho 5/10/15 bins | so sánh công bằng và đỡ tốn thời gian |
| Chạy đủ lưới 3 mức bins × 4 mức samples × 5 seed bằng VI; so VI với PI ở 10 bins, 10.000 episodes | thấy được cả hai yếu tố mà không chạy PI thừa |
| Seed thu samples và seed đánh giá không trùng nhau | không chấm policy trên chính dữ liệu đã học |

### Rủi ro kỹ thuật
| Rủi ro | Ảnh hưởng | Cách kiểm chứng |
| --- | --- | --- |
| Random Agent hiếm khi tới vùng góc/vị trí lớn | model thiếu, reward DP thấp | đo % cặp (s,a) đã thấy |
| 15 bins (50.625 state) với ít episodes rất thưa | policy kém | so theo lưới thí nghiệm |
| Lưới 60 cấu hình chạy lâu | tốn thời gian | đo thời gian từng cấu hình |
