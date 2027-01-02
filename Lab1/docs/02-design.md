# Lab 1 — 02. Design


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
    demo.py              # demo CartPole (chạy riêng, main.py không gọi)
  tests/                 # test_<module>.py
  results/               # results.json, biểu đồ, demo_cartpole.gif
  docs/                  # 00-README, 01-define, 02-design, 03-plan,
                         # 04..10: hướng dẫn từng thành viên, 11-ai-usage
  report/                # 04..10: mỗi thành viên một file báo cáo; BAO-CAO-LAB1.md: bản gộp
```

### Models (dữ liệu)
| Đối tượng | Nội dung |
| --- | --- |
| Transitions | `obs`, `action`, `reward`, `next_obs`, `terminated`, `episode`; lưu observation liên tục, chưa rời rạc hóa |
| State | chỉ số `0..bins⁴−1`, thêm một state **thất bại** `bins⁴` có V = 0 |
| Model | P̂ lưu thưa (chỉ các bộ (s,a,s') đã thấy), R̂(s,a), số mẫu của (s,a); tên thuộc tính xem [07-transition-model.md](07-transition-model.md) |
| Policy | mảng `bins⁴` phần tử, mỗi phần tử là action 0 hoặc 1 |

### Data flow
```
random rollouts -> Transitions -> discretize(bins) -> Model (P̂, R̂)
                -> Value / Policy Iteration -> Policy
                -> evaluate trên CartPole-v1 -> results/ -> report/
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
| `demo.run_live_demo(agents, bins, ...)` | list (tên, policy hoặc None) → dict tên → list reward; mở cửa sổ xem trực tiếp |
| `demo.save_comparison_gif(agents, bins, out_path, ...)` | như trên → file GIF, dict tên → số bước |

### Biểu đồ
Mỗi người viết hàm vẽ trong module của mình, ảnh lưu vào `results/`. Trục có tên và đơn vị, có chú thích khi nhiều đường.

| # | File | Nội dung | Hàm | Người vẽ |
| --- | --- | --- | --- | --- |
| 1 | `random_learning_curve.png` | reward theo episode của Random Agent, hai môi trường | `random_agent.plot_learning_curve` | Nguyễn Thị Vân Anh |
| 2 | `reward_by_bins.png` | reward theo số bins | `discretize.plot_reward_by_bins` | Nguyễn Thanh Bình |
| 3 | `reward_by_samples.png` | reward và % cặp (s,a) đã thấy theo số episodes | `model.plot_reward_by_samples` | Huỳnh Công Xuân Bảo |
| 4 | `vi_convergence.png` | mức thay đổi của V qua từng vòng VI | `value_iteration.plot_convergence` | Hồ Hữu An |
| 5 | `vi_vs_pi_cost.png` | số lượt quét và thời gian của VI, PI | `policy_iteration.plot_cost` | Nguyễn Hoàng Đăng |
| 6 | `reward_comparison.png` | reward của Random, VI, PI | `evaluate.plot_rewards` | Phạm Hải Đăng |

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
