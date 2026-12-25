# Lab 2 — 02. Design

### Kiến trúc và thư mục
```
Lab2/
  Đề_Lab2.md
  pytest.ini             # cho test import được src/
  src/
    config.py            # siêu tham số dùng chung
    env_info.py          # tạo môi trường, thông số môi trường
    policy.py            # ε-greedy, lịch giảm ε
    q_learning.py        # Bài 1
    sarsa.py             # Bài 2
    evaluate.py          # chạy policy đã học, learning curve chung
    decay_experiment.py  # thí nghiệm epsilon decay
    safety.py            # tỉ lệ rơi hố
    main.py              # chạy toàn bộ thí nghiệm, ghi results/
  tests/                 # test_<module>.py
  results/               # results.json, biểu đồ
  docs/                  # 00-README, 01-define, 02-design, 03-plan,
                         # 04..10: hướng dẫn từng thành viên, 11-ai-usage
  report/                # 04..10: mỗi thành viên một file báo cáo
```

### Siêu tham số (`config.py`)
Hai thuật toán dùng chung một cấu hình để so sánh công bằng.

| Tên | Giá trị | Lý do |
| --- | --- | --- |
| `ALPHA` | 0.1 | chạy nháp: 0,01 học quá chậm, từ 0,5 trở lên kém ổn định giữa các seed |
| `GAMMA` | 0.99 | chạy nháp: 0,9 và 0,95 cho tỉ lệ thắng thấp hơn; với 1,0 Q-learning không học được |
| `EPS_START` | 1.0 | theo đề |
| `EPS_END` | 0.01 | cuối quá trình gần như chỉ khai thác, vẫn còn khám phá |
| `EPS_DECAY` | 0.9995 | nhân sau mỗi episode; ε chạm 0,01 ở khoảng episode 9.200 |
| `DECAYS` | (0.99, 0.9995, 0.9999) | nhanh / vừa / chậm, dùng cho thí nghiệm decay |
| `EPISODES` | 20_000 | còn khoảng nửa thời gian để ổn định sau khi ε xuống thấp |
| `SEEDS` | (0, 1, 2, 3, 4) | |
| `EVAL_EPISODES` | 1_000 | mỗi seed; sai số chuẩn khoảng 1,4 điểm % |
| `WINDOW` | 500 | số episode của trung bình trượt khi vẽ learning curve |

"Chạy nháp" là lần thử bằng code tạm trước khi thiết kế, chỉ dùng để chọn tham số. Số liệu trong báo cáo phải chạy lại bằng code của nhóm.

### Models (dữ liệu)
| Đối tượng | Nội dung |
| --- | --- |
| State | số nguyên 0..15, `hàng * 4 + cột`; 0 là START, 15 là GOAL |
| Action | 0 trái, 1 xuống, 2 phải, 3 lên |
| Q | mảng `(16, 4)`, ban đầu toàn 0 |
| History | dict các mảng dài `episodes`: `reward` (1 nếu tới đích), `fell` (True nếu rơi hố), `steps` (số bước), `delta` (mức thay đổi lớn nhất của một ô Q trong episode) |

Mỗi episode kết thúc theo một trong ba cách: tới đích (`terminated`, reward 1), rơi hố (`terminated`, reward 0), hết 100 bước (`truncated`).

### Data flow
```
config -> make_env -> train_q_learning / train_sarsa -> Q, History
Q       -> evaluate (ε = 0)  -> tỉ lệ thắng, rơi hố, hết giờ
History -> learning curve, decay, safety -> results/ -> report/
```

### Interfaces
| Hàm | Input → Output |
| --- | --- |
| `env_info.make_env(is_slippery=True)` | → môi trường `FrozenLake-v1` 4x4 |
| `env_info.get_env_info(is_slippery=True)` | → dict thông số |
| `policy.epsilon_greedy(Q, state, epsilon, rng)` | → action (int) |
| `policy.epsilon_schedule(episodes, start, end, decay)` | → mảng ε của từng episode |
| `policy.plot_schedules(schedules, path)` | dict tên → mảng ε → file PNG |
| `q_learning.train_q_learning(env, epsilons, alpha, gamma, seed)` | → Q, History |
| `q_learning.plot_convergence(history, path)` | → file PNG |
| `q_learning.plot_policy(Q, path)` | → file PNG |
| `sarsa.train_sarsa(env, epsilons, alpha, gamma, seed)` | → Q, History |
| `evaluate.evaluate(Q, env, episodes, seed)` | → dict `win`, `fall`, `timeout` (tỉ lệ 0..1), `mean_steps` |
| `evaluate.run_one(algo, decay, seed, is_slippery=True)` | → dict `algo`, `decay`, `seed`, `Q`, `history`, `eval`; train rồi đánh giá một lần |
| `evaluate.moving_average(x, window)` | → mảng |
| `evaluate.plot_learning_curves(histories, path)` | dict tên thuật toán → list History (mỗi seed một phần tử) → file PNG |
| `decay_experiment.run_decay(decays, seeds)` | → dict (thuật toán, decay) → list kết quả `run_one` của từng seed |
| `decay_experiment.plot_decay(results, path)` | → file PNG |
| `safety.fall_rates(history, last)` | → dict `all` (cả quá trình train), `last` (`last` episode cuối) |
| `safety.plot_safety(rates, path)` | → file PNG |

Số episode train bằng độ dài mảng `epsilons`. Tham số không hợp lệ (số episode < 1, ε ngoài [0, 1], `alpha` ngoài (0, 1], `gamma` ngoài [0, 1]) thì báo `ValueError`.

### Biểu đồ
Mỗi người viết hàm vẽ trong module của mình, ảnh lưu vào `results/`. Trục có tên và đơn vị, có chú thích khi nhiều đường.

| # | File | Nội dung | Hàm | Người vẽ |
| --- | --- | --- | --- | --- |
| 1 | `epsilon_schedules.png` | ε theo episode của ba mức decay | `policy.plot_schedules` | Nguyễn Thanh Bình |
| 2 | `q_convergence.png` | `delta` theo episode (trung bình trượt) | `q_learning.plot_convergence` | Nguyễn Quốc An |
| 3 | `policy_q_learning.png`, `policy_sarsa.png` | lưới 4x4: Q lớn nhất và mũi tên hành động | `q_learning.plot_policy` | Nguyễn Quốc An viết hàm; ảnh SARSA do `main.py` tạo |
| 4 | `learning_curve.png` | tỉ lệ thắng theo episode của hai thuật toán | `evaluate.plot_learning_curves` | Huỳnh Công Xuân Bảo |
| 5 | `epsilon_decay.png` | tỉ lệ thắng của ba mức decay, hai thuật toán | `decay_experiment.plot_decay` | Nguyễn Thị Vân Anh |
| 6 | `safety.png` | tỉ lệ rơi hố khi train và khi đánh giá | `safety.plot_safety` | Nguyễn Hoàng Đăng |

### Quyết định và lý do
| Quyết định | Lý do |
| --- | --- |
| Nhiều action có Q bằng nhau thì chọn ngẫu nhiên giữa chúng | Q ban đầu toàn 0; lấy action đầu tiên sẽ khiến agent luôn đi trái |
| `terminated` → target = r, không cộng Q(s') | sau ô hố hoặc đích không còn phần thưởng nào |
| `truncated` → vẫn cộng γ·Q(s') | hết giờ không phải trạng thái kết thúc thật |
| ε của episode k (từ 0) là `max(end, start * decay**k)` | episode đầu tiên dùng đúng ε = 1,0 |
| Mỗi lần train tạo một `np.random.default_rng(seed)`; `env.reset(seed=seed)` chỉ ở episode đầu | chạy lại ra đúng kết quả cũ; reset cùng seed ở mọi episode sẽ lặp lại cùng một chuỗi trượt |
| Đánh giá dùng `epsilon_greedy` với ε = 0 và seed = seed train + 1000 | dùng lại code; không đánh giá trên cùng chuỗi ngẫu nhiên đã train |
| Mức decay 0,9995 trong thí nghiệm 2 dùng cùng cấu hình với thí nghiệm 1 | đối chiếu được hai thí nghiệm |

### Rủi ro kỹ thuật
| Rủi ro | Ảnh hưởng | Cách kiểm chứng |
| --- | --- | --- |
| FrozenLake không phạt khi rơi hố, nên hai thuật toán có thể ngang nhau (chạy nháp: cùng khoảng 74%) | số liệu có thể không cho thấy SARSA an toàn hơn | báo đúng số đo; giải thích riêng phần lý thuyết và vì sao môi trường này không thể hiện rõ |
| α cố định và băng trơn nên Q vẫn dao động quanh giá trị đúng | `delta` không về 0 | xem `delta` có giảm rồi đi ngang, và tỉ lệ thắng có ổn định không |
| 30 lần train, mỗi lần khoảng 1 phút (đo thử với SARSA) | chạy tuần tự mất hơn nửa tiếng | chạy song song các seed; `main.py` chỉ gọi `run_decay` một lần rồi dùng lại kết quả |
