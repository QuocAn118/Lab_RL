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
    demo.py              # quay video demo (chạy riêng, main.py không gọi)
  tests/                 # test_<module>.py
  results/               # results.json, biểu đồ, demo.mp4
  docs/                  # 00-README, 01-define, 02-design, 03-plan,
                         # 04..10: hướng dẫn từng thành viên, 11-ai-usage
  report/                # 04..10: mỗi thành viên một file báo cáo; BAO-CAO-LAB2.md: bản gộp
```

### Siêu tham số (`config.py`)
Hai thuật toán dùng chung một cấu hình để so sánh công bằng.

| Tên | Giá trị | Lý do |
| --- | --- | --- |
| `MAPS` | ("4x4", "8x8") | 4x4 là map chính; 8x8 để xem ảnh hưởng của số state |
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
| State | số nguyên, `hàng * số cột + cột`; 0 là START, ô cuối là GOAL (15 với 4x4, 63 với 8x8) |
| Action | 0 trái, 1 xuống, 2 phải, 3 lên |
| Q | mảng `(số state, 4)`, ban đầu toàn 0 |
| History | dict các mảng dài `episodes`: `reward` (1 nếu tới đích), `fell` (True nếu rơi hố), `steps` (số bước), `delta` (mức thay đổi lớn nhất của một ô Q trong episode) |

Mỗi episode kết thúc theo một trong ba cách: tới đích (`terminated`, reward 1), rơi hố (`terminated`, reward 0), hết số bước cho phép (`truncated`): 100 với 4x4, 200 với 8x8.

### Data flow
```
config -> make_env -> train_q_learning / train_sarsa -> Q, History
Q       -> evaluate (ε = 0)  -> tỉ lệ thắng, rơi hố, hết giờ
History -> learning curve, decay, safety -> results/ -> report/
```

### Interfaces
| Hàm | Input → Output |
| --- | --- |
| `env_info.make_env(map_name="4x4", is_slippery=True, render_mode=None)` | → môi trường FrozenLake; `render_mode="rgb_array"` chỉ dùng khi quay video |
| `env_info.get_env_info(map_name="4x4", is_slippery=True)` | → dict thông số |
| `policy.epsilon_greedy(Q, state, epsilon, rng)` | → action (int) |
| `policy.epsilon_schedule(episodes, start, end, decay)` | → mảng ε của từng episode |
| `policy.plot_schedules(schedules, path)` | dict tên → mảng ε → file PNG |
| `q_learning.train_q_learning(env, epsilons, alpha, gamma, seed)` | → Q, History |
| `q_learning.plot_convergence(history, path)` | → file PNG |
| `q_learning.plot_policy(Q, env, path)` | → file PNG |
| `sarsa.train_sarsa(env, epsilons, alpha, gamma, seed)` | → Q, History |
| `evaluate.evaluate(Q, env, episodes, seed)` | → dict `win`, `fall`, `timeout` (tỉ lệ 0..1), `mean_steps` |
| `evaluate.run_one(algo, decay, seed, map_name="4x4", is_slippery=True)` | → dict `algo`, `decay`, `seed`, `map_name`, `Q`, `history`, `eval`; train rồi đánh giá một lần |
| `evaluate.run_many(jobs)` | list tuple tham số của `run_one` → list kết quả cùng thứ tự; chạy song song |
| `evaluate.optimal_win_rate(env)` | → tỉ lệ thắng cao nhất có thể (mức trần của map) |
| `evaluate.moving_average(x, window)` | → mảng |
| `evaluate.plot_learning_curves(histories, path)` | dict tên thuật toán → list History (mỗi seed một phần tử) → file PNG |
| `evaluate.plot_map_comparison(results, ceilings, path)` | dict (map, thuật toán) → list kết quả `run_one`; dict map → mức trần → file PNG |
| `decay_experiment.run_decay(decays, seeds)` | → dict (thuật toán, decay) → list kết quả `run_one` của từng seed |
| `decay_experiment.plot_decay(results, path)` | → file PNG |
| `safety.fall_rates(history, last)` | → dict `all` (cả quá trình train), `last` (`last` episode cuối) |
| `safety.plot_safety(rates, path)` | → file PNG |
| `demo.load_rates(path)` | `results.json` → dict map → {tên agent: tỉ lệ thắng ± độ lệch chuẩn}, để ghi lên video |
| `demo.play(Q, epsilon, map_name, is_slippery, episodes, hold)` | → từng khung hình (ảnh bản đồ, trạng thái, kết quả); chơi đúng các ván đánh giá đầu tiên của `evaluate` |
| `demo.make_video(policies, path, scenes)` | dict (map, băng trơn) → {tên agent: Q}; danh sách cảnh → file MP4 |

Số episode train bằng độ dài mảng `epsilons`. Tham số không hợp lệ (số episode < 1, ε ngoài [0, 1], `alpha` ngoài (0, 1], `gamma` ngoài [0, 1], tên map hoặc tên thuật toán lạ) thì báo `ValueError`.

### Biểu đồ
Mỗi người viết hàm vẽ trong module của mình, ảnh lưu vào `results/`. Trục có tên và đơn vị, có chú thích khi nhiều đường.

| # | File | Nội dung | Hàm | Người vẽ |
| --- | --- | --- | --- | --- |
| 1 | `epsilon_schedules.png` | ε theo episode của ba mức decay | `policy.plot_schedules` | Nguyễn Thanh Bình |
| 2 | `q_convergence.png` | `delta` theo episode (trung bình trượt) | `q_learning.plot_convergence` | Nguyễn Quốc An |
| 3 | `policy_q_learning.png`, `policy_sarsa.png`, `policy_q_learning_8x8.png`, `policy_sarsa_8x8.png` | lưới của từng map: Q lớn nhất và mũi tên hành động | `q_learning.plot_policy` | Nguyễn Quốc An viết hàm; ảnh SARSA và ảnh 8x8 do `main.py` tạo |
| 4 | `learning_curve.png` | tỉ lệ thắng theo episode của hai thuật toán | `evaluate.plot_learning_curves` | Huỳnh Công Xuân Bảo |
| 5 | `epsilon_decay.png` | tỉ lệ thắng của ba mức decay, hai thuật toán | `decay_experiment.plot_decay` | Nguyễn Thị Vân Anh |
| 6 | `safety.png` | tỉ lệ rơi hố khi train và khi đánh giá | `safety.plot_safety` | Nguyễn Hoàng Đăng |
| 7 | `map_comparison.png` | tỉ lệ thắng theo episode trên 4x4 và 8x8, kèm mức trần của từng map | `evaluate.plot_map_comparison` | Huỳnh Công Xuân Bảo |

Tổng cộng 7 biểu đồ, 10 file ảnh.

### Quyết định và lý do
| Quyết định | Lý do |
| --- | --- |
| Nhiều action có Q bằng nhau thì chọn ngẫu nhiên giữa chúng | Q ban đầu toàn 0; lấy action đầu tiên sẽ khiến agent luôn đi trái |
| `terminated` → target = r, không cộng Q(s') | sau ô hố hoặc đích không còn phần thưởng nào |
| `truncated` → vẫn cộng γ·Q(s') | hết giờ không phải trạng thái kết thúc thật |
| ε của episode k (từ 0) là `max(end, start * decay**k)` | episode đầu tiên dùng đúng ε = 1,0 |
| Mỗi lần train tạo một `np.random.default_rng(seed)`; `env.reset(seed=seed)` chỉ ở episode đầu | chạy lại ra đúng kết quả cũ; reset cùng seed ở mọi episode sẽ lặp lại cùng một chuỗi trượt |
| Đánh giá dùng `epsilon_greedy` với ε = 0 và seed = seed train + 1000 | dùng lại code; không đánh giá trên cùng chuỗi ngẫu nhiên đã train |
| 8x8 dùng `FrozenLake8x8-v1` (200 bước), không dùng `FrozenLake-v1` với `map_name="8x8"` | cách sau vẫn giữ giới hạn 100 bước, quá ngắn cho map lớn: chạy nháp tỉ lệ thắng giảm từ 82–86% xuống khoảng 56% |
| So hai map bằng khoảng cách tới mức trần và tốc độ học, không so thẳng tỉ lệ thắng | hai map khác giới hạn bước và cách đặt hố nên mức trần khác nhau (74% và 91%) |
| Mức decay 0,9995 trong thí nghiệm 2 dùng cùng cấu hình với thí nghiệm 1 | đối chiếu được hai thí nghiệm |

### Rủi ro kỹ thuật
| Rủi ro | Ảnh hưởng | Cách kiểm chứng |
| --- | --- | --- |
| FrozenLake không phạt khi rơi hố, nên hai thuật toán có thể ngang nhau (chạy nháp: cùng khoảng 74%) | số liệu có thể không cho thấy SARSA an toàn hơn | báo đúng số đo; giải thích riêng phần lý thuyết và vì sao môi trường này không thể hiện rõ |
| α cố định và băng trơn nên Q vẫn dao động quanh giá trị đúng | `delta` không về 0 | xem `delta` có giảm rồi đi ngang, và tỉ lệ thắng có ổn định không |
| 40 lần train: 30 lần trên 4x4, mỗi lần khoảng 1,5–2 phút (đo với Q-learning ở lượt 3); 10 lần trên 8x8, ước tính khoảng 3 phút | chạy tuần tự mất hơn một tiếng | chạy song song bằng `evaluate.run_many`; mỗi cấu hình chỉ train một lần rồi dùng lại kết quả |
