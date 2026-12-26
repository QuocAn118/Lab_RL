# 09. Policy Iteration — Nguyễn Hoàng Đăng

## Cách làm

Triển khai thuật toán Policy Iteration trên mô hình MDP rời rạc ước lượng (`Model` và hàm `q_values` trong `src/model.py`) để giải bài toán `CartPole-v1` và so sánh chi phí với `value_iteration` (lượt 5):

- Trong `src/policy_iteration.py`:
  - `policy_iteration(model, gamma=0.99, tol=1e-6)`:
    - Kiểm tra tham số hợp lệ (`0 <= gamma < 1`, `tol > 0`; sai thì báo `ValueError`).
    - Khởi tạo `policy` gồm `n_states` phần tử `0` (`int64`), `V` dài `n_states + 1` bằng `0.0` (phần tử cuối `n_states` là state thất bại, luôn giữ bằng `0.0`).
    - **Policy Evaluation (lặp trên model thưa, warm-start):** ở mỗi vòng cải thiện, lọc ra đúng các bộ chuyển trạng thái `(s, a, s')` ứng với hành động hiện tại `a = policy[s]` (`P_sa = s*2 + a`), sau đó lặp cập nhật $V(s) \leftarrow R(s, \pi(s)) + \gamma \sum_{s'} \hat{P}(s' \mid s, \pi(s))\,V(s')$ (tính bằng `np.bincount`, giữ `V = 0` cho cặp `(s, π(s))` chưa quan sát và state thất bại) cho tới khi `max |V_new - V| < tol`. Nhờ giữ lại `V` từ vòng trước (warm-start) nên các vòng sau cần ít lượt quét hơn.
    - **Policy Improvement:** gọi `q_values(model, V, gamma=gamma)`, chọn `best_actions = argmax(Q, axis=1)`. Chỉ đổi hành động khi `Q(s, best) - Q(s, policy[s]) > 1e-12` để tránh dao động do sai số số học khi hai hành động hòa nhau. Dừng khi `policy` không thay đổi.
    - Trả về `(policy, V, info)` với `info = {"iters": số lần cải thiện policy, "eval_sweeps": tổng số lượt quét đánh giá, "sec": thời gian chạy}` đo bằng `time.perf_counter()`.
  - `plot_cost(vi_info, pi_info, path)`: vẽ 2 biểu đồ cột cạnh nhau so sánh tổng số lượt quét (`vi_info["iters"]` vs `pi_info["eval_sweeps"]`) và thời gian chạy (giây) giữa VI và PI. Khi truyền thêm danh sách `secs` của cả hai phương pháp, biểu đồ phải hiển thị trung vị, thanh khoảng `min–max` và từng điểm đo thực tế (giữ tương thích với trường hợp đo 1 lần khi chỉ có `sec`).
  - Khi chạy `python src/policy_iteration.py`: thu dữ liệu bằng `collect_transitions(episodes=10_000, seed=0)`, dựng mô hình `build_model(transitions, bins=10)`, chạy **8 lần xen kẽ** cả `value_iteration` và `policy_iteration` (`gamma = 0.99`, `tol = 1e-6`; lượt chẵn chạy `VI → PI`, lượt lẻ chạy `PI → VI`), kiểm tra số vòng và số lượt quét giữ nguyên giữa các lần, in số liệu tổng hợp và lưu `results/vi_vs_pi_cost.png`.
- Trong `tests/test_policy_iteration.py`:
  - Kiểm thử trên MDP 2 state tự tạo (có nghiệm tính tay) với cả `gamma = 0.5` và `gamma = 0.99`: PI ra đúng policy và `V` giống VI, `V[n_states] == 0`.
  - Kiểm thử state chưa quan sát (giữ action `0`, `V = 0`) và trường hợp hai hành động hòa nhau (không lặp vô hạn).
  - Kiểm thử định dạng `info`, tham số không hợp lệ, kiểm thử tích hợp trên model CartPole nhỏ (`50 episodes`, `bins = 3`) so với VI, và kiểm thử `plot_cost` xuất được file PNG (cả trường hợp đo 1 lần và đo lặp nhiều lần).

## Kết quả

- **Kiểm thử:** `python -m pytest -v` trong thư mục `Lab1/` đạt **60/60 test** (gồm **11/11 test** trong `tests/test_policy_iteration.py`).
- **Đo thực tế 8 lần xen kẽ trên model CartPole** (`python src/policy_iteration.py` với `bins = 10`, `episodes = 10.000`, `seed = 0`, `transitions = 221.824`, `visited_states = 680`, `gamma = 0.99`, `tol = 1e-6`):

| Chỉ số | Value Iteration (VI) | Policy Iteration (PI) |
| --- | ---: | ---: |
| Số vòng lặp (`iters`, ổn định) | 1.376 | 9 |
| Tổng số lượt quét (`sweeps`, ổn định) | 1.376 | 9.061 |
| Thời gian trung vị (8 lần xen kẽ) | 0,3207 s | 0,2240 s |
| Khoảng thời gian (`min–max`, 8 lần) | 0,3139–0,3281 s | 0,2206–0,2398 s |
| `V_max` | 100,00 | 100,00 |

- **Chi tiết 8 lần chạy xen kẽ (giây)** *(lượt chẵn: `VI → PI`, lượt lẻ: `PI → VI`)*:
  - **VI:** `[0.3139, 0.316, 0.3281, 0.323, 0.3201, 0.3242, 0.3173, 0.3213]` (số vòng giữ nguyên **1.376** ở cả 8 lần).
  - **PI:** `[0.2304, 0.2398, 0.2241, 0.222, 0.2239, 0.2234, 0.225, 0.2206]` (số vòng cải thiện giữ nguyên **9**, tổng lượt quét giữ nguyên **9.061** ở cả 8 lần).
  - **Đối chiếu trên máy khác** (theo phản hồi rà soát, đo 8 lần xen kẽ): trung vị VI **1,14 s**, PI **1,00 s**, dao động lớn hơn giữa các lần chạy.

- **Độ khớp giữa VI và PI:**
  - Sai khác giá trị lớn nhất `max |V_vi - V_pi| = 9.863e-05` (phù hợp với ngưỡng sai số Bellman $\approx \text{tol}/(1-\gamma) = 10^{-4}$).
  - Độ trùng khớp policy: **99,76%** trên toàn bộ 10.000 state; **96,47%** trên 680 state đã từng quan sát (chênh lệch nhỏ xảy ra ở các state có hai hành động gần như hòa nhau về giá trị Q).

*(Lưu ý: trong báo cáo lượt 5 của Hữu An chạy trên máy khác, VI mất `1,0574 s` nhưng cùng số vòng `1.376`.)*

![So sánh chi phí Value Iteration và Policy Iteration](../results/vi_vs_pi_cost.png)

## Trả lời câu hỏi

### 1. Phương pháp nào tốn tài nguyên hơn, VI hay PI?

Tùy tiêu chí tài nguyên xét đến:

- **Về số lượt quét (sweeps):** **PI tốn nhiều lượt quét hơn** — trên model `10 bins`, `10.000 episodes`, `seed = 0`, PI cần **9.061** lượt quét đánh giá (trong 9 vòng cải thiện policy), gấp **~6,59 lần** so với **1.376** lượt quét của VI. Đây là chỉ số **ổn định giữa các lần chạy và giữa các máy**. Nguyên nhân là ở mỗi vòng cải thiện, PI thực hiện Policy Evaluation lặp tới khi `delta < 1e-6`, với $\gamma = 0.99$ mỗi lần đánh giá mất nhiều lượt quét.
- **Về thời gian chạy thực tế (wall-clock time):** **hai phương pháp có thời gian chạy gần nhau.** Dù PI có số lượt quét nhiều hơn ~6,59 lần, thời gian chạy không chậm hơn tương ứng vì mỗi lượt quét Policy Evaluation của PI chỉ lọc sẵn các chuyển trạng thái ứng với **1 hành động cố định** `policy[s]` rồi cộng dồn bằng `np.bincount`, và chỉ gọi `q_values` đúng **9 lần** thay vì phải tính `q_values` và `max` trên cả 2 hành động ở toàn bộ **1.376** vòng như VI. Tuy vậy, do thời gian chạy dao động đáng kể giữa các lần chạy và giữa các máy nên không kết luận cứng một phương pháp luôn nhanh hơn phương pháp kia.
- **Về bộ nhớ:** cả hai đều dùng cùng biểu diễn thưa `Model` và lưu mảng `V` độ dài `n_states + 1`, `policy` độ dài `n_states`; chi phí bộ nhớ tương đương nhau, riêng PI cần thêm vài mảng phụ một chiều (`mask`, `s_pi`, `next_pi`, `prob_pi`, `r_pi`) cho bước đánh giá.

*(Số liệu gửi Hữu An hoàn thiện câu hỏi hội tụ ở báo cáo 08: VI `iters=1376`, PI `iters=9, eval_sweeps=9061` — ổn định; trung vị thời gian 8 lần xen kẽ trên máy này: VI `0,3207 s`, PI `0,2240 s`.)*

## Giới hạn

- Thời gian chạy dao động giữa các lần chạy và giữa các máy (dù đã chạy 8 lần xen kẽ và vẽ trung vị kèm khoảng `min–max` trên `results/vi_vs_pi_cost.png`); vì vậy về thời gian chỉ kết luận được VI và PI gần nhau, còn số lượt quét mới là chỉ số ổn định để so sánh.
- Số liệu mới đo trên **1 cấu hình và 1 seed** (`10 bins`, `10.000 episodes`, `seed = 0`), chưa lấy trung bình nhiều seed (việc so sánh đầy đủ trên 5 seed sẽ thực hiện ở lượt 7).
- Thời gian chạy phụ thuộc phần cứng và cách vector hóa; nếu thay Policy Evaluation lặp bằng giải hệ tuyến tính trực tiếp (hoặc Modified Policy Iteration với số lượt quét đánh giá giới hạn), chi phí và sự tương quan VI/PI sẽ khác.
- Model được thu bằng Random Agent nên độ phủ thấp (`680/10.000` state được quan sát); hiệu quả thực tế của policy trên môi trường `CartPole-v1` thật sẽ được đánh giá ở lượt 7.
