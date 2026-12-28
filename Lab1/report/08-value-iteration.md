# 08. Value Iteration — Hồ Hữu An

## Cách làm

Triển khai thuật toán Value Iteration trên mô hình MDP rời rạc ước lượng (`Model` và hàm `q_values` trong `src/model.py`):

$$V^{(k+1)}(s) = \max_a \sum_{s'} \hat{P}(s' \mid s, a)\,[R(s, a) + \gamma V^{(k)}(s')]$$

- Trong `src/value_iteration.py`:
  - `value_iteration(model, gamma=0.99, tol=1e-6)`: khởi tạo mảng `V` độ dài `n_states + 1` bằng `0` (phần tử cuối là state thất bại, luôn giữ bằng `0.0`). Ở mỗi vòng lặp gọi `q_values(model, V, gamma=gamma)`, cập nhật `V` theo `max` trên 2 hành động, ghi nhận mức thay đổi lớn nhất `delta` vào `deltas`, dừng khi `delta < tol`. Sau khi hội tụ, lấy `policy = argmax(Q, axis=1)` kiểu số nguyên (`0`/`1`) và trả về `(policy, V, info)` với `info = {"iters", "sec", "deltas"}`.
  - `plot_convergence(info, path, tol=1e-6)`: vẽ biểu đồ đường `deltas` theo số vòng lặp (trục dọc thang log), kèm đường ngang nét đứt tại `tol`.
  - Khi chạy `python src/value_iteration.py`: thu dữ liệu `10.000 episodes`, `seed = 0`, rời rạc hóa `10 bins`, chạy Value Iteration (`gamma = 0.99`, `tol = 1e-6`) và lưu biểu đồ vào `results/vi_convergence.png`.
- Trong `tests/test_value_iteration.py`:
  - Tự tạo MDP 2 state (`(0,0)->1, R=1`, `(0,1)->0, R=1`, `(1,0)->fail(2), R=0`, `(1,1)->1, R=2`) để tính tay nghiệm chính xác:
    - Với `gamma = 0.5`: `V* = [3.0, 4.0, 0.0]`, `policy* = [0, 1]`.
    - Với `gamma = 0.99`: `V* = [199.0, 200.0, 0.0]`, `policy* = [0, 1]` (kiểm tra trường hợp vòng lặp reward dương cho giá trị lớn).
  - Kiểm tra `V` của state thất bại luôn bằng `0`, `len(info["deltas"]) == info["iters"]` và `info["deltas"][-1] < tol`.

## Kết quả

- **Kiểm thử:** `python -m pytest` trong thư mục `Lab1/` đạt **49/49 test** (gồm **2/2 test** trong `tests/test_value_iteration.py`).
- **Chạy trên model thật** (`python src/value_iteration.py` với `bins = 10`, `episodes = 10.000`, `seed = 0`, `gamma = 0.99`, `tol = 1e-6`):
  - Số vòng lặp hội tụ (`iters`): **1376** (khớp với ước lượng lý thuyết $0.99^{1375} \approx 9.96 \times 10^{-7} < 10^{-6}$).
  - Thời gian chạy (`sec`): **1.0574 s**.
  - Giá trị trạng thái lớn nhất (`V_max`): **100.00** (bằng $\frac{1}{1 - 0.99} = 100$ khi xuất hiện vòng lặp sống nhận reward `+1` liên tục trong model ước lượng).

![Biểu đồ hội tụ Value Iteration](../results/vi_convergence.png)

Trên thang log, `delta` giảm tuyến tính (tương ứng giảm theo cấp số nhân với hệ số $\gamma = 0.99$) qua từng vòng lặp và cắt xuống dưới ngưỡng `tol = 1e-6` ở vòng thứ 1376.

## Trả lời câu hỏi

### 1. Phương pháp nào hội tụ nhanh hơn, VI hay PI?

Tùy theo tiêu chí đo tốc độ hội tụ. So sánh bằng số liệu đo trên cùng máy từ báo cáo 09 (`bins = 10`, `episodes = 10.000`, `seed = 0`, `gamma = 0.99`, `tol = 1e-6`, 8 lần chạy xen kẽ):

| Tiêu chí | Value Iteration (VI) | Policy Iteration (PI) | Nhanh hơn |
| --- | ---: | ---: | --- |
| Số vòng lặp ngoài (`iters`, ổn định) | 1.376 | 9 | **PI** (ít hơn ~153 lần) |
| Tổng số lượt quét (`sweeps`, ổn định) | 1.376 | 9.061 | **VI** (ít hơn ~6,59 lần) |
| Thời gian trung vị (8 lần xen kẽ) | 0,3207 s | 0,2240 s | **PI** (nhanh hơn ~30%) |
| Khoảng thời gian (`min–max`, 8 lần) | 0,3139–0,3281 s | 0,2206–0,2398 s | **PI** |

*(Lưu ý: không so trực tiếp thời gian của PI với mốc `1.0574 s` ở mục Kết quả vì khác máy; phải dùng cặp số đo cùng máy `0,3207 s` vs `0,2240 s` ở báo cáo 09.)*

**Giải thích lý do:**

- **Số vòng lặp ngoài (`iters`) — PI nhanh hơn áp đảo (`9` vs `1.376`):**
  - VI cập nhật $V$ từng bước theo toán tử Bellman tối ưu; với $\gamma = 0.99$ và chu trình sống nhận reward `+1` liên tục, độ lệch giảm theo $\delta_k \approx 0.99^{k-1}$, nên bắt buộc cần $k \approx \frac{\ln(10^{-6})}{\ln(0.99)} + 1 \approx 1.376$ vòng mới đạt `< 1e-6`.
  - PI đánh giá đầy đủ $V^{\pi}$ của policy hiện tại rồi mới cải thiện $\pi' = \arg\max_a Q^{\pi}(s,a)$, nhờ đó mỗi bước nhảy trực tiếp sang policy tốt hơn (tăng đơn điệu trên tập hữu hạn policy) nên chỉ cần **9** vòng cải thiện là dừng.
- **Tổng số lượt quét (`sweeps`, ổn định giữa các máy) — VI ít hơn (`1.376` vs `9.061`):**
  - Vì Policy Evaluation trong `src/policy_iteration.py` dùng đánh giá lặp tới cùng ngưỡng `tol = 1e-6` với $\gamma = 0.99$. Dù đã dùng warm-start (giữ lại `V` từ vòng trước), khi policy đổi ở nhiều trạng thái, mỗi vòng đánh giá vẫn cần hàng trăm đến hơn nghìn lượt quét; cộng dồn 9 vòng ra **9.061** lượt quét.
  - VI chỉ chạy đúng một quá trình co $0.99^k$ từ $V = 0$ tới $V^*$ (gộp luôn phép `max` ở mỗi bước), nên tổng lượt quét đúng bằng **1.376**.
- **Thời gian chạy thực tế — PI nhanh hơn ~30% (`0,2240 s` vs `0,3207 s`) dù quét nhiều gấp 6,59 lần:**
  - Mỗi vòng của VI đều gọi `q_values()` trên **cả 2 hành động** (`n_states * 2 = 20.000` ô, toàn bộ cạnh `model.P_sa`) rồi lấy `np.max` trên mảng 2D — lặp lại **1.376** lần.
  - Mỗi lượt quét Policy Evaluation của PI chỉ xử lý **1 hành động cố định** `policy[s]` đã lọc sẵn (~một nửa số cạnh, mảng 1D `10.000` phần tử) bằng `np.bincount`, không tính `Q` hay `max`; hàm `q_values()` chỉ gọi đúng **9** lần ở bước cải thiện policy. Vì mỗi lượt quét của PI nhẹ hơn nhiều lần nên tổng thời gian vẫn nhỏ hơn. Tuy nhiên, thời gian thực tế phụ thuộc phần cứng và cách cài đặt nên không kết luận PI luôn nhanh hơn trên mọi máy.

**Kết luận:** Cả hai hội tụ về cùng nghiệm tối ưu (`V_max = 100,00`, `max |V_vi - V_pi| = 9,863e-05`, trùng khớp policy **99,76%** trên 10.000 state và **96,47%** trên 680 state đã quan sát). **PI** hội tụ nhanh hơn theo số vòng lặp ngoài và thời gian chạy thực tế trong lần đo này, còn **VI** hội tụ với ít tổng số lượt quét hơn.

### 2. Dynamic Programming có cần environment model không?

**Có.** Dynamic Programming tính giá trị tối ưu dựa trên phương trình Bellman, đòi hỏi biết trước phân phối xác suất chuyển trạng thái $P(s' \mid s, a)$ và hàm phần thưởng $R(s, a)$ để tính giá trị kỳ vọng cho mọi hành động ở từng trạng thái. Trong bài toán này, Value Iteration dùng model ước lượng $(\hat{P}, \hat{R})$ từ `src/model.py`.

### 3. Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?

Vì môi trường `CartPole-v1` là mô phỏng liên tục không cung cấp sẵn bảng xác suất chuyển trạng thái và reward dạng MDP rời rạc cho thuật toán DP. Để áp dụng Value Iteration (hoặc Policy Iteration), cần thu thập các transitions mẫu bằng tương tác với môi trường, rời rạc hóa state, rồi ước lượng xác suất chuyển $\hat{P}(s' \mid s, a)$ và reward trung bình $\hat{R}(s, a)$ từ tần suất quan sát.

## Giới hạn

- Giá trị `V_max = 100.00` là giá trị trên **model rời rạc hóa ước lượng** (có thể xuất hiện chu trình sống không chuyển về state thất bại do rời rạc hóa hoặc thiếu mẫu); chưa khẳng định được hiệu quả của `policy` khi chạy trên `CartPole-v1` thật (sẽ đánh giá ở lượt 7).
- Độ chính xác của `policy` bị giới hạn bởi chất lượng model của lượt 4 (mất thông tin do rời rạc hóa và Random Agent khó khám phá các vùng trạng thái ít gặp).
- Các cặp `(s, a)` chưa từng quan sát có `Q = 0`; state chưa từng quan sát cả hai hành động mặc định chọn action `0`.
- Số liệu so sánh VI và PI mới đo trên 1 cấu hình, 1 seed (`10 bins`, `10.000 episodes`, `seed = 0`) từ báo cáo 09; đánh giá trên lưới 60 cấu hình và 5 seed được thực hiện ở báo cáo 10.
