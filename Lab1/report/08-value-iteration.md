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
  - Số vòng lặp hội tụ (`iters`): **1376** (khớp với ước lượng lý thuyết $0.99^{1376} \approx 9.96 \times 10^{-7} < 10^{-6}$).
  - Thời gian chạy (`sec`): **1.0574 s**.
  - Giá trị trạng thái lớn nhất (`V_max`): **100.00** (bằng $\frac{1}{1 - 0.99} = 100$ khi xuất hiện vòng lặp sống nhận reward `+1` liên tục trong model ước lượng).

![Biểu đồ hội tụ Value Iteration](../results/vi_convergence.png)

Trên thang log, `delta` giảm tuyến tính (tương ứng giảm theo cấp số nhân với hệ số $\gamma = 0.99$) qua từng vòng lặp và cắt xuống dưới ngưỡng `tol = 1e-6` ở vòng thứ 1376.

## Trả lời câu hỏi

### 1. Phương pháp nào hội tụ nhanh hơn, VI hay PI?

**Chờ lượt 6 (chưa có Policy Iteration).** Câu hỏi này sẽ được trả lời bằng số liệu chạy thật sau khi hoàn thành và gộp `src/policy_iteration.py` (hiện mới có số liệu của Value Iteration: `1376` vòng, `1.0574 s` trên cấu hình `10 bins`, `10.000 episodes`, `seed = 0`).

### 2. Dynamic Programming có cần environment model không?

**Có.** Dynamic Programming tính giá trị tối ưu dựa trên phương trình Bellman, đòi hỏi biết trước phân phối xác suất chuyển trạng thái $P(s' \mid s, a)$ và hàm phần thưởng $R(s, a)$ để tính giá trị kỳ vọng cho mọi hành động ở từng trạng thái. Trong bài toán này, Value Iteration dùng model ước lượng $(\hat{P}, \hat{R})$ từ `src/model.py`.

### 3. Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?

Vì môi trường `CartPole-v1` là mô phỏng liên tục không cung cấp sẵn bảng xác suất chuyển trạng thái và reward dạng MDP rời rạc cho thuật toán DP. Để áp dụng Value Iteration (hoặc Policy Iteration), cần thu thập các transitions mẫu bằng tương tác với môi trường, rời rạc hóa state, rồi ước lượng xác suất chuyển $\hat{P}(s' \mid s, a)$ và reward trung bình $\hat{R}(s, a)$ từ tần suất quan sát.

## Giới hạn

- Giá trị `V_max = 100.00` là giá trị trên **model rời rạc hóa ước lượng** (có thể xuất hiện chu trình sống không chuyển về state thất bại do rời rạc hóa hoặc thiếu mẫu); chưa khẳng định được hiệu quả của `policy` khi chạy trên `CartPole-v1` thật (sẽ đánh giá ở lượt 7).
- Độ chính xác của `policy` bị giới hạn bởi chất lượng model của lượt 4 (mất thông tin do rời rạc hóa và Random Agent khó khám phá các vùng trạng thái ít gặp).
- Các cặp `(s, a)` chưa từng quan sát có `Q = 0`; state chưa từng quan sát cả hai hành động mặc định chọn action `0`.
- Chưa có số liệu Policy Iteration (lượt 6) và chưa chạy lưới 60 cấu hình (lượt 7).
