# 10. Độ an toàn và chạy toàn bộ — Nguyễn Hoàng Đăng

## Cách làm
- **`src/safety.py`:** viết hai hàm dùng chung:
  - `fall_rates(history, last)`: tính tỉ lệ rơi hố trên toàn bộ quá trình huấn luyện (`"all"`) và trên `last` episode cuối (`"last"`). Kiểm tra hợp lệ `history["fell"]` (mảng 1D không rỗng) và `last` (số nguyên trong `[1, len(fell)]`, loại `bool`/`np.bool_`, sai thì báo `ValueError`).
  - `plot_safety(rates, path)`: vẽ biểu đồ cột nhóm kèm thanh độ lệch chuẩn (`ddof=0`) qua 5 seed cho 3 giai đoạn: **Train (all)**, **Train (last 1000)** và **Eval (ε = 0)**.
- **`src/main.py`:** chạy toàn bộ pipeline thí nghiệm của Lab 2 trong một lần gọi `python src/main.py` (toàn bộ lời gọi đặt trong `if __name__ == "__main__":` để `ProcessPoolExecutor` an toàn trên Windows):
  1. Gọi `decay_experiment.run_decay(DECAYS, SEEDS)` **một lần** (30 lần chạy trên `4x4`, `is_slippery=True`), tái sử dụng lát cắt `EPS_DECAY = 0.9995` cho so sánh chính, learning curve, so sánh map (phần `4x4`) và phân tích độ an toàn — không train lại.
  2. Gọi `evaluate.run_many` cho map `8x8` (2 thuật toán × 5 seed ở `EPS_DECAY = 0.9995`).
  3. Gọi `evaluate.run_one` cho `4x4`, `is_slippery=False`, `seed = 0` với cả hai thuật toán để kiểm chứng đường ngắn nhất.
  4. Tính `fall_rates(history, last=1000)` cho toàn bộ 42 lần chạy, vẽ lại đủ **7 biểu đồ (10 file PNG)** và ghi `results/results.json` (chỉ lưu các chỉ số tóm tắt, không lưu `Q` và `history`).

Siêu tham số lấy từ `src/config.py`: `ALPHA = 0.1`, `GAMMA = 0.99`, `EPS_START = 1.0`, `EPS_END = 0.01`, `EPS_DECAY = 0.9995`, `DECAYS = (0.99, 0.9995, 0.9999)`, `EPISODES = 20_000`, `SEEDS = (0, 1, 2, 3, 4)`, `EVAL_EPISODES = 1_000`, `WINDOW = 500`, `SAFETY_LAST = 1_000`.

Chạy lại trong thư mục `Lab2/`:

```bash
python -m pytest
python src/main.py
```

## Kết quả

### 1. Độ an toàn trên map 4x4 (cấu hình chính `decay = 0.9995`, 5 seed)

![Tỉ lệ rơi hố khi huấn luyện và khi đánh giá trên map 4x4](../results/safety.png)

| Thuật toán | Train (all, 20.000 ep) | Train (last 1.000 ep) | Eval (ε = 0, 1.000 ep/seed) | Tỉ lệ thắng (Eval) | Hết giờ (Eval) | Số bước TB (Eval) |
| --- | --- | --- | --- | --- | --- | --- |
| Q-learning | 39,47% ± 0,35% | 22,70% ± 1,24% | 15,44% ± 0,68% | 74,58% ± 1,14% | 9,98% ± 0,72% | 44,50 ± 1,12 |
| SARSA | 40,30% ± 0,72% | 23,60% ± 2,11% | 15,56% ± 0,38% | 74,32% ± 0,90% | 10,12% ± 0,81% | 44,83 ± 0,82 |

*(Chi tiết từng seed 0–4 cho `eval fall` trên 4x4: Q-learning `[15,8%; 14,9%; 16,6%; 14,8%; 15,1%]`; SARSA `[15,8%; 14,9%; 16,0%; 15,7%; 15,4%]`. Mức trần lý thuyết 4x4: **74,42%**.)*

Ở cả ba giai đoạn đo trên map `4x4`, tỉ lệ rơi hố giảm mạnh từ lúc còn khám phá nhiều (**~40%** trên cả quá trình train) xuống **~23%** ở 1.000 episode cuối (khi ε = 0,01) và còn **~15,5%** khi đánh giá thuần khai thác (ε = 0). Tuy nhiên, **chênh lệch giữa Q-learning và SARSA rất nhỏ**: khi đánh giá chỉ là **0,12 điểm phần trăm** (`15,44%` so với `15,56%`), nhỏ hơn độ lệch chuẩn của cả hai thuật toán (`0,68%` và `0,38%`).

### 2. Đối chiếu nhanh với map 8x8 và kiểm chứng không trơn

| Thí nghiệm | Thuật toán | Train (all) | Train (last 1.000) | Rơi hố (Eval) | Thắng (Eval) | Hết giờ (Eval) | Số bước TB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8x8 trơn (`decay = 0.9995`, trần 91,32%) | Q-learning | 33,41% ± 1,80% | 14,78% ± 1,36% | 11,32% ± 2,66% | 84,16% ± 2,04% | 4,52% ± 0,66% | 89,28 ± 2,75 |
| 8x8 trơn (`decay = 0.9995`, trần 91,32%) | SARSA | 32,24% ± 1,06% | 13,80% ± 2,22% | 7,42% ± 2,78% | 87,04% ± 1,57% | 5,54% ± 1,39% | 92,24 ± 4,27 |
| 4x4 không trơn (`seed = 0`) | Q-learning | 11,96% | 1,40% | 0,00% | 100,00% | 0,00% | **6,00** |
| 4x4 không trơn (`seed = 0`) | SARSA | 12,05% | 1,40% | 0,00% | 100,00% | 0,00% | **6,00** |

Trên cả hai lần chạy `4x4` không trơn (`is_slippery=False`, `seed = 0`), cả Q-learning lẫn SARSA đều thắng **100,00%** với đúng **6,00 bước** (đường ngắn nhất từ `START` tới `GOAL`), xác nhận cả hai cài đặt đều đúng.

### 3. Ảnh policy SARSA và map 8x8 xuất từ `main.py`

![Policy SARSA trên map 4x4](../results/policy_sarsa.png)

![Policy Q-learning trên map 8x8](../results/policy_q_learning_8x8.png)

![Policy SARSA trên map 8x8](../results/policy_sarsa_8x8.png)

*(Các biểu đồ còn lại gồm `epsilon_schedules.png`, `q_convergence.png`, `policy_q_learning.png`, `learning_curve.png`, `epsilon_decay.png` và `map_comparison.png` cũng được `main.py` tạo lại đồng bộ từ cùng một lần chạy với `results/results.json`.)*

## Trả lời câu hỏi

### 1. Vì sao SARSA thường "an toàn" hơn Q-learning? (Bài 2)

Cần **tách rõ hai phần**: lý thuyết và số liệu thực nghiệm đo được.

**Về mặt lý thuyết:**
- **SARSA (on-policy)** cập nhật theo chính hành động $a'$ mà agent sẽ thực sự thực hiện dưới policy ε-greedy:
  $$Q(s,a) \leftarrow Q(s,a) + \alpha \big[r + \gamma Q(s',a') - Q(s,a)\big]$$
  Vì $a'$ có thể là bước khám phá ngẫu nhiên dẫn thẳng vào hố, những ô nằm sát hố thường nhận target thấp hơn. Kết quả là giá trị $Q$ ở vùng gần hố bị hạ xuống và agent có xu hướng học **đường đi vòng xa hố hơn** (an toàn hơn khi vẫn còn khám phá).
- **Q-learning (off-policy)** cập nhật theo hành động tốt nhất lý tưởng $\max_{a'} Q(s', a')$:
  $$Q(s,a) \leftarrow Q(s,a) + \alpha \big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big]$$
  Target này giả định bước sau agent luôn đi tối ưu, bỏ qua rủi ro do khám phá ngẫu nhiên ở bước tiếp theo. Vì vậy Q-learning có thể ưa chuộng đường đi ngắn hơn nhưng sát hố hơn (kiểu bài toán *Cliff Walking* kinh điển).

**Về mặt số liệu đo được:**
- Trên **map `4x4`** (thí nghiệm chính), **số liệu KHÔNG cho thấy SARSA an toàn hơn Q-learning**: tỉ lệ rơi hố khi đánh giá của hai thuật toán gần như bằng nhau (`15,44% ± 0,68%` cho Q-learning so với `15,56% ± 0,38%` cho SARSA, lệch chỉ `0,12` điểm phần trăm); khi train SARSA thậm chí cao hơn rất nhẹ (`40,30%` so với `39,47%` cả quá trình; `23,60%` so với `22,70%` ở 1.000 episode cuối).
- **Lý do chính trên `FrozenLake`:**
  1. **Không phạt khi rơi hố:** trong `FrozenLake`, rơi hố chỉ nhận `reward = 0` và kết thúc episode (không bị phạt điểm âm lớn như `-100` ở *Cliff Walking*), nên mức độ chênh lệch giữa target của SARSA và Q-learning gần hố không đủ lớn để đổi chiến lược.
  2. **ε cuối rất nhỏ (`0,01`):** từ khoảng episode 9.200 trở đi, 99% thời gian agent chọn hành động tốt nhất, khiến `Q(s', a')` của SARSA và `max Q(s', ·)` của Q-learning gần như trùng nhau.
  3. **Mặt băng trơn (`is_slippery=True`) áp đảo rủi ro:** mỗi hành động chỉ đi đúng hướng với xác suất `1/3`, nên cả hai thuật toán đều phải học cách đi áp tường tránh hố; policy học được của hai thuật toán trên `4x4` rất giống nhau (như thấy trên `policy_q_learning.png` và `policy_sarsa.png`) và đều bám sát mức trần lý thuyết `74,42%`.
- **Ghi chú thêm trên `8x8`:** ở map lớn hơn này, số liệu cho thấy SARSA có tỉ lệ rơi hố khi đánh giá thấp hơn Q-learning (`7,42% ± 2,78%` so với `11,32% ± 2,66%`, lệch `3,90` điểm phần trăm), tuy nhiên độ lệch chuẩn giữa 5 seed còn khá lớn nên chỉ nên xem là tín hiệu ban đầu (cần thêm seed để khẳng định). Ở các mức decay khác trên `4x4`, SARSA rơi hố nhiều hơn và dao động mạnh giữa các seed. Với `0,9999`, ε vẫn còn khoảng 0,14 ở cuối quá trình train nên việc khám phá có thể ảnh hưởng trực tiếp tới target của SARSA. Với `0,99`, ε giảm rất sớm; kết quả xấu chủ yếu do seed 1 (rơi hố 73,8%), bốn seed còn lại chỉ 18,8–20,5% (xem thêm báo cáo `09`).

### 2. Câu 4 của đề: Trong môi trường rủi ro cao, thuật toán nào học an toàn hơn? Vì sao?

- **Về mặt nguyên lý (trả lời câu hỏi tổng quát):** trong môi trường rủi ro cao — đặc biệt khi lỗi gây **phạt âm lớn** và agent vẫn phải **khám phá trực tiếp trên môi trường thật** (on-line) — **SARSA học an toàn hơn Q-learning**. Vì SARSA là **on-policy**, nó tính cả xác suất bước khám phá trượt vào trạng thái nguy hiểm vào giá trị của ô kề cận, nên chủ động tránh xa vùng rủi ro trong suốt quá trình học lẫn khi vận hành nếu còn `ε > 0`.
- **Phân biệt hai mục tiêu sử dụng:**
  - Nếu ưu tiên **an toàn khi đang học hoặc môi trường có hình phạt nặng** (robot thật, điều khiển công nghiệp, tài chính, *Cliff Walking*): ưu tiên **SARSA** (hoặc các phương pháp an toàn hơn).
  - Nếu có thể **huấn luyện an toàn trong mô phỏng** rồi triển khai với chính sách greedy (`ε = 0`) nhằm tìm **policy tối ưu thuần túy**: **Q-learning** có lợi thế vì học trực tiếp giá trị của policy tối ưu mà không bị nhiễu bởi hành động khám phá.
- **Đối chiếu với `FrozenLake` 4x4 của bài lab:** trên chính môi trường này, vì rơi hố không bị phạt âm và `ε` giảm về `0,01`, lợi thế an toàn của SARSA không thể hiện rõ (cả hai đều rơi hố khoảng `15,5%` khi đánh giá và thắng khoảng `74,4%`). Do đó không nên lấy số liệu `4x4` của `FrozenLake` làm bằng chứng khẳng định SARSA luôn an toàn hơn trong thực tế.

## Giới hạn
- `safety.png` và bảng độ an toàn chính chỉ xét map `4x4` với `5 seed`, cố định `ALPHA = 0.1`, `GAMMA = 0.99`, `EPS_DECAY = 0.9995` và `last = 1000`.
- Trên `8x8`, dù SARSA có tỉ lệ rơi hố thấp hơn (`7,42%` so với `11,32%`), độ lệch chuẩn theo seed lớn (`~2,7%`) và mới chỉ có 5 seed nên chưa đủ kết luận thống kê mạnh.
- `FrozenLake` không có phần thưởng âm khi rơi hố nên chưa tái hiện rõ kịch bản "rủi ro cao" điển hình như *Cliff Walking*.
- `main.py` chỉ dùng 1 seed đại diện (`seed = 0`) để vẽ `q_convergence.png`, 4 ảnh `policy_*.png` và kiểm chứng `is_slippery=False`.
