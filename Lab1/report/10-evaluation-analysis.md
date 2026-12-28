# 10. Đánh giá và phân tích — Phạm Hải Đăng

## Cách làm
- `evaluate` chạy policy trên `CartPole-v1` thật: mỗi bước rời rạc hóa observation rồi chọn `policy[state]`. Episode thứ `ep` dùng `seed=1000000 + ep`, không trùng seed thu samples.
- `main.py` chạy Random Agent (5 seed, mỗi seed 100 episodes) và Value Iteration cho 3 mức bins (5, 10, 15) × 4 mức samples (100, 500, 1.000, 10.000) × 5 seed.
- VI và PI được so ở 10 bins, 10.000 episodes. Hai thuật toán dùng chung một model ở mỗi seed, mỗi policy đánh giá 100 episodes.

## Kết quả
Số liệu tổng hợp từ `results/results.json` (mỗi phương pháp đánh giá 5 seed × 100 episodes = 500 episodes trên `CartPole-v1`; VI và PI chạy ở cấu hình 10 bins, 10.000 episodes):

| Phương pháp | Reward trung bình | Độ lệch chuẩn | Số vòng lặp | Thời gian (giây) |
| --- | --- | --- | --- | --- |
| Random | 21,66 | 10,92 | không áp dụng | không áp dụng |
| Value Iteration | 189,81 | 57,27 *(giữa 5 seed: 5,55)* | 1.376 | 0,419 ± 0,049 |
| Policy Iteration | 187,20 | 56,98 *(giữa 5 seed: 6,86)* | 8,4 *(8.485,4 lượt quét đánh giá)* | 0,320 ± 0,048 |

*(Min–max reward: Random 9–72, VI 95–500, PI 101–500. Trên `MountainCar-v0`, Random Agent đạt trung bình -200,00 ± 0,00 ở mọi episode.)*

![So sánh reward giữa Random, VI và PI trên CartPole-v1](../results/reward_comparison.png)

Trên lưới cấu hình `bins × samples` (trung bình 5 seed của VI): ở 10.000 episodes, mức **10 bins** cho reward cao nhất (**189,81 ± 5,55**), cao hơn 5 bins (**136,83 ± 32,93**) và 15 bins (**161,87 ± 12,96**).

## Trả lời câu hỏi

### So sánh Policy từ DP với Random Agent
- **Reward trung bình:** Policy từ DP vượt trội hoàn toàn so với Random Agent. VI đạt **189,81** (gấp ~8,76 lần Random) và PI đạt **187,20** (gấp ~8,64 lần Random), so với chỉ **21,66** của Random Agent. Ngay cả episode thấp nhất của VI (95) và PI (101) vẫn cao hơn episode cao nhất của Random (72). Kết quả VI và PI gần như ngang nhau vì hai thuật toán đều giải cùng một MDP với cùng ngưỡng `tol = 1e-6`.
- **Tốc độ hội tụ:** Random Agent không học nên không có khái niệm hội tụ. Với DP, VI cần đúng **1.376 vòng lặp** (0,419 s) để hội tụ trên cả 5 seed; PI chỉ cần **8–9 vòng cải thiện policy** (nhưng thực hiện trung bình 8.485,4 lượt quét đánh giá) và chạy xong trong **0,320 s**. Nhìn theo `grid`, với 10 bins thì reward tăng mạnh khi tăng số mẫu thu từ 100 episodes (**80,85**) lên 500 (**153,92**) và 10.000 episodes (**189,81**).
- **Độ ổn định:** Xét theo độ lệch chuẩn tuyệt đối giữa các episode, Random thấp hơn (10,92 so với ~57 của VI/PI) chỉ vì reward của Random luôn kẹt ở mức rất thấp (9–72). Nếu xét hệ số biến thiên (std/mean) thì DP ổn định hơn nhiều (**~0,30** ở VI và PI so với **~0,50** ở Random). Giữa các seed, kết quả của DP cũng rất ổn định ở cấu hình 10 bins, 10.000 episodes (độ lệch chuẩn trung bình seed chỉ **5,55** với VI và **6,86** với PI).

### 1. State space rất lớn (ví dụ 100.000 trạng thái) thì DP còn khả thi không?
Vẫn khả thi nếu có model và chuyển trạng thái thưa: 100.000 trạng thái với 2 action chỉ là 200.000 giá trị Q mỗi lượt quét. Khó khăn là ma trận P đầy đủ (100.000 × 2 × 100.000) quá lớn nên phải lưu thưa, và cần rất nhiều samples để mỗi cặp (s, a) được thấy đủ. Khi số chiều tăng, số trạng thái tăng theo cấp số mũ (bins^d) nên DP dạng bảng sẽ không còn khả thi.

### 2. Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?
DP dạng bảng cần duyệt hết các trạng thái và lưu V cho từng trạng thái, còn không gian liên tục có vô hạn trạng thái. Tổng theo s' cũng trở thành tích phân. Vì vậy phải rời rạc hóa (mất độ chính xác) hoặc dùng hàm xấp xỉ.

### 3. Ưu và nhược điểm lớn nhất của model-based DP
- Ưu điểm: khi đã có model thì tính được policy mà không cần tương tác thêm; nếu model đúng và gamma < 1 thì hội tụ tới policy tối ưu của MDP đó.
- Nhược điểm: phụ thuộc vào model. Model ước lượng từ ít samples hoặc rời rạc hóa thô thì policy tối ưu trên model có thể kém trên môi trường thật.

## Giới hạn
- So sánh VI với PI mới làm ở một cấu hình (10 bins, 10.000 episodes).
- Samples chỉ thu bằng Random Agent nên nhiều vùng trạng thái có thể chưa được thấy.
