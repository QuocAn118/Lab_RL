# 10. Đánh giá và phân tích — Phạm Hải Đăng

## Cách làm
- `evaluate` chạy policy trên `CartPole-v1` thật: mỗi bước rời rạc hóa observation rồi chọn `policy[state]`. Episode thứ `ep` dùng `seed=1000000 + ep`, không trùng seed thu samples.
- `main.py` chạy Random Agent (5 seed, mỗi seed 100 episodes) và Value Iteration cho 3 mức bins (5, 10, 15) × 4 mức samples (100, 500, 1.000, 10.000) × 5 seed.
- VI và PI được so ở 10 bins, 10.000 episodes. Hai thuật toán dùng chung một model ở mỗi seed, mỗi policy đánh giá 100 episodes.

## Kết quả
Chưa đo. Số liệu và biểu đồ `results/reward_comparison.png` sẽ điền sau khi chạy `python src/main.py`.

| Phương pháp | Reward trung bình | Độ lệch chuẩn | Số vòng lặp | Thời gian (giây) |
| --- | --- | --- | --- | --- |
| Random | chưa đo | chưa đo | không áp dụng | không áp dụng |
| Value Iteration | chưa đo | chưa đo | chưa đo | chưa đo |
| Policy Iteration | chưa đo | chưa đo | chưa đo | chưa đo |

## Trả lời câu hỏi

### So sánh Policy từ DP với Random Agent
Chưa kết luận vì chưa đo. Cần so ba ý: reward trung bình, tốc độ hội tụ (Random Agent không học nên không có hội tụ) và độ ổn định (độ lệch chuẩn của reward).

### 1. State space rất lớn (ví dụ 100.000 trạng thái) thì DP còn khả thi không?
Vẫn khả thi nếu có model và chuyển trạng thái thưa: 100.000 trạng thái với 2 action chỉ là 200.000 giá trị Q mỗi lượt quét. Khó khăn là ma trận P đầy đủ (100.000 × 2 × 100.000) quá lớn nên phải lưu thưa, và cần rất nhiều samples để mỗi cặp (s, a) được thấy đủ. Khi số chiều tăng, số trạng thái tăng theo cấp số mũ (bins^d) nên DP dạng bảng sẽ không còn khả thi.

### 2. Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?
DP dạng bảng cần duyệt hết các trạng thái và lưu V cho từng trạng thái, còn không gian liên tục có vô hạn trạng thái. Tổng theo s' cũng trở thành tích phân. Vì vậy phải rời rạc hóa (mất độ chính xác) hoặc dùng hàm xấp xỉ.

### 3. Ưu và nhược điểm lớn nhất của model-based DP
- Ưu điểm: khi đã có model thì tính được policy mà không cần tương tác thêm; nếu model đúng và gamma < 1 thì hội tụ tới policy tối ưu của MDP đó.
- Nhược điểm: phụ thuộc vào model. Model ước lượng từ ít samples hoặc rời rạc hóa thô thì policy tối ưu trên model có thể kém trên môi trường thật.

## Giới hạn
- Chưa chạy trên Gymnasium thật nên chưa có số liệu.
- So sánh VI với PI mới làm ở một cấu hình (10 bins, 10.000 episodes).
- Samples chỉ thu bằng Random Agent nên nhiều vùng trạng thái có thể chưa được thấy.
