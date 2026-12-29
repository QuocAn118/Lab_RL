# 07. Transition Model — Huỳnh Công Xuân Bảo

## Cách làm

Sử dụng Random Agent tương tác với môi trường CartPole-v1 để thu thập các bộ dữ liệu chuyển trạng thái gồm trạng thái hiện tại, hành động, phần thưởng, trạng thái kế tiếp, điều kiện kết thúc và chỉ số episode.

Sử dụng hàm `discretize()` từ phần rời rạc hóa của Nguyễn Thanh Bình để chuyển observation liên tục thành các trạng thái rời rạc.

Xác suất chuyển trạng thái được ước lượng dựa trên tần suất xuất hiện của từng bộ (s, a, s'). Phần thưởng được ước lượng bằng trung bình các reward quan sát được tại mỗi cặp trạng thái – hành động.

Các transition có `terminated=True` được chuyển về trạng thái thất bại. Trường hợp `truncated=True` không được xem là thất bại.

Mô hình sử dụng biểu diễn thưa để tiết kiệm bộ nhớ. Hàm `q_values()` được xây dựng nhằm hỗ trợ Value Iteration và Policy Iteration.

## Kết quả

Đã triển khai bốn hàm:

- `collect_transitions()`: Thu thập dữ liệu.
- `build_model()`: Ước lượng mô hình MDP.
- `q_values()`: Tính giá trị Q.
- `plot_reward_by_samples()`: Trực quan hóa ảnh hưởng của số lượng samples.

Các bài kiểm thử đã đạt yêu cầu, bao gồm kiểm tra tính tái lập theo seed, tổng xác suất chuyển trạng thái, reward trung bình, trạng thái thất bại và giá trị Q trên dữ liệu tự tạo.

### Ảnh hưởng của số lượng samples đến chất lượng model

Thí nghiệm được thực hiện trên môi trường CartPole-v1,
cố định 10 bins trên mỗi chiều trạng thái và thay đổi
số episodes thu thập mẫu lần lượt là 100, 500, 1.000
và 10.000 episodes.

Mỗi cấu hình được thực nghiệm trên 5 seed. Giá trị
Mean ± Std thể hiện trung bình và độ lệch chuẩn
của kết quả giữa các seed.

![Reward theo số lượng episodes](../results/reward_by_samples.png)

*Hình: Reward trung bình và độ bao phủ các cặp
trạng thái – hành động theo số episodes thu mẫu.*

| Episodes | Transitions trung bình | Reward (Mean ± Std) | Độ bao phủ (%) |
| ---: | ---: | ---: | ---: |
| 100 | 2.207,6 | 80,846 ± 12,043 | 1,432 ± 0,097 |
| 500 | 11.175,4 | 153,922 ± 10,159 | 2,209 ± 0,092 |
| 1.000 | 22.526,4 | 152,696 ± 13,952 | 2,737 ± 0,114 |
| 10.000 | 222.548,6 | 189,812 ± 5,554 | 5,742 ± 0,160 |

### Nhận xét kết quả

- Khi tăng từ 100 lên 500 episodes, reward trung bình
  tăng từ 80,846 lên 153,922, tương đương khoảng 90,4%.
  Điều này cho thấy hiệu quả rõ rệt của việc bổ sung samples.

- Tại 1.000 episodes, reward giảm nhẹ xuống 152,696
  mặc dù độ bao phủ tăng lên 2,737%. Kết quả cho thấy
  tăng số lượng samples không bảo đảm reward luôn tăng.

- Cấu hình 10.000 episodes đạt reward trung bình cao nhất
  là 189,812 và độ lệch chuẩn thấp nhất là 5,554,
  cho thấy kết quả ổn định hơn giữa các seed.

- Độ bao phủ tăng từ 1,432% lên 5,742% khi tăng số
  episodes từ 100 lên 10.000.

Nhìn chung, việc tăng lượng samples giúp mở rộng độ
bao phủ và cải thiện hiệu quả policy. Tuy nhiên,
chất lượng model còn phụ thuộc vào sự phân bố
của dữ liệu thu thập được.
## Trả lời câu hỏi

### 1. Cần bao nhiêu samples để ước lượng tốt?

Dựa trên kết quả thực nghiệm, 500 episodes với khoảng
11.175 transitions trung bình đã cải thiện đáng kể
reward so với cấu hình 100 episodes.

Trong các cấu hình được khảo sát, 10.000 episodes
với khoảng 222.549 transitions trung bình mang lại
kết quả tốt nhất, đạt reward trung bình 189,812
và độ lệch chuẩn 5,554.

Nếu ưu tiên hiệu quả và tiết kiệm chi phí thu thập
dữ liệu, 500 episodes là một lựa chọn phù hợp.
Nếu ưu tiên reward và độ ổn định, 10.000 episodes
là cấu hình tốt nhất trong phạm vi thí nghiệm.

Tuy nhiên, chưa thể khẳng định 10.000 episodes là
số lượng mẫu tối ưu tuyệt đối vì chưa khảo sát
các mức episodes lớn hơn.

### 2. Model ước lượng có chính xác không?

Model ước lượng có khả năng hỗ trợ xây dựng policy
hiệu quả nhưng chưa thể coi là hoàn toàn chính xác.

Với 10 bins, không gian trạng thái gồm 10.000 trạng
thái thường và 20.000 cặp trạng thái – hành động.

Ngay cả khi thu thập 10.000 episodes, độ bao phủ
trung bình chỉ đạt 5,742%, nghĩa là khoảng 94,258%
các cặp trạng thái – hành động trong lưới chưa
được quan sát.

Nguyên nhân chính gồm:

- Random Agent không khám phá đồng đều không gian
  trạng thái.
- Rời rạc hóa làm mất một phần thông tin của
  trạng thái liên tục.
- Những cặp trạng thái – hành động chưa được quan sát
  không có đủ samples để ước lượng xác suất chuyển.

Mặc dù reward đạt 189,812 ở cấu hình tốt nhất,
kết quả này chỉ phản ánh hiệu quả của policy được
xây dựng từ model, không trực tiếp chứng minh
độ chính xác của xác suất chuyển trạng thái.

## Giới hạn

- Random Agent không đảm bảo khám phá toàn bộ không gian trạng thái.
- Quá trình rời rạc hóa làm mất một phần thông tin của trạng thái liên tục.
- Các cặp trạng thái – hành động chưa được quan sát có giá trị Q mặc định bằng 0.
- Chưa có kết quả thí nghiệm đầy đủ để đánh giá ảnh hưởng của số lượng samples.