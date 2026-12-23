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

Biểu đồ và kết quả thực nghiệm chính thức sẽ được bổ sung sau lượt 7.

## Trả lời câu hỏi

### 1. Cần bao nhiêu samples để ước lượng tốt?

Số lượng samples cần thiết phụ thuộc vào kích thước không gian trạng thái, mức độ bao phủ các cặp trạng thái – hành động và sự ổn định của xác suất ước lượng.

Khi tăng số lượng episodes, mô hình có cơ hội quan sát nhiều transitions hơn. Tuy nhiên, không thể khẳng định một số lượng samples cụ thể là đủ nếu chưa đánh giá thực nghiệm.

Kết luận định lượng sẽ được bổ sung sau lượt 7 với các mức 100, 500, 1.000 và 10.000 episodes.

### 2. Model ước lượng có chính xác không?

Mô hình là một xấp xỉ của môi trường thực tế. Độ chính xác phụ thuộc vào số lượng samples, cách rời rạc hóa và khả năng khám phá của Random Agent.

Những cặp trạng thái – hành động ít được quan sát có thể có xác suất ước lượng chưa ổn định. Chất lượng mô hình cần được đánh giá thêm thông qua hiệu quả của policy trên môi trường thực tế sau lượt 7.

## Giới hạn

- Random Agent không đảm bảo khám phá toàn bộ không gian trạng thái.
- Quá trình rời rạc hóa làm mất một phần thông tin của trạng thái liên tục.
- Các cặp trạng thái – hành động chưa được quan sát có giá trị Q mặc định bằng 0.
- Chưa có kết quả thí nghiệm đầy đủ để đánh giá ảnh hưởng của số lượng samples.