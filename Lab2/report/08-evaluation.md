# 08. Đánh giá và learning curve — Huỳnh Công Xuân Bảo

## 1. Cách làm

Thực hiện đánh giá và so sánh hai thuật toán Q-learning và SARSA trên môi trường FrozenLake với `is_slippery=True`, sử dụng hai kích thước bản đồ 4x4 và 8x8.

Các siêu tham số được lấy từ `src/config.py`:

| Tham số | Giá trị |
| --- | ---: |
| Learning rate (alpha) | 0.1 |
| Discount factor (gamma) | 0.99 |
| Epsilon ban đầu | 1.0 |
| Epsilon tối thiểu | 0.01 |
| Epsilon decay | 0.9995 |
| Episode huấn luyện | 20.000 |
| Episode đánh giá | 1.000 |
| Seed | 0, 1, 2, 3, 4 |
| Cửa sổ trung bình trượt | 500 |

Tổng cộng thực hiện 20 thí nghiệm, tương ứng với 2 kích thước bản đồ, 2 thuật toán và 5 seed.

Quy trình thực hiện:

- Sử dụng `run_one` để huấn luyện từng thuật toán và đánh giá policy sau khi học.
- Sử dụng `run_many` kết hợp `ProcessPoolExecutor` để chạy song song các thí nghiệm.
- Khi đánh giá, sử dụng epsilon-greedy với epsilon = 0 và không cập nhật Q-table.
- Seed đánh giá bằng seed huấn luyện cộng 1000.
- Sử dụng quy hoạch động trên mô hình chuyển trạng thái của môi trường để tính mức trần xác suất thắng.
- Learning curve được tính bằng trung bình trượt 500 episode, sau đó lấy trung bình và độ lệch chuẩn qua 5 seed.

## 2. Kết quả

### 2.1. Mức trần lý thuyết

| Bản đồ | Số state | Số bước tối đa | Mức trần tỉ lệ thắng |
| --- | ---: | ---: | ---: |
| 4x4 | 16 | 100 | 74.42% |
| 8x8 | 64 | 200 | 91.32% |

Mức trần được tính bằng quy hoạch động hữu hạn trên mô hình chuyển trạng thái của FrozenLake, không cần huấn luyện agent.

### 2.2. Kết quả đánh giá trên map 4x4

Các giá trị được biểu diễn dưới dạng trung bình ± độ lệch chuẩn qua 5 seed.

| Chỉ số | Q-learning | SARSA |
| --- | ---: | ---: |
| Tỉ lệ thắng | 74.58% ± 1.14% | 74.32% ± 0.90% |
| Tỉ lệ rơi hố | 15.44% ± 0.68% | 15.56% ± 0.38% |
| Tỉ lệ hết giờ | 9.98% ± 0.72% | 10.12% ± 0.81% |
| Số bước trung bình | 44.50 ± 1.12 | 44.83 ± 0.82 |
| Tỉ lệ thắng 500 episode train cuối | 68.00% ± 1.21% | 67.64% ± 2.04% |

Cả hai thuật toán đều đạt yêu cầu tỉ lệ thắng trung bình từ 70% trở lên khi đánh giá trên map 4x4.

### 2.3. Learning curve trên map 4x4

![Learning curve của Q-learning và SARSA](../results/learning_curve.png)

*Hình 1. So sánh learning curve của Q-learning và SARSA trên FrozenLake 4x4.*

Ở giai đoạn đầu, tỉ lệ thắng của hai thuật toán còn thấp do agent chủ yếu khám phá môi trường.

Trong khoảng 2.000–6.000 episode, Q-learning có xu hướng đạt tỉ lệ thắng cao hơn SARSA một chút. Tuy nhiên, khoảng cách giữa hai đường không lớn và thường nằm trong vùng biến động giữa các seed.

Từ khoảng 8.000–10.000 episode, cả hai thuật toán dần ổn định, với tỉ lệ thắng khi huấn luyện dao động chủ yếu trong khoảng 65–71%.

### 2.4. Kết quả đánh giá trên map 8x8

| Chỉ số | Q-learning | SARSA |
| --- | ---: | ---: |
| Tỉ lệ thắng | 84.16% ± 2.04% | 87.04% ± 1.57% |
| Tỉ lệ rơi hố | 11.32% ± 2.66% | 7.42% ± 2.78% |
| Tỉ lệ hết giờ | 4.52% ± 0.66% | 5.54% ± 1.39% |
| Số bước trung bình | 89.28 ± 2.75 | 92.24 ± 4.27 |
| Tỉ lệ thắng 500 episode train cuối | 80.60% ± 1.60% | 82.00% ± 1.67% |

Trên map 8x8, SARSA đạt tỉ lệ thắng trung bình cao hơn Q-learning 2.88 điểm phần trăm và có tỉ lệ rơi hố thấp hơn.

### 2.5. So sánh hai kích thước bản đồ

![So sánh learning curve trên map 4x4 và 8x8](../results/map_comparison.png)

*Hình 2. So sánh learning curve và mức trần lý thuyết trên hai kích thước bản đồ.*

| Map | Thuật toán | Tỉ lệ thắng đánh giá | Mức trần | Khoảng cách đến mức trần (điểm phần trăm) |
| --- | --- | ---: | ---: | ---: |
| 4x4 | Q-learning | 74.58% | 74.42% | -0.16 |
| 4x4 | SARSA | 74.32% | 74.42% | 0.10 |
| 8x8 | Q-learning | 84.16% | 91.32% | 7.16 |
| 8x8 | SARSA | 87.04% | 91.32% | 4.28 |

Khoảng cách đến mức trần được tính bằng mức trần lý thuyết trừ tỉ lệ thắng thực tế khi đánh giá.

## 3. Trả lời câu hỏi

### Câu 1. So sánh tỉ lệ thắng, rơi hố và hết giờ của hai thuật toán trên map 4x4

Q-learning đạt tỉ lệ thắng trung bình 74.58%, trong khi SARSA đạt 74.32%.

Q-learning có tỉ lệ rơi hố và hết giờ thấp hơn SARSA lần lượt 0.12 và 0.14 điểm phần trăm.

Tuy nhiên, chênh lệch tỉ lệ thắng chỉ là 0.26 điểm phần trăm, nhỏ hơn độ lệch chuẩn qua các seed của cả hai thuật toán.

Do đó, chưa thấy khác biệt rõ ràng về hiệu quả đánh giá giữa Q-learning và SARSA trên map 4x4.

### Câu 2. Thuật toán nào học nhanh hơn và ổn định hơn?

Dựa vào Hình 1, Q-learning có xu hướng học nhanh hơn một chút trong giai đoạn đầu, thể hiện qua đường learning curve thường nằm cao hơn SARSA trước khoảng 6.000 episode.

Q-learning là thuật toán off-policy, cập nhật Q-table dựa trên hành động có giá trị Q lớn nhất tại trạng thái tiếp theo. Trong khi đó, SARSA là thuật toán on-policy, sử dụng hành động tiếp theo được chọn theo chính sách epsilon-greedy.

Từ khoảng 8.000–10.000 episode trở đi, hai thuật toán đạt trạng thái tương đối ổn định và các đường learning curve thường xuyên giao nhau.

Ở 500 episode huấn luyện cuối:

- Q-learning đạt 68.00% ± 1.21%.
- SARSA đạt 67.64% ± 2.04%.

Q-learning có độ lệch chuẩn nhỏ hơn ở giai đoạn cuối huấn luyện. Tuy nhiên, khi đánh giá, SARSA lại có độ lệch chuẩn tỉ lệ thắng nhỏ hơn (0.90% so với 1.14%).

Vì vậy, chưa đủ căn cứ để khẳng định một thuật toán ổn định hơn thuật toán còn lại trong toàn bộ quá trình.

### Câu 3. Vì sao tỉ lệ thắng khi đánh giá cao hơn cuối quá trình train? Vì sao không thể đạt 100%?

Trong quá trình huấn luyện, agent sử dụng epsilon-greedy với epsilon giảm dần nhưng vẫn duy trì giá trị tối thiểu 0.01. Vì vậy, agent vẫn có thể chọn hành động ngẫu nhiên để khám phá.

Khi đánh giá, epsilon được đặt bằng 0. Agent chỉ chọn trong các hành động có giá trị Q lớn nhất, không thực hiện khám phá ngẫu nhiên theo epsilon và không cập nhật Q-table.

Kết quả trên map 4x4:

- Q-learning tăng từ 68.00% lên 74.58%, tương ứng 6.58 điểm phần trăm.
- SARSA tăng từ 67.64% lên 74.32%, tương ứng 6.68 điểm phần trăm.

Ngoài việc loại bỏ khám phá, quá trình đánh giá còn sử dụng Q-table cuối cùng thay vì các Q-table đang được cập nhật trong quá trình train.

Tỉ lệ thắng không thể đạt chắc chắn 100% vì môi trường có `is_slippery=True`. Hành động thực tế có thể khác hành động mà agent lựa chọn, dẫn đến rơi hố hoặc hết số bước cho phép.

Ngay cả policy tối ưu cũng chỉ đạt xác suất thắng lý thuyết khoảng 74.42% trên map 4x4.

Kết quả Q-learning đạt 74.58%, cao hơn mức trần 0.16 điểm phần trăm, là do sai số lấy mẫu khi đánh giá trên số episode hữu hạn. Điều này không có nghĩa là policy đã vượt mức tối ưu lý thuyết.

### Câu 4. Trên mỗi map, tỉ lệ thắng cách mức trần bao xa?

Trên map 4x4:

- Q-learning có khoảng cách đo được là -0.16 điểm phần trăm.
- SARSA thấp hơn mức trần 0.10 điểm phần trăm.

Cả hai thuật toán đều đạt kết quả thực nghiệm rất gần mức trần lý thuyết.

Trên map 8x8:

- Q-learning thấp hơn mức trần 7.16 điểm phần trăm.
- SARSA thấp hơn mức trần 4.28 điểm phần trăm.

Trong thí nghiệm này, SARSA có kết quả đánh giá cao hơn và gần mức trần hơn Q-learning trên map 8x8.

Tuy nhiên, không thể kết luận map 8x8 dễ hơn map 4x4 chỉ vì tỉ lệ thắng tuyệt đối cao hơn. Hai map có cách bố trí hố, giới hạn số bước và mức trần lý thuyết khác nhau.

### Câu 5. Map nào học chậm hơn và kém ổn định giữa các seed hơn?

Dựa vào Hình 2, map 8x8 có giai đoạn ban đầu với tỉ lệ thắng gần bằng 0 kéo dài hơn map 4x4.

Trong khoảng 2.000–5.000 episode, vùng độ lệch chuẩn trên map 8x8 rộng hơn, đặc biệt đối với Q-learning. Điều này cho thấy quá trình học ban đầu phụ thuộc nhiều hơn vào seed.

Sau khoảng 9.000–10.000 episode, learning curve của hai thuật toán trên map 8x8 dần ổn định. Thời điểm ổn định của hai map tương đối gần nhau, nên không thể khẳng định map 8x8 học chậm hơn ở mọi giai đoạn.

Map 4x4 có 16 trạng thái và 4 hành động, tương ứng với 64 phần tử trong Q-table. Map 8x8 có 64 trạng thái và 4 hành động, tương ứng với 256 phần tử trong Q-table.

Khi số trạng thái tăng:

- Agent cần khám phá nhiều cặp trạng thái và hành động hơn.
- Số lần cập nhật trung bình trên mỗi cặp trạng thái và hành động có thể giảm.
- Phần thưởng tại đích cần lan truyền qua nhiều trạng thái hơn.
- Các trạng thái ít được ghé thăm khó học được giá trị Q chính xác.

Do đó, map 8x8 đặt ra thách thức lớn hơn cho việc học Q-table, đặc biệt trong giai đoạn khám phá ban đầu. Kết quả thực nghiệm cũng cho thấy hai thuật toán trên map 8x8 còn cách mức trần nhiều hơn so với map 4x4.

## 4. Giới hạn

- Thí nghiệm chỉ sử dụng 5 seed nên chưa đủ để khẳng định sự khác biệt có ý nghĩa thống kê giữa hai thuật toán.
- Mỗi lần đánh giá sử dụng 1.000 episode nên tỉ lệ thắng đo được vẫn có sai số lấy mẫu.
- Trung bình trượt 500 episode giúp giảm nhiễu nhưng có thể che khuất những biến động ngắn hạn.
- Chỉ sử dụng các siêu tham số mặc định trong `config.py`, chưa khảo sát ảnh hưởng của các bộ siêu tham số khác.
- Chưa đo riêng thời gian huấn luyện của mỗi thuật toán trên từng bản đồ.

## 5. Kết luận

Q-learning và SARSA đều đạt yêu cầu tỉ lệ thắng trung bình từ 70% trở lên trên map 4x4 và cho kết quả rất gần mức trần lý thuyết.

Trên map 4x4, chưa thấy khác biệt rõ ràng về hiệu quả giữa hai thuật toán. Trên map 8x8, SARSA cho kết quả đánh giá tốt hơn trong phạm vi thí nghiệm đã thực hiện.

Toàn bộ kiểm thử đã đạt yêu cầu và hai biểu đồ được tạo trực tiếp từ code thực nghiệm.
