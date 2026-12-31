# 09. Thí nghiệm epsilon decay — Nguyễn Thị Vân Anh

## Cách làm
So sánh Q-learning và SARSA với ba mức decay: 0,99 (nhanh), 0,9995 (vừa), 0,9999 (chậm). 
Môi trường FrozenLake `4x4`, `is_slippery=True`. Mỗi cấu hình train `20.000 episode` với `5 seed (0–4)`, tổng 30 lần train. ε giảm từ `1,0` đến tối thiểu `0,01`; `alpha = 0,1`; `gamma = 0,99` 
Đánh giá mỗi Q-table bằng `1.000 episode` với ε = 0

## Kết quả

**_Biểu đồ 5._** Tỉ lệ thắng khi train của Q-learning và SARSA với ba mức epsilon decay<br>
![Epsilon Decay](../results/epsilon_decay.png)

| Thuật toán | Decay | Train (500 episode) | Đánh giá (ε = 0) | 
| --- | --- | --- | --- |
| q_learning | decay=0.99 | train: 68.04% ± 3.17% | eval: 73.84% ± 1.07% |
| q_learning | decay=0.9995 | train: 68.00% ± 1.21% | eval: 74.58% ± 1.14% |
| q_learning | decay=0.9999 | train: 30.48% ± 2.94% | eval: 74.72% ± 1.06% |
| sarsa | decay=0.99 | train: 56.76% ± 20.25% | eval: 63.94% ± 19.38% |
| sarsa | decay=0.9995 | train: 67.64% ± 2.04% | eval: 74.32% ± 0.90% |
| sarsa | decay=0.9999 | train: 30.36% ± 1.55% | eval: 61.58% ± 11.20% |

## Trả lời câu hỏi
### Câu 1. Decay ảnh hưởng thế nào tới tốc độ học và tỉ lệ thắng cuối cùng?
Epsilon decay quyết định tốc độ giảm xác suất khám phá (exploration), từ đó chuyển dần sang khai thác (exploitation) những gì Agent đã học.

**_Giai đoạn đầu_** 
- Ở cả hai thuật toán, decay 0,99 học nhanh nhất và 0,9999 chậm nhất. Tuy nhiên, khai thác quá sớm có nguy cơ khiến Agent chưa khám phá đủ môi trường, SARSA với 0,99 dao động lớn giữa các seed (đánh giá 63,94% ± 19,38%).

**_Giai đoạn sau_**
- Decay 0,9995 vượt 0,99 từ khoảng episode 4.500 (SARSA) và 5.700 (Q-learning), sau đó duy trì tỉ lệ thắng khi train khoảng 68%. Q-learning với 0,99 đuổi kịp sau khoảng episode 15.000, còn SARSA thì không. Trong ba mức, 0,9995 cân bằng tốt nhất giữa khám phá và khai thác.

**_Kết quả cuối_**
- Với 0,9999, tỉ lệ thắng khi train tăng chậm, chỉ đạt khoảng 30% và vẫn còn xu hướng tăng. Nguyên nhân là sau 20.000 episode, ε vẫn khoảng 0,14 nên Agent còn chọn nhiều hành động ngẫu nhiên. Tỉ lệ này thấp không đồng nghĩa Agent học kém: khi đánh giá với ε = 0, kết quả cao hơn rõ rệt.

### Câu 2. Hai thuật toán có phản ứng giống nhau không?
Hai thuật toán phản ứng không hoàn toàn giống nhau, có cả điểm giống và điểm khác

**Điểm giống:**
- Ở giai đoạn đầu, cả hai đều học nhanh nhất với decay 0,99
- Cả hai đều đạt kết quả cao và ổn định với decay 0,9995

**Điểm khác:**

Nhìn vào kết quả đánh giá:

| Decay | Q-learning | SARSA |
|---|---|---|
| 0,99 | 73,84% ± 1,07% | 63,94% ± 19,38% |
| 0,9995 | 74,58% ± 1,14% | 74,32% ± 0,90% |
| 0,9999 | 74,72% ± 1,06% | 61,58% ± 11,20% |

**_Nhận xét:_**
- Q-learning: tỉ lệ thắng ở cả ba mức đều khoảng 74–75%, chênh nhau tối đa 0,88 điểm phần trăm. Thuật toán ít nhạy với decay trong thí nghiệm này
- SARSA: thay đổi rõ rệt theo decay. Mức 0,99 và 0,9999 chỉ đạt 63,94% và 61,58%, thấp hơn mức 0,9995 (74,32%)
- Riêng với 0,99, độ lệch chuẩn lớn của SARSA chủ yếu do seed 1 chỉ đạt 25,2%, trong khi bốn seed còn lại đạt khoảng 73–75%

**Giải thích nguyên nhân**

| Q-learning | SARSA |
|---|---|
| Off-policy | On-policy |
| Cập nhật theo hành động tốt nhất ở trạng thái tiếp theo | Cập nhật theo hành động thực tế được chọn |

Vì SARSA dùng hành động thực tế được chọn để cập nhật Q-table nên quá trình khám phá có thể ảnh hưởng trực tiếp hơn đến việc học, nhất là khi ε còn lớn (decay 0,9999)

**Lưu ý.** Kết quả SARSA dao động lớn (±19,38% và ±11,20%), và chỉ có 5 seed nên chưa thể kết luận chắc chắn Q-learning luôn tốt hơn SARSA trong mọi trường hợp

### Câu 3. Đồ thị tổng reward dao động mạnh, không tăng theo thời gian. Nêu ba nguyên nhân có thể và cách khắc phục

Có ba nguyên nhân chính có thể dẫn đến hiện tượng tổng reward dao động mạnh hoặc không có xu hướng tăng theo thời gian:

**1. Epsilon decay chưa phù hợp**

Epsilon quá cao hoặc giảm quá chậm khiến agent tiếp tục thực hiện nhiều hành động ngẫu nhiên thay vì khai thác những hành động đã học được. Ngược lại, nếu epsilon giảm quá nhanh, agent có thể khai thác một policy chưa tối ưu và bỏ lỡ những hành động tốt hơn.

Trong thí nghiệm epsilon decay, Q-learning với `decay = 0.9999` có train win rate là `30.48%`, thấp hơn đáng kể so với `68.00%` ở `decay = 0.9995`. Điều này phù hợp với khả năng agent duy trì khám phá quá lâu. Tuy nhiên, evaluation win rate của `decay = 0.9999` vẫn đạt `74.72%`, cho thấy agent vẫn học được policy có chất lượng tốt dù tỷ lệ thắng trong quá trình training thấp.

**Cách khắc phục:** Điều chỉnh epsilon decay, epsilon tối thiểu và thử nghiệm nhiều lịch khám phá khác nhau để cân bằng giữa exploration và exploitation.

**2. Learning rate (alpha) chưa phù hợp**

Learning rate quá lớn có thể khiến Q-value thay đổi mạnh sau mỗi lần cập nhật, gây thiếu ổn định trong quá trình học. Ngược lại, learning rate quá nhỏ khiến agent cập nhật chậm và cần nhiều episode hơn để hội tụ.

**Cách khắc phục:** Thử nghiệm nhiều giá trị alpha khác nhau, chẳng hạn `0.01`, `0.05` và `0.1`, sau đó so sánh learning curve và tỷ lệ thắng. Trong thí nghiệm hiện tại, alpha được cố định ở `0.1` nên chưa thể xác định đây có phải nguyên nhân thực tế hay không.

**3. Môi trường có tính ngẫu nhiên**

Trong thí nghiệm, FrozenLake được thiết lập `is_slippery=True`. Vì vậy, hành động của agent không phải lúc nào cũng đưa nó đến trạng thái dự kiến. Sự ngẫu nhiên này có thể khiến agent nhận kết quả khác nhau giữa các episode, làm learning curve khó ổn định hơn.

Kết quả SARSA với `decay = 0.99` có train win rate là `56.76% ± 20.25%` và evaluation win rate là `63.94% ± 19.38%`. Độ lệch chuẩn lớn cho thấy kết quả giữa 5 lần chạy với các seed khác nhau có sự khác biệt đáng kể.

**Cách khắc phục:** Tăng số lượng seed để đánh giá đáng tin cậy hơn, sử dụng trung bình trượt (Moving Average) để quan sát xu hướng học và có thể so sánh với môi trường `is_slippery=False` để đánh giá ảnh hưởng của tính ngẫu nhiên.

**Kết luận:** Qua thí nghiệm, epsilon decay và tính ngẫu nhiên của môi trường là những yếu tố có cơ sở để xem xét khi phân tích hiệu suất học. Tuy nhiên, chưa thể kết luận learning rate là nguyên nhân vì alpha được giữ cố định trong toàn bộ thí nghiệm. Ngoài ra, cần phân biệt tỷ lệ thắng trong training với evaluation: tỷ lệ thắng training thấp không đồng nghĩa policy đã học không tốt, như trường hợp Q-learning với `decay = 0.9999` đã thể hiện. 

## Giới hạn
- Chỉ thử trên map `4x4`
- Chỉ dùng `5 seed` và ba mức decay
- Giữ cố định `alpha = 0,1` và `gamma = 0,99`.
- Với `0,9999`, đường học còn tăng khi hết `20.000 episode` nên chưa phản ánh kết quả cuối cùng
- Chưa kiểm chứng được vì sao `seed 1` của SARSA `0,99` học kém