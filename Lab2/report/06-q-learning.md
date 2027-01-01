# 06. Q-learning — Nguyễn Quốc An

## Cách làm
[q_learning.py](../src/q_learning.py) có ba hàm: `train_q_learning` (huấn luyện), `plot_convergence` (biểu đồ hội tụ) và `plot_policy` (vẽ policy đã học trên bản đồ, dùng được cho cả 4x4 và 8x8).

Các bước huấn luyện:
1. Khởi tạo Q-table toàn 0, kích thước (số state, số action) lấy từ môi trường.
2. Mỗi episode dùng một giá trị ε lấy từ `epsilon_schedule`: bắt đầu ở 1,0, nhân 0,9995 sau mỗi episode, thấp nhất là 0,01.
3. Mỗi bước: chọn a bằng ε-greedy, đi một bước để nhận r và s', rồi cập nhật:

   $$Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]$$

4. Lặp tới khi tới đích, rơi hố hoặc hết số bước cho phép.

Hai điểm cần chú ý:
- Khi tới đích hoặc rơi hố (`terminated`), target chỉ là r, vì sau đó không còn phần thưởng nào.
- Khi hết giờ (`truncated`), target vẫn cộng γ·max Q(s',·), vì ô đang đứng không phải trạng thái kết thúc.

Siêu tham số lấy từ [config.py](../src/config.py): α = 0,1; γ = 0,99; 20.000 episode.

Chạy lại trong thư mục `Lab2/`:

```bash
python -m pytest tests/test_q_learning.py
python src/q_learning.py      # train seed 0, in số liệu và vẽ hai biểu đồ
```

## Kết quả
Map 4x4, `is_slippery=True`, seed 0. Một lần train mất khoảng 91–123 giây bằng CPU (đo hai lần, lần chậm hơn chạy cùng lúc với test).

### Tỉ lệ thắng tăng dần khi train

| Episode | Thắng | Rơi hố | Số bước trung bình | `delta` trung bình |
| --- | --- | --- | --- | --- |
| 1–2.000 | 5,9% | 94,1% | 11,1 | 0,0140 |
| 2.001–4.000 | 21,8% | 77,8% | 22,0 | 0,0355 |
| 4.001–6.000 | 41,2% | 55,4% | 32,9 | 0,0326 |
| 6.001–8.000 | 60,8% | 32,5% | 39,6 | 0,0282 |
| 8.001–10.000 | 66,1% | 24,6% | 43,3 | 0,0260 |
| 10.001–12.000 | 70,5% | 20,9% | 42,5 | 0,0255 |
| 12.001–14.000 | 69,2% | 21,8% | 42,9 | 0,0259 |
| 14.001–16.000 | 65,5% | 24,1% | 43,5 | 0,0266 |
| 16.001–18.000 | 66,8% | 24,1% | 43,2 | 0,0262 |
| 18.001–20.000 | 69,8% | 22,0% | 42,3 | 0,0258 |

Phần còn lại là các episode hết 100 bước. Tỉ lệ thắng tăng nhanh trong khoảng 10.000 episode đầu, cùng lúc ε giảm, rồi dao động quanh 65–70%. Đây là tỉ lệ lúc train, vẫn còn 1% khám phá; tỉ lệ khi đánh giá với ε = 0 do lượt 5 đo.

### Q-table có hội tụ không?

![Mức thay đổi của Q-table theo episode](../results/q_convergence.png)

`delta` là mức thay đổi lớn nhất của một ô Q trong một episode.
- **Lúc đầu thấp** không phải vì đã hội tụ, mà vì Q toàn 0 và agent hiếm khi tới đích nên gần như chưa có gì để cập nhật.
- **Tăng tới khoảng episode 3.700** khi agent bắt đầu tới đích thường xuyên và phần thưởng lan ngược về các ô phía trước.
- **Giảm rồi đi ngang quanh 0,026** từ khoảng episode 8.000.

`delta` không về 0. Learning rate cố định 0,1 và băng trơn khiến mỗi bước đi vẫn kéo Q theo kết quả ngẫu nhiên vừa gặp. Vì vậy Q-table chỉ ổn định quanh một mức, chưa hội tụ hẳn tới một giá trị. Muốn hội tụ hẳn thì α phải giảm dần theo thời gian.

Để biết mức đó có đúng không, Q học được đã được so với giá trị tối ưu tính bằng Value Iteration trên bảng xác suất `P` của môi trường (tính riêng một lần để đối chiếu, không nằm trong code nộp):
- Ở cả 11 ô không phải hố hay đích, hành động có Q lớn nhất đều là hành động tối ưu.
- max Q của ô START là 0,566, giá trị tối ưu là 0,542.
- Trung bình 11 ô, max Q lệch 0,033. Lệch nhiều nhất là 0,146 ở ô 10. Không phải do thiếu dữ liệu: hành động tốt nhất ở ô này được cập nhật hơn 21.000 lần. Lý do có thể là đi trái từ ô 10 dẫn tới ba ô có giá trị rất khác nhau (ô 6, 9, 14: khoảng 0,36; 0,64; 0,86), nên với α cố định, Q dao động mạnh theo lần trượt gần nhất.

### Policy học được

![Policy học được trên map 4x4](../results/policy_q_learning.png)

Số trong mỗi ô là max Q, mũi tên là hành động tốt nhất. Ô càng gần đích thì giá trị càng cao.

Có những mũi tên trông như đi sai, ví dụ ở START agent đi **trái**, vào tường. Đó là do băng trơn: mỗi hành động chỉ có 1/3 khả năng đi đúng hướng, 2/3 còn lại trượt sang hai hướng vuông góc. Đi trái ở cột đầu thì chỉ có thể đứng yên, lên hoặc xuống, không bao giờ trượt sang hố ở ô 5. Agent chấp nhận đi lâu hơn (trung bình hơn 40 bước) để tránh hố.

### Kiểm tra trên map 8x8 không trơn
Video demo [demo.mp4](../results/demo.mp4) có một cảnh trên map 8x8 không trơn, nên cấu hình chính được chạy thử trước trên map này với 5 seed, cho cả hai thuật toán:

| | Q-learning | SARSA |
| --- | --- | --- |
| Tỉ lệ thắng khi đánh giá (ε = 0, 1.000 episode mỗi seed) | 100% ở cả 5 seed | 100% ở cả 5 seed |
| Số bước | 14 | 14 |

14 bước là đường ngắn nhất (7 bước xuống và 7 bước sang phải). Kết quả này chỉ cho thấy cả hai cùng giải được map khi băng không trơn, không cho thấy bên nào tốt hơn.

Chạy lại trong thư mục `Lab2/src/` (29 giây trên máy Mac của An, máy khác có thể lâu hơn):

```bash
python -c "from evaluate import run_one; [print(a, s, run_one(a, 0.9995, s, '8x8', False)['eval']) for a in ('q_learning', 'sarsa') for s in range(5)]"
```

### Kiểm thử
12 test của phần này đều đạt. Các test chính:
- Q trả về khớp với bản tính lại độc lập từ nhật ký từng bước, kể cả ở những bước hết giờ.
- Băng không trơn: agent tới đích bằng đường ngắn nhất, đúng 6 bước.
- Cùng seed ra cùng Q; tham số sai báo `ValueError`.

## Trả lời câu hỏi
### Câu 1. Nguyên lý hoạt động của Q-learning. Vì sao gọi là off-policy?

**Nguyên lý.** Q(s,a) ước lượng tổng phần thưởng có chiết khấu nhận được nếu làm hành động a ở state s rồi sau đó luôn đi tốt nhất. Agent không cần biết trước xác suất chuyển của môi trường. Sau mỗi bước, agent so giá trị đang có với một ước lượng mới hơn:

- **Target:** r + γ·max Q(s',a'), gồm phần thưởng vừa nhận và giá trị tốt nhất của ô kế tiếp.
- **Sai số TD:** target − Q(s,a).
- **Cập nhật:** kéo Q(s,a) về phía target một đoạn bằng α.

Vì target dùng chính Q đang học (bootstrapping), agent cập nhật được ngay sau từng bước, không cần chờ hết episode. Trong FrozenLake chỉ có đích cho phần thưởng, nên giá trị xuất hiện ở ô cạnh đích trước rồi lan dần về START qua nhiều episode.

Ví dụ: α = 0,1; γ = 0,99; Q(s,a) = 0,5; r = 0; max Q(s',·) = 0,8.
Target = 0 + 0,99 × 0,8 = 0,792. Q mới = 0,5 + 0,1 × (0,792 − 0,5) = 0,5292.

**Vì sao là off-policy.** Có hai policy khác nhau cùng tham gia:
- **Policy hành động** (behavior policy): ε-greedy, đôi khi đi ngẫu nhiên để khám phá.
- **Policy được học** (target policy): greedy, thể hiện ở phép max trong target.

Khi agent đi một bước ngẫu nhiên ở s', target của Q-learning vẫn tính theo hành động tốt nhất ở s', không theo hành động ngẫu nhiên đó. Agent học giá trị của policy greedy trong khi đang đi theo policy ε-greedy, nên gọi là off-policy. SARSA thì dùng đúng hành động a' mà agent sẽ đi, nên là on-policy.

Trong code, điều này nằm ở hai dòng: `action = epsilon_greedy(...)` chọn bước đi, còn `Q[next_state].max()` tính target.

## Giới hạn
- Số liệu trên là của một seed. So sánh 5 seed, tỉ lệ thắng khi đánh giá và so với SARSA nằm ở báo cáo `08`.
- Map 8x8 ở đây chỉ chạy khi băng không trơn; kết quả 8x8 băng trơn nằm ở báo cáo `08`.
- α cố định nên Q-table còn dao động, như đã nói ở phần hội tụ.
