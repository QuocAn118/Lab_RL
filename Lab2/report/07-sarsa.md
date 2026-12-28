# 07. SARSA — Phạm Hải Đăng

## Cách làm
`train_sarsa` (trong `src/sarsa.py`) tạo bảng Q toàn 0. Mỗi episode: reset môi trường, chọn a bằng ε-greedy, rồi lặp: đi a, nhận r và s', chọn a' bằng ε-greedy, cập nhật, gán s ← s', a ← a'.

Q(s,a) ← Q(s,a) + α [r + γ Q(s',a') − Q(s,a)]

- Rơi hố hoặc tới đích (`terminated`): target = r.
- Hết số bước (`truncated`): vẫn cộng γ Q(s',a').
- `delta` là giá trị lớn nhất của |α × sai số| trong một episode.
- Siêu tham số lấy từ `src/config.py`: α = 0,1; γ = 0,99; ε giảm từ 1,0 xuống 0,01 (decay 0,9995); 20.000 episodes.

## Kết quả
Chưa đo. Điền sau khi chạy `python src/sarsa.py`.

- Tỉ lệ thắng 1.000 episode cuối (seed 0): chưa đo.
- Q-table thu được: chưa đo.

## Trả lời câu hỏi
### Câu 2: So sánh công thức cập nhật của Q-learning và SARSA

| Thuật toán | Target |
| --- | --- |
| Q-learning | r + γ max Q(s', a') |
| SARSA | r + γ Q(s', a'), với a' là action sẽ đi thật |

SARSA là **on-policy**: chính sách dùng để đi (ε-greedy) cũng là chính sách được đánh giá trong target. Q-learning là **off-policy**: đi theo ε-greedy nhưng target giả định bước sau chọn action tốt nhất.

**Ví dụ tính tay:** Q(s,a) = 0,5; r = 0; γ = 0,99; α = 0,1; Q(s') = [0,2; 0,8; 0,4; 0,1]. Do khám phá, a' được chọn là action có Q = 0,2.

| | Target | Q(s,a) mới |
| --- | --- | --- |
| Q-learning | 0 + 0,99 × 0,8 = 0,792 | 0,5 + 0,1 × (0,792 − 0,5) = 0,5292 |
| SARSA | 0 + 0,99 × 0,2 = 0,198 | 0,5 + 0,1 × (0,198 − 0,5) = 0,4698 |

**Ảnh hưởng tới chiến lược học:** SARSA tính cả rủi ro do chính việc khám phá gây ra, nên ô gần hố bị đánh giá thấp hơn và agent có xu hướng đi cẩn thận hơn. Q-learning học giá trị của đường đi tốt nhất, bỏ qua khả năng bước sau đi ngẫu nhiên. Khi ε giảm dần về gần 0, hai target gần nhau.

## Giới hạn
- Chưa chạy trên Gymnasium thật nên chưa có số liệu.
- FrozenLake không phạt điểm khi rơi hố, nên khác biệt về độ an toàn có thể không rõ.
