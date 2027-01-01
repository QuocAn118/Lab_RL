# 07. SARSA — Phạm Hải Đăng

## Cách làm
`train_sarsa` (trong `src/sarsa.py`) tạo bảng Q toàn 0. Mỗi episode: reset môi trường, chọn a bằng ε-greedy, rồi lặp: đi a, nhận r và s', chọn a' bằng ε-greedy, cập nhật, gán s ← s', a ← a'.

Q(s,a) ← Q(s,a) + α [r + γ Q(s',a') − Q(s,a)]

- Rơi hố hoặc tới đích (`terminated`): target = r.
- Hết số bước (`truncated`): vẫn cộng γ Q(s',a').
- `delta` là giá trị lớn nhất của |α × sai số| trong một episode.
- Siêu tham số lấy từ `src/config.py`: α = 0,1; γ = 0,99; ε giảm từ 1,0 xuống 0,01 (decay 0,9995); 20.000 episodes.

## Kết quả
Kết quả chạy `python src/sarsa.py` trên map `4x4`, `is_slippery=True`, cấu hình từ `src/config.py` (α = 0,1; γ = 0,99; ε: 1,0 → 0,01, decay = 0,9995; 20.000 episodes; seed = 0):

- **Tỉ lệ thắng 1.000 episode cuối (seed 0):** **70,0%**.
- **Q-table thu được** (hàng = state `0..15`, cột = trái, xuống, phải, lên; làm tròn 4 chữ số):

```text
[[0.5271 0.4729 0.4663 0.4713]
 [0.3386 0.2511 0.1862 0.4863]
 [0.3916 0.3544 0.3526 0.4252]
 [0.2863 0.2516 0.2896 0.4024]
 [0.5368 0.3512 0.3208 0.256 ]
 [0.     0.     0.     0.    ]
 [0.1467 0.0606 0.2767 0.156 ]
 [0.     0.     0.     0.    ]
 [0.4254 0.4633 0.3384 0.5753]
 [0.3632 0.6391 0.4335 0.3669]
 [0.5919 0.3763 0.4014 0.2847]
 [0.     0.     0.     0.    ]
 [0.     0.     0.     0.    ]
 [0.5233 0.4566 0.7396 0.3707]
 [0.717  0.8738 0.7646 0.6834]
 [0.     0.     0.     0.    ]]
```

*(Các hàng toàn 0 là ô hố `5, 7, 11, 12` và ô đích `15`, vì episode kết thúc ngay khi vào các ô này.)*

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
- Số liệu trên chỉ là 1 seed (seed 0) khi huấn luyện; kết quả đánh giá trên 5 seed và so sánh với Q-learning nằm ở [08-evaluation.md](08-evaluation.md).
- FrozenLake không phạt điểm khi rơi hố, nên khác biệt về độ an toàn có thể không rõ.
