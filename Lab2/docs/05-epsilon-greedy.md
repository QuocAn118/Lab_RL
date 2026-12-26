# 05. Hướng dẫn: ε-greedy — Nguyễn Thanh Bình

**Lượt 2.** Bắt đầu khi An báo đã gộp lượt 1. Quy trình git và quy định chung (gồm quy định comment): [00-README.md](00-README.md).

## Việc cần làm
Viết hàm chọn hành động ε-greedy và lịch giảm ε. Cả Q-learning lẫn SARSA đều dùng code này.

## File phải nộp
`src/policy.py`, `tests/test_policy.py`, `results/epsilon_schedules.png`, `report/05-epsilon-greedy.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `epsilon_greedy(Q, state, epsilon, rng)` | bảng Q, state, ε, `np.random.Generator` | action (kiểu `int`) |
| `epsilon_schedule(episodes, start, end, decay)` | số episode, ε đầu, ε cuối, hệ số giảm | mảng dài `episodes`, phần tử k (từ 0) là `max(end, start * decay**k)` |
| `plot_schedules(schedules, path)` | dict `{tên: mảng ε}`, đường dẫn PNG | file PNG, mỗi lịch một đường |

- Với xác suất ε chọn ngẫu nhiên đều trong mọi action; còn lại chọn action có Q lớn nhất.
- Nhiều action cùng có Q lớn nhất thì chọn ngẫu nhiên giữa chúng. Không dùng thẳng `np.argmax`: hàm này luôn lấy action đầu tiên, mà Q ban đầu toàn 0 nên agent sẽ chỉ đi trái.
- Hàm này chạy hàng trăm nghìn lần mỗi lần train, nên chọn phần tử ngẫu nhiên bằng `best[rng.integers(len(best))]`, đừng dùng `rng.choice(best)` (đo thử chậm hơn khoảng 4 lần).
- Chỉ lấy số ngẫu nhiên từ `rng` được truyền vào, để cùng seed ra cùng kết quả.
- Số episode < 1 hoặc ε ngoài [0, 1] thì báo `ValueError`.
- Chạy `python src/policy.py` vẽ lại biểu đồ với ba mức `DECAYS` và `EPISODES` trong `config.py`.

## Cần test
ε = 0 luôn chọn Q lớn nhất; ε = 1 chọn đủ 4 action với tần suất gần bằng nhau; Q bằng nhau thì mọi action tốt nhất đều có lúc được chọn; lịch ε bắt đầu ở `start`, không tăng, không thấp hơn `end`; tham số sai báo lỗi.

## Câu hỏi phải trả lời
Câu 3 của đề: vai trò của ε-greedy trong hai thuật toán. Điều gì xảy ra nếu:
1. ε quá lớn?
2. ε quá nhỏ?

Nói thêm: trong SARSA, ε còn ảnh hưởng tới target; trong Q-learning thì không. Số liệu so sánh các mức decay do Vân Anh đo ở lượt 6, phần này chỉ cần lý thuyết và biểu đồ ε.

## Xong khi
Test đạt, biểu đồ tạo được từ code và có trong báo cáo, câu 3 trả lời đủ các ý.
