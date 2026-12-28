# 07. Hướng dẫn: SARSA — Phạm Hải Đăng

**Lượt 4.** Bắt đầu khi An báo đã gộp lượt 2, làm song song với lượt 3 (Q-learning), không cần chờ. Quy trình git và quy định chung (gồm quy định comment): [00-README.md](00-README.md).

## Việc cần làm
Cài đặt SARSA theo 7 bước trong [đề bài](../Đề_Lab2.md):
Q(s,a) ← Q(s,a) + α [r + γ Q(s',a') − Q(s,a)]

## File phải nộp
`src/sarsa.py`, `tests/test_sarsa.py`, `report/07-sarsa.md`, dòng của mình trong `11-ai-usage.md`. Phần này không phải vẽ biểu đồ.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `train_sarsa(env, epsilons, alpha, gamma, seed)` | môi trường, mảng ε của từng episode, α, γ, seed | `(Q, history)` |

- `history` là dict 4 mảng dài bằng `epsilons`: `reward`, `fell`, `steps`, `delta`. Ý nghĩa xem mục Models trong [02-design.md](02-design.md).
- Kích thước Q lấy từ `env.observation_space.n` và `env.action_space.n`, không ghi sẵn 16, để chạy được cả map 8x8.
- Chọn a đầu tiên trước khi vào vòng lặp. Trong vòng lặp: đi bước a, chọn a' bằng `policy.epsilon_greedy`, cập nhật, rồi **đi đúng a' đó** ở bước sau. Chọn lại a' lần nữa là sai, vì không còn là SARSA.
- `terminated` (rơi hố, tới đích): target chỉ là r. `truncated` (hết số bước cho phép): vẫn chọn a' và cộng γ·Q(s',a').
- Tạo một `np.random.default_rng(seed)` cho cả lần train; `env.reset(seed=seed)` chỉ ở episode đầu, các episode sau gọi `env.reset()`.
- α ngoài (0, 1], γ ngoài [0, 1] hoặc `epsilons` rỗng thì báo `ValueError`.
- Chạy `python src/sarsa.py` train một seed với cấu hình trong `config.py`, in Q-table và tỉ lệ thắng của 1.000 episode cuối. Một lần train mất khoảng 1–2 phút.

## Cần test
- Bọc môi trường để ghi lại từng bước (s, a, r, s'), rồi tự tính lại Q từ bản ghi, với a' là action của bước kế tiếp. Kết quả phải khớp Q trả về. Dùng ε = 1, `is_slippery=False`, khoảng 1.000 episode để chắc chắn có lần tới đích; nếu không, Q toàn 0 và test không kiểm tra được gì. Episode bị `truncated` không ghi được a' cuối cùng, nên chọn seed không có episode nào như vậy.
- `is_slippery=False`: train 3.000 episode với `epsilon_schedule(3000, 1.0, 0.01, 0.998)`, rồi đi với ε = 0 phải tới đích trong 6 bước.
- Cùng seed ra cùng Q; tham số sai báo lỗi.

## Câu hỏi phải trả lời
Câu 2 của đề: so sánh công thức cập nhật của Q-learning và SARSA. Sự khác biệt này ảnh hưởng thế nào tới chiến lược học của agent?

Nêu rõ vì sao SARSA là on-policy, và dùng một ví dụ số tính tay cho thấy hai công thức ra hai target khác nhau.

## Xong khi
Test đạt, báo cáo có Q-table thu được, tỉ lệ thắng 1.000 episode cuối và trả lời đủ câu 2.
