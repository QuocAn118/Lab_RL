# 06. Hướng dẫn: Q-learning — Nguyễn Quốc An

**Lượt 3 (đã xong).** Làm sau khi đã gộp lượt 2, song song với lượt 4 (SARSA). Quy trình git và quy định chung (gồm quy định comment): [00-README.md](00-README.md).

## Việc cần làm
Cài đặt Q-learning theo [đề bài](../Đề_Lab2.md) (Bài 1):
Q(s,a) ← Q(s,a) + α [r + γ max Q(s',·) − Q(s,a)]

Vẽ hai biểu đồ: mức hội tụ của Q-table và policy học được.

## File phải nộp
`src/q_learning.py`, `tests/test_q_learning.py`, `results/q_convergence.png`, `results/policy_q_learning.png`, `report/06-q-learning.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `train_q_learning(env, epsilons, alpha, gamma, seed)` | môi trường, mảng ε của từng episode, α, γ, seed | `(Q, history)` |
| `plot_convergence(history, path)` | history của một lần train, đường dẫn | file PNG |
| `plot_policy(Q, env, path)` | Q-table, môi trường (để đọc bản đồ), đường dẫn | file PNG |

- `history` là dict 4 mảng dài bằng `epsilons`: `reward`, `fell`, `steps`, `delta`. Ý nghĩa xem mục Models trong [02-design.md](02-design.md).
- Kích thước Q lấy từ `env.observation_space.n` và `env.action_space.n`, không ghi sẵn 16, để chạy được cả map 8x8.
- Chọn action để đi bằng `policy.epsilon_greedy`, nhưng target dùng max Q(s',·). Đây là điểm khác SARSA.
- `terminated` (rơi hố, tới đích): target chỉ là r. `truncated` (hết số bước cho phép): vẫn cộng γ max Q(s',·).
- Tạo một `np.random.default_rng(seed)` cho cả lần train; `env.reset(seed=seed)` chỉ ở episode đầu, các episode sau gọi `env.reset()`.
- α ngoài (0, 1], γ ngoài [0, 1] hoặc `epsilons` rỗng thì báo `ValueError`.
- `plot_convergence` vẽ trung bình trượt của `delta`, cửa sổ `config.WINDOW`.
- `plot_policy` tô màu và ghi số theo max Q, vẽ mũi tên hành động tốt nhất, ghi rõ ô START, HOLE, GOAL. Hàm phải dùng được cho cả Q của SARSA và map 8x8, vì lượt 7 gọi lại.
- Chạy `python src/q_learning.py` train một seed với cấu hình trong `config.py`, in tỉ lệ thắng theo 10 đoạn, in Q-table và vẽ hai biểu đồ. Một lần train mất khoảng 1,5–2 phút.

## Cần test
- Bọc môi trường để ghi lại từng bước, rồi tự tính lại Q từ bản ghi. Kết quả phải khớp Q trả về, kể cả ở bước bị `truncated`. Phải có lần tới đích; nếu không, Q toàn 0 và test không kiểm tra được gì.
- `is_slippery=False`: train 3.000 episode với `epsilon_schedule(3000, 1.0, 0.01, 0.998)`, rồi đi theo Q lớn nhất phải tới đích trong 6 bước.
- `history` đủ độ dài, không có episode nào vừa thắng vừa rơi hố.
- Cùng seed ra cùng Q; tham số sai báo lỗi.
- Hai hàm vẽ tạo được file PNG với cả map 4x4 và 8x8.

## Câu hỏi phải trả lời
Câu 1 của đề: trình bày nguyên lý hoạt động của Q-learning. Vì sao Q-learning được gọi là off-policy?

Nêu rõ policy nào dùng để đi, policy nào được học, và chỉ ra hai chỗ đó trong code. Kèm một ví dụ cập nhật tính tay.

## Xong khi
Test đạt, có đủ hai biểu đồ, báo cáo có bảng tỉ lệ thắng theo giai đoạn, nhận xét Q-table có hội tụ không và trả lời đủ câu 1.
