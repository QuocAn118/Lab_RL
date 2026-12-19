# 08. Hướng dẫn: Value Iteration — Hồ Hữu An

**Lượt 5.** Bắt đầu khi An báo đã gộp lượt 4. Cần `model` của Xuân Bảo. Quy định chung: [00-README.md](00-README.md).

## Việc cần làm
Viết Value Iteration trên model ước lượng (mục 4d):
V(k+1)(s) = max_a Σ P̂(s'|s,a) [R(s,a) + γ V(k)(s')]

## File phải nộp
`src/value_iteration.py`, `tests/test_value_iteration.py`, `results/vi_convergence.png`, `report/08-value-iteration.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `value_iteration(model, gamma=0.99, tol=1e-6)` | `Model` | `(policy, V, info)` |
| `plot_convergence(info, path)` | `info` của VI, đường dẫn PNG | file PNG |

- `policy`: mảng `n_states` phần tử 0/1. `V`: dài `n_states + 1`, phần tử cuối (thất bại) luôn bằng 0.
- `info`: dict `{"iters": số vòng, "sec": thời gian chạy, "deltas": danh sách mức thay đổi lớn nhất của V ở từng vòng}`.
- Dừng khi thay đổi lớn nhất của V nhỏ hơn `tol`. Dùng `model.q_values`.
- Biểu đồ: trục ngang là số vòng, trục dọc là `deltas` (thang log), có đường ngang ở `tol`. Chạy `python src/value_iteration.py` để vẽ lại trên model thật: 10 bins, 10.000 episodes, seed 0.

## Cần test
MDP 2 state tự tạo, tính tay được policy và V; V của state thất bại bằng 0; `deltas` dài bằng `iters` và phần tử cuối nhỏ hơn `tol`. Chú ý: vòng lặp có reward dương và γ = 0,99 cho giá trị rất lớn.

## Câu hỏi phải trả lời
1. Phương pháp nào hội tụ nhanh hơn, VI hay PI? (trả lời sau lượt 6, dùng số liệu chạy thật)
2. Dynamic Programming có cần environment model không?
3. Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?

## Xong khi
Test đạt, biểu đồ tạo được từ code và có trong báo cáo, câu 2 và 3 đã trả lời; câu 1 ghi rõ là chờ cho tới khi có PI.
