# 09. Hướng dẫn: Policy Iteration — Nguyễn Hoàng Đăng

**Lượt 6.** Bắt đầu khi An báo đã gộp lượt 5. Cần `model` và `value_iteration`. Quy định chung: [00-README.md](00-README.md).

## Việc cần làm
Viết Policy Iteration gồm Policy Evaluation và Policy Improvement (mục 4d), so sánh với Value Iteration.

## File phải nộp
`src/policy_iteration.py`, `tests/test_policy_iteration.py`, `results/vi_vs_pi_cost.png`, `report/09-policy-iteration.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `policy_iteration(model, gamma=0.99, tol=1e-6)` | `Model` | `(policy, V, info)` |
| `plot_cost(vi_info, pi_info, path)` | `info` của VI và PI, đường dẫn PNG | file PNG |

- Định dạng `policy`, `V` giống [Value Iteration](08-value-iteration.md).
- `info`: `{"iters": số lần cải thiện policy, "eval_sweeps": tổng số lượt quét khi đánh giá, "sec": thời gian}`.
- Dừng khi policy không đổi.
- Biểu đồ: hai biểu đồ cột cạnh nhau, một bên là tổng số lượt quét (VI: `iters`, PI: `eval_sweeps`), một bên là thời gian (giây). Chạy `python src/policy_iteration.py` để đo và vẽ lại: 10 bins, 10.000 episodes, seed 0.

## Cần test
MDP nhỏ tự tạo: PI ra cùng policy với VI và V gần bằng nhau.

## Câu hỏi phải trả lời
1. Phương pháp nào tốn tài nguyên hơn, VI hay PI? Đo trên model thật (10 bins, 10.000 episodes) bằng `collect_transitions` và `build_model`: số vòng, số lượt quét, thời gian.

Gửi số liệu đo cho Hữu An để trả lời câu hội tụ.

## Xong khi
Test đạt, báo cáo có biểu đồ và bảng so sánh từ lần chạy thật và cách đo.
