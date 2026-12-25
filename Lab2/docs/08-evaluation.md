# 08. Hướng dẫn: Đánh giá và learning curve — Huỳnh Công Xuân Bảo

**Lượt 5.** Bắt đầu khi An báo đã gộp cả lượt 3 và lượt 4. Quy trình git và quy định chung (gồm quy định comment): [00-README.md](00-README.md).

## Việc cần làm
Viết hàm đánh giá policy đã học, hàm chạy trọn một lần thí nghiệm, vẽ learning curve của Q-learning và SARSA trên cùng biểu đồ, rồi so sánh khi `is_slippery=True`.

## File phải nộp
`src/evaluate.py`, `tests/test_evaluate.py`, `results/learning_curve.png`, `report/08-evaluation.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `evaluate(Q, env, episodes, seed)` | bảng Q, môi trường, số episode, seed | dict `win`, `fall`, `timeout` (tỉ lệ 0..1), `mean_steps` (số bước trung bình mỗi episode) |
| `run_one(algo, decay, seed, is_slippery=True)` | `"q_learning"` hoặc `"sarsa"`, hệ số decay, seed train | dict `algo`, `decay`, `seed`, `Q`, `history`, `eval` |
| `moving_average(x, window)` | mảng, độ dài cửa sổ | mảng dài `len(x) - window + 1` |
| `plot_learning_curves(histories, path)` | dict `{tên thuật toán: list history}`, đường dẫn PNG | file PNG |

- `evaluate` chọn action bằng `epsilon_greedy` với ε = 0 và **không cập nhật Q**.
- `run_one` train với siêu tham số trong `config.py`, sau đó đánh giá `EVAL_EPISODES` episode với seed = seed train + 1000. Vân Anh và Hoàng Đăng sẽ gọi lại hàm này. Tên thuật toán lạ thì báo `ValueError`.
- Biểu đồ: trục ngang là episode, trục dọc là tỉ lệ thắng (trung bình trượt `WINDOW` episode). Mỗi thuật toán một đường trung bình qua các seed, kèm dải mờ ± độ lệch chuẩn. Giá trị đầu tiên của đường nằm ở episode thứ `WINDOW`.
- Chạy `python src/evaluate.py`: train 2 thuật toán × 5 seed ở `EPS_DECAY`, in bảng kết quả và vẽ biểu đồ. Một lần train mất khoảng 1 phút, nên chạy song song bằng `concurrent.futures.ProcessPoolExecutor`. Trên Windows, phần này phải nằm trong `if __name__ == "__main__":`.

## Cần test
Dùng `is_slippery=False` và Q tự đặt để biết trước kết quả, không cần train:
- Q chỉ đường 0 → 4 → 8 → 9 → 13 → 14 → 15: `win` = 1, `mean_steps` = 6.
- Q chỉ đường 0 → 1 → 5: `fall` = 1.
- Q luôn đi trái: `timeout` = 1.

Ngoài ra: ba tỉ lệ cộng lại bằng 1; `evaluate` không làm đổi Q; `moving_average` đúng trên mảng nhỏ tính tay; `episodes=0` báo lỗi.

## Câu hỏi phải trả lời
So sánh hai thuật toán khi `is_slippery=True`:
1. Bảng tỉ lệ thắng, rơi hố, hết giờ khi đánh giá (trung bình ± độ lệch chuẩn qua 5 seed).
2. Thuật toán nào học nhanh hơn, ổn định hơn? Dựa vào learning curve.
3. Vì sao tỉ lệ thắng khi đánh giá cao hơn cuối quá trình train? Vì sao không thể đạt 100%? (policy tối ưu cũng chỉ khoảng 74%)

Chênh lệch nhỏ hơn độ lệch chuẩn giữa các seed thì kết luận là chưa thấy khác biệt rõ.

## Xong khi
Test đạt, biểu đồ tạo được từ code và có trong báo cáo, tỉ lệ thắng trung bình của mỗi thuật toán ≥ 70%. Nếu thấp hơn thì báo An, không tự đổi siêu tham số.
