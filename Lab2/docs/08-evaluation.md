# 08. Hướng dẫn: Đánh giá và learning curve — Huỳnh Công Xuân Bảo

**Lượt 5.** Bắt đầu khi An báo đã gộp cả lượt 3 và lượt 4. Quy trình git và quy định chung (gồm quy định comment): [00-README.md](00-README.md).

## Việc cần làm
Viết hàm đánh giá policy đã học, hàm chạy trọn một lần thí nghiệm, vẽ learning curve của Q-learning và SARSA trên cùng biểu đồ, rồi so sánh khi `is_slippery=True`. Sau đó chạy thêm map 8x8 và so sánh với 4x4.

## File phải nộp
`src/evaluate.py`, `tests/test_evaluate.py`, `results/learning_curve.png`, `results/map_comparison.png`, `report/08-evaluation.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `evaluate(Q, env, episodes, seed)` | bảng Q, môi trường, số episode, seed | dict `win`, `fall`, `timeout` (tỉ lệ 0..1), `mean_steps` (số bước trung bình mỗi episode) |
| `run_one(algo, decay, seed, map_name="4x4", is_slippery=True)` | `"q_learning"` hoặc `"sarsa"`, hệ số decay, seed train, map, có trơn hay không | dict `algo`, `decay`, `seed`, `map_name`, `Q`, `history`, `eval` |
| `run_many(jobs)` | list tuple tham số của `run_one`, ví dụ `("sarsa", 0.9995, 0, "8x8")` | list kết quả, cùng thứ tự với `jobs` |
| `optimal_win_rate(env)` | môi trường | tỉ lệ thắng cao nhất có thể (mức trần) |
| `moving_average(x, window)` | mảng, độ dài cửa sổ | mảng dài `len(x) - window + 1` |
| `plot_learning_curves(histories, path)` | dict `{tên thuật toán: list history}`, đường dẫn PNG | file PNG |
| `plot_map_comparison(results, ceilings, path)` | dict `{(map, thuật toán): list kết quả run_one}`, dict `{map: mức trần}`, đường dẫn PNG | file PNG |

- `evaluate` chọn action bằng `epsilon_greedy` với ε = 0 và **không cập nhật Q**.
- `run_one` train với siêu tham số trong `config.py`, sau đó đánh giá `EVAL_EPISODES` episode với seed = seed train + 1000. Vân Anh và Hoàng Đăng sẽ gọi lại hàm này. Tên thuật toán lạ thì báo `ValueError`.
- `run_many` chạy các `run_one` song song bằng `concurrent.futures.ProcessPoolExecutor`. Trên Windows, chỗ gọi hàm này phải nằm trong `if __name__ == "__main__":`.
- `optimal_win_rate` tính bằng quy hoạch động trên `env.unwrapped.P`, không cần train. Bắt đầu với V = 0, lặp đúng số bước tối đa của map: V mới(s) = max_a Σ p · (r + V(s') nếu chưa kết thúc). Kết quả là V của ô 0.
- Learning curve: trục ngang là episode, trục dọc là tỉ lệ thắng (trung bình trượt `WINDOW` episode). Mỗi thuật toán một đường trung bình qua các seed, kèm dải mờ ± độ lệch chuẩn. Giá trị đầu tiên của đường nằm ở episode thứ `WINDOW`.
- So sánh map: hai khung cạnh nhau, dùng chung trục dọc, mỗi map một khung. Vẽ đường như learning curve, thêm đường ngang ở mức trần của map đó.
- Chạy `python src/evaluate.py`: train 2 map × 2 thuật toán × 5 seed ở `EPS_DECAY` bằng `run_many`, in bảng kết quả và vẽ hai biểu đồ. Một lần train mất khoảng 1,5–2 phút với 4x4, ước tính 3 phút với 8x8.

## Cần test
Dùng `is_slippery=False` và Q tự đặt để biết trước kết quả, không cần train:
- Q chỉ đường 0 → 4 → 8 → 9 → 13 → 14 → 15: `win` = 1, `mean_steps` = 6.
- Q chỉ đường 0 → 1 → 5: `fall` = 1.
- Q luôn đi trái: `timeout` = 1.
- `optimal_win_rate`: bằng 1 khi không trơn; khi trơn, khoảng 0,744 với 4x4 và 0,913 với 8x8.

Ngoài ra: ba tỉ lệ cộng lại bằng 1; `evaluate` không làm đổi Q; `moving_average` đúng trên mảng nhỏ tính tay; `episodes=0` báo lỗi.

## Câu hỏi phải trả lời
So sánh hai thuật toán khi `is_slippery=True`, map 4x4:
1. Bảng tỉ lệ thắng, rơi hố, hết giờ khi đánh giá (trung bình ± độ lệch chuẩn qua 5 seed).
2. Thuật toán nào học nhanh hơn, ổn định hơn? Dựa vào learning curve.
3. Vì sao tỉ lệ thắng khi đánh giá cao hơn cuối quá trình train? Vì sao không thể đạt 100%? (policy tối ưu cũng chỉ khoảng 74%)

So sánh map 4x4 và 8x8:

4. Trên mỗi map, tỉ lệ thắng cách mức trần bao xa?
5. Map nào học chậm hơn, kém ổn định giữa các seed hơn? Vì sao số state lớn làm Q-table khó học hơn?

Không kết luận "8x8 dễ hơn" chỉ vì tỉ lệ thắng cao hơn: hai map khác số bước tối đa và cách đặt hố, nên mức trần khác nhau.

Chênh lệch nhỏ hơn độ lệch chuẩn giữa các seed thì kết luận là chưa thấy khác biệt rõ.

## Xong khi
Test đạt, hai biểu đồ tạo được từ code và có trong báo cáo, tỉ lệ thắng trung bình trên 4x4 của mỗi thuật toán ≥ 70%. Map 8x8 không có ngưỡng, chỉ báo đúng số đo. Nếu 4x4 không đạt ngưỡng thì báo An, không tự đổi siêu tham số.
