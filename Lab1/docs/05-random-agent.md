# 05. Hướng dẫn: Random Agent — Nguyễn Thị Vân Anh

**Lượt 2.** Bắt đầu khi An báo đã gộp lượt 1. Quy trình git và quy định chung: [00-README.md](00-README.md).

## Việc cần làm
Viết Random Agent cho `CartPole-v1` và `MountainCar-v0`, chạy ít nhất 100 episodes mỗi môi trường, vẽ learning curve.

## File phải nộp
`src/random_agent.py`, `tests/test_random_agent.py`, `results/random_learning_curve.png`, `report/05-random-agent.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `run_random(name, episodes=100, seed=0)` | tên môi trường, số episodes, seed | mảng numpy dài `episodes`, mỗi phần tử là tổng reward của một episode |
| `plot_learning_curve(curves, path)` | dict `{tên env: mảng reward}`, đường dẫn PNG | ghi file PNG, mỗi môi trường một biểu đồ, có đường reward trung bình |

- `episodes < 1` thì báo `ValueError`.
- Episode kết thúc khi `terminated` hoặc `truncated`.
- Cùng seed phải ra cùng kết quả (nhớ seed cả `action_space`).
- Chạy `python src/random_agent.py` phải tạo lại được file PNG.

## Cần test
Số phần tử trả về; cùng seed ra cùng kết quả; `episodes=0` báo lỗi; khoảng giá trị reward hợp lý của từng môi trường.

## Câu hỏi phải trả lời
1. Reward trung bình của random agent là bao nhiêu?
2. Có xu hướng tăng theo thời gian không?
3. Random agent có hội tụ không?
4. Vì sao cần một policy học được?

## Xong khi
Test đạt, PNG tạo được từ code, báo cáo trả lời đủ 4 câu kèm số liệu và biểu đồ.
