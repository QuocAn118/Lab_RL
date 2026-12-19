# 10. Hướng dẫn: Đánh giá và phân tích — Phạm Hải Đăng

**Lượt 7.** Bắt đầu khi An báo đã gộp lượt 6. Cần mọi module trước đó. Quy định chung: [00-README.md](00-README.md).

## Việc cần làm
Viết hàm đánh giá policy trên môi trường thật, viết file chạy toàn bộ thí nghiệm, so sánh DP với Random Agent (mục 4e) và trả lời phần phân tích (mục 5).

## File phải nộp
`src/evaluate.py`, `src/main.py`, `tests/test_evaluate.py`, `results/results.json`, `results/reward_comparison.png`, `report/10-evaluation-analysis.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
**`evaluate(policy, bins=10, episodes=100, seed=1000000)`** chạy `CartPole-v1`, chọn action = `policy[discretize(obs, bins)]`, trả về mảng reward từng episode. Episode thứ `ep` gọi `reset(seed=seed + ep)`. `episodes < 1` thì báo `ValueError`.

**`plot_rewards(rewards, path)`** nhận dict `{tên: mảng reward}` của Random, VI, PI, vẽ biểu đồ hộp (boxplot) để thấy cả mức reward và độ ổn định.

**`main.py`** (chạy `python src/main.py`):
- Thu 10.000 episodes một lần cho mỗi seed 0..4; mức 100, 500, 1.000 lấy các episode đầu.
- Chạy VI cho mọi cấu hình: bins 5, 10, 15 × 4 mức samples × 5 seed, đánh giá 100 episodes.
- So VI với PI ở 10 bins, 10.000 episodes; vẽ `reward_comparison.png` từ reward của cả 5 seed.
- Ghi `results/results.json`:

| Khóa | Nội dung |
| --- | --- |
| `env_info` | kết quả `get_env_info` của hai môi trường |
| `random` | mean, std, min, max của mỗi môi trường |
| `grid` | danh sách: `bins`, `episodes`, `seed`, `transitions`, `sa_visited_pct`, `iters`, `sec`, `reward_mean`, `reward_std` |
| `compare` | `info` (bỏ `deltas` cho gọn), reward của VI và PI theo từng seed |

## Cần test
`evaluate` trả đúng số phần tử, reward trong `1..500`, cùng seed ra cùng kết quả, báo lỗi khi `episodes=0`.

## Câu hỏi phải trả lời
So sánh Policy từ DP với Random Agent theo reward trung bình, tốc độ hội tụ, độ ổn định. Sau đó:
1. Nếu state space rất lớn (ví dụ 100.000 trạng thái) thì DP còn khả thi không?
2. Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?
3. Ưu điểm và nhược điểm lớn nhất của model-based DP là gì?

## Xong khi
Test đạt, `main.py` chạy hết từ máy sạch đã cài thư viện, báo cáo có biểu đồ và trả lời đủ bằng số liệu trong `results/`. Nhắn Thanh Bình, Xuân Bảo bổ sung phần số liệu.
