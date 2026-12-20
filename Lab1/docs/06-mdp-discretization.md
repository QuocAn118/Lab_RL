# 06. Hướng dẫn: MDP và rời rạc hóa — Nguyễn Thanh Bình

**Lượt 3.** Bắt đầu khi An báo đã gộp lượt 1, làm song song với lượt 2. Quy trình git và quy định chung: [00-README.md](00-README.md).

## Việc cần làm
Mô hình hóa CartPole dưới dạng MDP (mục 4a) và viết hàm rời rạc hóa state (mục 4b).

## File phải nộp
`src/discretize.py`, `tests/test_discretize.py`, `results/reward_by_bins.png` (sau lượt 7), `report/06-mdp-discretization.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `discretize(obs, bins=10)` | mảng `(N,4)` gồm (x, ẋ, θ, θ̇) | mảng `N` số nguyên trong `0..bins⁴−1` |
| `plot_reward_by_bins(results, path)` | nội dung `results.json`, đường dẫn PNG | file PNG |

- Khoảng chia: x ±2,4; ẋ ±3; θ ±0,21; θ̇ ±3,5. Chia đều mỗi khoảng thành `bins` phần.
- Giá trị ngoài khoảng dồn vào bin biên.
- Chỉ số ghép theo thứ tự (x, ẋ, θ, θ̇), θ̇ thay đổi nhanh nhất (giống `np.ravel_multi_index`).
- `bins < 1` thì báo `ValueError`.
- Biểu đồ: trục ngang là số bins, trục dọc là trung bình `reward_mean` của 5 seed kèm thanh độ lệch chuẩn; mỗi mức episodes một đường. Chạy `python src/discretize.py` để vẽ lại từ `results/results.json`.

## Cần test
Một điểm giữa khoảng; điểm dưới và trên khoảng; nhiều dòng cùng lúc; `bins` không hợp lệ.

## Câu hỏi phải trả lời
Trước hết xác định State, Action, Reward, Terminal condition của MDP CartPole.
1. Vì sao CartPole không phải MDP hữu hạn?
2. Vì sao không thể áp dụng trực tiếp Dynamic Programming?
3. Nếu tăng số bins thì điều gì xảy ra?
4. Trade-off giữa độ chính xác và chi phí tính toán?

## Bổ sung sau lượt 7
Vẽ `results/reward_by_bins.png`, đưa biểu đồ và kết quả 5, 10, 15 bins vào báo cáo và đối chiếu với câu 3, 4.

## Xong khi
Test đạt, báo cáo trả lời đủ; phần số liệu và biểu đồ bins ghi rõ "chờ lượt 7" cho tới khi có.
