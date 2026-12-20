# 07. Hướng dẫn: Model từ samples — Huỳnh Công Xuân Bảo

**Lượt 4.** Bắt đầu khi An báo đã gộp lượt 3, không cần chờ lượt 2. Cần `discretize` của Thanh Bình. Quy định chung: [00-README.md](00-README.md).

## Việc cần làm
Thu transitions bằng random agent, ước lượng P̂(s'|s,a) = count(s,a,s') / count(s,a) và R̂(s,a) (mục 4c).

## File phải nộp
`src/model.py`, `tests/test_model.py`, `results/reward_by_samples.png` (sau lượt 7), `report/07-transition-model.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm và dữ liệu cần viết
**`collect_transitions(episodes, seed=0)`** trả về dict các mảng numpy cùng độ dài: `obs` (N,4), `action`, `reward`, `next_obs` (N,4), `terminated` (bool), `episode` (đánh số từ 0).
- Episode thứ `ep` gọi `reset(seed=seed*100000 + ep)`; bộ sinh action khởi tạo bằng `seed`.
- `episodes < 1` thì báo `ValueError`.

**`Model`** là dataclass (để VI, PI tạo được MDP nhỏ khi test):

| Thuộc tính | Nội dung |
| --- | --- |
| `n_states` | `bins⁴`; state thất bại có chỉ số `n_states` |
| `visited` | bool `(n_states, 2)` |
| `n_sa` | số mẫu `(n_states, 2)` |
| `R` | R̂ `(n_states, 2)` |
| `P_sa`, `P_next`, `P_prob` | ba mảng cùng độ dài, mỗi phần tử là một bộ (s,a,s') đã thấy: `P_sa = s*2 + a`, `P_next = s'`, `P_prob = P̂` |

**`build_model(transitions, bins=10)`** trả về `Model`. Dòng có `terminated` thì s' = `n_states`; dòng bị `truncated` thì s' là state bình thường.

**`q_values(model, V, gamma=0.99)`**: `V` dài `n_states + 1`; trả về `(n_states, 2)` với Q = R̂ + γ Σ P̂ V(s'); (s,a) chưa thấy thì Q = 0.

**`plot_reward_by_samples(results, path)`** vẽ từ nội dung `results.json`, lấy các dòng 10 bins: hai biểu đồ cạnh nhau, trục ngang là số episodes (thang log), một bên là `reward_mean`, một bên là `sa_visited_pct`, lấy trung bình 5 seed kèm thanh độ lệch chuẩn. Chạy `python src/model.py` để vẽ lại.

## Cần test
Tổng `P_prob` của mỗi (s,a) đã thấy bằng 1; dữ liệu tự tạo cho P̂, R̂ đúng như tính tay; `terminated` đi về state thất bại; `q_values` đúng trên ví dụ nhỏ. Không lập bảng P̂ đầy đủ (quá lớn).

## Câu hỏi phải trả lời
1. Cần bao nhiêu samples để ước lượng tốt?
2. Model ước lượng có chính xác không?

## Bổ sung sau lượt 7
Lấy kết quả 100, 500, 1.000, 10.000 episodes trong `results/results.json`, vẽ `results/reward_by_samples.png` và trả lời hai câu trên bằng số liệu.

## Xong khi
Test đạt; báo cáo mô tả cách ước lượng, số liệu và biểu đồ chờ lượt 7 ghi rõ là chờ.
