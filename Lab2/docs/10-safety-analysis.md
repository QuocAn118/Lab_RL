# 10. Hướng dẫn: Độ an toàn và chạy toàn bộ — Nguyễn Hoàng Đăng

**Lượt 7.** Bắt đầu khi An báo đã gộp lượt 6. Cần mọi module trước đó. Quy trình git và quy định chung (gồm quy định comment): [00-README.md](00-README.md).

## Việc cần làm
Đo tỉ lệ rơi hố của Q-learning và SARSA trên map 4x4, giải thích vì sao SARSA thường "an toàn" hơn, và viết file chạy toàn bộ thí nghiệm.

## File phải nộp
`src/safety.py`, `src/main.py`, `tests/test_safety.py`, toàn bộ `results/` (gồm `results.json`, `safety.png`), `report/10-safety-analysis.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `fall_rates(history, last)` | history của một lần train, số episode cuối cần xét | dict `{"all": tỉ lệ rơi hố cả quá trình, "last": tỉ lệ của `last` episode cuối}` |
| `plot_safety(rates, path)` | dict `{tên thuật toán: {"all": [...], "last": [...], "eval": [...]}}`, mỗi list có một giá trị cho mỗi seed | file PNG, biểu đồ cột có thanh độ lệch chuẩn |

- `last` < 1 hoặc lớn hơn số episode thì báo `ValueError`. Thí nghiệm dùng `last=1000`.
- Giá trị `eval` lấy từ `fall` trong kết quả của `evaluate.run_one`.

**`main.py`** (chạy `python src/main.py`):
1. Gọi `run_decay(DECAYS, SEEDS)` **một lần**. Kết quả ở `EPS_DECAY` dùng luôn cho so sánh chính, learning curve và độ an toàn, không train lại.
2. Gọi `evaluate.run_many` cho map 8x8: 2 thuật toán × 5 seed ở `EPS_DECAY`. Phần 4x4 của biểu đồ so sánh map lấy từ bước 1.
3. Gọi `run_one` với map 4x4, `is_slippery=False`, seed 0, cho mỗi thuật toán.
4. Vẽ lại đủ 7 biểu đồ (10 file) trong [02-design.md](02-design.md). Các ảnh `policy_*.png` và `q_convergence.png` dùng Q và history của seed 0.
5. Ghi `results/results.json`:

| Khóa | Nội dung |
| --- | --- |
| `config` | các siêu tham số đã dùng |
| `env_info` | kết quả `get_env_info` của hai map |
| `ceilings` | mức trần của hai map, từ `optimal_win_rate` |
| `runs` | danh sách 40 lần chạy trơn: `map_name`, `algo`, `decay`, `seed`, `win`, `fall`, `timeout`, `mean_steps`, `train_fall_all`, `train_fall_last` |
| `not_slippery` | như `runs`, cho 2 lần chạy không trơn |

Mọi lời gọi phải nằm trong `if __name__ == "__main__":` vì `run_decay` và `run_many` chạy song song. Không ghi `Q` và `history` vào JSON.

## Cần test
`fall_rates` đúng trên history nhỏ tự đặt; `last` không hợp lệ báo lỗi; `plot_safety` tạo được file PNG.

## Câu hỏi phải trả lời
1. Vì sao SARSA thường "an toàn" hơn Q-learning? (Bài 2)
2. Câu 4 của đề: trong môi trường rủi ro cao, thuật toán nào học an toàn hơn? Vì sao?

Tách rõ hai phần trong báo cáo:
- **Lý thuyết:** target của SARSA tính cả những bước khám phá ngẫu nhiên, target của Q-learning thì giả định luôn chọn hành động tốt nhất. Từ đó suy ra cách mỗi thuật toán đánh giá ô nằm cạnh hố.
- **Số liệu:** ghi đúng số đo được. Khi chạy nháp, hai thuật toán gần như ngang nhau, nên có thể nhóm cũng không thấy SARSA an toàn hơn. Nếu vậy thì nói thẳng và giải thích vì sao: rơi hố chỉ nhận reward 0 chứ không bị phạt, và ε cuối chỉ còn 0,01 nên hai target gần giống nhau.

## Xong khi
Test đạt, `main.py` chạy hết từ máy sạch đã cài thư viện, `results/` đủ 10 ảnh và `results.json`, báo cáo trả lời đủ bằng số liệu trong `results/`. Hai lần chạy không trơn phải tới đích trong 6 bước.
