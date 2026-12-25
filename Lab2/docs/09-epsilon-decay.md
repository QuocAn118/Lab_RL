# 09. Hướng dẫn: Thí nghiệm epsilon decay — Nguyễn Thị Vân Anh

**Lượt 6.** Bắt đầu khi An báo đã gộp lượt 5. Cần `evaluate` của Xuân Bảo. Quy trình git và quy định chung (gồm quy định comment): [00-README.md](00-README.md).

## Việc cần làm
Train cả hai thuật toán với ba mức decay (nhanh, vừa, chậm), so sánh quá trình học và kết quả cuối.

## File phải nộp
`src/decay_experiment.py`, `tests/test_decay_experiment.py`, `results/epsilon_decay.png`, `report/09-epsilon-decay.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `run_decay(decays, seeds)` | các mức decay, các seed | dict `{(tên thuật toán, decay): list kết quả của evaluate.run_one}` |
| `plot_decay(results, path)` | dict ở trên, đường dẫn PNG | file PNG |

- Không viết lại vòng lặp train: gọi `evaluate.run_one` cho từng cặp (thuật toán, decay, seed).
- Có 30 lần train, mỗi lần khoảng 1 phút. Chạy song song bằng `concurrent.futures.ProcessPoolExecutor` để khỏi chờ hơn nửa tiếng. Trên Windows, chỗ gọi `run_decay` phải nằm trong `if __name__ == "__main__":`.
- Biểu đồ có hai khung, mỗi thuật toán một khung, dùng chung trục dọc. Mỗi khung có 3 đường tỉ lệ thắng (trung bình trượt, trung bình qua các seed) ứng với 3 mức decay. Dùng lại `evaluate.moving_average`.
- Chạy `python src/decay_experiment.py` với `DECAYS` và `SEEDS`, in bảng kết quả và vẽ biểu đồ.

## Cần test
Thay `evaluate.run_one` bằng hàm giả trả kết quả ngay thì test mới nhanh (tiến trình con không thấy hàm giả, nên khi chỉ có một việc thì gọi thẳng, không mở tiến trình): đủ khóa (thuật toán, decay), đủ seed, đúng thứ tự seed; `plot_decay` tạo được file PNG từ dữ liệu nhỏ tự đặt.

## Câu hỏi phải trả lời
**Phân tích epsilon decay (Bài 2):**
1. ε giảm nhanh, vừa, chậm ảnh hưởng thế nào tới tốc độ học và tỉ lệ thắng cuối cùng?
2. Hai thuật toán có phản ứng giống nhau không?

Với 0,9999, sau 20.000 episode ε vẫn còn khoảng 0,14. Vì vậy cần nhìn cả hai con số: tỉ lệ thắng lúc train (có khám phá) và lúc đánh giá (ε = 0).

**Câu 5 của đề:** đồ thị tổng reward dao động mạnh, không tăng theo thời gian. Nêu ba nguyên nhân có thể và cách khắc phục. Nguyên nhân nào thấy được trong thí nghiệm của mình thì dẫn số liệu.

## Xong khi
Test đạt, đủ 3 mức decay × 2 thuật toán × 5 seed, báo cáo có biểu đồ, bảng trung bình ± độ lệch chuẩn và trả lời đủ câu hỏi.
