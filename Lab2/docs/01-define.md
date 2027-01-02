# Lab 2 — 01. Define

### Bài toán
Tìm đường từ START đến GOAL trên mặt băng trơn mà không rơi xuống hố. Agent không biết trước model của môi trường, chỉ học từ trải nghiệm bằng Q-learning (off-policy) và SARSA (on-policy). Đề bài: [Đề_Lab2.md](../Đề_Lab2.md).

### Người dùng
Nhóm 7 thành viên thực hiện; giảng viên chấm bài.

### Input / Output
- **Input:** môi trường FrozenLake của Gymnasium, map chính 4x4 (16 state), map phụ 8x8 (64 state).
- **Output:** Q-table và policy của hai thuật toán, biểu đồ, số liệu thí nghiệm, báo cáo trả lời câu hỏi của đề (tiếng Việt), video demo so sánh hai thuật toán.

### Phạm vi
| Mục đề | Nội dung |
| --- | --- |
| Bài 1 | Q-table, ε-greedy, Q-learning |
| Bài 2 | SARSA, learning curve chung, so sánh khi `is_slippery=True`, thay đổi epsilon decay, độ an toàn |
| C | 5 câu hỏi |

**Ngoài phạm vi:** map ngẫu nhiên, môi trường khác FrozenLake, Expected SARSA, mạng neural.

### Thí nghiệm
| # | Thí nghiệm | Cấu hình |
| --- | --- | --- |
| 1 | So sánh Q-learning và SARSA | `is_slippery=True`, cấu hình chính, 5 seed |
| 2 | Epsilon decay | 0,99 / 0,9995 / 0,9999, cả hai thuật toán, 5 seed |
| 3 | Độ an toàn | tỉ lệ rơi hố khi train và khi đánh giá, lấy từ các lần chạy của thí nghiệm 1 |
| 4 | Kiểm tra thuật toán | `is_slippery=False`, 1 seed |
| 5 | So sánh map 4x4 và 8x8 | `is_slippery=True`, cấu hình chính, cả hai thuật toán, 5 seed |
| 6 | Kiểm tra trên 8x8 cho video demo | `is_slippery=False`, cấu hình chính, cả hai thuật toán, 5 seed; Nguyễn Quốc An chạy riêng, `main.py` không cần chạy |

Thí nghiệm 1 đến 4 chỉ dùng map 4x4.

Cấu hình chính nằm ở mục Siêu tham số trong [02-design.md](02-design.md). Kết quả nhiều seed báo trung bình ± độ lệch chuẩn giữa các seed.

### Ràng buộc
Python 3.13; `gymnasium`, `numpy`, `matplotlib`; thêm `imageio-ffmpeg` nếu muốn quay lại video demo; chạy bằng CPU. Code tách module trong `src/`, test trong `tests/`, kết quả trong `results/`, tài liệu và hướng dẫn trong `docs/`, báo cáo trong `report/`.

### Tiêu chí đánh giá
- Map 4x4, `is_slippery=True`: tỉ lệ thắng khi đánh giá của mỗi thuật toán đạt trung bình ≥ 70% (policy tối ưu đạt khoảng 74% trong giới hạn 100 bước).
- Map 8x8: có tỉ lệ thắng của hai thuật toán kèm mức trần của map (khoảng 91% trong giới hạn 200 bước). Không đặt ngưỡng đạt.
- Map 4x4, `is_slippery=False`: cả hai thuật toán tới đích bằng đường ngắn nhất, 6 bước.
- Learning curve cho thấy tỉ lệ thắng tăng theo số episode.
- Có số liệu cho cả 6 thí nghiệm.
- Có đủ các biểu đồ trong `results/` (danh sách ở [02-design.md](02-design.md)), tạo lại được từ code.
- Mỗi câu hỏi trong đề có câu trả lời.
- Test chạy đạt; lệnh chạy trong README dùng được.

### Phân công
Mỗi thành viên tự viết code, test và file báo cáo của phần mình. Nguyễn Quốc An viết tài liệu chung, hướng dẫn và gộp báo cáo. Mỗi lab mỗi người nhận một loại việc khác các lab trước.

| Thành viên | Code | Báo cáo (trong `report/`) | Mục đề |
| --- | --- | --- | --- |
| Hồ Hữu An | `config`, `env_info` | `04-environment.md` | B: khởi tạo và đặc điểm môi trường |
| Nguyễn Thanh Bình | `policy` | `05-epsilon-greedy.md` | Bài 1: ε-greedy; câu 3 |
| Nguyễn Quốc An | `q_learning`, `demo` | `06-q-learning.md` | Bài 1; câu 1; video demo |
| Phạm Hải Đăng | `sarsa` | `07-sarsa.md` | Bài 2: cài đặt SARSA; câu 2 |
| Huỳnh Công Xuân Bảo | `evaluate` | `08-evaluation.md` | Bài 2: learning curve chung, so sánh khi `is_slippery=True`; so sánh map 4x4 và 8x8 |
| Nguyễn Thị Vân Anh | `decay_experiment` | `09-epsilon-decay.md` | Bài 2: epsilon decay; câu 5 |
| Nguyễn Hoàng Đăng | `safety`, `main` | `10-safety-analysis.md` | Bài 2: vì sao SARSA thường "an toàn" hơn; câu 4 |
