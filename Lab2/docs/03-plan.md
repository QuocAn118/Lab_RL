# Lab 2 — 03. Plan

## Thứ tự làm việc
Làm theo lượt: người trước bàn giao xong thì người sau mới bắt đầu. Riêng lượt 3 và 4 làm song song ngay sau lượt 2. Lab 2 chạy ngay, không chờ Lab 1 xong.

| Lượt | Người | Phải nộp | Nhận từ lượt trước | Cách kiểm chứng | Trạng thái |
| --- | --- | --- | --- | --- | --- |
| 0 | Nguyễn Quốc An | tài liệu chung, hướng dẫn cho 6 bạn | — | cả nhóm đọc được và biết việc của mình | Xong |
| 1 | Hồ Hữu An | `pytest.ini`, `src/config.py`, `src/env_info.py`, test, `report/04-environment.md` | — | test đúng số state, 4 action, giới hạn bước của cả hai map | Xong |
| 2 | Nguyễn Thanh Bình | `src/policy.py`, test, biểu đồ 1, `report/05-epsilon-greedy.md` | `config` | ε = 0 luôn chọn Q lớn nhất, ε = 1 chọn đều các action, Q bằng nhau thì chọn ngẫu nhiên | Xong |
| 3 | Nguyễn Quốc An | `src/q_learning.py`, test, biểu đồ 2 và 3, `report/06-q-learning.md` | `env_info`, `policy` | một bước cập nhật đúng số tính tay; không trơn thì tới đích trong 6 bước | Xong |
| 4 | Phạm Hải Đăng | `src/sarsa.py`, test, `report/07-sarsa.md` | `env_info`, `policy` | như lượt 3, target dùng đúng a' được chọn | Xong |
| 5 | Huỳnh Công Xuân Bảo | `src/evaluate.py`, test, biểu đồ 4 và 7, `report/08-evaluation.md` | `q_learning`, `sarsa` | ba tỉ lệ cộng lại bằng 1; tỉ lệ thắng trên 4x4 ≥ 70% ở cấu hình chính | Xong |
| 6 | Nguyễn Thị Vân Anh | `src/decay_experiment.py`, test, biểu đồ 5, `report/09-epsilon-decay.md` | `evaluate` | đủ 3 mức decay × 2 thuật toán × 5 seed | Xong |
| 7 | Nguyễn Hoàng Đăng | `src/safety.py`, `src/main.py`, test, `results/`, biểu đồ 6, `report/10-safety-analysis.md` | tất cả module trên | `python src/main.py` chạy hết và ghi `results/` | Xong |
| Ngoài lượt | Nguyễn Quốc An | `src/demo.py`, test, `results/demo.mp4` | `env_info`, `policy`, `evaluate` | các ván trên video trùng với các ván đầu của `evaluate` | Xong |

## Sau lượt 7
Nguyễn Quốc An gộp các file trong `report/` theo thứ tự số, đối chiếu số liệu trong báo cáo với `results/` và kiểm tra lại toàn bộ. **Đã xong:** bản gộp là [BAO-CAO-LAB2.md](../report/BAO-CAO-LAB2.md). Khi sửa file báo cáo nào thì sửa cả bản gộp.

## Điều kiện bàn giao (mọi lượt)
1. Test của phần mình chạy đạt.
2. Code đã có comment và docstring theo quy định trong [00-README.md](00-README.md).
3. File báo cáo của phần mình đã trả lời đủ câu hỏi được giao.
4. Đã commit trên nhánh của mình, chỉ gồm file của phần mình, và đã push.
5. Đã nhắn Nguyễn Quốc An.
6. An kiểm tra, gộp nhánh vào `main` và báo người lượt sau.

Quy trình git xem [00-README.md](00-README.md).

## Rủi ro
- Một lượt trễ thì các lượt cần code của nó phải chờ. Lượt 5 cần cả lượt 3 và 4.
- Phạm Hải Đăng (lượt 4) và Nguyễn Hoàng Đăng (lượt 7) còn việc ở Lab 1, có thể trùng thời gian.
- Lượt 3 và 4 cùng sửa `11-ai-usage.md` nên khi gộp có thể xung đột; giữ lại dòng của cả hai người.
- Module làm sai hàm trong [02-design.md](02-design.md) thì lượt sau không ghép được.
