# Lab 1 — 03. Plan

## Thứ tự làm việc
Làm theo lượt: người trước bàn giao xong thì người sau mới bắt đầu. Riêng lượt 2 và 3 làm song song ngay sau lượt 1; lượt 4 chỉ chờ lượt 3, không chờ lượt 2. Lượt 2 phải xong trước lượt 7.

| Lượt | Người | Phải nộp | Nhận từ lượt trước | Cách kiểm chứng | Trạng thái |
| --- | --- | --- | --- | --- | --- |
| 0 | Nguyễn Quốc An | tài liệu chung, hướng dẫn cho 6 bạn | — | cả nhóm đọc được và biết việc của mình | Xong |
| 1 | Nguyễn Quốc An | `pytest.ini`, `src/env_info.py`, `tests/test_env_info.py`, `report/04-environment.md` | — | test đúng số chiều observation và số action của hai môi trường | Xong |
| 2 | Nguyễn Thị Vân Anh | `src/random_agent.py`, test, biểu đồ 1, `report/05-random-agent.md` | cấu trúc thư mục và cách chạy test | chạy ≥ 100 episodes trên hai môi trường, có biểu đồ | Xong |
| 3 | Nguyễn Thanh Bình | `src/discretize.py`, test, `report/06-mdp-discretization.md` | — | test giá trị giữa khoảng, ngoài khoảng, `bins` không hợp lệ | Xong |
| 4 | Huỳnh Công Xuân Bảo | `src/model.py`, test, `report/07-transition-model.md` | `discretize` | tổng P̂ của mỗi (s,a) đã thấy bằng 1 | Xong |
| 5 | Hồ Hữu An | `src/value_iteration.py`, test, biểu đồ 4, `report/08-value-iteration.md` | `model` | đúng đáp án trên MDP nhỏ tính tay | Xong |
| 6 | Nguyễn Hoàng Đăng | `src/policy_iteration.py`, test, biểu đồ 5, `report/09-policy-iteration.md` | `model`, `value_iteration` | cùng policy với VI trên MDP nhỏ | Xong |
| 7 | Phạm Hải Đăng | `src/evaluate.py`, `src/main.py`, test, `results/`, biểu đồ 6, `report/10-evaluation-analysis.md` | tất cả module trên | `python src/main.py` chạy hết và ghi `results/` | Xong |
| Ngoài lượt | Nguyễn Hoàng Đăng | `src/demo.py`, test, `results/demo_cartpole.gif` | `discretize`, `model`, `value_iteration`, `policy_iteration` | chạy lại ra đúng file GIF đã nộp | Xong |

## Sau lượt 7
Các thí nghiệm cần đủ mọi module nên phần số liệu được bổ sung sau:

| Người | Bổ sung | Lấy từ |
| --- | --- | --- |
| Nguyễn Thanh Bình | biểu đồ 2 và kết quả 5/10/15 bins vào `06-mdp-discretization.md` | `results/` |
| Huỳnh Công Xuân Bảo | biểu đồ 3 và kết quả 100/500/1.000/10.000 episodes vào `07-transition-model.md` | `results/` |

Riêng Hồ Hữu An trả lời câu "phương pháp nào hội tụ nhanh hơn" sau lượt 6, bằng số liệu của Nguyễn Hoàng Đăng.

Cuối cùng Nguyễn Quốc An gộp các file trong `report/` theo thứ tự số và kiểm tra lại toàn bộ. **Đã xong:** bản gộp là [BAO-CAO-LAB1.md](../report/BAO-CAO-LAB1.md). Khi sửa file báo cáo nào thì sửa cả bản gộp.

## Điều kiện bàn giao (mọi lượt)
1. Test của phần mình chạy đạt.
2. File báo cáo của phần mình đã trả lời đủ câu hỏi được giao.
3. Đã commit trên nhánh của mình, chỉ gồm file của phần mình, và đã push.
4. Đã nhắn Nguyễn Quốc An.
5. An kiểm tra, gộp nhánh vào `main` và báo người lượt sau.

Quy trình git xem [00-README.md](00-README.md).

## Rủi ro
- Một lượt trễ thì các lượt cần code của nó phải chờ. Lượt 2 trễ thì chỉ ảnh hưởng lượt 7.
- Lượt 2 và 3 cùng sửa `11-ai-usage.md` nên khi gộp có thể xung đột; giữ lại dòng của cả hai người.
- Module làm sai hàm trong [02-design.md](02-design.md) thì lượt sau không ghép được.
