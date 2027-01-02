# Lab 1 — Nền tảng Reinforcement Learning (đọc file này đầu tiên)

Làm quen Gymnasium với `CartPole-v1` và `MountainCar-v0`, viết Random Agent, mô hình hóa CartPole thành MDP rời rạc và giải bằng Value Iteration, Policy Iteration.

## Thứ tự đọc
1. [Đề bài](../Đề_Lab1.md)
2. `00-README.md` (file này): cài đặt và quy định chung
3. [01-define.md](01-define.md): phạm vi, tiêu chí, ai làm phần nào
4. [02-design.md](02-design.md): cấu trúc code, tên hàm, quyết định kỹ thuật
5. [03-plan.md](03-plan.md): thứ tự lượt và điều kiện bàn giao
6. File hướng dẫn của mình (`04` đến `10`)

## Cài đặt và chạy
Các lệnh chạy trong thư mục `Lab1/`.

```bash
pip install "gymnasium[classic-control]" numpy matplotlib pytest
python -m pytest          # chạy test (có từ lượt 1)
python src/main.py        # chạy toàn bộ thí nghiệm (có sau lượt 7)
```

Xem demo CartPole so sánh Random Agent, Value Iteration và Policy Iteration (bản quay sẵn: [demo_cartpole.gif](../results/demo_cartpole.gif)):

```bash
python src/demo.py                                        # mở cửa sổ xem trực tiếp
python src/demo.py --save-gif results/demo_cartpole.gif   # xuất lại file GIF
```

## Quy trình làm việc
Mỗi người làm trên nhánh của mình, không làm thẳng trên `main`. Tên nhánh tự đặt.

1. Chờ tới lượt (xem [03-plan.md](03-plan.md)).
2. Kéo `main` mới nhất, tạo nhánh của mình từ đó:
   ```bash
   git switch main
   git pull
   git switch -c <nhánh-của-bạn>
   ```
3. Làm phần của mình, chỉ sửa file của mình.
4. Chạy test, commit, rồi `git push -u origin <nhánh-của-bạn>`.
5. Nhắn Nguyễn Quốc An. An kiểm tra và gộp nhánh vào `main`.
6. An báo người lượt sau bắt đầu.

## Quy định chung
- Đặt đúng tên file, tên hàm, input và output như trong [02-design.md](02-design.md). Cần đổi thì báo An trước.
- Mỗi module `src/<module>.py` có test `tests/test_<module>.py`.
- Số liệu trong báo cáo phải lấy từ lần chạy thật; chưa đo thì ghi là chưa đo.
- Hiểu phần mình nộp và giải thích được khi giảng viên hỏi.
- Ai dùng AI thì tự điền dòng của mình trong `11-ai-usage.md`: công cụ, mục đích, AI hỗ trợ gì, mình làm gì.

## Mẫu file báo cáo
Mỗi người một file trong `report/`, viết tiếng Việt, theo các mục:

```markdown
# <Số>. <Tên phần> — <Họ tên>

## Cách làm
## Kết quả
## Trả lời câu hỏi
## Giới hạn
```
