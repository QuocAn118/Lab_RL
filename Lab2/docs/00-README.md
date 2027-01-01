# Lab 2 — Q-learning và SARSA trên FrozenLake (đọc file này đầu tiên)

Cài đặt Q-learning và SARSA bằng Q-table, huấn luyện trên FrozenLake (map chính 4x4, map phụ 8x8), rồi so sánh hai thuật toán.

## Thứ tự đọc
1. [Đề bài](../Đề_Lab2.md)
2. `00-README.md` (file này): cài đặt và quy định chung
3. [01-define.md](01-define.md): phạm vi, tiêu chí, ai làm phần nào
4. [02-design.md](02-design.md): cấu trúc code, tên hàm, siêu tham số
5. [03-plan.md](03-plan.md): thứ tự lượt và điều kiện bàn giao
6. File hướng dẫn của mình (`04` đến `10`)

## Cài đặt và chạy
Các lệnh chạy trong thư mục `Lab2/`.

```bash
pip install "gymnasium[toy-text]" numpy matplotlib pytest
python -m pytest          # chạy test (có từ lượt 1)
python src/main.py        # chạy toàn bộ thí nghiệm (có sau lượt 7)
```

Quay lại video demo `results/demo.mp4` (không bắt buộc, chỉ cần khi muốn tạo lại video):

```bash
pip install pygame imageio-ffmpeg   # pygame không cài được (ví dụ Python 3.14) thì dùng pygame-ce
python src/demo.py                  # train 8 lần rồi quay 5 cảnh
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
- Lấy siêu tham số từ `src/config.py`, không tự gõ lại số trong module.
- Mỗi module `src/<module>.py` có test `tests/test_<module>.py`, trừ `config.py` và `main.py`.
- Comment bằng tiếng Việt, dễ hiểu, cho **mọi dòng có xử lý**: tính toán, điều kiện, vòng lặp, gọi môi trường, cập nhật Q. Comment nói dòng đó làm gì và vì sao, không chỉ đọc lại code. Dòng `import`, `return` đơn giản và dòng trống thì không cần. Ví dụ:
  ```python
  # Rơi hố hoặc tới đích thì không còn bước sau, nên target chỉ là reward
  target = r if terminated else r + gamma * Q[s_next].max()
  # Kéo Q(s,a) về phía target một đoạn bằng alpha
  Q[s, a] += alpha * (target - Q[s, a])
  ```
- Mỗi hàm có docstring ghi rõ input, output.
- Số liệu trong báo cáo phải lấy từ lần chạy thật; chưa đo thì ghi là chưa đo. Kết quả khác lý thuyết thì vẫn ghi đúng như đo được.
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
