# 11. AI Usage

Ai dùng AI thì tự điền dòng của mình, ghi đúng việc AI đã làm. Không dùng thì ghi "Không dùng".

| Người | Công cụ | Mục đích | AI hỗ trợ | Phần mình làm |
| --- | --- | --- | --- | --- |
| Nguyễn Quốc An | Claude Code (Claude Opus 5.6) | Tài liệu chung và hướng dẫn nhóm (lượt 0) | Đề xuất phân công, chạy nháp để chọn siêu tham số; soạn `00`–`03` và các file hướng dẫn `04`, `05`, `07`–`10` | Đưa yêu cầu, chọn cách làm theo lượt, quy tắc xoay việc, phạm vi chỉ dùng FrozenLake, quy định comment; duyệt siêu tham số |
| Hồ Hữu An | Antigravity | Hỗ trợ hoàn thành lượt 1: môi trường FrozenLake và cấu hình chung | Giải thích yêu cầu, hướng dẫn từng bước; viết `pytest.ini`, `src/config.py`, `src/env_info.py`, `tests/test_env_info.py`, `report/04-environment.md` kèm comment tiếng Việt; chạy kiểm thử và lấy số liệu từ môi trường | Cung cấp yêu cầu lượt 1, đọc giải thích và hướng dẫn, tự kiểm tra lại code, báo cáo và thực hiện tạo nhánh/push |
| Nguyễn Thanh Bình | OpenAI Codex | Hỗ trợ lượt 2: ε-greedy và lịch giảm ε | Đọc yêu cầu; viết `src/policy.py`, `tests/test_policy.py`, báo cáo `05-epsilon-greedy.md` với comment/docstring tiếng Việt; chạy test, tạo biểu đồ từ `src/config.py`, commit và push trên nhánh Lab 2 riêng | Cung cấp yêu cầu và quy trình làm nhánh riêng, yêu cầu dùng cấu hình chung; cần tự đọc, kiểm tra và giải thích nội dung trước khi nộp |
| Phạm Hải Đăng | | | | |
| Huỳnh Công Xuân Bảo | | | | |
| Nguyễn Thị Vân Anh | | | | |
| Nguyễn Hoàng Đăng | | | | |
