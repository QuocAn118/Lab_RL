# 11. AI Usage

Ai dùng AI thì tự điền dòng của mình, ghi đúng việc AI đã làm. Không dùng thì ghi "Không dùng".

| Người | Công cụ | Mục đích | AI hỗ trợ | Phần mình làm |
| --- | --- | --- | --- | --- |
| Nguyễn Quốc An | Claude Code (Claude Opus 5.6) | Tài liệu chung và hướng dẫn nhóm (lượt 0); Q-learning (lượt 3) | Đề xuất phân công, chạy nháp để chọn siêu tham số; soạn `00`–`03` và các file hướng dẫn `04`–`10`; viết `q_learning.py`, test, biểu đồ và báo cáo `06-q-learning.md` | Đưa yêu cầu, chọn cách làm theo lượt, quy tắc xoay việc, phạm vi chỉ dùng FrozenLake, quy định comment; duyệt siêu tham số |
| Hồ Hữu An | Antigravity | Hỗ trợ hoàn thành lượt 1: môi trường FrozenLake và cấu hình chung | Giải thích yêu cầu, hướng dẫn từng bước; viết `pytest.ini`, `src/config.py`, `src/env_info.py`, `tests/test_env_info.py`, `report/04-environment.md` kèm comment tiếng Việt; chạy kiểm thử và lấy số liệu từ môi trường | Cung cấp yêu cầu lượt 1, đọc giải thích và hướng dẫn, tự kiểm tra lại code, báo cáo và thực hiện tạo nhánh/push |
| Nguyễn Thanh Bình | OpenAI Codex | Hỗ trợ lượt 2: ε-greedy và lịch giảm ε | Viết policy, test, báo cáo; tạo biểu đồ từ config; rút gọn theo góp ý, đo thời gian chọn action, đối chiếu bản cũ và chạy lại test; commit/push | Cung cấp yêu cầu làm nhánh riêng, dùng cấu hình chung và góp ý rút gọn; cần tự đọc, kiểm tra và giải thích nội dung trước khi nộp |
| Phạm Hải Đăng | Claude (Claude Sonnet 5.6) | Làm lượt 4: SARSA | Viết `src/sarsa.py`, `tests/test_sarsa.py` kèm comment, nháp `report/07-sarsa.md` | Đưa yêu cầu; cần tự chạy, kiểm tra số liệu và đọc hiểu trước khi nộp |
| Huỳnh Công Xuân Bảo | OpenAI Codex | Hỗ trợ lượt 5: đánh giá policy, learning curve và so sánh Q-learning với SARSA | Đọc và đối chiếu code các lượt trước; viết `src/evaluate.py`, `tests/test_evaluate.py` kèm comment tiếng Việt; phân tích kết quả và biểu đồ thực nghiệm; soạn `report/08-evaluation.md` | Cung cấp yêu cầu và code hiện có; tích hợp code, chạy kiểm thử, thực hiện 20 thí nghiệm, kiểm tra số liệu và biểu đồ; đọc hiểu báo cáo, commit và push nhánh riêng |
| Nguyễn Thị Vân Anh | Claude (Claude Sonnet 5.6) | Hỗ trợ lượt 6: thí nghiệm epsilon decay và phân tích kết quả | Giải thích khái niệm, review và sửa lỗi. Hỗ trợ phân tích learning curve, giải thích số liệu, đề xuất nguyên nhân, cách khắc phục và giới hạn thí nghiệm. Viết test `tests/test_decay_experiment.py`| Đưa yêu cầu. Hoàn thiện code, chạy thí nghiệm và kiểm thử. Kiểm tra số liệu, biểu đồ và hoàn thiện báo cáo |
| Nguyễn Hoàng Đăng | | | | |
