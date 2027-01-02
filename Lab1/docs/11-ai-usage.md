# 11. AI Usage

Ai dùng AI thì tự điền dòng của mình. Không dùng thì ghi "Không dùng".

| Người | Công cụ | Mục đích | AI hỗ trợ | Phần mình làm |
| --- | --- | --- | --- | --- |
| Nguyễn Quốc An | Claude Code (Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6) | Tài liệu chung, hướng dẫn nhóm, phần môi trường (lượt 1); gộp báo cáo | Soạn `00`–`03`, các file hướng dẫn `04`–`10`; viết `env_info.py`, test và nháp báo cáo `04-environment.md`; soát số liệu báo cáo `04`–`10` và ghép thành `BAO-CAO-LAB1.md` | Đưa yêu cầu, quyết định phạm vi, cấu trúc, phân công, quy trình; duyệt |
| Nguyễn Thị Vân Anh | Claude Code (Claude Sonnet 5.5)|Hỗ trợ phân tích yêu cầu, triển khai Random Agent và kiểm thử (Lượt 2) | Giải thích khái niệm, gợi ý cấu trúc file, chức năng các hàm của `src/random_agent.py`, `tests/test_random_agent.py`, `report/05-random-agent.md` | Chạy code và 5 test, kiểm tra kết quả, đối chiếu biểu đồ và hoàn thành báo cáo |
| Nguyễn Thanh Bình | OpenAI Codex | Hỗ trợ lượt 3 và bổ sung kết quả số bins sau lượt 7 | Viết/rút gọn code, test, báo cáo; kiểm thử; đọc `results.json`, kiểm tra đủ cấu hình, tạo `reward_by_bins.png`, tổng hợp số liệu và nhận xét vào báo cáo 06 | Cung cấp yêu cầu và phạm vi phần Bình |
| Huỳnh Công Xuân Bảo | OpenAI Codex | Hỗ trợ triển khai Transition Model (lượt 4) | Hướng dẫn viết code, giải thích thuật toán, kiểm thử và soạn báo cáo | Triển khai code trên máy cá nhân, sửa lỗi, chạy kiểm thử và đối chiếu kết quả |
| Hồ Hữu An | Antigravity | Hỗ trợ triển khai Value Iteration, kiểm thử và báo cáo (lượt 5) | Hỗ trợ triển khai và kiểm thử, soạn báo cáo `report/08-value-iteration.md`, giải thích code và kết quả | Kiểm tra yêu cầu, chạy `python -m pytest` và `python src/value_iteration.py` xuất `results/vi_convergence.png`, rà soát báo cáo |
| Nguyễn Hoàng Đăng | Antigravity | Hỗ trợ triển khai Policy Iteration, kiểm thử, vẽ biểu đồ, viết báo cáo (lượt 6) và demo CartPole | Đọc hướng dẫn, viết `src/policy_iteration.py`, `tests/test_policy_iteration.py`, nháp `report/09-policy-iteration.md`, giải thích kết quả so sánh VI vs PI; viết `src/demo.py`, `tests/test_demo.py` và xuất `results/demo_cartpole.gif` | Tạo nhánh `hoangdang`, chạy `pytest` và `src/policy_iteration.py` xuất `results/vi_vs_pi_cost.png`, kiểm tra số liệu, duyệt báo cáo và kiểm tra GIF demo |
| Phạm Hải Đăng | Claude (Claude Sonnet 5.6) | Làm phần lượt 7 | Viết `evaluate.py`, `main.py`, `test_evaluate.py`, nháp báo cáo `10-evaluation-analysis.md` | Đưa yêu cầu, chạy `src/main.py` để lấy kết quả |
