# 06 — Review: kiểm tra code và giả định

## Mục tiêu và đầu vào
Đánh giá thay đổi so với Describe trước khi tin kết quả AI. Dùng diff, contracts, tiêu chí chấp nhận và code gọi module.

## Các bước thực hiện
1. Xem danh sách file và diff; phát hiện thay đổi ngoài phạm vi, file sinh tự động hoặc sửa nhầm.
2. **Logic:** theo luồng input → xử lý → output để kiểm tra code có đáp ứng từng tiêu chí và nhánh điều kiện hay không.
3. Kiểm tra contracts: tên, kiểu dữ liệu, cấu trúc trả về, hành vi lỗi và tương thích với bên gọi.
4. Xác minh các giả định của AI: API/hàm có tồn tại, dependency đã khai báo, đường dẫn đúng, cấu hình khớp môi trường.
5. **Edge cases:** xem nhánh lỗi và ca biên liên quan trực tiếp đến nhiệm vụ (thiếu, rỗng, sai kiểu, biên, trùng lặp khi có ý nghĩa).
6. **Security:** kiểm tra input validation, rò rỉ bí mật/credential, phân quyền và nguy cơ injection/truy cập trái phép nếu có.
7. **Performance & Readability:** phát hiện vòng lặp/truy vấn thừa, rò rỉ tài nguyên, đặt tên khó hiểu, hàm quá dài hoặc logic lặp khó bảo trì.
8. **Tests:** đọc test để xem có kiểm tra hành vi mong đợi (normal + invalid/edge case) hay chỉ phản chiếu implementation.
9. Sửa vấn đề đã có bằng chứng. Nếu không rõ nguyên nhân, chuyển Debug; nếu không có lỗi chặn, chuyển Run.
10. Ghi những điều review chưa chứng minh được để kiểm tra khi chạy và test.

## Đầu ra cần có
- Kết luận về phạm vi diff và các tiêu chí được code xử lý.
- Danh sách phát hiện theo cấu trúc **`Issue + Severity (High / Medium / Low) + Fix`**.
- Danh sách hành vi cần xác minh thực tế ở Run/Test.

Review bằng mắt không thay thế bằng chứng runtime hoặc test. Không coi nhận xét tự tin của AI là kết quả xác minh.

## Điều kiện chuyển bước
- Không còn lỗi review đã biết ngăn chạy hoặc làm sai hành vi cốt lõi.
- Các giả định chưa kiểm chứng được ghi rõ.
- Chưa gọi module hoàn thành chỉ vì diff đã review.

## Prompt mẫu
```text
Dùng $vibe-coding để review thay đổi của nhiệm vụ hiện tại.
Kiểm tra đủ 6 khía cạnh: logic, edge cases, security, performance, readability và tests.
Đối chiếu với tiêu chí chấp nhận, contracts và code bên gọi.
Báo cáo theo cấu trúc: Issue | Severity (High/Medium/Low) | Fix.
Sửa vấn đề có bằng chứng rồi tiếp tục Run/Test trong phạm vi được giao.
```
