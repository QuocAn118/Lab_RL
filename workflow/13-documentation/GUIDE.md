# 13 — Documentation: tài liệu project và việc dùng AI

## Mục tiêu và đầu vào
Giữ mô tả, hướng dẫn sử dụng và ghi nhận AI khớp với project thực tế. Dùng Define/Design/Plan, code hiện tại, lệnh đã chạy và lịch sử hỗ trợ đã biết.

## Các bước thực hiện
1. Đọc tài liệu hiện có và quy ước repo; cập nhật đúng nơi, tránh tạo bản sao mâu thuẫn.
2. Ghi `Project_description.md` từ giai đoạn chuẩn bị, cập nhật khi phạm vi hoặc thiết kế thay đổi.
3. Tạo/cập nhật `README.md` khi cần giới thiệu, chạy hoặc bàn giao project.
4. Ghi `AI_Usage.md` với công cụ thực sự dùng, mục đích và đóng góp đã xác định.
5. Kiểm tra paths, tên scripts, commands và mô tả API so với code. Không đưa lệnh chưa xác nhận vào tài liệu như đã chạy thành công.
6. Nêu điều kiện môi trường, giới hạn hoặc phần chưa hoàn thành khi ảnh hưởng người dùng.
7. Review tài liệu cùng code, giữ thuật ngữ và tính năng nhất quán.
8. Mỗi lần sửa ghi hồ sơ theo `rules/DOCS.md`: file trong `workflow/docs/changes/YYYY-MM/YYYY-MM-DD/`, dòng trong `README.md` của ngày, commit có `Change: CHG-…`. Phản hồi người khác gửi vào `issues/`, giữ nguyên bản gốc. Mẫu ở `workflow/docs/templates/`; chạy `python scripts/check_docs.py`.

## Cấu trúc tài liệu

### Project_description.md
- **Define:** project name, problem, target users, input/output, core features, tech constraints, evaluation criteria, phạm vi và giả định.
- **Design:** system architecture, models, folder structure, data flow, interfaces/APIs, technical risks.
- **Plan:** modules, dependencies, milestones, tiêu chí kiểm chứng và trạng thái thực tế.

### README.md
- Project overview.
- Problem statement.
- Main features.
- System architecture.
- Folder structure.
- Installation / Run / Test (dựa trên lệnh đã chạy thật trong repo).
- Example input - output.
- Results (kết quả kiểm chứng/đo đạc thực tế).
- Limitations (giới hạn ảnh hưởng việc dùng project).
- Future improvements.

Bốn mục đầu và các mục còn lại đồng bộ với đặc tả, code và kết quả kiểm chứng thật; không đưa lệnh hoặc số liệu chưa xác nhận.

### AI_Usage.md
Đồng bộ với `workflow/docs/09_AI_USAGE.md`, gồm đủ 6 thông tin:
- **Tóm tắt chung:** Tools used; Main purpose; Student's contributions.
- **Bảng chi tiết theo lần sửa (`CHG-…`):** Important AI-generated components (module / file AI hỗ trợ); Prompt purpose (mục đích prompt chính); Student modifications (đã review / chỉnh sửa gì); kết quả kiểm tra đã chạy.

| Tools used | Main purpose | Important AI-generated components | Prompt purpose | Student modifications | Student's contributions |
| --- | --- | --- | --- | --- | --- |
| Tên công cụ đã dùng | Mục đích cụ thể | Module / file AI hỗ trợ | Mục đích prompt chính | Phần đã review / sửa | Phần đóng góp được xác nhận |

Ghi trung thực, không bịa công cụ hay đóng góp của người dùng. Nếu chưa biết phần đóng góp, ghi “chưa xác nhận” và chỉ hỏi khi thông tin đó cần cho bàn giao. **Không được phép để AI tạo toàn bộ project rồi nộp trực tiếp.**

## Đầu ra cần có
Tài liệu chịu ảnh hưởng được cập nhật; project mới có ba file trên ở mức phù hợp. Với repo hiện có, tôn trọng tên/vị trí tương đương thay vì bắt buộc đổi cấu trúc.

## Điều kiện chuyển bước
- Nội dung khớp code, phạm vi và kết quả kiểm chứng hiện tại.
- Người khác có thể xác định cách chạy/kiểm tra và vai trò AI từ tài liệu.
- Không chờ đến cuối project mới ghi Define/Design hoặc kế hoạch.

## Prompt mẫu
```text
Dùng $vibe-coding để cập nhật tài liệu theo project hiện tại.
Kiểm tra Project_description.md, README.md và AI_Usage.md
hoặc tài liệu tương đương của repo. Dùng lệnh đã xác nhận,
ghi trung thực công cụ AI và đóng góp, nêu phần chưa có thông tin.
```
