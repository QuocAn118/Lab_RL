# 04. Hướng dẫn: Môi trường FrozenLake — Hồ Hữu An

**Lượt 1.** Bắt đầu khi An báo tài liệu chung đã xong. Quy trình git và quy định chung (gồm quy định comment): [00-README.md](00-README.md).

## Việc cần làm
Tạo môi trường FrozenLake với map 4x4 (chính) và 8x8 (phụ), đọc thông số, và tạo file siêu tham số dùng chung cho cả nhóm.

## File phải nộp
`pytest.ini`, `src/config.py`, `src/env_info.py`, `tests/test_env_info.py`, `report/04-environment.md`, dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `make_env(map_name="4x4", is_slippery=True)` | `"4x4"` hoặc `"8x8"`, có trơn hay không | môi trường FrozenLake |
| `get_env_info(map_name="4x4", is_slippery=True)` | như trên | dict thông số |

- 4x4 dùng `gym.make("FrozenLake-v1", map_name="4x4", ...)`, 8x8 dùng `gym.make("FrozenLake8x8-v1", ...)`. Đừng tạo 8x8 bằng `FrozenLake-v1` với `map_name="8x8"`: cách đó chỉ cho 100 bước, quá ngắn. Tên map khác thì báo `ValueError`.
- Khóa của dict: `map_name`, `n_states`, `n_actions`, `map` (danh sách chuỗi, mỗi hàng một chuỗi, ví dụ `"SFFF"`), `holes` (danh sách số thứ tự các ô hố), `goal`, `max_episode_steps`, `is_slippery`.
- Thông số đọc từ chính môi trường, không ghi sẵn trong code. Bản đồ nằm ở `env.unwrapped.desc`, xác suất chuyển ở `env.unwrapped.P`.
- `config.py` chép đúng tên và giá trị trong bảng Siêu tham số của [02-design.md](02-design.md), mỗi dòng có comment nói tham số đó để làm gì.
- `pytest.ini` giống [của Lab 1](../../Lab1/pytest.ini).
- Chạy `python src/env_info.py` phải in được thông số của cả hai map, bản trơn và không trơn.

## Cần test
- 4x4: 16 state, 4 action, tối đa 100 bước; hố ở các ô 5, 7, 11, 12, đích ở ô 15.
- 8x8: 64 state, 4 action, tối đa 200 bước; có 10 hố, đích ở ô 63.
- Khi không trơn, mỗi (state, action) chỉ có một kết quả; khi trơn, đi phải từ ô 0 có 3 kết quả, mỗi kết quả xác suất 1/3.
- Tên map lạ báo lỗi.

## Câu hỏi phải trả lời
Đề không có câu hỏi riêng cho phần này, báo cáo trả lời các ý sau:
1. State space và action space gồm những gì, đánh số thế nào?
2. Khi nào agent được reward? Rơi hố thì reward là bao nhiêu?
3. Episode kết thúc trong những trường hợp nào?
4. `is_slippery=True` làm hành động thay đổi thế nào? Nêu ví dụ từ `P`.
5. Map 4x4 và 8x8 khác nhau những gì (số state, số hố, số bước tối đa)?

## Xong khi
Test đạt, chương trình in đủ thông số, `config.py` khớp với [02-design.md](02-design.md), báo cáo trả lời đủ 5 ý.
