# 04. Môi trường FrozenLake — Hồ Hữu An

## Cách làm

Thiết lập cấu hình dùng chung và module đọc thông số môi trường FrozenLake cho cả hai bản đồ `4x4` (chính) và `8x8` (phụ):

- [pytest.ini](../pytest.ini): cấu hình `pythonpath = src` và `testpaths = tests` giống Lab 1 để test import trực tiếp từ `src/`.
- [config.py](../src/config.py): khai báo đủ 11 siêu tham số theo bảng trong [02-design.md](../docs/02-design.md), mỗi dòng có chú thích tiếng Việt giải thích mục đích.
- [env_info.py](../src/env_info.py):
  - `make_env(map_name="4x4", is_slippery=True, render_mode=None)`: map `4x4` dùng `FrozenLake-v1`, map `8x8` dùng `FrozenLake8x8-v1` (để giữ giới hạn 200 bước thay vì 100 bước của `FrozenLake-v1`); tên map lạ báo `ValueError`. `render_mode` được thêm sau lượt 1 để quay video demo; khi train giữ `None`.
  - `get_env_info(map_name="4x4", is_slippery=True)`: đọc trực tiếp `observation_space.n`, `action_space.n`, `spec.max_episode_steps` và giải mã bản đồ từ `env.unwrapped.desc` để trích xuất danh sách `holes` và `goal`.
- [test_env_info.py](../tests/test_env_info.py): kiểm tra thông số `4x4`, `8x8`, tính tất định khi `is_slippery=False`, xác suất trượt tại `P[0][2]` khi `is_slippery=True` và báo lỗi `ValueError` với tên map không hợp lệ.

Chạy lại trong thư mục `Lab2/`:

```bash
python src/env_info.py
python -m pytest -v
```

## Kết quả

Kiểm tra trên Python 3.13.2, `gymnasium` 1.4.0: toàn bộ **8/8 test đạt** (`0.49s`).

| Thông số | `4x4` | `8x8` |
| --- | --- | --- |
| Môi trường Gymnasium | `FrozenLake-v1` (`map_name="4x4"`) | `FrozenLake8x8-v1` |
| Số state (`n_states`) | 16 | 64 |
| Số action (`n_actions`) | 4 | 4 |
| Số hố (`holes`) | 4 (`[5, 7, 11, 12]`) | 10 (`[19, 29, 35, 41, 42, 46, 49, 52, 54, 59]`) |
| Đích (`goal`) | 15 | 63 |
| Giới hạn bước (`max_episode_steps`) | 100 | 200 |
| `is_slippery` | Có cả `True` và `False` | Có cả `True` và `False` |

Bản đồ `4x4`: `['SFFF', 'FHFH', 'FFFH', 'HFFG']`.

Bản đồ `8x8`: `['SFFFFFFF', 'FFFFFFFF', 'FFFHFFFF', 'FFFFFHFF', 'FFFHFFFF', 'FHHFFFHF', 'FHFFHFHF', 'FFFHFFFG']`.

## Trả lời câu hỏi

### 1. State space và action space gồm những gì, đánh số thế nào?

- **State space:** rời rạc (`Discrete`), đánh số nguyên từ `0` đến `n_states - 1` theo thứ tự từ trái sang phải, từ trên xuống dưới: `state = hàng * số_cột + cột`. Ô `0` là xuất phát (`S`), ô cuối (`15` với `4x4`, `63` với `8x8`) là đích (`G`).
- **Action space:** rời rạc (`Discrete(4)`), gồm 4 hướng di chuyển: `0` = trái, `1` = xuống, `2` = phải, `3` = lên.

### 2. Khi nào agent được reward? Rơi hố thì reward là bao nhiêu?

Agent nhận reward **`+1`** duy nhất ở bước đi vào ô đích (`G`). Mọi bước còn lại đều có reward **`0`**, kể cả khi rơi xuống hố (`H`). Ví dụ kiểm tra trực tiếp trên `4x4` (`is_slippery=False`):

- Đi phải từ ô `14` vào đích `15`: `P[14][2] = [(1.0, 15, 1, True)]` → `reward = 1`, `terminated = True`.
- Đi phải từ ô `4` vào hố `5`: `P[4][2] = [(1.0, 5, 0, True)]` → `reward = 0`, `terminated = True`.

### 3. Episode kết thúc trong những trường hợp nào?

Có 3 trường hợp kết thúc:

1. **Tới đích (`G`):** `terminated = True`, `reward = 1`.
2. **Rơi xuống hố (`H`):** `terminated = True`, `reward = 0`.
3. **Hết số bước cho phép:** `truncated = True` (sau `100` bước với `4x4`, `200` bước với `8x8`).

### 4. `is_slippery=True` làm hành động thay đổi thế nào? Nêu ví dụ từ `P`.

Khi `is_slippery=False`, mỗi cặp `(state, action)` chỉ có **1** kết quả với xác suất `1.0`. Khi `is_slippery=True`, mặt băng trơn khiến hành động bị trượt sang 1 trong 3 hướng (hướng dự định và 2 hướng vuông góc), mỗi hướng xác suất `1/3` (nếu trượt ra ngoài biên thì đứng yên tại ô cũ).

Ví dụ thực tế đo từ `4x4` tại ô bắt đầu `0` với hành động đi phải (`action = 2`):

- `is_slippery=False`: `P[0][2] = [(1.0, 1, 0, False)]` — chắc chắn sang ô `1`.
- `is_slippery=True`: `P[0][2] = [(0.33333333333333337, 4, 0, False), (0.3333333333333333, 1, 0, False), (0.33333333333333337, 0, 0, False)]` — có `1/3` xác suất trượt xuống ô `4`, `1/3` sang đúng ô `1`, và `1/3` trượt lên biên nên đứng lại tại ô `0`.

### 5. Map 4x4 và 8x8 khác nhau những gì (số state, số hố, số bước tối đa)?

- **Số state:** `4x4` có **16** ô, `8x8` có **64** ô (gấp 4 lần).
- **Số hố:** `4x4` có **4** hố (`25,0%` số ô), `8x8` có **10** hố (`15,6%` số ô).
- **Số bước tối đa:** `4x4` giới hạn **100** bước, `8x8` (khi dùng `FrozenLake8x8-v1`) giới hạn **200** bước.

## Giới hạn

- `FrozenLake` không phạt reward âm khi rơi hố (`reward = 0`), nên khi huấn luyện ở các lượt sau sự khác biệt về độ "an toàn" giữa SARSA và Q-learning có thể không thể hiện rõ qua điểm số.
- Thông số đo trên `gymnasium` 1.4.0; phiên bản khác có thể thay đổi `max_episode_steps` hoặc cách tạo map.
- Lượt 1 mới chuẩn bị môi trường và cấu hình chung, chưa chạy huấn luyện hay đánh giá thuật toán.
