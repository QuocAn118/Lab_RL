# 04. Môi trường CartPole và MountainCar — Nguyễn Quốc An

## Cách làm
Chương trình [env_info.py](../src/env_info.py) khởi tạo từng môi trường, đọc thông số từ chính môi trường và đi thử một bước để lấy reward. Chạy lại bằng lệnh sau trong thư mục `Lab1/`:

```bash
python src/env_info.py
python -m pytest tests/test_env_info.py
```

Điều kiện kết thúc được kiểm chứng trong [test_env_info.py](../tests/test_env_info.py): đặt môi trường sát ngưỡng, đi một bước và xem episode có dừng không. Cả 8 test đều đạt (Python 3.13.9, gymnasium 1.4.0).

## Kết quả

| Thông số | CartPole-v1 | MountainCar-v0 |
| --- | --- | --- |
| Observation space | `Box`, 4 chiều | `Box`, 2 chiều |
| Giới hạn observation | x: ±4,8; θ: ±0,419 rad; hai vận tốc không giới hạn | vị trí: −1,2 đến 0,6; vận tốc: ±0,07 |
| Action space | `Discrete(2)` | `Discrete(3)` |
| Reward mỗi bước | +1 | −1 |
| Kết thúc do môi trường (`terminated`) | \|x\| > 2,4 hoặc \|θ\| > 12° (0,2094 rad) | vị trí ≥ 0,5 và vận tốc ≥ 0 |
| Kết thúc do hết giờ (`truncated`) | 500 bước | 200 bước |

## Trả lời câu hỏi

### 1. Observation có bao nhiêu chiều?
- **CartPole: 4 chiều**, gồm vị trí xe x, vận tốc xe ẋ, góc cột θ và vận tốc góc θ̇.
- **MountainCar: 2 chiều**, gồm vị trí và vận tốc của xe.

### 2. State space là liên tục hay rời rạc?
**Liên tục** ở cả hai môi trường. Observation space có kiểu `Box`, mỗi chiều là một số thực, nên số state là vô hạn. Đây là lý do phải rời rạc hóa CartPole trước khi dùng Dynamic Programming ở mục 4.

### 3. Action space là rời rạc hay liên tục?
**Rời rạc** ở cả hai môi trường.
- CartPole có 2 action: 0 là đẩy xe sang trái, 1 là đẩy sang phải.
- MountainCar có 3 action: 0 là tăng tốc sang trái, 1 là không tăng tốc, 2 là tăng tốc sang phải.

### 4. Reward được tính như thế nào?
- **CartPole:** +1 cho mỗi bước, kể cả bước làm episode kết thúc. Tổng reward bằng số bước giữ được cột, tối đa 500.
- **MountainCar:** −1 cho mỗi bước, kể cả bước tới đích. Tổng reward càng gần 0 thì tới đích càng nhanh; không tới đích thì nhận −200.

Hai môi trường khuyến khích ngược nhau: CartPole thưởng cho việc kéo dài episode, MountainCar phạt việc kéo dài.

### 5. Khi nào episode kết thúc?
- **CartPole:** khi xe ra khỏi khoảng ±2,4, khi cột nghiêng quá 12°, hoặc khi đủ 500 bước.
- **MountainCar:** khi xe tới đích (vị trí ≥ 0,5 và vận tốc ≥ 0), hoặc khi đủ 200 bước.

Gymnasium tách hai loại kết thúc. `terminated` nghĩa là tới trạng thái kết thúc thật của bài toán: thất bại ở CartPole, thành công ở MountainCar. `truncated` nghĩa là bị cắt vì hết số bước cho phép. Mục 4 chỉ coi `terminated` là thất bại khi ước lượng model.

## Giới hạn
- Giới hạn observation của CartPole (±4,8 và ±0,419 rad) rộng gấp đôi ngưỡng kết thúc, nên không dùng được làm khoảng chia bin. Phần rời rạc hóa lấy theo ngưỡng kết thúc.
- Thông số ứng với phiên bản `CartPole-v1` và `MountainCar-v0`; phiên bản khác có thể khác, ví dụ số bước tối đa.
