# 05. Hướng dẫn: Random Agent — Nguyễn Thị Vân Anh

## Cách làm
Ở mỗi bước, Agent chọn hành động ngẫu nhiên từ `action_space`. Agent không sử dụng state để quyết định và không học từ dữ liệu đã thu được<br>
|Môi trường | Action | Reward | Episode kết thúc khi | 
|:--|:--|:--|:--|
|`CartPole-v1`| 0: đẩy trái <br> 1: đẩy phải| +1 mỗi bước| cột nghiêng quá ±12°, xe vượt ±2,4 m, hoặc đủ 500 bước|
|`MountainCar-v0`| 0: đẩy trái <br> 1: không đẩy <br> 2: đẩy phải| -1 mỗi bước | xe đến đích hoặc đủ 200 bước |
---
## Cài đặt 
Module `random_agent.py` gồm hai hàm:<br>
- `run_random(name, episodes=100, seed=0)`
    - Trả về mảng Numpy độ dài `episode`, mỗi phần tử là tổng reward của một episode. Episode kết thúc khi `terminated` hoặc `truncated`. `episodes < 1` thì báo `ValueError`
    
- `plot_learning_curve(curves, path)`
    - Vẽ mỗi môi trường một biểu đồ, gồm reward từng episode và reward trung bình cộng dồn

Để kết quả lặp lại được, `action_space` được seed một lần, còn môi trường chỉ được seed ở lần `reset` đầu tiên. Nếu seed lại ở mọi episode thì các episode sẽ có cùng trạng thái ban đầu

Chạy trong thư mục `Lab1/`:

```python
python src/random_agent.py
python -m pytest tests/test_random_agent.py
```

Lệnh đầu in số liệu và ghi `results/random_learning_curve.png`

## Kết quả
### Kiểm thử
`test_random_agent.py` kiểm tra số phần tử trả về, tính lặp lại khi cùng seed, lỗi khi `episodes = 0` và khoảng reward của hai môi trường. Kết quả với *Python 3.13.5* và *pytest 9.2.0*: **_5 test đạt_**

**100 episodes (seed = 0)** 
| Môi trường | Reward trung bình | Thấp nhất | Cao nhất | 
|:--|:--:|:--:|:--:|
|`CartPole-v1` | 21.61 | 10 | 72|
|`MountainCar-v0` | -200.00 | -200 | -200 | 

**Biểu đồ 1:** Learning curve của random agent<br>
![Learning curve của random agent](../results/random_learning_curve.png)

`Episode reward` là tổng reward của từng episode, `Average reward` là trung bình từ episode đầu đến episode hiện tại

### Kiểm tra với 5 seed - mỗi seed 100 episodes
| Seed | CartPole-v1 | MountainCar-v0 | 
|:--|:--:|:--:|
| 0 | 21.61 | -200.0|
| 1 | 20.67 | -200.0|
| 2 | 22.59 | -200.0|
| 3 | 22.22 | -200.0|
| 4 | 21.23 | -200.0|
| Trung bình ± độ lệch chuẩn| 21,66 ± 0,68 | -200,00 ± 0,00| 

Độ lệch chuẩn (`ddof = 0`) được tính trên năm giá trị reward trung bình. Kết quả CartPole giữa các seed chênh lệch nhỏ, nên nhận xét ở seed 0 không phải do riêng seed này. Có thể chạy lại trong `Lab1/`:
```python
python -c "import sys; sys.path.insert(0,'src'); from random_agent import run_random; [print(e, s, run_random(e, seed=s).mean()) for e in ['CartPole-v1','MountainCar-v0'] for s in range(5)]"
```

## Trả lời câu hỏi 
### 1. Reward trung bình của random agent là bao nhiêu?<br>
Reward trung bình là 21,61 trên CartPole và -200 trên MountainCar. Trên CartPole, giá trị này thấp so với mức tối đa 500: trung bình agent chỉ duy trì được khoảng 22 bước. Trên MountainCar, không episode nào đến đích trong 200 bước

### 2. Có xu hướng tăng theo thời gian không?
Không. Reward từng episode trên CartPole dao động từ 10 đến 72 nhưng không tăng dần, đường trung bình gần như đi ngang quanh 20–23 ở phần sau. Trên MountainCar, reward không đổi ở mức -200

### 3. Random agent có hội tụ không?
Không hội tụ theo nghĩa học tập, vì cách chọn action không thay đổi và không tiến đến policy tối ưu. Đường trung bình ổn định dần chỉ vì được tính trên nhiều episodes hơn, nên mỗi episode mới ảnh hưởng ít đi

### 4. Vì sao cần một policy học được?
Random agent bỏ qua state, chẳng hạn cột đang nghiêng trái nhưng vẫn có thể đẩy xe sang phải. Trên MountainCar, việc lấy đà cần chuỗi action phối hợp với vị trí và vận tốc, điều mà chọn ngẫu nhiên khó tạo ra. Policy học được chọn action theo state dựa trên kinh nghiệm, nhằm tăng tổng reward

## Giới hạn
- Thử 5 seed, mỗi seed 100 episodes, phiên bản thư viện khác có thể cho giá trị khác
- Test khoảng reward chỉ chạy 5 episodes mỗi môi trường