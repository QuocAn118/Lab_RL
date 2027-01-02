# Báo cáo Lab 1 — Nền tảng Reinforcement Learning

Báo cáo gộp từ 7 phần của các thành viên, giữ nguyên nội dung từng phần. Đề bài: [Đề_Lab1.md](../Đề_Lab1.md). Số liệu gốc: [results.json](../results/results.json). Demo CartPole: [demo_cartpole.gif](../results/demo_cartpole.gif). Phần dùng AI: [11-ai-usage.md](../docs/11-ai-usage.md).

## Mục lục

- [04. Môi trường CartPole và MountainCar — Nguyễn Quốc An](#phan-04)
- [05. Random Agent — Nguyễn Thị Vân Anh](#phan-05)
- [06. MDP và rời rạc hóa CartPole — Nguyễn Thanh Bình](#phan-06)
- [07. Transition Model — Huỳnh Công Xuân Bảo](#phan-07)
- [08. Value Iteration — Hồ Hữu An](#phan-08)
- [09. Policy Iteration — Nguyễn Hoàng Đăng](#phan-09)
- [10. Đánh giá và phân tích — Phạm Hải Đăng](#phan-10)

## Câu hỏi của đề được trả lời ở đâu

| Mục | Câu hỏi của đề | Nằm ở |
| --- | --- | --- |
| 2 | Observation có bao nhiêu chiều? | [Phần 04](#cau-01) |
| 2 | State space là liên tục hay rời rạc? | [Phần 04](#cau-02) |
| 2 | Action space là rời rạc hay liên tục? | [Phần 04](#cau-03) |
| 2 | Reward được tính như thế nào? | [Phần 04](#cau-04) |
| 2 | Khi nào episode kết thúc? | [Phần 04](#cau-05) |
| 3 | Reward trung bình của random agent là bao nhiêu? | [Phần 05](#cau-06) |
| 3 | Có xu hướng tăng theo thời gian không? | [Phần 05](#cau-07) |
| 3 | Random agent có hội tụ không? | [Phần 05](#cau-08) |
| 3 | Vì sao cần một policy học được? | [Phần 05](#cau-09) |
| 4a | Vì sao CartPole không phải MDP hữu hạn? | [Phần 06](#cau-10) |
| 4a | Vì sao không thể áp dụng trực tiếp Dynamic Programming? | [Phần 06](#cau-11) |
| 4b | Nếu tăng số bins thì điều gì xảy ra? | [Phần 06](#cau-12) |
| 4b | Trade-off giữa độ chính xác và chi phí tính toán? | [Phần 06](#cau-13) |
| 4c | Cần bao nhiêu samples để ước lượng tốt? | [Phần 07](#cau-14) |
| 4c | Model ước lượng có chính xác không? | [Phần 07](#cau-15) |
| 4d | Value Iteration hay Policy Iteration hội tụ nhanh hơn? | [Phần 08](#cau-16) |
| 4d | Value Iteration hay Policy Iteration tốn tài nguyên hơn? | [Phần 09](#cau-17) |
| 4e | So sánh policy từ DP với Random Agent | [Phần 10](#cau-18) |
| 5 | DP có cần environment model không? | [Phần 08](#cau-19) |
| 5 | Vì sao phải ước lượng transition probabilities trước khi áp dụng DP? | [Phần 08](#cau-20) |
| 5 | State space rất lớn thì DP còn khả thi không? | [Phần 10](#cau-21) |
| 5 | Vì sao DP khó áp dụng trực tiếp cho môi trường continuous? | [Phần 10](#cau-22) |
| 5 | Ưu điểm và nhược điểm lớn nhất của model-based DP là gì? | [Phần 10](#cau-23) |

---

<a id="phan-04"></a>

## 04. Môi trường CartPole và MountainCar — Nguyễn Quốc An

### Cách làm
Chương trình [env_info.py](../src/env_info.py) khởi tạo từng môi trường, đọc thông số từ chính môi trường và đi thử một bước để lấy reward. Chạy lại bằng lệnh sau trong thư mục `Lab1/`:

```bash
python src/env_info.py
python -m pytest tests/test_env_info.py
```

Điều kiện kết thúc được kiểm chứng trong [test_env_info.py](../tests/test_env_info.py): đặt môi trường sát ngưỡng, đi một bước và xem episode có dừng không. Cả 8 test đều đạt (Python 3.13.9, gymnasium 1.4.0).

### Kết quả

| Thông số | CartPole-v1 | MountainCar-v0 |
| --- | --- | --- |
| Observation space | `Box`, 4 chiều | `Box`, 2 chiều |
| Giới hạn observation | x: ±4,8; θ: ±0,419 rad; hai vận tốc không giới hạn | vị trí: −1,2 đến 0,6; vận tốc: ±0,07 |
| Action space | `Discrete(2)` | `Discrete(3)` |
| Reward mỗi bước | +1 | −1 |
| Kết thúc do môi trường (`terminated`) | \|x\| > 2,4 hoặc \|θ\| > 12° (0,2094 rad) | vị trí ≥ 0,5 và vận tốc ≥ 0 |
| Kết thúc do hết giờ (`truncated`) | 500 bước | 200 bước |

### Trả lời câu hỏi

<a id="cau-01"></a>

#### 1. Observation có bao nhiêu chiều?
- **CartPole: 4 chiều**, gồm vị trí xe x, vận tốc xe ẋ, góc cột θ và vận tốc góc θ̇.
- **MountainCar: 2 chiều**, gồm vị trí và vận tốc của xe.

<a id="cau-02"></a>

#### 2. State space là liên tục hay rời rạc?
**Liên tục** ở cả hai môi trường. Observation space có kiểu `Box`, mỗi chiều là một số thực, nên số state là vô hạn. Đây là lý do phải rời rạc hóa CartPole trước khi dùng Dynamic Programming ở mục 4.

<a id="cau-03"></a>

#### 3. Action space là rời rạc hay liên tục?
**Rời rạc** ở cả hai môi trường.
- CartPole có 2 action: 0 là đẩy xe sang trái, 1 là đẩy sang phải.
- MountainCar có 3 action: 0 là tăng tốc sang trái, 1 là không tăng tốc, 2 là tăng tốc sang phải.

<a id="cau-04"></a>

#### 4. Reward được tính như thế nào?
- **CartPole:** +1 cho mỗi bước, kể cả bước làm episode kết thúc. Tổng reward bằng số bước giữ được cột, tối đa 500.
- **MountainCar:** −1 cho mỗi bước, kể cả bước tới đích. Tổng reward càng gần 0 thì tới đích càng nhanh; không tới đích thì nhận −200.

Hai môi trường khuyến khích ngược nhau: CartPole thưởng cho việc kéo dài episode, MountainCar phạt việc kéo dài.

<a id="cau-05"></a>

#### 5. Khi nào episode kết thúc?
- **CartPole:** khi xe ra khỏi khoảng ±2,4, khi cột nghiêng quá 12°, hoặc khi đủ 500 bước.
- **MountainCar:** khi xe tới đích (vị trí ≥ 0,5 và vận tốc ≥ 0), hoặc khi đủ 200 bước.

Gymnasium tách hai loại kết thúc. `terminated` nghĩa là tới trạng thái kết thúc thật của bài toán: thất bại ở CartPole, thành công ở MountainCar. `truncated` nghĩa là bị cắt vì hết số bước cho phép. Mục 4 chỉ coi `terminated` là thất bại khi ước lượng model.

### Giới hạn
- Giới hạn observation của CartPole (±4,8 và ±0,419 rad) rộng gấp đôi ngưỡng kết thúc, nên không dùng được làm khoảng chia bin. Phần rời rạc hóa lấy theo ngưỡng kết thúc.
- Thông số ứng với phiên bản `CartPole-v1` và `MountainCar-v0`; phiên bản khác có thể khác, ví dụ số bước tối đa.

---

<a id="phan-05"></a>

## 05. Random Agent — Nguyễn Thị Vân Anh

### Cách làm
Ở mỗi bước, Agent chọn hành động ngẫu nhiên từ `action_space`. Agent không sử dụng state để quyết định và không học từ dữ liệu đã thu được<br>
|Môi trường | Action | Reward | Episode kết thúc khi | 
|:--|:--|:--|:--|
|`CartPole-v1`| 0: đẩy trái <br> 1: đẩy phải| +1 mỗi bước| cột nghiêng quá ±12°, xe vượt ±2,4 m, hoặc đủ 500 bước|
|`MountainCar-v0`| 0: đẩy trái <br> 1: không đẩy <br> 2: đẩy phải| -1 mỗi bước | xe đến đích hoặc đủ 200 bước |

#### Cài đặt
Module `random_agent.py` gồm hai hàm:<br>
- `run_random(name, episodes=100, seed=0)`
    - Trả về mảng Numpy độ dài `episode`, mỗi phần tử là tổng reward của một episode. Episode kết thúc khi `terminated` hoặc `truncated`. `episodes < 1` thì báo `ValueError`
    
- `plot_learning_curve(curves, path)`
    - Vẽ mỗi môi trường một biểu đồ, gồm reward từng episode và reward trung bình cộng dồn

Để kết quả lặp lại được, `action_space` được seed một lần, còn môi trường chỉ được seed ở lần `reset` đầu tiên. Nếu seed lại ở mọi episode thì các episode sẽ có cùng trạng thái ban đầu

Chạy trong thư mục `Lab1/`:

```bash
python src/random_agent.py
python -m pytest tests/test_random_agent.py
```

Lệnh đầu in số liệu và ghi `results/random_learning_curve.png`

### Kết quả
#### Kiểm thử
`test_random_agent.py` kiểm tra số phần tử trả về, tính lặp lại khi cùng seed, lỗi khi `episodes = 0` và khoảng reward của hai môi trường. Kết quả với *Python 3.13.5* và *pytest 9.2.0*: **_5 test đạt_**

**100 episodes (seed = 0)** 
| Môi trường | Reward trung bình | Thấp nhất | Cao nhất | 
|:--|:--:|:--:|:--:|
|`CartPole-v1` | 21,61 | 10 | 72|
|`MountainCar-v0` | -200,00 | -200 | -200 | 

**Biểu đồ 1:** Learning curve của random agent<br>
![Learning curve của random agent](../results/random_learning_curve.png)

`Episode reward` là tổng reward của từng episode, `Average reward` là trung bình từ episode đầu đến episode hiện tại

#### Kiểm tra với 5 seed - mỗi seed 100 episodes
| Seed | CartPole-v1 | MountainCar-v0 | 
|:--|:--:|:--:|
| 0 | 21,61 | -200,0|
| 1 | 20,67 | -200,0|
| 2 | 22,59 | -200,0|
| 3 | 22,22 | -200,0|
| 4 | 21,23 | -200,0|
| Trung bình ± độ lệch chuẩn| 21,66 ± 0,68 | -200,00 ± 0,00| 

Độ lệch chuẩn (`ddof = 0`) được tính trên năm giá trị reward trung bình. Kết quả CartPole giữa các seed chênh lệch nhỏ, nên nhận xét ở seed 0 không phải do riêng seed này. Có thể chạy lại trong `Lab1/`:
```bash
python -c "import sys; sys.path.insert(0,'src'); from random_agent import run_random; [print(e, s, run_random(e, seed=s).mean()) for e in ['CartPole-v1','MountainCar-v0'] for s in range(5)]"
```

### Trả lời câu hỏi 
<a id="cau-06"></a>

#### 1. Reward trung bình của random agent là bao nhiêu?<br>
Reward trung bình là 21,61 trên CartPole và -200 trên MountainCar. Trên CartPole, giá trị này thấp so với mức tối đa 500: trung bình agent chỉ duy trì được khoảng 22 bước. Trên MountainCar, không episode nào đến đích trong 200 bước

<a id="cau-07"></a>

#### 2. Có xu hướng tăng theo thời gian không?
Không. Reward từng episode trên CartPole dao động từ 10 đến 72 nhưng không tăng dần, đường trung bình gần như đi ngang quanh 20–23 ở phần sau. Trên MountainCar, reward không đổi ở mức -200

<a id="cau-08"></a>

#### 3. Random agent có hội tụ không?
Không hội tụ theo nghĩa học tập, vì cách chọn action không thay đổi và không tiến đến policy tối ưu. Đường trung bình ổn định dần chỉ vì được tính trên nhiều episodes hơn, nên mỗi episode mới ảnh hưởng ít đi

<a id="cau-09"></a>

#### 4. Vì sao cần một policy học được?
Random agent bỏ qua state, chẳng hạn cột đang nghiêng trái nhưng vẫn có thể đẩy xe sang phải. Trên MountainCar, việc lấy đà cần chuỗi action phối hợp với vị trí và vận tốc, điều mà chọn ngẫu nhiên khó tạo ra. Policy học được chọn action theo state dựa trên kinh nghiệm, nhằm tăng tổng reward

### Giới hạn
- Thử 5 seed, mỗi seed 100 episodes, phiên bản thư viện khác có thể cho giá trị khác
- Test khoảng reward chỉ chạy 5 episodes mỗi môi trường

---

<a id="phan-06"></a>

## 06. MDP và rời rạc hóa CartPole — Nguyễn Thanh Bình

### Cách làm

#### Mô hình MDP

CartPole được mô tả bởi bộ $(S, A, P, R, \gamma)$:

- **State:** $s=(x,\dot{x},\theta,\dot{\theta})$, gồm vị trí xe (m), vận tốc xe (m/s), góc cột so với phương thẳng đứng (rad) và vận tốc góc (rad/s). Cả bốn biến đều liên tục.
- **Action:** $A=\{0,1\}$; 0 đẩy xe sang trái, 1 đẩy xe sang phải.
- **Transition:** trạng thái tiếp theo do động lực học của CartPole quyết định khi tác dụng lực. Nhóm không dùng công thức động lực học để lập bảng chuyển mà ước lượng $\hat{P}(s'\mid s,a)$ từ samples ở lượt 4.
- **Reward:** mặc định của `CartPole-v1` là +1 cho mỗi bước gọi `step` hợp lệ trong episode, kể cả bước gây thất bại. Vì vậy tổng reward bằng số bước duy trì được episode. Không cộng reward tiếp sau khi episode đã kết thúc.
- **Terminal condition:** `terminated=True` khi $|x|>2{,}4$ m hoặc $|\theta|>12^\circ\approx0{,}20944$ rad. Giới hạn 500 bước của `CartPole-v1` gây `truncated=True`: episode dừng vì hết thời gian, không phải vì thất bại vật lý.
- **Discount:** dùng $\gamma=0{,}99$ theo thiết kế chung.

Trong MDP rời rạc, thêm một state thất bại hấp thụ có chỉ số `bins**4`, với $V=0$; reward của bước đi vào state này vẫn là +1. Hàm `discretize` chỉ trả state thường. Lượt 4 gán state thất bại dựa trên cờ `terminated`, còn `truncated` giữ trạng thái kế tiếp bình thường để không coi hết giờ là thất bại. Nếu mô hình hóa chính xác mục tiêu hữu hạn 500 bước thì cần thêm số bước còn lại vào state; thiết kế của nhóm dùng mô hình dừng vì thất bại, có chiết khấu, rồi đánh giá với giới hạn 500 bước.

#### Chia bins và ghép chỉ số

Module [discretize.py](../src/discretize.py) cung cấp `discretize(obs, bins=10)`. Input là mảng `(N, 4)`, output là mảng `int64` `(N,)` có giá trị trong `0..bins**4-1`.

| Chiều | Khoảng chia | Độ rộng một bin |
| --- | --- | --- |
| $x$ | $[-2{,}4; 2{,}4]$ | $4{,}8/b$ m |
| $\dot{x}$ | $[-3; 3]$ | $6/b$ m/s |
| $\theta$ | $[-0{,}21; 0{,}21]$ | $0{,}42/b$ rad |
| $\dot{\theta}$ | $[-3{,}5; 3{,}5]$ | $7/b$ rad/s |

Với $b=\text{bins}$, mỗi khoảng chia đều thành $b$ phần. Biên trong thuộc bin bên phải; đầu mút trên cùng thuộc bin cuối. Giá trị ngoài khoảng được dồn vào bin đầu/cuối, không tạo chỉ số âm hoặc vượt giới hạn. Khoảng góc ±0,21 là giá trị làm tròn dùng để chia bin, khác ngưỡng kết thúc chính xác ±12°. Hai khoảng vận tốc là giả định hữu hạn để rời rạc hóa, không phải giới hạn vật lý của môi trường.

Gọi $i_x,i_{\dot{x}},i_\theta,i_{\dot{\theta}}$ là chỉ số bin của bốn chiều. Chỉ số ghép là:

$$
s_d = ((i_x b + i_{\dot{x}})b+i_\theta)b+i_{\dot{\theta}}.
$$

Thứ tự này giống `np.ravel_multi_index(..., (b,b,b,b))` mặc định: vận tốc góc thay đổi nhanh nhất. Ví dụ với 10 bins, observation `(0,0,0,0)` có bộ chỉ số `(5,5,5,5)`, nên state là `5555`. Hàm không sửa observation đầu vào. `bins` phải là số nguyên dương; giá trị không hợp lệ báo `ValueError`. Input sai shape hoặc chứa `NaN` cũng bị từ chối. Batch rỗng `(0,4)` trả về mảng rỗng; `bins=1` đưa mọi observation về state 0.

#### Vẽ và tổng hợp kết quả

`plot_reward_by_bins(results, path)` đọc danh sách `results['grid']` theo giao diện trong [hướng dẫn lượt 7](../docs/10-evaluation-analysis.md). Với từng cặp `(bins, episodes)`, lấy trung bình và độ lệch chuẩn tổng thể (`ddof=0`) của **năm giá trị `reward_mean` theo seed**. Không dùng trung bình của `reward_std`, vì trường đó mô tả biến động giữa các episode trong một seed. Trục ngang là số bins mỗi chiều; trục dọc là tổng reward trung bình mỗi episode đánh giá; mỗi mức số episodes thu samples là một đường với thanh sai số ±1 độ lệch chuẩn.

Số liệu lấy trực tiếp từ [results.json](../results/results.json) do lượt 7 cung cấp, không chạy lại huấn luyện hay tạo dữ liệu mẫu. File có đủ 60 cấu hình: 3 mức bins × 4 mức số episodes thu samples × 5 seed (0–4), không trùng hay thiếu bộ `(bins, episodes, seed)`. Mỗi policy được giải bằng VI với γ = 0,99, `tol=1e-6`, rồi đánh giá 100 episodes trên CartPole thật. Theo `main.py` và `evaluate.py`, mọi cấu hình dùng chung các seed đánh giá 1.000.000–1.000.099; năm seed trong bảng là seed **thu samples**, không phải năm bộ seed đánh giá khác nhau. Mỗi seed thu 10.000 episodes một lần; các mức nhỏ hơn lấy các episodes đầu và cùng dữ liệu được dùng cho cả ba mức bins.

Chạy trong thư mục `Lab1/` bằng Python 3.13 đã cài các thư viện trong README:

```powershell
python -m pytest tests/test_discretize.py
python -m pytest
python src/discretize.py
```

Hai lệnh test chạy được ngay ở lượt 3. Lệnh cuối đọc `results/results.json` từ lượt 7 và ghi `results/reward_by_bins.png`, không cần tham số dòng lệnh. Khi chưa có dữ liệu, chương trình báo đang chờ lượt 7 và không tạo ảnh. Đường dẫn được tính từ vị trí module nên không phụ thuộc thư mục đang đứng. Muốn vẽ dữ liệu khác, có thể gọi trực tiếp `plot_reward_by_bins(results, path)`.

### Kết quả

#### Kiểm thử lượt 3

[test_discretize.py](../tests/test_discretize.py) kiểm tra điểm giữa khoảng ở 5/10/15 bins; biên trong và hai đầu mút; dữ liệu dưới/trên khoảng; batch nhiều dòng; thứ tự 16 tâm bin khi `bins=2`; `bins=1`; batch rỗng và input không hợp lệ. Test biểu đồ dùng dữ liệu tự tạo, kiểm tra đúng trung bình và độ lệch chuẩn giữa năm seed, file PNG, và lệnh chạy từ thư mục khác. Dữ liệu tự tạo chỉ ở test, không được dùng làm kết quả thí nghiệm.

Đã chạy `python -m pytest` ngày 21/12/2026 trong môi trường Python 3.13.18, NumPy 2.5.5, Matplotlib 3.11.2, Gymnasium 1.4.0, pytest 9.2.0: **35 test đạt**, gồm **27 test lượt 3** và 8 test môi trường đã có. Môi trường kiểm thử cục bộ nằm tại `Lab1/.venv/` (đã được `.gitignore` bỏ qua); trên Windows có thể dùng trực tiếp `.\.venv\Scripts\python.exe -m pytest` khi đang ở `Lab1/`.

Ngày 28/12/2026, đã rút gọn module từ **104 xuống 79 dòng**, test từ **147 xuống 125 dòng**, giữ đủ 27 ca test của phần này. Ở lần bàn giao bản rút gọn trước lượt 7, toàn bộ **60/60 test đạt**, gồm cả model, VI và PI của các thành viên khác. Bản hiện tại bỏ các tùy chọn ngoài thiết kế; test dùng `runpy` chạy bản sao script, kiểm tra đường dẫn mặc định, PNG và thông báo khi thiếu dữ liệu. Đối chiếu riêng với bản trước rút gọn cho 28.035 chỉ số state (có cả biên/vượt khoảng và số bins lớn): kết quả giống hoàn toàn; ảnh biểu đồ từ cùng dữ liệu mẫu lúc đó cũng giống từng byte. Đây là kiểm tra tương thích, không phải số liệu reward thực nghiệm.

Sau khi nhận đủ code lượt 7 và bổ sung biểu đồ từ dữ liệu thật, đã chạy lại toàn bộ Lab 1: **64/64 test đạt**. Chú thích biểu đồ được đặt ngoài vùng dữ liệu để không che thanh sai số.

#### Thí nghiệm số bins

Kích thước state space tính trực tiếp từ lưới:

| Bins mỗi chiều | State thường $b^4$ | Tổng state gồm thất bại | Cặp $(s,a)$ thường $2b^4$ |
| --- | --- | --- | --- |
| 5 | 625 | 626 | 1.250 |
| 10 | 10.000 | 10.001 | 20.000 |
| 15 | 50.625 | 50.626 | 101.250 |

![Biểu đồ 2: reward theo số bins, mỗi đường là một mức episodes thu samples; thanh sai số là độ lệch chuẩn giữa năm seed](../results/reward_by_bins.png)

Mỗi ô dưới đây là **reward trung bình ± độ lệch chuẩn giữa năm seed** của VI, đơn vị reward/episode đánh giá. Trung bình và std được tính từ năm `reward_mean`, làm tròn hai chữ số thập phân; thanh sai số là ±1 std, không phải khoảng tin cậy.

| Episodes thu samples | 5 bins | 10 bins | 15 bins |
| --- | --- | --- | --- |
| 100 | 114,71 ± 64,48 | 80,85 ± 12,04 | 55,17 ± 8,31 |
| 500 | 90,08 ± 2,15 | 153,92 ± 10,16 | 102,82 ± 3,56 |
| 1.000 | 91,83 ± 1,11 | 152,70 ± 13,95 | 115,93 ± 9,38 |
| 10.000 | 136,83 ± 32,93 | **189,81 ± 5,55** | 161,87 ± 12,96 |

Ở 100 episodes thu samples, 5 bins có mean cao nhất nhưng biến động giữa seed rất lớn (std 64,48). Tại 500, 1.000 và 10.000 episodes, 10 bins có mean cao nhất trong ba mức khảo sát. Reward không tăng đơn điệu theo số bins: ở 10.000 episodes, từ 5 lên 10 bins tăng mean từ 136,83 lên 189,81; từ 10 lên 15 bins lại giảm còn 161,87. Reward cũng không tăng ở mọi lần bổ sung samples: ví dụ 5 bins giảm từ 114,71 ở 100 episodes xuống 90,08 ở 500 episodes. Báo đúng kết quả quan sát này, không giả định thêm dữ liệu luôn làm policy tốt hơn.

Để đối chiếu chi phí và độ phủ, cùng cấu hình **10.000 episodes thu samples**, lấy trung bình giữa năm seed từ các trường `sa_visited_pct` và `sec`:

| Bins | Cặp $(s,a)$ đã thấy (%) | Thời gian VI (giây), mean ± std |
| --- | --- | --- |
| 5 | 18,864 | 0,048 ± 0,006 |
| 10 | 5,742 | 0,419 ± 0,049 |
| 15 | 2,737 | 2,167 ± 0,223 |

`sec` chỉ đo giải VI, không gồm thu samples, dựng model hay đánh giá. Tỷ lệ cặp đã thấy dùng mẫu số $2b^4$, nên không so trực tiếp số phần trăm như một thước đo độ chính xác của model. Các số này cho thấy lưới mịn làm bài toán lớn hơn và dữ liệu phủ một phần nhỏ hơn của không gian state/action. Trong lưới thí nghiệm hiện có, 10 bins cân bằng reward và chi phí tốt hơn 15 bins: mean reward cao hơn, std giữa seed nhỏ hơn và VI nhanh hơn. Đây là kết luận cho dữ liệu và pipeline đang dùng, không phải khẳng định 10 bins luôn tối ưu.

### Trả lời câu hỏi

<a id="cau-10"></a>

#### 1. Vì sao CartPole không phải MDP hữu hạn?

State gồm bốn biến nhận giá trị liên tục nên số trạng thái không hữu hạn, dù action chỉ có hai giá trị. Một miền bị chặn của biến thực vẫn có vô số giá trị. Số action hữu hạn và giới hạn độ dài episode không biến state space thành hữu hạn.

<a id="cau-11"></a>

#### 2. Vì sao không thể áp dụng trực tiếp Dynamic Programming?

VI/PI dạng bảng trong bài cần liệt kê state, lưu $V(s)$ và policy, rồi thực hiện cập nhật Bellman qua mô hình chuyển trạng thái. Không thể lập bảng hữu hạn cho mọi giá trị thực của state CartPole. Ngoài ra, giao diện môi trường chỉ cho lấy mẫu `step`, không cung cấp sẵn bảng xác suất chuyển. Nhóm vì vậy rời rạc hóa state rồi ước lượng model từ samples. Các phương pháp DP cho không gian liên tục có thể dùng xấp xỉ hàm hoặc kỹ thuật số khác, nhưng không phải VI/PI dạng bảng đang triển khai.

<a id="cau-12"></a>

#### 3. Nếu tăng số bins thì điều gì xảy ra?

Mỗi bin hẹp hơn nên giảm việc gộp những trạng thái vật lý khác nhau, giúp policy có khả năng phân biệt và điều khiển chi tiết hơn. Đổi lại, số state tăng theo lũy thừa bậc bốn: từ 5 lên 10 bins tăng 16 lần, từ 10 lên 15 tăng 5,0625 lần. Với cùng lượng samples, dữ liệu trung bình trên mỗi cặp `(s,a)` giảm, nhiều cặp chưa được thấy và model kém chắc chắn hơn. Theo quy ước nhóm, action chưa thấy có Q=0; state chưa thấy cả hai action chọn action 0, nên vùng thiếu dữ liệu có thể điều khiển kém.

Vì vậy tăng bins **không bảo đảm reward tăng**. Kết quả đo phù hợp với nhận định này: ở 10.000 episodes, 10 bins đạt 189,81 ± 5,55 còn 15 bins chỉ đạt 161,87 ± 12,96; khi chỉ có 100 episodes, 5 bins lại có mean cao nhất, dù không ổn định giữa seed. Không kết luận một mức bins tốt nhất cho mọi lượng dữ liệu.

<a id="cau-13"></a>

#### 4. Trade-off giữa độ chính xác và chi phí tính toán?

Ít bins tiết kiệm bộ nhớ, cập nhật nhanh và gom được nhiều samples trong mỗi cặp `(s,a)`, nhưng mất thông tin động lực học do nhiều observation khác nhau dùng chung state. Nhiều bins giảm sai số lượng tử hóa nhưng tăng số mẫu cần thu, bộ nhớ và công sức giải MDP; ước lượng từ ít mẫu có thể còn kém chính xác hơn lưới thô.

Bảng V/policy có kích thước $O(b^4)$, các bảng theo `(s,a)` có kích thước $O(2b^4)$. Nếu lưu chuyển trạng thái đầy đủ thì cần $O(2b^8)$ phần tử, nên thiết kế nhóm chỉ lưu các chuyển đã thấy. Với $K$ bộ `(s,a,s')` được lưu, một lượt cập nhật Bellman của mô hình thưa tốn khoảng $O(K+2b^4)$; tổng thời gian còn phụ thuộc số vòng hội tụ. Do đó cần chọn bins dựa trên cả reward, độ phủ samples và chi phí thực tế, không chỉ độ mịn của lưới.

Đối chiếu thực nghiệm tại 10.000 episodes: từ 10 lên 15 bins làm số state tăng từ 10.000 lên 50.625, thời gian VI trung bình từ 0,419 lên 2,167 giây, nhưng reward giảm từ 189,81 xuống 161,87. Ngược lại, 5 bins giải VI nhanh nhất nhưng reward thấp hơn 10 bins. Với cấu hình đã đo, chọn 10 bins hợp lý hơn việc chỉ tăng độ phân giải.

### Giới hạn

- Khoảng vận tốc ±3 và ±3,5 là giả định. Dồn mọi giá trị vượt khoảng vào bin biên làm mất khác biệt giữa các vận tốc lớn.
- Rời rạc hóa là xấp xỉ: hai observation cùng bin có thể chuyển sang các bin khác nhau dưới cùng action. Quá trình sau khi gộp state không được bảo đảm là MDP Markov chính xác; model từ mẫu còn phụ thuộc phân bố observation bên trong từng bin.
- Samples chỉ do Random Agent thu, nên nhiều vùng state/action vẫn chưa được thấy, nhất là khi lưới mịn. Số liệu reward và độ phủ gợi ý ảnh hưởng của lượng dữ liệu nhưng không tách riêng được mọi nguyên nhân gây chênh lệch.
- Chỉ khảo sát 5/10/15 bins, bốn mức episodes và năm seed thu samples; các policy dùng chung 100 seed reset để đánh giá. Std trong bảng mô tả biến động giữa năm seed thu mẫu, không phải sai số chuẩn hay bằng chứng về ý nghĩa thống kê.
- Số liệu và thời gian lấy từ file kết quả lượt 7, không chạy lại thí nghiệm. Thời gian VI phụ thuộc máy thực hiện; chưa đo chi phí bộ nhớ thực tế hay tổng thời gian toàn pipeline cho từng mức bins.
- AI hỗ trợ code, test và bản báo cáo này; đã ghi trong [11-ai-usage.md](../docs/11-ai-usage.md).

---

<a id="phan-07"></a>

## 07. Transition Model — Huỳnh Công Xuân Bảo

### Cách làm

Sử dụng Random Agent tương tác với môi trường CartPole-v1 để thu thập các bộ dữ liệu chuyển trạng thái gồm trạng thái hiện tại, hành động, phần thưởng, trạng thái kế tiếp, điều kiện kết thúc và chỉ số episode.

Sử dụng hàm `discretize()` từ phần rời rạc hóa của Nguyễn Thanh Bình để chuyển observation liên tục thành các trạng thái rời rạc.

Xác suất chuyển trạng thái được ước lượng dựa trên tần suất xuất hiện của từng bộ (s, a, s'). Phần thưởng được ước lượng bằng trung bình các reward quan sát được tại mỗi cặp trạng thái – hành động.

Các transition có `terminated=True` được chuyển về trạng thái thất bại. Trường hợp `truncated=True` không được xem là thất bại.

Mô hình sử dụng biểu diễn thưa để tiết kiệm bộ nhớ. Hàm `q_values()` được xây dựng nhằm hỗ trợ Value Iteration và Policy Iteration.

### Kết quả

Đã triển khai bốn hàm:

- `collect_transitions()`: Thu thập dữ liệu.
- `build_model()`: Ước lượng mô hình MDP.
- `q_values()`: Tính giá trị Q.
- `plot_reward_by_samples()`: Trực quan hóa ảnh hưởng của số lượng samples.

Các bài kiểm thử đã đạt yêu cầu, bao gồm kiểm tra tính tái lập theo seed, tổng xác suất chuyển trạng thái, reward trung bình, trạng thái thất bại và giá trị Q trên dữ liệu tự tạo.

#### Ảnh hưởng của số lượng samples đến chất lượng model

Thí nghiệm được thực hiện trên môi trường CartPole-v1,
cố định 10 bins trên mỗi chiều trạng thái và thay đổi
số episodes thu thập mẫu lần lượt là 100, 500, 1.000
và 10.000 episodes.

Mỗi cấu hình được thực nghiệm trên 5 seed. Giá trị
Mean ± Std thể hiện trung bình và độ lệch chuẩn
của kết quả giữa các seed.

![Reward theo số lượng episodes](../results/reward_by_samples.png)

*Hình: Reward trung bình và độ bao phủ các cặp
trạng thái – hành động theo số episodes thu mẫu.*

| Episodes | Transitions trung bình | Reward (Mean ± Std) | Độ bao phủ (%) |
| ---: | ---: | ---: | ---: |
| 100 | 2.207,6 | 80,846 ± 12,043 | 1,432 ± 0,097 |
| 500 | 11.175,4 | 153,922 ± 10,159 | 2,209 ± 0,092 |
| 1.000 | 22.526,4 | 152,696 ± 13,952 | 2,737 ± 0,114 |
| 10.000 | 222.548,6 | 189,812 ± 5,554 | 5,742 ± 0,160 |

#### Nhận xét kết quả

- Khi tăng từ 100 lên 500 episodes, reward trung bình
  tăng từ 80,846 lên 153,922, tương đương khoảng 90,4%.
  Điều này cho thấy hiệu quả rõ rệt của việc bổ sung samples.

- Tại 1.000 episodes, reward giảm nhẹ xuống 152,696
  mặc dù độ bao phủ tăng lên 2,737%. Kết quả cho thấy
  tăng số lượng samples không bảo đảm reward luôn tăng.

- Cấu hình 10.000 episodes đạt reward trung bình cao nhất
  là 189,812 và độ lệch chuẩn thấp nhất là 5,554,
  cho thấy kết quả ổn định hơn giữa các seed.

- Độ bao phủ tăng từ 1,432% lên 5,742% khi tăng số
  episodes từ 100 lên 10.000.

Nhìn chung, việc tăng lượng samples giúp mở rộng độ
bao phủ và cải thiện hiệu quả policy. Tuy nhiên,
chất lượng model còn phụ thuộc vào sự phân bố
của dữ liệu thu thập được.

### Trả lời câu hỏi

<a id="cau-14"></a>

#### 1. Cần bao nhiêu samples để ước lượng tốt?

Dựa trên kết quả thực nghiệm, 500 episodes với khoảng
11.175 transitions trung bình đã cải thiện đáng kể
reward so với cấu hình 100 episodes.

Trong các cấu hình được khảo sát, 10.000 episodes
với khoảng 222.549 transitions trung bình mang lại
kết quả tốt nhất, đạt reward trung bình 189,812
và độ lệch chuẩn 5,554.

Nếu ưu tiên hiệu quả và tiết kiệm chi phí thu thập
dữ liệu, 500 episodes là một lựa chọn phù hợp.
Nếu ưu tiên reward và độ ổn định, 10.000 episodes
là cấu hình tốt nhất trong phạm vi thí nghiệm.

Tuy nhiên, chưa thể khẳng định 10.000 episodes là
số lượng mẫu tối ưu tuyệt đối vì chưa khảo sát
các mức episodes lớn hơn.

<a id="cau-15"></a>

#### 2. Model ước lượng có chính xác không?

Model ước lượng có khả năng hỗ trợ xây dựng policy
hiệu quả nhưng chưa thể coi là hoàn toàn chính xác.

Với 10 bins, không gian trạng thái gồm 10.000 trạng
thái thường và 20.000 cặp trạng thái – hành động.

Ngay cả khi thu thập 10.000 episodes, độ bao phủ
trung bình chỉ đạt 5,742%, nghĩa là khoảng 94,258%
các cặp trạng thái – hành động trong lưới chưa
được quan sát.

Nguyên nhân chính gồm:

- Random Agent không khám phá đồng đều không gian
  trạng thái.
- Rời rạc hóa làm mất một phần thông tin của
  trạng thái liên tục.
- Những cặp trạng thái – hành động chưa được quan sát
  không có đủ samples để ước lượng xác suất chuyển.

Mặc dù reward đạt 189,812 ở cấu hình tốt nhất,
kết quả này chỉ phản ánh hiệu quả của policy được
xây dựng từ model, không trực tiếp chứng minh
độ chính xác của xác suất chuyển trạng thái.

### Giới hạn

- Random Agent không đảm bảo khám phá toàn bộ không gian trạng thái.
- Quá trình rời rạc hóa làm mất một phần thông tin của trạng thái liên tục.
- Các cặp trạng thái – hành động chưa được quan sát có giá trị Q mặc định bằng 0.
- Mới khảo sát tới 10.000 episodes, với 10 bins và 5 seed.

---

<a id="phan-08"></a>

## 08. Value Iteration — Hồ Hữu An

### Cách làm

Triển khai thuật toán Value Iteration trên mô hình MDP rời rạc ước lượng (`Model` và hàm `q_values` trong `src/model.py`):

$$V^{(k+1)}(s) = \max_a \sum_{s'} \hat{P}(s' \mid s, a)\,[R(s, a) + \gamma V^{(k)}(s')]$$

- Trong `src/value_iteration.py`:
  - `value_iteration(model, gamma=0.99, tol=1e-6)`: khởi tạo mảng `V` độ dài `n_states + 1` bằng `0` (phần tử cuối là state thất bại, luôn giữ bằng `0.0`). Ở mỗi vòng lặp gọi `q_values(model, V, gamma=gamma)`, cập nhật `V` theo `max` trên 2 hành động, ghi nhận mức thay đổi lớn nhất `delta` vào `deltas`, dừng khi `delta < tol`. Sau khi hội tụ, lấy `policy = argmax(Q, axis=1)` kiểu số nguyên (`0`/`1`) và trả về `(policy, V, info)` với `info = {"iters", "sec", "deltas"}`.
  - `plot_convergence(info, path, tol=1e-6)`: vẽ biểu đồ đường `deltas` theo số vòng lặp (trục dọc thang log), kèm đường ngang nét đứt tại `tol`.
  - Khi chạy `python src/value_iteration.py`: thu dữ liệu `10.000 episodes`, `seed = 0`, rời rạc hóa `10 bins`, chạy Value Iteration (`gamma = 0.99`, `tol = 1e-6`) và lưu biểu đồ vào `results/vi_convergence.png`.
- Trong `tests/test_value_iteration.py`:
  - Tự tạo MDP 2 state (`(0,0)->1, R=1`, `(0,1)->0, R=1`, `(1,0)->fail(2), R=0`, `(1,1)->1, R=2`) để tính tay nghiệm chính xác:
    - Với `gamma = 0.5`: `V* = [3.0, 4.0, 0.0]`, `policy* = [0, 1]`.
    - Với `gamma = 0.99`: `V* = [199.0, 200.0, 0.0]`, `policy* = [0, 1]` (kiểm tra trường hợp vòng lặp reward dương cho giá trị lớn).
  - Kiểm tra `V` của state thất bại luôn bằng `0`, `len(info["deltas"]) == info["iters"]` và `info["deltas"][-1] < tol`.

### Kết quả

- **Kiểm thử:** `python -m pytest` trong thư mục `Lab1/` đạt **49/49 test** (gồm **2/2 test** trong `tests/test_value_iteration.py`).
- **Chạy trên model thật** (`python src/value_iteration.py` với `bins = 10`, `episodes = 10.000`, `seed = 0`, `gamma = 0.99`, `tol = 1e-6`):
  - Số vòng lặp hội tụ (`iters`): **1376** (khớp với ước lượng lý thuyết $0.99^{1375} \approx 9.96 \times 10^{-7} < 10^{-6}$).
  - Thời gian chạy (`sec`): **1.0574 s**.
  - Giá trị trạng thái lớn nhất (`V_max`): **100.00** (bằng $\frac{1}{1 - 0.99} = 100$ khi xuất hiện vòng lặp sống nhận reward `+1` liên tục trong model ước lượng).

![Biểu đồ hội tụ Value Iteration](../results/vi_convergence.png)

Trên thang log, `delta` giảm tuyến tính (tương ứng giảm theo cấp số nhân với hệ số $\gamma = 0.99$) qua từng vòng lặp và cắt xuống dưới ngưỡng `tol = 1e-6` ở vòng thứ 1376.

### Trả lời câu hỏi

<a id="cau-16"></a>

#### 1. Phương pháp nào hội tụ nhanh hơn, VI hay PI?

Tùy theo tiêu chí đo tốc độ hội tụ. So sánh bằng số liệu đo trên cùng máy từ báo cáo 09 (`bins = 10`, `episodes = 10.000`, `seed = 0`, `gamma = 0.99`, `tol = 1e-6`, 8 lần chạy xen kẽ):

| Tiêu chí | Value Iteration (VI) | Policy Iteration (PI) | Nhanh hơn |
| --- | ---: | ---: | --- |
| Số vòng lặp ngoài (`iters`, ổn định) | 1.376 | 9 | **PI** (ít hơn ~153 lần) |
| Tổng số lượt quét (`sweeps`, ổn định) | 1.376 | 9.061 | **VI** (ít hơn ~6,59 lần) |
| Thời gian trung vị (8 lần xen kẽ) | 0,3207 s | 0,2240 s | **PI** (nhanh hơn ~30%) |
| Khoảng thời gian (`min–max`, 8 lần) | 0,3139–0,3281 s | 0,2206–0,2398 s | **PI** |

*(Lưu ý: không so trực tiếp thời gian của PI với mốc `1.0574 s` ở mục Kết quả vì khác máy; phải dùng cặp số đo cùng máy `0,3207 s` vs `0,2240 s` ở báo cáo 09.)*

**Giải thích lý do:**

- **Số vòng lặp ngoài (`iters`) — PI nhanh hơn áp đảo (`9` vs `1.376`):**
  - VI cập nhật $V$ từng bước theo toán tử Bellman tối ưu; với $\gamma = 0.99$ và chu trình sống nhận reward `+1` liên tục, độ lệch giảm theo $\delta_k \approx 0.99^{k-1}$, nên bắt buộc cần $k \approx \frac{\ln(10^{-6})}{\ln(0.99)} + 1 \approx 1.376$ vòng mới đạt `< 1e-6`.
  - PI đánh giá đầy đủ $V^{\pi}$ của policy hiện tại rồi mới cải thiện $\pi' = \arg\max_a Q^{\pi}(s,a)$, nhờ đó mỗi bước nhảy trực tiếp sang policy tốt hơn (tăng đơn điệu trên tập hữu hạn policy) nên chỉ cần **9** vòng cải thiện là dừng.
- **Tổng số lượt quét (`sweeps`, ổn định giữa các máy) — VI ít hơn (`1.376` vs `9.061`):**
  - Vì Policy Evaluation trong `src/policy_iteration.py` dùng đánh giá lặp tới cùng ngưỡng `tol = 1e-6` với $\gamma = 0.99$. Dù đã dùng warm-start (giữ lại `V` từ vòng trước), khi policy đổi ở nhiều trạng thái, mỗi vòng đánh giá vẫn cần hàng trăm đến hơn nghìn lượt quét; cộng dồn 9 vòng ra **9.061** lượt quét.
  - VI chỉ chạy đúng một quá trình co $0.99^k$ từ $V = 0$ tới $V^*$ (gộp luôn phép `max` ở mỗi bước), nên tổng lượt quét đúng bằng **1.376**.
- **Thời gian chạy thực tế — PI nhanh hơn ~30% (`0,2240 s` vs `0,3207 s`) dù quét nhiều gấp 6,59 lần:**
  - Mỗi vòng của VI đều gọi `q_values()` trên **cả 2 hành động** (`n_states * 2 = 20.000` ô, toàn bộ cạnh `model.P_sa`) rồi lấy `np.max` trên mảng 2D — lặp lại **1.376** lần.
  - Mỗi lượt quét Policy Evaluation của PI chỉ xử lý **1 hành động cố định** `policy[s]` đã lọc sẵn (~một nửa số cạnh, mảng 1D `10.000` phần tử) bằng `np.bincount`, không tính `Q` hay `max`; hàm `q_values()` chỉ gọi đúng **9** lần ở bước cải thiện policy. Vì mỗi lượt quét của PI nhẹ hơn nhiều lần nên tổng thời gian vẫn nhỏ hơn. Tuy nhiên, thời gian thực tế phụ thuộc phần cứng và cách cài đặt nên không kết luận PI luôn nhanh hơn trên mọi máy.

**Kết luận:** Cả hai hội tụ về cùng nghiệm tối ưu (`V_max = 100,00`, `max |V_vi - V_pi| = 9,863e-05`, trùng khớp policy **99,76%** trên 10.000 state và **96,47%** trên 680 state đã quan sát). **PI** hội tụ nhanh hơn theo số vòng lặp ngoài và thời gian chạy thực tế trong lần đo này, còn **VI** hội tụ với ít tổng số lượt quét hơn.

<a id="cau-19"></a>

#### 2. Dynamic Programming có cần environment model không?

**Có.** Dynamic Programming tính giá trị tối ưu dựa trên phương trình Bellman, đòi hỏi biết trước phân phối xác suất chuyển trạng thái $P(s' \mid s, a)$ và hàm phần thưởng $R(s, a)$ để tính giá trị kỳ vọng cho mọi hành động ở từng trạng thái. Trong bài toán này, Value Iteration dùng model ước lượng $(\hat{P}, \hat{R})$ từ `src/model.py`.

<a id="cau-20"></a>

#### 3. Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?

Vì môi trường `CartPole-v1` là mô phỏng liên tục không cung cấp sẵn bảng xác suất chuyển trạng thái và reward dạng MDP rời rạc cho thuật toán DP. Để áp dụng Value Iteration (hoặc Policy Iteration), cần thu thập các transitions mẫu bằng tương tác với môi trường, rời rạc hóa state, rồi ước lượng xác suất chuyển $\hat{P}(s' \mid s, a)$ và reward trung bình $\hat{R}(s, a)$ từ tần suất quan sát.

### Giới hạn

- Giá trị `V_max = 100.00` là giá trị trên **model rời rạc hóa ước lượng** (có thể xuất hiện chu trình sống không chuyển về state thất bại do rời rạc hóa hoặc thiếu mẫu); chưa khẳng định được hiệu quả của `policy` khi chạy trên `CartPole-v1` thật (xem báo cáo 10).
- Độ chính xác của `policy` bị giới hạn bởi chất lượng model của lượt 4 (mất thông tin do rời rạc hóa và Random Agent khó khám phá các vùng trạng thái ít gặp).
- Các cặp `(s, a)` chưa từng quan sát có `Q = 0`; state chưa từng quan sát cả hai hành động mặc định chọn action `0`.
- Số liệu so sánh VI và PI mới đo trên 1 cấu hình, 1 seed (`10 bins`, `10.000 episodes`, `seed = 0`) từ báo cáo 09; đánh giá trên lưới 60 cấu hình và 5 seed được thực hiện ở báo cáo 10.

---

<a id="phan-09"></a>

## 09. Policy Iteration — Nguyễn Hoàng Đăng

### Cách làm

Triển khai thuật toán Policy Iteration trên mô hình MDP rời rạc ước lượng (`Model` và hàm `q_values` trong `src/model.py`) để giải bài toán `CartPole-v1` và so sánh chi phí với `value_iteration` (lượt 5):

- Trong `src/policy_iteration.py`:
  - `policy_iteration(model, gamma=0.99, tol=1e-6)`:
    - Kiểm tra tham số hợp lệ (`0 <= gamma < 1`, `tol > 0`; sai thì báo `ValueError`).
    - Khởi tạo `policy` gồm `n_states` phần tử `0` (`int64`), `V` dài `n_states + 1` bằng `0.0` (phần tử cuối `n_states` là state thất bại, luôn giữ bằng `0.0`).
    - **Policy Evaluation (lặp trên model thưa, warm-start):** ở mỗi vòng cải thiện, lọc ra đúng các bộ chuyển trạng thái `(s, a, s')` ứng với hành động hiện tại `a = policy[s]` (`P_sa = s*2 + a`), sau đó lặp cập nhật $V(s) \leftarrow R(s, \pi(s)) + \gamma \sum_{s'} \hat{P}(s' \mid s, \pi(s))\,V(s')$ (tính bằng `np.bincount`, giữ `V = 0` cho cặp `(s, π(s))` chưa quan sát và state thất bại) cho tới khi `max |V_new - V| < tol`. Nhờ giữ lại `V` từ vòng trước (warm-start) nên các vòng sau cần ít lượt quét hơn.
    - **Policy Improvement:** gọi `q_values(model, V, gamma=gamma)`, chọn `best_actions = argmax(Q, axis=1)`. Chỉ đổi hành động khi `Q(s, best) - Q(s, policy[s]) > 1e-12` để tránh dao động do sai số số học khi hai hành động hòa nhau. Dừng khi `policy` không thay đổi.
    - Trả về `(policy, V, info)` với `info = {"iters": số lần cải thiện policy, "eval_sweeps": tổng số lượt quét đánh giá, "sec": thời gian chạy}` đo bằng `time.perf_counter()`.
  - `plot_cost(vi_info, pi_info, path)`: vẽ 2 biểu đồ cột cạnh nhau so sánh tổng số lượt quét (`vi_info["iters"]` vs `pi_info["eval_sweeps"]`) và thời gian chạy (giây) giữa VI và PI. Khi truyền thêm danh sách `secs` của cả hai phương pháp, biểu đồ phải hiển thị trung vị, thanh khoảng `min–max` và từng điểm đo thực tế (giữ tương thích với trường hợp đo 1 lần khi chỉ có `sec`).
  - Khi chạy `python src/policy_iteration.py`: thu dữ liệu bằng `collect_transitions(episodes=10_000, seed=0)`, dựng mô hình `build_model(transitions, bins=10)`, chạy **8 lần xen kẽ** cả `value_iteration` và `policy_iteration` (`gamma = 0.99`, `tol = 1e-6`; lượt chẵn chạy `VI → PI`, lượt lẻ chạy `PI → VI`), kiểm tra số vòng và số lượt quét giữ nguyên giữa các lần, in số liệu tổng hợp và lưu `results/vi_vs_pi_cost.png`.
- Trong `tests/test_policy_iteration.py`:
  - Kiểm thử trên MDP 2 state tự tạo (có nghiệm tính tay) với cả `gamma = 0.5` và `gamma = 0.99`: PI ra đúng policy và `V` giống VI, `V[n_states] == 0`.
  - Kiểm thử state chưa quan sát (giữ action `0`, `V = 0`) và trường hợp hai hành động hòa nhau (không lặp vô hạn).
  - Kiểm thử định dạng `info`, tham số không hợp lệ, kiểm thử tích hợp trên model CartPole nhỏ (`50 episodes`, `bins = 3`) so với VI, và kiểm thử `plot_cost` xuất được file PNG (cả trường hợp đo 1 lần và đo lặp nhiều lần).

### Kết quả

- **Kiểm thử:** `python -m pytest -v` trong thư mục `Lab1/` đạt **60/60 test** (gồm **11/11 test** trong `tests/test_policy_iteration.py`).
- **Đo thực tế 8 lần xen kẽ trên model CartPole** (`python src/policy_iteration.py` với `bins = 10`, `episodes = 10.000`, `seed = 0`, `transitions = 221.824`, `visited_states = 680`, `gamma = 0.99`, `tol = 1e-6`):

| Chỉ số | Value Iteration (VI) | Policy Iteration (PI) |
| --- | ---: | ---: |
| Số vòng lặp (`iters`, ổn định) | 1.376 | 9 |
| Tổng số lượt quét (`sweeps`, ổn định) | 1.376 | 9.061 |
| Thời gian trung vị (8 lần xen kẽ) | 0,3207 s | 0,2240 s |
| Khoảng thời gian (`min–max`, 8 lần) | 0,3139–0,3281 s | 0,2206–0,2398 s |
| `V_max` | 100,00 | 100,00 |

- **Chi tiết 8 lần chạy xen kẽ (giây)** *(lượt chẵn: `VI → PI`, lượt lẻ: `PI → VI`)*:
  - **VI:** `[0.3139, 0.316, 0.3281, 0.323, 0.3201, 0.3242, 0.3173, 0.3213]` (số vòng giữ nguyên **1.376** ở cả 8 lần).
  - **PI:** `[0.2304, 0.2398, 0.2241, 0.222, 0.2239, 0.2234, 0.225, 0.2206]` (số vòng cải thiện giữ nguyên **9**, tổng lượt quét giữ nguyên **9.061** ở cả 8 lần).

- **Độ khớp giữa VI và PI:**
  - Sai khác giá trị lớn nhất `max |V_vi - V_pi| = 9.863e-05` (phù hợp với ngưỡng sai số Bellman $\approx \text{tol}/(1-\gamma) = 10^{-4}$).
  - Độ trùng khớp policy: **99,76%** trên toàn bộ 10.000 state; **96,47%** trên 680 state đã từng quan sát (chênh lệch nhỏ xảy ra ở các state có hai hành động gần như hòa nhau về giá trị Q).

*(Lưu ý: trong báo cáo lượt 5 của Hữu An chạy trên máy khác, VI mất `1,0574 s` nhưng cùng số vòng `1.376`.)*

![So sánh chi phí Value Iteration và Policy Iteration](../results/vi_vs_pi_cost.png)

### Trả lời câu hỏi

<a id="cau-17"></a>

#### 1. Phương pháp nào tốn tài nguyên hơn, VI hay PI?

Tùy tiêu chí tài nguyên xét đến:

- **Về số lượt quét (sweeps):** **PI tốn nhiều lượt quét hơn** — trên model `10 bins`, `10.000 episodes`, `seed = 0`, PI cần **9.061** lượt quét đánh giá (trong 9 vòng cải thiện policy), gấp **~6,59 lần** so với **1.376** lượt quét của VI. Đây là chỉ số **ổn định giữa các lần chạy và giữa các máy**. Nguyên nhân là ở mỗi vòng cải thiện, PI thực hiện Policy Evaluation lặp tới khi `delta < 1e-6`, với $\gamma = 0.99$ mỗi lần đánh giá mất nhiều lượt quét.
- **Về thời gian chạy thực tế (wall-clock time):** **trong lần đo này PI nhanh hơn VI khoảng 30%** (trung vị 0,2240 s so với 0,3207 s, 8 lần chạy). Dù PI có số lượt quét nhiều hơn ~6,59 lần, thời gian chạy vẫn thấp hơn vì mỗi lượt quét Policy Evaluation của PI chỉ lọc sẵn các chuyển trạng thái ứng với **1 hành động cố định** `policy[s]` rồi cộng dồn bằng `np.bincount`, và chỉ gọi `q_values` đúng **9 lần** thay vì phải tính `q_values` và `max` trên cả 2 hành động ở toàn bộ **1.376** vòng như VI. Tuy vậy, thời gian phụ thuộc phần cứng nên không kết luận PI luôn nhanh hơn.
- **Về bộ nhớ:** cả hai đều dùng cùng biểu diễn thưa `Model` và lưu mảng `V` độ dài `n_states + 1`, `policy` độ dài `n_states`; chi phí bộ nhớ tương đương nhau, riêng PI cần thêm vài mảng phụ một chiều (`mask`, `s_pi`, `next_pi`, `prob_pi`, `r_pi`) cho bước đánh giá.

*(Số liệu gửi Hữu An hoàn thiện câu hỏi hội tụ ở báo cáo 08: VI `iters=1376`, PI `iters=9, eval_sweeps=9061` — ổn định; trung vị thời gian 8 lần xen kẽ trên máy này: VI `0,3207 s`, PI `0,2240 s`.)*

### Giới hạn

- Thời gian chỉ đo trên một máy (8 lần xen kẽ, trung vị kèm khoảng `min–max` trên `results/vi_vs_pi_cost.png`). Thời gian phụ thuộc phần cứng nên không kết luận PI luôn nhanh hơn; số lượt quét mới là chỉ số ổn định để so sánh.
- Số liệu mới đo trên **1 cấu hình và 1 seed** (`10 bins`, `10.000 episodes`, `seed = 0`), chưa lấy trung bình nhiều seed (so sánh trên 5 seed xem [báo cáo 10](#phan-10)).
- Thời gian chạy phụ thuộc phần cứng và cách vector hóa; nếu thay Policy Evaluation lặp bằng giải hệ tuyến tính trực tiếp (hoặc Modified Policy Iteration với số lượt quét đánh giá giới hạn), chi phí và sự tương quan VI/PI sẽ khác.
- Model được thu bằng Random Agent nên độ phủ thấp (`680/10.000` state được quan sát); hiệu quả thực tế của policy trên môi trường `CartPole-v1` thật được đánh giá ở [báo cáo 10](#phan-10).

---

<a id="phan-10"></a>

## 10. Đánh giá và phân tích — Phạm Hải Đăng

### Cách làm
- `evaluate` chạy policy trên `CartPole-v1` thật: mỗi bước rời rạc hóa observation rồi chọn `policy[state]`. Episode thứ `ep` dùng `seed=1000000 + ep`, không trùng seed thu samples.
- `main.py` chạy Random Agent (5 seed, mỗi seed 100 episodes) và Value Iteration cho 3 mức bins (5, 10, 15) × 4 mức samples (100, 500, 1.000, 10.000) × 5 seed.
- VI và PI được so ở 10 bins, 10.000 episodes. Hai thuật toán dùng chung một model ở mỗi seed, mỗi policy đánh giá 100 episodes.

### Kết quả
Số liệu tổng hợp từ `results/results.json` (mỗi phương pháp đánh giá 5 seed × 100 episodes = 500 episodes trên `CartPole-v1`; VI và PI chạy ở cấu hình 10 bins, 10.000 episodes):

| Phương pháp | Reward trung bình | Độ lệch chuẩn | Số vòng lặp | Thời gian (giây) |
| --- | --- | --- | --- | --- |
| Random | 21,66 | 10,92 | không áp dụng | không áp dụng |
| Value Iteration | 189,81 | 57,27 *(giữa 5 seed: 5,55)* | 1.376 | 0,419 ± 0,049 |
| Policy Iteration | 187,20 | 56,98 *(giữa 5 seed: 6,86)* | 8,4 *(8.485,4 lượt quét đánh giá)* | 0,319 ± 0,048 |

*(Min–max reward: Random 9–72, VI 95–500, PI 101–500. Trên `MountainCar-v0`, Random Agent đạt trung bình -200,00 ± 0,00 ở mọi episode.)*

![So sánh reward giữa Random, VI và PI trên CartPole-v1](../results/reward_comparison.png)

Trên lưới cấu hình `bins × samples` (trung bình 5 seed của VI): ở 10.000 episodes, mức **10 bins** cho reward cao nhất (**189,81 ± 5,55**), cao hơn 5 bins (**136,83 ± 32,93**) và 15 bins (**161,87 ± 12,96**).

### Trả lời câu hỏi

<a id="cau-18"></a>

#### So sánh Policy từ DP với Random Agent
- **Reward trung bình:** Policy từ DP vượt trội hoàn toàn so với Random Agent. VI đạt **189,81** (gấp ~8,76 lần Random) và PI đạt **187,20** (gấp ~8,64 lần Random), so với chỉ **21,66** của Random Agent. Ngay cả episode thấp nhất của VI (95) và PI (101) vẫn cao hơn episode cao nhất của Random (72). Kết quả VI và PI gần như ngang nhau vì hai thuật toán đều giải cùng một MDP với cùng ngưỡng `tol = 1e-6`.
- **Tốc độ hội tụ:** Random Agent không học nên không có khái niệm hội tụ. Với DP, VI cần đúng **1.376 vòng lặp** (0,419 s) để hội tụ trên cả 5 seed; PI chỉ cần **8–9 vòng cải thiện policy** (nhưng thực hiện trung bình 8.485,4 lượt quét đánh giá) và chạy xong trong **0,319 s**. Nhìn theo `grid`, với 10 bins thì reward tăng mạnh khi tăng số mẫu thu từ 100 episodes (**80,85**) lên 500 (**153,92**) và 10.000 episodes (**189,81**).
- **Độ ổn định:** Xét theo độ lệch chuẩn tuyệt đối giữa các episode, Random thấp hơn (10,92 so với ~57 của VI/PI) chỉ vì reward của Random luôn kẹt ở mức rất thấp (9–72). Nếu xét hệ số biến thiên (std/mean) thì DP ổn định hơn nhiều (**~0,30** ở VI và PI so với **~0,50** ở Random). Giữa các seed, kết quả của DP cũng rất ổn định ở cấu hình 10 bins, 10.000 episodes (độ lệch chuẩn trung bình seed chỉ **5,55** với VI và **6,86** với PI).

<a id="cau-21"></a>

#### 1. State space rất lớn (ví dụ 100.000 trạng thái) thì DP còn khả thi không?
Vẫn khả thi nếu có model và chuyển trạng thái thưa: 100.000 trạng thái với 2 action chỉ là 200.000 giá trị Q mỗi lượt quét. Khó khăn là ma trận P đầy đủ (100.000 × 2 × 100.000) quá lớn nên phải lưu thưa, và cần rất nhiều samples để mỗi cặp (s, a) được thấy đủ. Khi số chiều tăng, số trạng thái tăng theo cấp số mũ (bins^d) nên DP dạng bảng sẽ không còn khả thi.

<a id="cau-22"></a>

#### 2. Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?
DP dạng bảng cần duyệt hết các trạng thái và lưu V cho từng trạng thái, còn không gian liên tục có vô hạn trạng thái. Tổng theo s' cũng trở thành tích phân. Vì vậy phải rời rạc hóa (mất độ chính xác) hoặc dùng hàm xấp xỉ.

<a id="cau-23"></a>

#### 3. Ưu và nhược điểm lớn nhất của model-based DP
- Ưu điểm: khi đã có model thì tính được policy mà không cần tương tác thêm; nếu model đúng và gamma < 1 thì hội tụ tới policy tối ưu của MDP đó.
- Nhược điểm: phụ thuộc vào model. Model ước lượng từ ít samples hoặc rời rạc hóa thô thì policy tối ưu trên model có thể kém trên môi trường thật.

### Giới hạn
- So sánh VI với PI mới làm ở một cấu hình (10 bins, 10.000 episodes).
- Samples chỉ thu bằng Random Agent nên nhiều vùng trạng thái có thể chưa được thấy.
