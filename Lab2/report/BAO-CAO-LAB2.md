# Báo cáo Lab 2 — Q-learning và SARSA trên FrozenLake

Báo cáo gộp từ 7 phần của các thành viên, giữ nguyên nội dung từng phần. Đề bài: [Đề_Lab2.md](../Đề_Lab2.md). Số liệu gốc: [results.json](../results/results.json). Video demo: [demo.mp4](../results/demo.mp4). Phần dùng AI: [11-ai-usage.md](../docs/11-ai-usage.md).

## Mục lục

- [04. Môi trường FrozenLake — Hồ Hữu An](#phan-04)
- [05. Chính sách ε-greedy — Nguyễn Thanh Bình](#phan-05)
- [06. Q-learning — Nguyễn Quốc An](#phan-06)
- [07. SARSA — Phạm Hải Đăng](#phan-07)
- [08. Đánh giá và learning curve — Huỳnh Công Xuân Bảo](#phan-08)
- [09. Thí nghiệm epsilon decay — Nguyễn Thị Vân Anh](#phan-09)
- [10. Độ an toàn và chạy toàn bộ — Nguyễn Hoàng Đăng](#phan-10)

## Câu hỏi của đề được trả lời ở đâu

| Yêu cầu của đề | Nằm ở |
| --- | --- |
| Câu 1. Nguyên lý Q-learning, vì sao là off-policy | [Phần 06](#cau-1) |
| Câu 2. So sánh công thức cập nhật của Q-learning và SARSA | [Phần 07](#cau-2) |
| Câu 3. Vai trò của ε-greedy, ε quá lớn hoặc quá nhỏ | [Phần 05](#cau-3) |
| Câu 4. Môi trường rủi ro cao, thuật toán nào học an toàn hơn | [Phần 10](#cau-4) |
| Câu 5. Reward dao động mạnh, không tăng: nguyên nhân và cách khắc phục | [Phần 09](#cau-5) |
| Bài 2. Learning curve và so sánh khi `is_slippery=True` | [Phần 08](#bai-2-so-sanh) |
| Bài 2. Thay đổi epsilon decay và phân tích | [Phần 09](#bai-2-decay) |
| Bài 2. Vì sao SARSA thường "an toàn" hơn Q-learning | [Phần 10](#bai-2-an-toan) |

---

<a id="phan-04"></a>

## 04. Môi trường FrozenLake — Hồ Hữu An

### Cách làm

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

### Kết quả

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

### Trả lời câu hỏi

#### 1. State space và action space gồm những gì, đánh số thế nào?

- **State space:** rời rạc (`Discrete`), đánh số nguyên từ `0` đến `n_states - 1` theo thứ tự từ trái sang phải, từ trên xuống dưới: `state = hàng * số_cột + cột`. Ô `0` là xuất phát (`S`), ô cuối (`15` với `4x4`, `63` với `8x8`) là đích (`G`).
- **Action space:** rời rạc (`Discrete(4)`), gồm 4 hướng di chuyển: `0` = trái, `1` = xuống, `2` = phải, `3` = lên.

#### 2. Khi nào agent được reward? Rơi hố thì reward là bao nhiêu?

Agent nhận reward **`+1`** duy nhất ở bước đi vào ô đích (`G`). Mọi bước còn lại đều có reward **`0`**, kể cả khi rơi xuống hố (`H`). Ví dụ kiểm tra trực tiếp trên `4x4` (`is_slippery=False`):

- Đi phải từ ô `14` vào đích `15`: `P[14][2] = [(1.0, 15, 1, True)]` → `reward = 1`, `terminated = True`.
- Đi phải từ ô `4` vào hố `5`: `P[4][2] = [(1.0, 5, 0, True)]` → `reward = 0`, `terminated = True`.

#### 3. Episode kết thúc trong những trường hợp nào?

Có 3 trường hợp kết thúc:

1. **Tới đích (`G`):** `terminated = True`, `reward = 1`.
2. **Rơi xuống hố (`H`):** `terminated = True`, `reward = 0`.
3. **Hết số bước cho phép:** `truncated = True` (sau `100` bước với `4x4`, `200` bước với `8x8`).

#### 4. `is_slippery=True` làm hành động thay đổi thế nào? Nêu ví dụ từ `P`.

Khi `is_slippery=False`, mỗi cặp `(state, action)` chỉ có **1** kết quả với xác suất `1.0`. Khi `is_slippery=True`, mặt băng trơn khiến hành động bị trượt sang 1 trong 3 hướng (hướng dự định và 2 hướng vuông góc), mỗi hướng xác suất `1/3` (nếu trượt ra ngoài biên thì đứng yên tại ô cũ).

Ví dụ thực tế đo từ `4x4` tại ô bắt đầu `0` với hành động đi phải (`action = 2`):

- `is_slippery=False`: `P[0][2] = [(1.0, 1, 0, False)]` — chắc chắn sang ô `1`.
- `is_slippery=True`: `P[0][2] = [(0.33333333333333337, 4, 0, False), (0.3333333333333333, 1, 0, False), (0.33333333333333337, 0, 0, False)]` — có `1/3` xác suất trượt xuống ô `4`, `1/3` sang đúng ô `1`, và `1/3` trượt lên biên nên đứng lại tại ô `0`.

#### 5. Map 4x4 và 8x8 khác nhau những gì (số state, số hố, số bước tối đa)?

- **Số state:** `4x4` có **16** ô, `8x8` có **64** ô (gấp 4 lần).
- **Số hố:** `4x4` có **4** hố (`25,0%` số ô), `8x8` có **10** hố (`15,6%` số ô).
- **Số bước tối đa:** `4x4` giới hạn **100** bước, `8x8` (khi dùng `FrozenLake8x8-v1`) giới hạn **200** bước.

### Giới hạn

- `FrozenLake` không phạt reward âm khi rơi hố (`reward = 0`), nên khi huấn luyện ở các lượt sau sự khác biệt về độ "an toàn" giữa SARSA và Q-learning có thể không thể hiện rõ qua điểm số.
- Thông số đo trên `gymnasium` 1.4.0; phiên bản khác có thể thay đổi `max_episode_steps` hoặc cách tạo map.
- Lượt 1 mới chuẩn bị môi trường và cấu hình chung, chưa chạy huấn luyện hay đánh giá thuật toán.

---

<a id="phan-05"></a>

## 05. Chính sách ε-greedy — Nguyễn Thanh Bình

### Cách làm

#### Chọn hành động dùng chung cho hai thuật toán

[policy.py](../src/policy.py) triển khai ba hàm theo đúng giao diện chung: `epsilon_greedy(Q, state, epsilon, rng)`, `epsilon_schedule(episodes, start, end, decay)` và `plot_schedules(schedules, path)`.

`epsilon_greedy` không sửa Q-table. Với xác suất ε, hàm khám phá bằng cách chọn đều trong **mọi** action, kể cả action hiện tốt nhất. Với xác suất $1-\varepsilon$, hàm khai thác: tìm các action có Q lớn nhất tại state hiện tại rồi chọn đều giữa chúng. Kết quả trả về là `int` Python. Số action được đọc từ `Q.shape[1]`, không ghi cố định vào policy.

Gọi $n=|A|$, và $M(s)=\{a:Q(s,a)=\max_b Q(s,b)\}$ có $m$ phần tử. Xác suất chọn mỗi action là:

$$
\pi_\varepsilon(a\mid s)=
\begin{cases}
\varepsilon/n+(1-\varepsilon)/m, & a\in M(s),\\
\varepsilon/n, & a\notin M(s).
\end{cases}
$$

Khi ε = 0, chỉ chọn action tốt nhất; nếu hòa thì vẫn chọn ngẫu nhiên. Khi ε = 1, chọn đều toàn bộ action. Ví dụ FrozenLake có bốn action, ε = 0,4 và chỉ action 1 tốt nhất: xác suất tương ứng là `(0,1; 0,7; 0,1; 0,1)`. Đây là ví dụ kiểm thử phép trộn, không phải thay cấu hình train của nhóm.

Không dùng `np.argmax` để phá hòa vì Q ban đầu toàn 0; chọn phần tử cực đại đầu tiên sẽ tạo thiên lệch sang action 0 (trái). Hàm chuyển hàng Q hiện tại thành list, tìm giá trị lớn nhất bằng `max`, rồi lấy các chỉ số có giá trị bằng mức đó. Sau cùng chọn `best[rng.integers(len(best))]` theo hướng dẫn, không dùng `rng.choice(best)`. Cách tìm cực đại này phù hợp với hàng Q chỉ có bốn action của FrozenLake và dễ giải thích bằng Python cơ bản. Cả nhánh khám phá lẫn khai thác chỉ dùng `rng` truyền vào. Bên train/đánh giá cần tạo một generator cho cả lần chạy, không khởi tạo lại ở từng bước.

#### Lịch giảm ε và cấu hình

Episode $k$ được đánh số từ 0, với:

$$
\varepsilon_k=\max(\text{end},\ \text{start}\times\text{decay}^k).
$$

Do đó episode đầu dùng đúng `start`, không bị nhân decay sớm. Hàm yêu cầu số episode là số nguyên dương; `start`, `end`, `decay` hữu hạn và thuộc `[0,1]`; `start >= end`. Các trường hợp không hợp lệ báo `ValueError`. Hai đầu mút decay cũng được hỗ trợ: decay = 0 giữ `start` ở episode 0 rồi về `end`, decay = 1 giữ nguyên `start`.

Lệnh vẽ đọc trực tiếp `EPISODES`, `EPS_START`, `EPS_END` và từng mức trong `DECAYS` từ [config.py](../src/config.py), không khai báo lại siêu tham số trong module. Cấu hình hiện tại dùng 20.000 episodes, ε đầu 1,0, ε sàn 0,01 và ba mức decay 0,99 / 0,9995 / 0,9999. `EPS_DECAY` là mức mặc định khi tích hợp train; biểu đồ lượt 2 dùng cả danh sách `DECAYS` để so sánh lịch.

Mọi dòng xử lý trong module và test có comment tiếng Việt; mỗi hàm có docstring mô tả input/output. Chỉ kiểm tra ε trong đường gọi chọn action thường xuyên; bên gọi cần cấp Q-table số thực hữu hạn, ít nhất một action, state hợp lệ và `np.random.Generator`.

#### Chạy lại

Các lệnh sau chạy trong `Lab2/`, bằng Python 3.13 với thư viện theo README:

```powershell
python -m pytest tests/test_policy.py -q
python -m pytest -q
python src/policy.py
```

Môi trường kiểm tra cục bộ nằm trong `Lab2/.venv/` và không đưa vào Git. Có thể thay `python` bằng `.\.venv\Scripts\python.exe` trên Windows. Lệnh cuối tự ghi `results/epsilon_schedules.png`, không cần tùy chọn dòng lệnh. Đường dẫn tính từ vị trí module nên chạy từ ngoài thư mục Lab2 cũng được. Muốn lưu ở nơi khác, gọi trực tiếp `plot_schedules(schedules, path)`.

### Kết quả

#### Biểu đồ lịch ε

![Lịch ε của ba hệ số decay từ config.py](../results/epsilon_schedules.png)

Ảnh trên được tạo thật bằng `python src/policy.py`. Trục ngang là chỉ số episode từ 0 đến 19.999, trục dọc là xác suất khám phá ε; mỗi đường mang chú thích decay riêng. Các số sau được đọc trực tiếp từ mảng do `epsilon_schedule` tạo với cấu hình hiện tại:

| Decay | ε tại k = 0 | Chỉ số đầu tiên có ε = 0,01 | ε tại k = 19.999 |
| --- | --- | --- | --- |
| 0,99 | 1,0 | 459 (episode thứ 460) | 0,01 |
| 0,9995 | 1,0 | 9.209 (episode thứ 9.210) | 0,01 |
| 0,9999 | 1,0 | Chưa chạm sàn trong 20.000 episodes | 0,1353352830 |

Decay càng gần 1 thì ε giảm càng chậm. Mức 0,99 kết thúc giai đoạn khám phá mạnh rất sớm; 0,9995 chạm sàn khoảng giữa quá trình; 0,9999 vẫn có khoảng 13,53% xác suất vào nhánh khám phá ở episode cuối. Đây là đặc tính của **lịch ε**, chưa phải bằng chứng lịch nào có tỉ lệ thắng cao hơn. Việc đo ảnh hưởng đến hai thuật toán thuộc lượt 6.

#### Kiểm tra phân phối chọn action

Đã gọi hàm thật 16.000 lần cho mỗi tình huống, dùng `np.random.default_rng(SEEDS[0])` (seed 0) mới ở đầu mỗi tình huống. Dữ liệu Q dưới đây là các ví dụ kiểm thử, không phải Q-table học từ môi trường:

| Tình huống | Q tại state | ε | Số lần chọn action 0 / 1 / 2 / 3 |
| --- | --- | --- | --- |
| Khám phá toàn phần | `(1; 4; 2; −1)` | 1 | 3.993 / 3.983 / 4.036 / 3.988 |
| Khai thác khi mọi Q bằng nhau | `(0; 0; 0; 0)` | 0 | 3.993 / 3.983 / 4.036 / 3.988 |
| Hai action cùng tốt nhất | `(7; −1; 7; −2)` | 0 | 7.976 / 0 / 8.024 / 0 |
| Kết hợp khám phá và khai thác | `(1; 4; 2; −1)` | 0,4 | 1.578 / 11.250 / 1.585 / 1.587 |

Hai hàng đầu có cùng kết quả vì cùng seed và cùng cách lấy một số thực rồi một số nguyên mỗi bước. Với hai action hòa, chỉ action 0 và 2 được chọn, gần tỉ lệ 1/2. Ở hàng cuối, action 1 được chọn khoảng 70,31%, gần xác suất lý thuyết 70%; nhánh khám phá vẫn bao gồm action này.

Các test tần suất dùng sai số tuyệt đối tối đa 0,02 (2 điểm phần trăm), cố định seed để chạy lại được. Đây là kiểm tra phân phối trên bộ ví dụ cụ thể, không phải chứng minh thống kê về chất lượng policy đã học.

#### Kết quả kiểm thử

Ngày 26/12/2026, đã chạy `python -m pytest -q` trên Python 3.13.18, NumPy 2.5.5, Matplotlib 3.11.2, Gymnasium 1.4.0 và pytest 9.2.0: **59/59 test đạt**, gồm **51 test policy** và 8 test môi trường có sẵn.

Ngày 28/12/2026, đã rút gọn module từ **160 xuống 79 dòng**, test từ **305 xuống 185 dòng**, vẫn giữ đủ 51 ca test policy. Chú thích ngắn ngay cạnh dòng xử lý; docstring vẫn ghi input/output; các kiểm tra phân phối dùng chung một test tham số hóa. Bỏ tùy chọn ngoài thiết kế; dùng list để tìm các action hòa Q. Chạy lại toàn bộ Lab 2: **59/59 test đạt**. Đối chiếu với bản trước rút gọn: 10.240 action theo cùng seed khớp nguyên chuỗi; các lịch ε và file PNG của ba lịch giống hoàn toàn. Giữ siêu tham số và input/output của các hàm theo thiết kế.

Đo riêng nhánh khai thác (ε = 0) trên máy kiểm tra bằng `timeit.repeat`, 20.000 lần gọi/lượt, 5 lượt, lấy trung vị thời gian mỗi lần gọi: Q = `[1,4,2,-1]` giảm từ **6,449 xuống 4,214 µs**; Q toàn 0 giảm từ **7,293 xuống 3,699 µs** khi đổi cách tìm cực đại từ NumPy sang list. Mỗi phép đo dùng `np.random.default_rng(SEEDS[0])`. Đây là microbenchmark với bốn action, không phải thời gian train và không thay thế phép đo trên máy khác; nhánh khám phá giữ nguyên cách chọn.

[test_policy.py](../tests/test_policy.py) kiểm tra chọn đúng state, ε = 0, ε = 1, hòa Q, xác suất trộn ở ε trung gian, kiểu `int`, không sửa Q, cùng seed cho cùng chuỗi action và không dùng RNG toàn cục. Phần lịch kiểm tra ví dụ tính tay, ba mức decay từ cấu hình, giới hạn 0/1 của decay, một episode, lịch hằng và lỗi tham số. Phần vẽ kiểm tra tọa độ/chú thích từng đường, PNG được ghi thật, đóng hình, dữ liệu sai và entry point khi đổi thư mục làm việc. Một test thay cấu hình tạm thời để xác nhận CLI không ghi cứng siêu tham số; thay đổi này chỉ có hiệu lực trong test.

Lệnh vẽ dùng đúng đường dẫn `results/epsilon_schedules.png` trong thiết kế. Test entry point chạy bản sao script trong thư mục tạm để kiểm tra cả đường dẫn mặc định và việc chạy từ ngoài Lab2, không ghi đè ảnh bài nộp. Biểu đồ nộp kèm ở trên là file từ cấu hình thật, không phải cấu hình tạm trong test.

### Trả lời câu hỏi

<a id="cau-3"></a>

#### Vai trò của ε-greedy trong Q-learning và SARSA

ε-greedy cân bằng **khám phá** (thử action để thu thêm thông tin) và **khai thác** (chọn action đang có Q cao nhất). FrozenLake chỉ thưởng khi tới đích, nên nếu không khám phá đủ, agent có thể không tìm được chuỗi hành động dẫn tới reward và Q vẫn nghèo thông tin. Lịch giảm ε giúp thử nhiều lúc đầu rồi ưu tiên kiến thức đã học về sau. Phá hòa ngẫu nhiên đặc biệt cần thiết khi Q khởi tạo toàn 0.

Cả hai thuật toán dùng ε-greedy để chọn hành động đi trong môi trường, nhưng cách tạo target khác nhau ở bước **chưa terminal**:

$$
y_{Q\text{-learning}}=r+\gamma\max_b Q(s',b),
\qquad
y_{SARSA}=r+\gamma Q(s',a'),\quad a'\sim\pi_\varepsilon(\cdot\mid s').
$$

Trong Q-learning, ε không xuất hiện trực tiếp trong công thức target: target giả định chọn action tốt nhất ở state sau, dù action thực tế đang khám phá. Tuy vậy, ε vẫn ảnh hưởng dữ liệu trải nghiệm và gián tiếp ảnh hưởng các Q-value đã học. Đây là đặc điểm off-policy.

Trong SARSA, action kế tiếp $a'$ được lấy từ chính policy ε-greedy rồi được thực hiện ở bước sau. Vì vậy ε còn ảnh hưởng trực tiếp đến phân phối target thông qua $a'$. Thuật toán học theo policy đang đi, bao gồm cả khả năng khám phá; đây là đặc điểm on-policy. Khi đã terminal, cả hai chỉ dùng target bằng reward, không cộng Q của bước sau.

Ví dụ số minh họa, không phải kết quả chạy môi trường: ở một bước chưa terminal có `r=0`, `Q(s',:)=(0,2; 0,9; 0,4; 0,1)` và γ = 0,99 theo cấu hình. Q-learning có target `0,99 × 0,9 = 0,891`. Nếu ε-greedy chọn $a'=0$, SARSA có target `0,99 × 0,2 = 0,198`. Sự khác nhau đến từ hành động tiếp theo được dùng để bootstrap.

#### 1. Nếu ε quá lớn?

Agent tiếp tục chọn nhiều action ngẫu nhiên, khó tận dụng đường đi tốt đã tìm được; reward khi train có thể thấp và dao động, và agent dễ thử hành động dẫn tới hố. Khi ε = 1, hành vi hoàn toàn ngẫu nhiên dù Q có khác biệt. Q-learning vẫn có thể học từ các mẫu đó, nhưng hành vi thu mẫu không chuyển sang khai thác. SARSA đồng thời học giá trị của policy có nhiều khám phá vì các action đó đi vào target. Không thể chỉ từ ε lớn mà kết luận Q-learning chắc chắn không hội tụ; còn phụ thuộc điều kiện học và độ phủ dữ liệu.

#### 2. Nếu ε quá nhỏ?

Agent ít thử các action đang có Q thấp, dễ bám vào đánh giá ban đầu chưa chính xác và bỏ lỡ đường đi tốt hơn. Nếu ε nhỏ ngay từ đầu, phần thưởng thưa của FrozenLake khiến việc tìm tới đích càng khó. Phá hòa ngẫu nhiên giúp giảm thiên lệch khi Q bằng nhau nhưng không thay thế khám phá sau khi một action có Q trội hơn.

Do đó ε nên cao lúc đầu, giảm dần và giữ mức sàn nhỏ như thiết kế. Khi đánh giá policy đã học, nhóm dùng ε = 0 để đo khả năng khai thác, đồng thời vẫn phá hòa ngẫu nhiên theo seed. So sánh lịch decay nào tốt hơn phải dựa trên thí nghiệm của lượt 6, không suy ra chỉ từ độ dốc biểu đồ ε.

### Giới hạn

- Lượt 2 chỉ kiểm chứng policy, lịch và biểu đồ; chưa train Q-learning/SARSA, chưa có tỉ lệ thắng, learning curve hoặc kết luận thực nghiệm về decay tốt nhất.
- `EPS_END` dương duy trì khám phá; ε không tiến về 0. Kết hợp với learning rate cố định của cấu hình, không khẳng định hội tụ tối ưu từ riêng lịch này.
- Q-table đầu vào phải hợp lệ và hữu hạn. Module không quét toàn bảng ở mỗi action để tránh chi phí lặp không cần thiết trong hàng trăm nghìn bước train.
- Khám phá ngẫu nhiên vẫn có thể chọn action nguy hiểm; ε-greedy không bảo đảm an toàn. FrozenLake không phạt reward âm khi rơi hố, nên không mặc định SARSA luôn thắng hoặc an toàn hơn; các phần sau cần báo đúng số đo.
- AI đã hỗ trợ code, test và báo cáo; ghi nhận tại [11-ai-usage.md](../docs/11-ai-usage.md).

---

<a id="phan-06"></a>

## 06. Q-learning — Nguyễn Quốc An

### Cách làm
[q_learning.py](../src/q_learning.py) có ba hàm: `train_q_learning` (huấn luyện), `plot_convergence` (biểu đồ hội tụ) và `plot_policy` (vẽ policy đã học trên bản đồ, dùng được cho cả 4x4 và 8x8).

Các bước huấn luyện:
1. Khởi tạo Q-table toàn 0, kích thước (số state, số action) lấy từ môi trường.
2. Mỗi episode dùng một giá trị ε lấy từ `epsilon_schedule`: bắt đầu ở 1,0, nhân 0,9995 sau mỗi episode, thấp nhất là 0,01.
3. Mỗi bước: chọn a bằng ε-greedy, đi một bước để nhận r và s', rồi cập nhật:

   $$Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]$$

4. Lặp tới khi tới đích, rơi hố hoặc hết số bước cho phép.

Hai điểm cần chú ý:
- Khi tới đích hoặc rơi hố (`terminated`), target chỉ là r, vì sau đó không còn phần thưởng nào.
- Khi hết giờ (`truncated`), target vẫn cộng γ·max Q(s',·), vì ô đang đứng không phải trạng thái kết thúc.

Siêu tham số lấy từ [config.py](../src/config.py): α = 0,1; γ = 0,99; 20.000 episode.

Chạy lại trong thư mục `Lab2/`:

```bash
python -m pytest tests/test_q_learning.py
python src/q_learning.py      # train seed 0, in số liệu và vẽ hai biểu đồ
```

### Kết quả
Map 4x4, `is_slippery=True`, seed 0. Một lần train mất khoảng 91–123 giây bằng CPU (đo hai lần, lần chậm hơn chạy cùng lúc với test).

#### Tỉ lệ thắng tăng dần khi train

| Episode | Thắng | Rơi hố | Số bước trung bình | `delta` trung bình |
| --- | --- | --- | --- | --- |
| 1–2.000 | 5,9% | 94,1% | 11,1 | 0,0140 |
| 2.001–4.000 | 21,8% | 77,8% | 22,0 | 0,0355 |
| 4.001–6.000 | 41,2% | 55,4% | 32,9 | 0,0326 |
| 6.001–8.000 | 60,8% | 32,5% | 39,6 | 0,0282 |
| 8.001–10.000 | 66,1% | 24,6% | 43,3 | 0,0260 |
| 10.001–12.000 | 70,5% | 20,9% | 42,5 | 0,0255 |
| 12.001–14.000 | 69,2% | 21,8% | 42,9 | 0,0259 |
| 14.001–16.000 | 65,5% | 24,1% | 43,5 | 0,0266 |
| 16.001–18.000 | 66,8% | 24,1% | 43,2 | 0,0262 |
| 18.001–20.000 | 69,8% | 22,0% | 42,3 | 0,0258 |

Phần còn lại là các episode hết 100 bước. Tỉ lệ thắng tăng nhanh trong khoảng 10.000 episode đầu, cùng lúc ε giảm, rồi dao động quanh 65–70%. Đây là tỉ lệ lúc train, vẫn còn 1% khám phá; tỉ lệ khi đánh giá với ε = 0 do lượt 5 đo.

#### Q-table có hội tụ không?

![Mức thay đổi của Q-table theo episode](../results/q_convergence.png)

`delta` là mức thay đổi lớn nhất của một ô Q trong một episode.
- **Lúc đầu thấp** không phải vì đã hội tụ, mà vì Q toàn 0 và agent hiếm khi tới đích nên gần như chưa có gì để cập nhật.
- **Tăng tới khoảng episode 3.700** khi agent bắt đầu tới đích thường xuyên và phần thưởng lan ngược về các ô phía trước.
- **Giảm rồi đi ngang quanh 0,026** từ khoảng episode 8.000.

`delta` không về 0. Learning rate cố định 0,1 và băng trơn khiến mỗi bước đi vẫn kéo Q theo kết quả ngẫu nhiên vừa gặp. Vì vậy Q-table chỉ ổn định quanh một mức, chưa hội tụ hẳn tới một giá trị. Muốn hội tụ hẳn thì α phải giảm dần theo thời gian.

Để biết mức đó có đúng không, Q học được đã được so với giá trị tối ưu tính bằng Value Iteration trên bảng xác suất `P` của môi trường (tính riêng một lần để đối chiếu, không nằm trong code nộp):
- Ở cả 11 ô không phải hố hay đích, hành động có Q lớn nhất đều là hành động tối ưu.
- max Q của ô START là 0,566, giá trị tối ưu là 0,542.
- Trung bình 11 ô, max Q lệch 0,034. Lệch nhiều nhất là 0,147 ở ô 10. Không phải do thiếu dữ liệu: hành động tốt nhất ở ô này được cập nhật hơn 21.000 lần. Lý do có thể là đi trái từ ô 10 dẫn tới ba ô có giá trị rất khác nhau (ô 6, 9, 14: khoảng 0,36; 0,64; 0,86), nên với α cố định, Q dao động mạnh theo lần trượt gần nhất.

#### Policy học được

![Policy học được trên map 4x4](../results/policy_q_learning.png)

Số trong mỗi ô là max Q, mũi tên là hành động tốt nhất. Ô càng gần đích thì giá trị càng cao.

Có những mũi tên trông như đi sai, ví dụ ở START agent đi **trái**, vào tường. Đó là do băng trơn: mỗi hành động chỉ có 1/3 khả năng đi đúng hướng, 2/3 còn lại trượt sang hai hướng vuông góc. Đi trái ở cột đầu thì chỉ có thể đứng yên, lên hoặc xuống, không bao giờ trượt sang hố ở ô 5. Agent chấp nhận đi lâu hơn (trung bình hơn 40 bước) để tránh hố.

#### Kiểm tra trên map 8x8 không trơn
Video demo [demo.mp4](../results/demo.mp4) có một cảnh trên map 8x8 không trơn, nên cấu hình chính được chạy thử trước trên map này với 5 seed, cho cả hai thuật toán:

| | Q-learning | SARSA |
| --- | --- | --- |
| Tỉ lệ thắng khi đánh giá (ε = 0, 1.000 episode mỗi seed) | 100% ở cả 5 seed | 100% ở cả 5 seed |
| Số bước | 14 | 14 |

14 bước là đường ngắn nhất (7 bước xuống và 7 bước sang phải). Kết quả này chỉ cho thấy cả hai cùng giải được map khi băng không trơn, không cho thấy bên nào tốt hơn.

Chạy lại trong thư mục `Lab2/src/` (29 giây trên máy Mac của An, máy khác có thể lâu hơn):

```bash
python -c "from evaluate import run_one; [print(a, s, run_one(a, 0.9995, s, '8x8', False)['eval']) for a in ('q_learning', 'sarsa') for s in range(5)]"
```

#### Kiểm thử
12 test của phần này đều đạt. Các test chính:
- Q trả về khớp với bản tính lại độc lập từ nhật ký từng bước, kể cả ở những bước hết giờ.
- Băng không trơn: agent tới đích bằng đường ngắn nhất, đúng 6 bước.
- Cùng seed ra cùng Q; tham số sai báo `ValueError`.

### Trả lời câu hỏi
<a id="cau-1"></a>

#### Câu 1. Nguyên lý hoạt động của Q-learning. Vì sao gọi là off-policy?

**Nguyên lý.** Q(s,a) ước lượng tổng phần thưởng có chiết khấu nhận được nếu làm hành động a ở state s rồi sau đó luôn đi tốt nhất. Agent không cần biết trước xác suất chuyển của môi trường. Sau mỗi bước, agent so giá trị đang có với một ước lượng mới hơn:

- **Target:** r + γ·max Q(s',a'), gồm phần thưởng vừa nhận và giá trị tốt nhất của ô kế tiếp.
- **Sai số TD:** target − Q(s,a).
- **Cập nhật:** kéo Q(s,a) về phía target một đoạn bằng α.

Vì target dùng chính Q đang học (bootstrapping), agent cập nhật được ngay sau từng bước, không cần chờ hết episode. Trong FrozenLake chỉ có đích cho phần thưởng, nên giá trị xuất hiện ở ô cạnh đích trước rồi lan dần về START qua nhiều episode.

Ví dụ: α = 0,1; γ = 0,99; Q(s,a) = 0,5; r = 0; max Q(s',·) = 0,8.
Target = 0 + 0,99 × 0,8 = 0,792. Q mới = 0,5 + 0,1 × (0,792 − 0,5) = 0,5292.

**Vì sao là off-policy.** Có hai policy khác nhau cùng tham gia:
- **Policy hành động** (behavior policy): ε-greedy, đôi khi đi ngẫu nhiên để khám phá.
- **Policy được học** (target policy): greedy, thể hiện ở phép max trong target.

Khi agent đi một bước ngẫu nhiên ở s', target của Q-learning vẫn tính theo hành động tốt nhất ở s', không theo hành động ngẫu nhiên đó. Agent học giá trị của policy greedy trong khi đang đi theo policy ε-greedy, nên gọi là off-policy. SARSA thì dùng đúng hành động a' mà agent sẽ đi, nên là on-policy.

Trong code, điều này nằm ở hai dòng: `action = epsilon_greedy(...)` chọn bước đi, còn `Q[next_state].max()` tính target.

### Giới hạn
- Số liệu trên là của một seed. So sánh 5 seed, tỉ lệ thắng khi đánh giá và so với SARSA nằm ở báo cáo `08`.
- Map 8x8 ở đây chỉ chạy khi băng không trơn; kết quả 8x8 băng trơn nằm ở báo cáo `08`.
- α cố định nên Q-table còn dao động, như đã nói ở phần hội tụ.

---

<a id="phan-07"></a>

## 07. SARSA — Phạm Hải Đăng

### Cách làm
`train_sarsa` (trong `src/sarsa.py`) tạo bảng Q toàn 0. Mỗi episode: reset môi trường, chọn a bằng ε-greedy, rồi lặp: đi a, nhận r và s', chọn a' bằng ε-greedy, cập nhật, gán s ← s', a ← a'.

Q(s,a) ← Q(s,a) + α [r + γ Q(s',a') − Q(s,a)]

- Rơi hố hoặc tới đích (`terminated`): target = r.
- Hết số bước (`truncated`): vẫn cộng γ Q(s',a').
- `delta` là giá trị lớn nhất của |α × sai số| trong một episode.
- Siêu tham số lấy từ `src/config.py`: α = 0,1; γ = 0,99; ε giảm từ 1,0 xuống 0,01 (decay 0,9995); 20.000 episodes.

### Kết quả
Kết quả chạy `python src/sarsa.py` trên map `4x4`, `is_slippery=True`, cấu hình từ `src/config.py` (α = 0,1; γ = 0,99; ε: 1,0 → 0,01, decay = 0,9995; 20.000 episodes; seed = 0):

- **Tỉ lệ thắng 1.000 episode cuối (seed 0):** **70,0%**.
- **Q-table thu được** (hàng = state `0..15`, cột = trái, xuống, phải, lên; làm tròn 4 chữ số):

```text
[[0.5271 0.4729 0.4663 0.4713]
 [0.3386 0.2511 0.1862 0.4863]
 [0.3916 0.3544 0.3526 0.4252]
 [0.2863 0.2516 0.2896 0.4024]
 [0.5368 0.3512 0.3208 0.256 ]
 [0.     0.     0.     0.    ]
 [0.1467 0.0606 0.2767 0.156 ]
 [0.     0.     0.     0.    ]
 [0.4254 0.4633 0.3384 0.5753]
 [0.3632 0.6391 0.4335 0.3669]
 [0.5919 0.3763 0.4014 0.2847]
 [0.     0.     0.     0.    ]
 [0.     0.     0.     0.    ]
 [0.5233 0.4566 0.7396 0.3707]
 [0.717  0.8738 0.7646 0.6834]
 [0.     0.     0.     0.    ]]
```

*(Các hàng toàn 0 là ô hố `5, 7, 11, 12` và ô đích `15`, vì episode kết thúc ngay khi vào các ô này.)*

### Trả lời câu hỏi
<a id="cau-2"></a>

#### Câu 2: So sánh công thức cập nhật của Q-learning và SARSA

| Thuật toán | Target |
| --- | --- |
| Q-learning | r + γ max Q(s', a') |
| SARSA | r + γ Q(s', a'), với a' là action sẽ đi thật |

SARSA là **on-policy**: chính sách dùng để đi (ε-greedy) cũng là chính sách được đánh giá trong target. Q-learning là **off-policy**: đi theo ε-greedy nhưng target giả định bước sau chọn action tốt nhất.

**Ví dụ tính tay:** Q(s,a) = 0,5; r = 0; γ = 0,99; α = 0,1; Q(s') = [0,2; 0,8; 0,4; 0,1]. Do khám phá, a' được chọn là action có Q = 0,2.

| | Target | Q(s,a) mới |
| --- | --- | --- |
| Q-learning | 0 + 0,99 × 0,8 = 0,792 | 0,5 + 0,1 × (0,792 − 0,5) = 0,5292 |
| SARSA | 0 + 0,99 × 0,2 = 0,198 | 0,5 + 0,1 × (0,198 − 0,5) = 0,4698 |

**Ảnh hưởng tới chiến lược học:** SARSA tính cả rủi ro do chính việc khám phá gây ra, nên ô gần hố bị đánh giá thấp hơn và agent có xu hướng đi cẩn thận hơn. Q-learning học giá trị của đường đi tốt nhất, bỏ qua khả năng bước sau đi ngẫu nhiên. Khi ε giảm dần về gần 0, hai target gần nhau.

### Giới hạn
- Số liệu trên chỉ là 1 seed (seed 0) khi huấn luyện; kết quả đánh giá trên 5 seed và so sánh với Q-learning nằm ở [08-evaluation.md](#phan-08).
- FrozenLake không phạt điểm khi rơi hố, nên khác biệt về độ an toàn có thể không rõ.

---

<a id="phan-08"></a>

## 08. Đánh giá và learning curve — Huỳnh Công Xuân Bảo

### 1. Cách làm

Thực hiện đánh giá và so sánh hai thuật toán Q-learning và SARSA trên môi trường FrozenLake với `is_slippery=True`, sử dụng hai kích thước bản đồ 4x4 và 8x8.

Các siêu tham số được lấy từ `src/config.py`:

| Tham số | Giá trị |
| --- | ---: |
| Learning rate (alpha) | 0.1 |
| Discount factor (gamma) | 0.99 |
| Epsilon ban đầu | 1.0 |
| Epsilon tối thiểu | 0.01 |
| Epsilon decay | 0.9995 |
| Episode huấn luyện | 20.000 |
| Episode đánh giá | 1.000 |
| Seed | 0, 1, 2, 3, 4 |
| Cửa sổ trung bình trượt | 500 |

Tổng cộng thực hiện 20 thí nghiệm, tương ứng với 2 kích thước bản đồ, 2 thuật toán và 5 seed.

Quy trình thực hiện:

- Sử dụng `run_one` để huấn luyện từng thuật toán và đánh giá policy sau khi học.
- Sử dụng `run_many` kết hợp `ProcessPoolExecutor` để chạy song song các thí nghiệm.
- Khi đánh giá, sử dụng epsilon-greedy với epsilon = 0 và không cập nhật Q-table.
- Seed đánh giá bằng seed huấn luyện cộng 1000.
- Sử dụng quy hoạch động trên mô hình chuyển trạng thái của môi trường để tính mức trần xác suất thắng.
- Learning curve được tính bằng trung bình trượt 500 episode, sau đó lấy trung bình và độ lệch chuẩn qua 5 seed.

### 2. Kết quả

#### 2.1. Mức trần lý thuyết

| Bản đồ | Số state | Số bước tối đa | Mức trần tỉ lệ thắng |
| --- | ---: | ---: | ---: |
| 4x4 | 16 | 100 | 74.42% |
| 8x8 | 64 | 200 | 91.32% |

Mức trần được tính bằng quy hoạch động hữu hạn trên mô hình chuyển trạng thái của FrozenLake, không cần huấn luyện agent.

#### 2.2. Kết quả đánh giá trên map 4x4

Các giá trị được biểu diễn dưới dạng trung bình ± độ lệch chuẩn qua 5 seed.

| Chỉ số | Q-learning | SARSA |
| --- | ---: | ---: |
| Tỉ lệ thắng | 74.58% ± 1.14% | 74.32% ± 0.90% |
| Tỉ lệ rơi hố | 15.44% ± 0.68% | 15.56% ± 0.38% |
| Tỉ lệ hết giờ | 9.98% ± 0.72% | 10.12% ± 0.81% |
| Số bước trung bình | 44.50 ± 1.12 | 44.83 ± 0.82 |
| Tỉ lệ thắng 500 episode train cuối | 68.00% ± 1.21% | 67.64% ± 2.04% |

Cả hai thuật toán đều đạt yêu cầu tỉ lệ thắng trung bình từ 70% trở lên khi đánh giá trên map 4x4.

#### 2.3. Learning curve trên map 4x4

![Learning curve của Q-learning và SARSA](../results/learning_curve.png)

*Hình 1. So sánh learning curve của Q-learning và SARSA trên FrozenLake 4x4.*

Ở giai đoạn đầu, tỉ lệ thắng của hai thuật toán còn thấp do agent chủ yếu khám phá môi trường.

Trong khoảng 2.000–6.000 episode, Q-learning có xu hướng đạt tỉ lệ thắng cao hơn SARSA một chút. Tuy nhiên, khoảng cách giữa hai đường không lớn và thường nằm trong vùng biến động giữa các seed.

Từ khoảng 8.000–10.000 episode, cả hai thuật toán dần ổn định, với tỉ lệ thắng khi huấn luyện dao động chủ yếu trong khoảng 65–71%.

#### 2.4. Kết quả đánh giá trên map 8x8

| Chỉ số | Q-learning | SARSA |
| --- | ---: | ---: |
| Tỉ lệ thắng | 84.16% ± 2.04% | 87.04% ± 1.57% |
| Tỉ lệ rơi hố | 11.32% ± 2.66% | 7.42% ± 2.78% |
| Tỉ lệ hết giờ | 4.52% ± 0.66% | 5.54% ± 1.39% |
| Số bước trung bình | 89.28 ± 2.75 | 92.24 ± 4.27 |
| Tỉ lệ thắng 500 episode train cuối | 80.60% ± 1.60% | 82.00% ± 1.67% |

Trên map 8x8, SARSA đạt tỉ lệ thắng trung bình cao hơn Q-learning 2.88 điểm phần trăm và có tỉ lệ rơi hố thấp hơn.

#### 2.5. So sánh hai kích thước bản đồ

![So sánh learning curve trên map 4x4 và 8x8](../results/map_comparison.png)

*Hình 2. So sánh learning curve và mức trần lý thuyết trên hai kích thước bản đồ.*

| Map | Thuật toán | Tỉ lệ thắng đánh giá | Mức trần | Khoảng cách đến mức trần (điểm phần trăm) |
| --- | --- | ---: | ---: | ---: |
| 4x4 | Q-learning | 74.58% | 74.42% | -0.16 |
| 4x4 | SARSA | 74.32% | 74.42% | 0.10 |
| 8x8 | Q-learning | 84.16% | 91.32% | 7.16 |
| 8x8 | SARSA | 87.04% | 91.32% | 4.28 |

Khoảng cách đến mức trần được tính bằng mức trần lý thuyết trừ tỉ lệ thắng thực tế khi đánh giá.

<a id="bai-2-so-sanh"></a>

### 3. Trả lời câu hỏi

#### Câu 1. So sánh tỉ lệ thắng, rơi hố và hết giờ của hai thuật toán trên map 4x4

Q-learning đạt tỉ lệ thắng trung bình 74.58%, trong khi SARSA đạt 74.32%.

Q-learning có tỉ lệ rơi hố và hết giờ thấp hơn SARSA lần lượt 0.12 và 0.14 điểm phần trăm.

Tuy nhiên, chênh lệch tỉ lệ thắng chỉ là 0.26 điểm phần trăm, nhỏ hơn độ lệch chuẩn qua các seed của cả hai thuật toán.

Do đó, chưa thấy khác biệt rõ ràng về hiệu quả đánh giá giữa Q-learning và SARSA trên map 4x4.

#### Câu 2. Thuật toán nào học nhanh hơn và ổn định hơn?

Dựa vào Hình 1, Q-learning có xu hướng học nhanh hơn một chút trong giai đoạn đầu, thể hiện qua đường learning curve thường nằm cao hơn SARSA trước khoảng 6.000 episode.

Q-learning là thuật toán off-policy, cập nhật Q-table dựa trên hành động có giá trị Q lớn nhất tại trạng thái tiếp theo. Trong khi đó, SARSA là thuật toán on-policy, sử dụng hành động tiếp theo được chọn theo chính sách epsilon-greedy.

Từ khoảng 8.000–10.000 episode trở đi, hai thuật toán đạt trạng thái tương đối ổn định và các đường learning curve thường xuyên giao nhau.

Ở 500 episode huấn luyện cuối:

- Q-learning đạt 68.00% ± 1.21%.
- SARSA đạt 67.64% ± 2.04%.

Q-learning có độ lệch chuẩn nhỏ hơn ở giai đoạn cuối huấn luyện. Tuy nhiên, khi đánh giá, SARSA lại có độ lệch chuẩn tỉ lệ thắng nhỏ hơn (0.90% so với 1.14%).

Vì vậy, chưa đủ căn cứ để khẳng định một thuật toán ổn định hơn thuật toán còn lại trong toàn bộ quá trình.

#### Câu 3. Vì sao tỉ lệ thắng khi đánh giá cao hơn cuối quá trình train? Vì sao không thể đạt 100%?

Trong quá trình huấn luyện, agent sử dụng epsilon-greedy với epsilon giảm dần nhưng vẫn duy trì giá trị tối thiểu 0.01. Vì vậy, agent vẫn có thể chọn hành động ngẫu nhiên để khám phá.

Khi đánh giá, epsilon được đặt bằng 0. Agent chỉ chọn trong các hành động có giá trị Q lớn nhất, không thực hiện khám phá ngẫu nhiên theo epsilon và không cập nhật Q-table.

Kết quả trên map 4x4:

- Q-learning tăng từ 68.00% lên 74.58%, tương ứng 6.58 điểm phần trăm.
- SARSA tăng từ 67.64% lên 74.32%, tương ứng 6.68 điểm phần trăm.

Ngoài việc loại bỏ khám phá, quá trình đánh giá còn sử dụng Q-table cuối cùng thay vì các Q-table đang được cập nhật trong quá trình train.

Tỉ lệ thắng không thể đạt chắc chắn 100% vì môi trường có `is_slippery=True`. Hành động thực tế có thể khác hành động mà agent lựa chọn, dẫn đến rơi hố hoặc hết số bước cho phép.

Ngay cả policy tối ưu cũng chỉ đạt xác suất thắng lý thuyết khoảng 74.42% trên map 4x4.

Kết quả Q-learning đạt 74.58%, cao hơn mức trần 0.16 điểm phần trăm, là do sai số lấy mẫu khi đánh giá trên số episode hữu hạn. Điều này không có nghĩa là policy đã vượt mức tối ưu lý thuyết.

#### Câu 4. Trên mỗi map, tỉ lệ thắng cách mức trần bao xa?

Trên map 4x4:

- Q-learning có khoảng cách đo được là -0.16 điểm phần trăm.
- SARSA thấp hơn mức trần 0.10 điểm phần trăm.

Cả hai thuật toán đều đạt kết quả thực nghiệm rất gần mức trần lý thuyết.

Trên map 8x8:

- Q-learning thấp hơn mức trần 7.16 điểm phần trăm.
- SARSA thấp hơn mức trần 4.28 điểm phần trăm.

Trong thí nghiệm này, SARSA có kết quả đánh giá cao hơn và gần mức trần hơn Q-learning trên map 8x8.

Tuy nhiên, không thể kết luận map 8x8 dễ hơn map 4x4 chỉ vì tỉ lệ thắng tuyệt đối cao hơn. Hai map có cách bố trí hố, giới hạn số bước và mức trần lý thuyết khác nhau.

#### Câu 5. Map nào học chậm hơn và kém ổn định giữa các seed hơn?

Dựa vào Hình 2, map 8x8 có giai đoạn ban đầu với tỉ lệ thắng gần bằng 0 kéo dài hơn map 4x4.

Trong khoảng 2.000–5.000 episode, vùng độ lệch chuẩn trên map 8x8 rộng hơn, đặc biệt đối với Q-learning. Điều này cho thấy quá trình học ban đầu phụ thuộc nhiều hơn vào seed.

Sau khoảng 9.000–10.000 episode, learning curve của hai thuật toán trên map 8x8 dần ổn định. Thời điểm ổn định của hai map tương đối gần nhau, nên không thể khẳng định map 8x8 học chậm hơn ở mọi giai đoạn.

Map 4x4 có 16 trạng thái và 4 hành động, tương ứng với 64 phần tử trong Q-table. Map 8x8 có 64 trạng thái và 4 hành động, tương ứng với 256 phần tử trong Q-table.

Khi số trạng thái tăng:

- Agent cần khám phá nhiều cặp trạng thái và hành động hơn.
- Số lần cập nhật trung bình trên mỗi cặp trạng thái và hành động có thể giảm.
- Phần thưởng tại đích cần lan truyền qua nhiều trạng thái hơn.
- Các trạng thái ít được ghé thăm khó học được giá trị Q chính xác.

Do đó, map 8x8 đặt ra thách thức lớn hơn cho việc học Q-table, đặc biệt trong giai đoạn khám phá ban đầu. Kết quả thực nghiệm cũng cho thấy hai thuật toán trên map 8x8 còn cách mức trần nhiều hơn so với map 4x4.

### 4. Giới hạn

- Thí nghiệm chỉ sử dụng 5 seed nên chưa đủ để khẳng định sự khác biệt có ý nghĩa thống kê giữa hai thuật toán.
- Mỗi lần đánh giá sử dụng 1.000 episode nên tỉ lệ thắng đo được vẫn có sai số lấy mẫu.
- Trung bình trượt 500 episode giúp giảm nhiễu nhưng có thể che khuất những biến động ngắn hạn.
- Chỉ sử dụng các siêu tham số mặc định trong `config.py`, chưa khảo sát ảnh hưởng của các bộ siêu tham số khác.
- Chưa đo riêng thời gian huấn luyện của mỗi thuật toán trên từng bản đồ.

### 5. Kết luận

Q-learning và SARSA đều đạt yêu cầu tỉ lệ thắng trung bình từ 70% trở lên trên map 4x4 và cho kết quả rất gần mức trần lý thuyết.

Trên map 4x4, chưa thấy khác biệt rõ ràng về hiệu quả giữa hai thuật toán. Trên map 8x8, SARSA cho kết quả đánh giá tốt hơn trong phạm vi thí nghiệm đã thực hiện.

Toàn bộ kiểm thử đã đạt yêu cầu và hai biểu đồ được tạo trực tiếp từ code thực nghiệm.

---

<a id="phan-09"></a>

## 09. Thí nghiệm epsilon decay — Nguyễn Thị Vân Anh

### Cách làm
So sánh Q-learning và SARSA với ba mức decay: 0,99 (nhanh), 0,9995 (vừa), 0,9999 (chậm). 
Môi trường FrozenLake `4x4`, `is_slippery=True`. Mỗi cấu hình train `20.000 episode` với `5 seed (0–4)`, tổng 30 lần train. ε giảm từ `1,0` đến tối thiểu `0,01`; `alpha = 0,1`; `gamma = 0,99` 
Đánh giá mỗi Q-table bằng `1.000 episode` với ε = 0

### Kết quả

**_Biểu đồ 5._** Tỉ lệ thắng khi train của Q-learning và SARSA với ba mức epsilon decay<br>
![Epsilon Decay](../results/epsilon_decay.png)

| Thuật toán | Decay | Train (500 episode) | Đánh giá (ε = 0) | 
| --- | --- | --- | --- |
| q_learning | 0.99 | 68.04% ± 3.17% | 73.84% ± 1.07% |
| q_learning | 0.9995 | 68.00% ± 1.21% | 74.58% ± 1.14% |
| q_learning | 0.9999 | 30.48% ± 2.94% | 74.72% ± 1.06% |
| sarsa | 0.99 | 56.76% ± 20.25% | 63.94% ± 19.38% |
| sarsa | 0.9995 | 67.64% ± 2.04% | 74.32% ± 0.90% |
| sarsa | 0.9999 | 30.36% ± 1.55% | 61.58% ± 11.20% |

### Trả lời câu hỏi
<a id="bai-2-decay"></a>

#### Câu 1. Decay ảnh hưởng thế nào tới tốc độ học và tỉ lệ thắng cuối cùng?
Epsilon decay quyết định tốc độ giảm xác suất khám phá (exploration), từ đó chuyển dần sang khai thác (exploitation) những gì Agent đã học.

**_Giai đoạn đầu_** 
- Ở cả hai thuật toán, decay 0,99 học nhanh nhất và 0,9999 chậm nhất. Tuy nhiên, khai thác quá sớm có nguy cơ khiến Agent chưa khám phá đủ môi trường, SARSA với 0,99 dao động lớn giữa các seed (đánh giá 63,94% ± 19,38%).

**_Giai đoạn sau_**
- Decay 0,9995 vượt 0,99 từ khoảng episode 4.500 (SARSA) và 5.700 (Q-learning), sau đó duy trì tỉ lệ thắng khi train khoảng 68%. Q-learning với 0,99 đuổi kịp sau khoảng episode 15.000, còn SARSA thì không. Trong ba mức, 0,9995 cân bằng tốt nhất giữa khám phá và khai thác.

**_Kết quả cuối_**
- Với 0,9999, tỉ lệ thắng khi train tăng chậm, chỉ đạt khoảng 30% và vẫn còn xu hướng tăng. Nguyên nhân là sau 20.000 episode, ε vẫn khoảng 0,14 nên Agent còn chọn nhiều hành động ngẫu nhiên. Tỉ lệ này thấp không đồng nghĩa Agent học kém: khi đánh giá với ε = 0, kết quả cao hơn rõ rệt.

#### Câu 2. Hai thuật toán có phản ứng giống nhau không?
Hai thuật toán phản ứng không hoàn toàn giống nhau, có cả điểm giống và điểm khác

**Điểm giống:**
- Ở giai đoạn đầu, cả hai đều học nhanh nhất với decay 0,99
- Cả hai đều đạt kết quả cao và ổn định với decay 0,9995

**Điểm khác:**

Nhìn vào kết quả đánh giá:

| Decay | Q-learning | SARSA |
|---|---|---|
| 0,99 | 73,84% ± 1,07% | 63,94% ± 19,38% |
| 0,9995 | 74,58% ± 1,14% | 74,32% ± 0,90% |
| 0,9999 | 74,72% ± 1,06% | 61,58% ± 11,20% |

**_Nhận xét:_**
- Q-learning: tỉ lệ thắng ở cả ba mức đều khoảng 74–75%, chênh nhau tối đa 0,88 điểm phần trăm. Thuật toán ít nhạy với decay trong thí nghiệm này
- SARSA: thay đổi rõ rệt theo decay. Mức 0,99 và 0,9999 chỉ đạt 63,94% và 61,58%, thấp hơn mức 0,9995 (74,32%)
- Riêng với 0,99, độ lệch chuẩn lớn của SARSA chủ yếu do seed 1 chỉ đạt 25,2%, trong khi bốn seed còn lại đạt khoảng 73–75%

**Giải thích nguyên nhân**

| Q-learning | SARSA |
|---|---|
| Off-policy | On-policy |
| Cập nhật theo hành động tốt nhất ở trạng thái tiếp theo | Cập nhật theo hành động thực tế được chọn |

Vì SARSA dùng hành động thực tế được chọn để cập nhật Q-table nên quá trình khám phá có thể ảnh hưởng trực tiếp hơn đến việc học, nhất là khi ε còn lớn (decay 0,9999)

**Lưu ý.** Kết quả SARSA dao động lớn (±19,38% và ±11,20%), và chỉ có 5 seed nên chưa thể kết luận chắc chắn Q-learning luôn tốt hơn SARSA trong mọi trường hợp

<a id="cau-5"></a>

#### Câu 5 của đề. Đồ thị tổng reward dao động mạnh, không tăng theo thời gian. Nêu ba nguyên nhân có thể và cách khắc phục

Có ba nguyên nhân chính có thể dẫn đến hiện tượng tổng reward dao động mạnh hoặc không có xu hướng tăng theo thời gian:

**1. Epsilon decay chưa phù hợp**

Epsilon quá cao hoặc giảm quá chậm khiến agent tiếp tục thực hiện nhiều hành động ngẫu nhiên thay vì khai thác những hành động đã học được. Ngược lại, nếu epsilon giảm quá nhanh, agent có thể khai thác một policy chưa tối ưu và bỏ lỡ những hành động tốt hơn.

Trong thí nghiệm epsilon decay, Q-learning với `decay = 0.9999` có train win rate là `30.48%`, thấp hơn đáng kể so với `68.00%` ở `decay = 0.9995`. Điều này phù hợp với khả năng agent duy trì khám phá quá lâu. Tuy nhiên, evaluation win rate của `decay = 0.9999` vẫn đạt `74.72%`, cho thấy agent vẫn học được policy có chất lượng tốt dù tỷ lệ thắng trong quá trình training thấp.

**Cách khắc phục:** Điều chỉnh epsilon decay, epsilon tối thiểu và thử nghiệm nhiều lịch khám phá khác nhau để cân bằng giữa exploration và exploitation.

**2. Learning rate (alpha) chưa phù hợp**

Learning rate quá lớn có thể khiến Q-value thay đổi mạnh sau mỗi lần cập nhật, gây thiếu ổn định trong quá trình học. Ngược lại, learning rate quá nhỏ khiến agent cập nhật chậm và cần nhiều episode hơn để hội tụ.

**Cách khắc phục:** Thử nghiệm nhiều giá trị alpha khác nhau, chẳng hạn `0.01`, `0.05` và `0.1`, sau đó so sánh learning curve và tỷ lệ thắng. Trong thí nghiệm hiện tại, alpha được cố định ở `0.1` nên chưa thể xác định đây có phải nguyên nhân thực tế hay không.

**3. Môi trường có tính ngẫu nhiên**

Trong thí nghiệm, FrozenLake được thiết lập `is_slippery=True`. Vì vậy, hành động của agent không phải lúc nào cũng đưa nó đến trạng thái dự kiến. Sự ngẫu nhiên này có thể khiến agent nhận kết quả khác nhau giữa các episode, làm learning curve khó ổn định hơn.

Ngay cả khi đánh giá với `ε = 0`, mức `decay = 0,9995` của hai thuật toán cũng chỉ thắng khoảng `74%`. Điều này phù hợp với ảnh hưởng của môi trường trơn, tuy nhiên thí nghiệm chưa chạy `is_slippery=False` nên chưa tách được nguyên nhân này

**Cách khắc phục:** Tăng số lượng seed để đánh giá đáng tin cậy hơn, sử dụng trung bình trượt (Moving Average) để quan sát xu hướng học và có thể so sánh với môi trường `is_slippery=False` để đánh giá ảnh hưởng của tính ngẫu nhiên.

**Kết luận:** Qua thí nghiệm, epsilon decay và tính ngẫu nhiên của môi trường là những yếu tố có cơ sở để xem xét khi phân tích hiệu suất học. Tuy nhiên, chưa thể kết luận learning rate là nguyên nhân vì alpha được giữ cố định trong toàn bộ thí nghiệm. Ngoài ra, cần phân biệt tỷ lệ thắng trong training với evaluation: tỷ lệ thắng training thấp không đồng nghĩa policy đã học không tốt, như trường hợp Q-learning với `decay = 0.9999` đã thể hiện. 

### Giới hạn
- Chỉ thử trên map `4x4`
- Chỉ dùng `5 seed` và ba mức decay
- Giữ cố định `alpha = 0,1` và `gamma = 0,99`.
- Với `0,9999`, đường học còn tăng khi hết `20.000 episode` nên chưa phản ánh kết quả cuối cùng
- Chưa kiểm chứng được vì sao `seed 1` của SARSA `0,99` học kém

---

<a id="phan-10"></a>

## 10. Độ an toàn và chạy toàn bộ — Nguyễn Hoàng Đăng

### Cách làm
- **`src/safety.py`:** viết hai hàm dùng chung:
  - `fall_rates(history, last)`: tính tỉ lệ rơi hố trên toàn bộ quá trình huấn luyện (`"all"`) và trên `last` episode cuối (`"last"`). Kiểm tra hợp lệ `history["fell"]` (mảng 1D không rỗng) và `last` (số nguyên trong `[1, len(fell)]`, loại `bool`/`np.bool_`, sai thì báo `ValueError`).
  - `plot_safety(rates, path)`: vẽ biểu đồ cột nhóm kèm thanh độ lệch chuẩn (`ddof=0`) qua 5 seed cho 3 giai đoạn: **Train (all)**, **Train (last 1000)** và **Eval (ε = 0)**.
- **`src/main.py`:** chạy toàn bộ pipeline thí nghiệm của Lab 2 trong một lần gọi `python src/main.py` (toàn bộ lời gọi đặt trong `if __name__ == "__main__":` để `ProcessPoolExecutor` an toàn trên Windows):
  1. Gọi `decay_experiment.run_decay(DECAYS, SEEDS)` **một lần** (30 lần chạy trên `4x4`, `is_slippery=True`), tái sử dụng lát cắt `EPS_DECAY = 0.9995` cho so sánh chính, learning curve, so sánh map (phần `4x4`) và phân tích độ an toàn — không train lại.
  2. Gọi `evaluate.run_many` cho map `8x8` (2 thuật toán × 5 seed ở `EPS_DECAY = 0.9995`).
  3. Gọi `evaluate.run_one` cho `4x4`, `is_slippery=False`, `seed = 0` với cả hai thuật toán để kiểm chứng đường ngắn nhất.
  4. Tính `fall_rates(history, last=1000)` cho toàn bộ 42 lần chạy, vẽ lại đủ **7 biểu đồ (10 file PNG)** và ghi `results/results.json` (chỉ lưu các chỉ số tóm tắt, không lưu `Q` và `history`).

Siêu tham số lấy từ `src/config.py`: `ALPHA = 0.1`, `GAMMA = 0.99`, `EPS_START = 1.0`, `EPS_END = 0.01`, `EPS_DECAY = 0.9995`, `DECAYS = (0.99, 0.9995, 0.9999)`, `EPISODES = 20_000`, `SEEDS = (0, 1, 2, 3, 4)`, `EVAL_EPISODES = 1_000`, `WINDOW = 500`, `SAFETY_LAST = 1_000`.

Chạy lại trong thư mục `Lab2/`:

```bash
python -m pytest
python src/main.py
```

### Kết quả

#### 1. Độ an toàn trên map 4x4 (cấu hình chính `decay = 0.9995`, 5 seed)

![Tỉ lệ rơi hố khi huấn luyện và khi đánh giá trên map 4x4](../results/safety.png)

| Thuật toán | Train (all, 20.000 ep) | Train (last 1.000 ep) | Eval (ε = 0, 1.000 ep/seed) | Tỉ lệ thắng (Eval) | Hết giờ (Eval) | Số bước TB (Eval) |
| --- | --- | --- | --- | --- | --- | --- |
| Q-learning | 39,47% ± 0,35% | 22,70% ± 1,24% | 15,44% ± 0,68% | 74,58% ± 1,14% | 9,98% ± 0,72% | 44,50 ± 1,12 |
| SARSA | 40,30% ± 0,72% | 23,60% ± 2,11% | 15,56% ± 0,38% | 74,32% ± 0,90% | 10,12% ± 0,81% | 44,83 ± 0,82 |

*(Chi tiết từng seed 0–4 cho `eval fall` trên 4x4: Q-learning `[15,8%; 14,9%; 16,6%; 14,8%; 15,1%]`; SARSA `[15,8%; 14,9%; 16,0%; 15,7%; 15,4%]`. Mức trần lý thuyết 4x4: **74,42%**.)*

Ở cả ba giai đoạn đo trên map `4x4`, tỉ lệ rơi hố giảm mạnh từ lúc còn khám phá nhiều (**~40%** trên cả quá trình train) xuống **~23%** ở 1.000 episode cuối (khi ε = 0,01) và còn **~15,5%** khi đánh giá thuần khai thác (ε = 0). Tuy nhiên, **chênh lệch giữa Q-learning và SARSA rất nhỏ**: khi đánh giá chỉ là **0,12 điểm phần trăm** (`15,44%` so với `15,56%`), nhỏ hơn độ lệch chuẩn của cả hai thuật toán (`0,68%` và `0,38%`).

#### 2. Đối chiếu nhanh với map 8x8 và kiểm chứng không trơn

| Thí nghiệm | Thuật toán | Train (all) | Train (last 1.000) | Rơi hố (Eval) | Thắng (Eval) | Hết giờ (Eval) | Số bước TB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8x8 trơn (`decay = 0.9995`, trần 91,32%) | Q-learning | 33,41% ± 1,80% | 14,78% ± 1,36% | 11,32% ± 2,66% | 84,16% ± 2,04% | 4,52% ± 0,66% | 89,28 ± 2,75 |
| 8x8 trơn (`decay = 0.9995`, trần 91,32%) | SARSA | 32,24% ± 1,06% | 13,80% ± 2,22% | 7,42% ± 2,78% | 87,04% ± 1,57% | 5,54% ± 1,39% | 92,24 ± 4,27 |
| 4x4 không trơn (`seed = 0`) | Q-learning | 11,96% | 1,40% | 0,00% | 100,00% | 0,00% | **6,00** |
| 4x4 không trơn (`seed = 0`) | SARSA | 12,05% | 1,40% | 0,00% | 100,00% | 0,00% | **6,00** |

Trên cả hai lần chạy `4x4` không trơn (`is_slippery=False`, `seed = 0`), cả Q-learning lẫn SARSA đều thắng **100,00%** với đúng **6,00 bước** (đường ngắn nhất từ `START` tới `GOAL`), xác nhận cả hai cài đặt đều đúng.

#### 3. Ảnh policy SARSA và map 8x8 xuất từ `main.py`

![Policy SARSA trên map 4x4](../results/policy_sarsa.png)

![Policy Q-learning trên map 8x8](../results/policy_q_learning_8x8.png)

![Policy SARSA trên map 8x8](../results/policy_sarsa_8x8.png)

*(Các biểu đồ còn lại gồm `epsilon_schedules.png`, `q_convergence.png`, `policy_q_learning.png`, `learning_curve.png`, `epsilon_decay.png` và `map_comparison.png` cũng được `main.py` tạo lại đồng bộ từ cùng một lần chạy với `results/results.json`.)*

### Trả lời câu hỏi

<a id="bai-2-an-toan"></a>

#### 1. Vì sao SARSA thường "an toàn" hơn Q-learning? (Bài 2)

Cần **tách rõ hai phần**: lý thuyết và số liệu thực nghiệm đo được.

**Về mặt lý thuyết:**
- **SARSA (on-policy)** cập nhật theo chính hành động $a'$ mà agent sẽ thực sự thực hiện dưới policy ε-greedy:
  $$Q(s,a) \leftarrow Q(s,a) + \alpha \big[r + \gamma Q(s',a') - Q(s,a)\big]$$
  Vì $a'$ có thể là bước khám phá ngẫu nhiên dẫn thẳng vào hố, những ô nằm sát hố thường nhận target thấp hơn. Kết quả là giá trị $Q$ ở vùng gần hố bị hạ xuống và agent có xu hướng học **đường đi vòng xa hố hơn** (an toàn hơn khi vẫn còn khám phá).
- **Q-learning (off-policy)** cập nhật theo hành động tốt nhất lý tưởng $\max_{a'} Q(s', a')$:
  $$Q(s,a) \leftarrow Q(s,a) + \alpha \big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big]$$
  Target này giả định bước sau agent luôn đi tối ưu, bỏ qua rủi ro do khám phá ngẫu nhiên ở bước tiếp theo. Vì vậy Q-learning có thể ưa chuộng đường đi ngắn hơn nhưng sát hố hơn (kiểu bài toán *Cliff Walking* kinh điển).

**Về mặt số liệu đo được:**
- Trên **map `4x4`** (thí nghiệm chính), **số liệu KHÔNG cho thấy SARSA an toàn hơn Q-learning**: tỉ lệ rơi hố khi đánh giá của hai thuật toán gần như bằng nhau (`15,44% ± 0,68%` cho Q-learning so với `15,56% ± 0,38%` cho SARSA, lệch chỉ `0,12` điểm phần trăm); khi train SARSA thậm chí cao hơn rất nhẹ (`40,30%` so với `39,47%` cả quá trình; `23,60%` so với `22,70%` ở 1.000 episode cuối).
- **Lý do chính trên `FrozenLake`:**
  1. **Không phạt khi rơi hố:** trong `FrozenLake`, rơi hố chỉ nhận `reward = 0` và kết thúc episode (không bị phạt điểm âm lớn như `-100` ở *Cliff Walking*), nên mức độ chênh lệch giữa target của SARSA và Q-learning gần hố không đủ lớn để đổi chiến lược.
  2. **ε cuối rất nhỏ (`0,01`):** từ khoảng episode 9.200 trở đi, 99% thời gian agent chọn hành động tốt nhất, khiến `Q(s', a')` của SARSA và `max Q(s', ·)` của Q-learning gần như trùng nhau.
  3. **Mặt băng trơn (`is_slippery=True`) áp đảo rủi ro:** mỗi hành động chỉ đi đúng hướng với xác suất `1/3`, nên cả hai thuật toán đều phải học cách đi áp tường tránh hố; policy học được của hai thuật toán trên `4x4` rất giống nhau (như thấy trên `policy_q_learning.png` và `policy_sarsa.png`) và đều bám sát mức trần lý thuyết `74,42%`.
- **Ghi chú thêm trên `8x8`:** ở map lớn hơn này, số liệu cho thấy SARSA có tỉ lệ rơi hố khi đánh giá thấp hơn Q-learning (`7,42% ± 2,78%` so với `11,32% ± 2,66%`, lệch `3,90` điểm phần trăm), tuy nhiên độ lệch chuẩn giữa 5 seed còn khá lớn nên chỉ nên xem là tín hiệu ban đầu (cần thêm seed để khẳng định). Ở các mức decay khác trên `4x4`, SARSA rơi hố nhiều hơn và dao động mạnh giữa các seed. Với `0,9999`, ε vẫn còn khoảng 0,14 ở cuối quá trình train nên việc khám phá có thể ảnh hưởng trực tiếp tới target của SARSA. Với `0,99`, ε giảm rất sớm; kết quả xấu chủ yếu do seed 1 (rơi hố 73,8%), bốn seed còn lại chỉ 18,8–20,5% (xem thêm báo cáo `09`).

<a id="cau-4"></a>

#### 2. Câu 4 của đề: Trong môi trường rủi ro cao, thuật toán nào học an toàn hơn? Vì sao?

- **Về mặt nguyên lý (trả lời câu hỏi tổng quát):** trong môi trường rủi ro cao — đặc biệt khi lỗi gây **phạt âm lớn** và agent vẫn phải **khám phá trực tiếp trên môi trường thật** (on-line) — **SARSA học an toàn hơn Q-learning**. Vì SARSA là **on-policy**, nó tính cả xác suất bước khám phá trượt vào trạng thái nguy hiểm vào giá trị của ô kề cận, nên chủ động tránh xa vùng rủi ro trong suốt quá trình học lẫn khi vận hành nếu còn `ε > 0`.
- **Phân biệt hai mục tiêu sử dụng:**
  - Nếu ưu tiên **an toàn khi đang học hoặc môi trường có hình phạt nặng** (robot thật, điều khiển công nghiệp, tài chính, *Cliff Walking*): ưu tiên **SARSA** (hoặc các phương pháp an toàn hơn).
  - Nếu có thể **huấn luyện an toàn trong mô phỏng** rồi triển khai với chính sách greedy (`ε = 0`) nhằm tìm **policy tối ưu thuần túy**: **Q-learning** có lợi thế vì học trực tiếp giá trị của policy tối ưu mà không bị nhiễu bởi hành động khám phá.
- **Đối chiếu với `FrozenLake` 4x4 của bài lab:** trên chính môi trường này, vì rơi hố không bị phạt âm và `ε` giảm về `0,01`, lợi thế an toàn của SARSA không thể hiện rõ (cả hai đều rơi hố khoảng `15,5%` khi đánh giá và thắng khoảng `74,4%`). Do đó không nên lấy số liệu `4x4` của `FrozenLake` làm bằng chứng khẳng định SARSA luôn an toàn hơn trong thực tế.

### Giới hạn
- `safety.png` và bảng độ an toàn chính chỉ xét map `4x4` với `5 seed`, cố định `ALPHA = 0.1`, `GAMMA = 0.99`, `EPS_DECAY = 0.9995` và `last = 1000`.
- Trên `8x8`, dù SARSA có tỉ lệ rơi hố thấp hơn (`7,42%` so với `11,32%`), độ lệch chuẩn theo seed lớn (`~2,7%`) và mới chỉ có 5 seed nên chưa đủ kết luận thống kê mạnh.
- `FrozenLake` không có phần thưởng âm khi rơi hố nên chưa tái hiện rõ kịch bản "rủi ro cao" điển hình như *Cliff Walking*.
- `main.py` chỉ dùng 1 seed đại diện (`seed = 0`) để vẽ `q_convergence.png`, 4 ảnh `policy_*.png` và kiểm chứng `is_slippery=False`.
