# 05. Chính sách ε-greedy — Nguyễn Thanh Bình

## Cách làm

### Chọn hành động dùng chung cho hai thuật toán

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

### Lịch giảm ε và cấu hình

Episode $k$ được đánh số từ 0, với:

$$
\varepsilon_k=\max(\text{end},\ \text{start}\times\text{decay}^k).
$$

Do đó episode đầu dùng đúng `start`, không bị nhân decay sớm. Hàm yêu cầu số episode là số nguyên dương; `start`, `end`, `decay` hữu hạn và thuộc `[0,1]`; `start >= end`. Các trường hợp không hợp lệ báo `ValueError`. Hai đầu mút decay cũng được hỗ trợ: decay = 0 giữ `start` ở episode 0 rồi về `end`, decay = 1 giữ nguyên `start`.

Lệnh vẽ đọc trực tiếp `EPISODES`, `EPS_START`, `EPS_END` và từng mức trong `DECAYS` từ [config.py](../src/config.py), không khai báo lại siêu tham số trong module. Cấu hình hiện tại dùng 20.000 episodes, ε đầu 1,0, ε sàn 0,01 và ba mức decay 0,99 / 0,9995 / 0,9999. `EPS_DECAY` là mức mặc định khi tích hợp train; biểu đồ lượt 2 dùng cả danh sách `DECAYS` để so sánh lịch.

Mọi dòng xử lý trong module và test có comment tiếng Việt; mỗi hàm có docstring mô tả input/output. Chỉ kiểm tra ε trong đường gọi chọn action thường xuyên; bên gọi cần cấp Q-table số thực hữu hạn, ít nhất một action, state hợp lệ và `np.random.Generator`.

### Chạy lại

Các lệnh sau chạy trong `Lab2/`, bằng Python 3.13 với thư viện theo README:

```powershell
python -m pytest tests/test_policy.py -q
python -m pytest -q
python src/policy.py
```

Môi trường kiểm tra cục bộ nằm trong `Lab2/.venv/` và không đưa vào Git. Có thể thay `python` bằng `.\.venv\Scripts\python.exe` trên Windows. Lệnh cuối tự ghi `results/epsilon_schedules.png`, không cần tùy chọn dòng lệnh. Đường dẫn tính từ vị trí module nên chạy từ ngoài thư mục Lab2 cũng được. Muốn lưu ở nơi khác, gọi trực tiếp `plot_schedules(schedules, path)`.

## Kết quả

### Biểu đồ lịch ε

![Lịch ε của ba hệ số decay từ config.py](../results/epsilon_schedules.png)

Ảnh trên được tạo thật bằng `python src/policy.py`. Trục ngang là chỉ số episode từ 0 đến 19.999, trục dọc là xác suất khám phá ε; mỗi đường mang chú thích decay riêng. Các số sau được đọc trực tiếp từ mảng do `epsilon_schedule` tạo với cấu hình hiện tại:

| Decay | ε tại k = 0 | Chỉ số đầu tiên có ε = 0,01 | ε tại k = 19.999 |
| --- | --- | --- | --- |
| 0,99 | 1,0 | 459 (episode thứ 460) | 0,01 |
| 0,9995 | 1,0 | 9.209 (episode thứ 9.210) | 0,01 |
| 0,9999 | 1,0 | Chưa chạm sàn trong 20.000 episodes | 0,1353352830 |

Decay càng gần 1 thì ε giảm càng chậm. Mức 0,99 kết thúc giai đoạn khám phá mạnh rất sớm; 0,9995 chạm sàn khoảng giữa quá trình; 0,9999 vẫn có khoảng 13,53% xác suất vào nhánh khám phá ở episode cuối. Đây là đặc tính của **lịch ε**, chưa phải bằng chứng lịch nào có tỉ lệ thắng cao hơn. Việc đo ảnh hưởng đến hai thuật toán thuộc lượt 6.

### Kiểm tra phân phối chọn action

Đã gọi hàm thật 16.000 lần cho mỗi tình huống, dùng `np.random.default_rng(SEEDS[0])` (seed 0) mới ở đầu mỗi tình huống. Dữ liệu Q dưới đây là các ví dụ kiểm thử, không phải Q-table học từ môi trường:

| Tình huống | Q tại state | ε | Số lần chọn action 0 / 1 / 2 / 3 |
| --- | --- | --- | --- |
| Khám phá toàn phần | `(1; 4; 2; −1)` | 1 | 3.993 / 3.983 / 4.036 / 3.988 |
| Khai thác khi mọi Q bằng nhau | `(0; 0; 0; 0)` | 0 | 3.993 / 3.983 / 4.036 / 3.988 |
| Hai action cùng tốt nhất | `(7; −1; 7; −2)` | 0 | 7.976 / 0 / 8.024 / 0 |
| Kết hợp khám phá và khai thác | `(1; 4; 2; −1)` | 0,4 | 1.578 / 11.250 / 1.585 / 1.587 |

Hai hàng đầu có cùng kết quả vì cùng seed và cùng cách lấy một số thực rồi một số nguyên mỗi bước. Với hai action hòa, chỉ action 0 và 2 được chọn, gần tỉ lệ 1/2. Ở hàng cuối, action 1 được chọn khoảng 70,31%, gần xác suất lý thuyết 70%; nhánh khám phá vẫn bao gồm action này.

Các test tần suất dùng sai số tuyệt đối tối đa 0,02 (2 điểm phần trăm), cố định seed để chạy lại được. Đây là kiểm tra phân phối trên bộ ví dụ cụ thể, không phải chứng minh thống kê về chất lượng policy đã học.

### Kết quả kiểm thử

Ngày 26/12/2026, đã chạy `python -m pytest -q` trên Python 3.13.18, NumPy 2.5.5, Matplotlib 3.11.2, Gymnasium 1.4.0 và pytest 9.2.0: **59/59 test đạt**, gồm **51 test policy** và 8 test môi trường có sẵn.

Ngày 28/12/2026, đã rút gọn module từ **160 xuống 79 dòng**, test từ **305 xuống 185 dòng**, vẫn giữ đủ 51 ca test policy. Chú thích ngắn ngay cạnh dòng xử lý; docstring vẫn ghi input/output; các kiểm tra phân phối dùng chung một test tham số hóa. Bỏ tùy chọn ngoài thiết kế; dùng list để tìm các action hòa Q. Chạy lại toàn bộ Lab 2: **59/59 test đạt**. Đối chiếu với bản trước rút gọn: 10.240 action theo cùng seed khớp nguyên chuỗi; các lịch ε và file PNG của ba lịch giống hoàn toàn. Giữ siêu tham số và input/output của các hàm theo thiết kế.

Đo riêng nhánh khai thác (ε = 0) trên máy kiểm tra bằng `timeit.repeat`, 20.000 lần gọi/lượt, 5 lượt, lấy trung vị thời gian mỗi lần gọi: Q = `[1,4,2,-1]` giảm từ **6,449 xuống 4,214 µs**; Q toàn 0 giảm từ **7,293 xuống 3,699 µs** khi đổi cách tìm cực đại từ NumPy sang list. Mỗi phép đo dùng `np.random.default_rng(SEEDS[0])`. Đây là microbenchmark với bốn action, không phải thời gian train và không thay thế phép đo trên máy khác; nhánh khám phá giữ nguyên cách chọn.

[test_policy.py](../tests/test_policy.py) kiểm tra chọn đúng state, ε = 0, ε = 1, hòa Q, xác suất trộn ở ε trung gian, kiểu `int`, không sửa Q, cùng seed cho cùng chuỗi action và không dùng RNG toàn cục. Phần lịch kiểm tra ví dụ tính tay, ba mức decay từ cấu hình, giới hạn 0/1 của decay, một episode, lịch hằng và lỗi tham số. Phần vẽ kiểm tra tọa độ/chú thích từng đường, PNG được ghi thật, đóng hình, dữ liệu sai và entry point khi đổi thư mục làm việc. Một test thay cấu hình tạm thời để xác nhận CLI không ghi cứng siêu tham số; thay đổi này chỉ có hiệu lực trong test.

Lệnh vẽ dùng đúng đường dẫn `results/epsilon_schedules.png` trong thiết kế. Test entry point chạy bản sao script trong thư mục tạm để kiểm tra cả đường dẫn mặc định và việc chạy từ ngoài Lab2, không ghi đè ảnh bài nộp. Biểu đồ nộp kèm ở trên là file từ cấu hình thật, không phải cấu hình tạm trong test.

## Trả lời câu hỏi

### Vai trò của ε-greedy trong Q-learning và SARSA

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

### 1. Nếu ε quá lớn?

Agent tiếp tục chọn nhiều action ngẫu nhiên, khó tận dụng đường đi tốt đã tìm được; reward khi train có thể thấp và dao động, và agent dễ thử hành động dẫn tới hố. Khi ε = 1, hành vi hoàn toàn ngẫu nhiên dù Q có khác biệt. Q-learning vẫn có thể học từ các mẫu đó, nhưng hành vi thu mẫu không chuyển sang khai thác. SARSA đồng thời học giá trị của policy có nhiều khám phá vì các action đó đi vào target. Không thể chỉ từ ε lớn mà kết luận Q-learning chắc chắn không hội tụ; còn phụ thuộc điều kiện học và độ phủ dữ liệu.

### 2. Nếu ε quá nhỏ?

Agent ít thử các action đang có Q thấp, dễ bám vào đánh giá ban đầu chưa chính xác và bỏ lỡ đường đi tốt hơn. Nếu ε nhỏ ngay từ đầu, phần thưởng thưa của FrozenLake khiến việc tìm tới đích càng khó. Phá hòa ngẫu nhiên giúp giảm thiên lệch khi Q bằng nhau nhưng không thay thế khám phá sau khi một action có Q trội hơn.

Do đó ε nên cao lúc đầu, giảm dần và giữ mức sàn nhỏ như thiết kế. Khi đánh giá policy đã học, nhóm dùng ε = 0 để đo khả năng khai thác, đồng thời vẫn phá hòa ngẫu nhiên theo seed. So sánh lịch decay nào tốt hơn phải dựa trên thí nghiệm của lượt 6, không suy ra chỉ từ độ dốc biểu đồ ε.

## Giới hạn

- Lượt 2 chỉ kiểm chứng policy, lịch và biểu đồ; chưa train Q-learning/SARSA, chưa có tỉ lệ thắng, learning curve hoặc kết luận thực nghiệm về decay tốt nhất.
- `EPS_END` dương duy trì khám phá; ε không tiến về 0. Kết hợp với learning rate cố định của cấu hình, không khẳng định hội tụ tối ưu từ riêng lịch này.
- Q-table đầu vào phải hợp lệ và hữu hạn. Module không quét toàn bảng ở mỗi action để tránh chi phí lặp không cần thiết trong hàng trăm nghìn bước train.
- Khám phá ngẫu nhiên vẫn có thể chọn action nguy hiểm; ε-greedy không bảo đảm an toàn. FrozenLake không phạt reward âm khi rơi hố, nên không mặc định SARSA luôn thắng hoặc an toàn hơn; các phần sau cần báo đúng số đo.
- AI đã hỗ trợ code, test và báo cáo; ghi nhận tại [11-ai-usage.md](../docs/11-ai-usage.md). Thành viên cần tự đọc, kiểm tra và giải thích được nội dung trước khi nộp.
