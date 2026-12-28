# 06. MDP và rời rạc hóa CartPole — Nguyễn Thanh Bình

## Cách làm

### Mô hình MDP

CartPole được mô tả bởi bộ $(S, A, P, R, \gamma)$:

- **State:** $s=(x,\dot{x},\theta,\dot{\theta})$, gồm vị trí xe (m), vận tốc xe (m/s), góc cột so với phương thẳng đứng (rad) và vận tốc góc (rad/s). Cả bốn biến đều liên tục.
- **Action:** $A=\{0,1\}$; 0 đẩy xe sang trái, 1 đẩy xe sang phải.
- **Transition:** trạng thái tiếp theo do động lực học của CartPole quyết định khi tác dụng lực. Nhóm không dùng công thức động lực học để lập bảng chuyển mà ước lượng $\hat{P}(s'\mid s,a)$ từ samples ở lượt 4.
- **Reward:** mặc định của `CartPole-v1` là +1 cho mỗi bước gọi `step` hợp lệ trong episode, kể cả bước gây thất bại. Vì vậy tổng reward bằng số bước duy trì được episode. Không cộng reward tiếp sau khi episode đã kết thúc.
- **Terminal condition:** `terminated=True` khi $|x|>2{,}4$ m hoặc $|\theta|>12^\circ\approx0{,}20944$ rad. Giới hạn 500 bước của `CartPole-v1` gây `truncated=True`: episode dừng vì hết thời gian, không phải vì thất bại vật lý.
- **Discount:** dùng $\gamma=0{,}99$ theo thiết kế chung.

Trong MDP rời rạc, thêm một state thất bại hấp thụ có chỉ số `bins**4`, với $V=0$; reward của bước đi vào state này vẫn là +1. Hàm `discretize` chỉ trả state thường. Lượt 4 gán state thất bại dựa trên cờ `terminated`, còn `truncated` giữ trạng thái kế tiếp bình thường để không coi hết giờ là thất bại. Nếu mô hình hóa chính xác mục tiêu hữu hạn 500 bước thì cần thêm số bước còn lại vào state; thiết kế của nhóm dùng mô hình dừng vì thất bại, có chiết khấu, rồi đánh giá với giới hạn 500 bước.

### Chia bins và ghép chỉ số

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

### Vẽ lại biểu đồ sau lượt 7

`plot_reward_by_bins(results, path)` đọc danh sách `results['grid']` theo giao diện trong [hướng dẫn lượt 7](../docs/10-evaluation-analysis.md). Với từng cặp `(bins, episodes)`, lấy trung bình và độ lệch chuẩn tổng thể (`ddof=0`) của **năm giá trị `reward_mean` theo seed**. Không dùng trung bình của `reward_std`, vì trường đó mô tả biến động giữa các episode trong một seed. Trục ngang là số bins mỗi chiều; trục dọc là tổng reward trung bình mỗi episode đánh giá; mỗi mức số episodes thu samples là một đường với thanh sai số ±1 độ lệch chuẩn.

Chạy trong thư mục `Lab1/` bằng Python 3.13 đã cài các thư viện trong README:

```powershell
python -m pytest tests/test_discretize.py
python -m pytest
python src/discretize.py
```

Hai lệnh test chạy được ngay ở lượt 3. Lệnh cuối đọc `results/results.json` từ lượt 7 và ghi `results/reward_by_bins.png`, không cần tham số dòng lệnh. Khi chưa có dữ liệu, chương trình báo đang chờ lượt 7 và không tạo ảnh. Đường dẫn được tính từ vị trí module nên không phụ thuộc thư mục đang đứng. Muốn vẽ dữ liệu khác, có thể gọi trực tiếp `plot_reward_by_bins(results, path)`.

## Kết quả

### Kiểm thử lượt 3

[test_discretize.py](../tests/test_discretize.py) kiểm tra điểm giữa khoảng ở 5/10/15 bins; biên trong và hai đầu mút; dữ liệu dưới/trên khoảng; batch nhiều dòng; thứ tự 16 tâm bin khi `bins=2`; `bins=1`; batch rỗng và input không hợp lệ. Test biểu đồ dùng dữ liệu tự tạo, kiểm tra đúng trung bình và độ lệch chuẩn giữa năm seed, file PNG, và lệnh chạy từ thư mục khác. Dữ liệu tự tạo chỉ ở test, không được dùng làm kết quả thí nghiệm.

Đã chạy `python -m pytest` ngày 21/12/2026 trong môi trường Python 3.13.18, NumPy 2.5.5, Matplotlib 3.11.2, Gymnasium 1.4.0, pytest 9.2.0: **35 test đạt**, gồm **27 test lượt 3** và 8 test môi trường đã có. Môi trường kiểm thử cục bộ nằm tại `Lab1/.venv/` (đã được `.gitignore` bỏ qua); trên Windows có thể dùng trực tiếp `.\.venv\Scripts\python.exe -m pytest` khi đang ở `Lab1/`.

Ngày 28/12/2026, đã rút gọn module từ **104 xuống 79 dòng**, test từ **147 xuống 125 dòng**, giữ đủ 27 ca test của phần này. Chạy lại toàn bộ Lab 1 hiện có: **60/60 test đạt**, gồm cả model, VI và PI của các thành viên khác. Bản hiện tại bỏ các tùy chọn ngoài thiết kế; test dùng `runpy` chạy bản sao script, kiểm tra đường dẫn mặc định, PNG và thông báo khi thiếu dữ liệu. Đối chiếu riêng với bản trước rút gọn cho 28.035 chỉ số state (có cả biên/vượt khoảng và số bins lớn): kết quả giống hoàn toàn; ảnh biểu đồ từ cùng dữ liệu mẫu cũng giống từng byte. Đây là kiểm tra tương thích, không phải số liệu reward thực nghiệm.

### Thí nghiệm số bins — chờ lượt 7

Số state thường và số cặp `(s,a)` dưới đây tính trực tiếp từ kích thước lưới, không phải số liệu reward đã đo:

| Bins mỗi chiều | State thường $b^4$ | Tổng state gồm thất bại | Cặp $(s,a)$ thường $2b^4$ | Reward đánh giá |
| --- | --- | --- | --- | --- |
| 5 | 625 | 626 | 1.250 | Chờ lượt 7 |
| 10 | 10.000 | 10.001 | 20.000 | Chờ lượt 7 |
| 15 | 50.625 | 50.626 | 101.250 | Chờ lượt 7 |

**Biểu đồ 2 (`results/reward_by_bins.png`): chờ lượt 7.** Repository hiện chưa có `model`, VI, PI, `evaluate`, `main` và kết quả thực nghiệm để so sánh reward. Chưa có căn cứ kết luận mức bins nào tốt nhất.

Sau lượt 7, chạy lệnh vẽ ở trên; đưa ảnh vào báo cáo; bổ sung bảng reward trung bình ± độ lệch chuẩn theo 5 seed cho từng mức 5/10/15 bins và 100/500/1.000/10.000 episodes. So sánh cùng số episodes thu samples, cùng seed và 100 episode đánh giá mỗi policy; sau đó đối chiếu nhận xét thực nghiệm với câu 3 và 4 dưới đây.

## Trả lời câu hỏi

### 1. Vì sao CartPole không phải MDP hữu hạn?

State gồm bốn biến nhận giá trị liên tục nên số trạng thái không hữu hạn, dù action chỉ có hai giá trị. Một miền bị chặn của biến thực vẫn có vô số giá trị. Số action hữu hạn và giới hạn độ dài episode không biến state space thành hữu hạn.

### 2. Vì sao không thể áp dụng trực tiếp Dynamic Programming?

VI/PI dạng bảng trong bài cần liệt kê state, lưu $V(s)$ và policy, rồi thực hiện cập nhật Bellman qua mô hình chuyển trạng thái. Không thể lập bảng hữu hạn cho mọi giá trị thực của state CartPole. Ngoài ra, giao diện môi trường chỉ cho lấy mẫu `step`, không cung cấp sẵn bảng xác suất chuyển. Nhóm vì vậy rời rạc hóa state rồi ước lượng model từ samples. Các phương pháp DP cho không gian liên tục có thể dùng xấp xỉ hàm hoặc kỹ thuật số khác, nhưng không phải VI/PI dạng bảng đang triển khai.

### 3. Nếu tăng số bins thì điều gì xảy ra?

Mỗi bin hẹp hơn nên giảm việc gộp những trạng thái vật lý khác nhau, giúp policy có khả năng phân biệt và điều khiển chi tiết hơn. Đổi lại, số state tăng theo lũy thừa bậc bốn: từ 5 lên 10 bins tăng 16 lần, từ 10 lên 15 tăng 5,0625 lần. Với cùng lượng samples, dữ liệu trung bình trên mỗi cặp `(s,a)` giảm, nhiều cặp chưa được thấy và model kém chắc chắn hơn. Theo quy ước nhóm, action chưa thấy có Q=0; state chưa thấy cả hai action chọn action 0, nên vùng thiếu dữ liệu có thể điều khiển kém.

Vì vậy tăng bins **không bảo đảm reward tăng**. Cần đối chiếu kết quả thật sau lượt 7; ở thời điểm lượt 3 mới có kết luận về độ phân giải và kích thước bảng.

### 4. Trade-off giữa độ chính xác và chi phí tính toán?

Ít bins tiết kiệm bộ nhớ, cập nhật nhanh và gom được nhiều samples trong mỗi cặp `(s,a)`, nhưng mất thông tin động lực học do nhiều observation khác nhau dùng chung state. Nhiều bins giảm sai số lượng tử hóa nhưng tăng số mẫu cần thu, bộ nhớ và công sức giải MDP; ước lượng từ ít mẫu có thể còn kém chính xác hơn lưới thô.

Bảng V/policy có kích thước $O(b^4)$, các bảng theo `(s,a)` có kích thước $O(2b^4)$. Nếu lưu chuyển trạng thái đầy đủ thì cần $O(2b^8)$ phần tử, nên thiết kế nhóm chỉ lưu các chuyển đã thấy. Với $K$ bộ `(s,a,s')` được lưu, một lượt cập nhật Bellman của mô hình thưa tốn khoảng $O(K+2b^4)$; tổng thời gian còn phụ thuộc số vòng hội tụ. Do đó cần chọn bins dựa trên cả reward, độ phủ samples và chi phí thực tế, không chỉ độ mịn của lưới.

## Giới hạn

- Khoảng vận tốc ±3 và ±3,5 là giả định. Dồn mọi giá trị vượt khoảng vào bin biên làm mất khác biệt giữa các vận tốc lớn.
- Rời rạc hóa là xấp xỉ: hai observation cùng bin có thể chuyển sang các bin khác nhau dưới cùng action. Quá trình sau khi gộp state không được bảo đảm là MDP Markov chính xác; model từ mẫu còn phụ thuộc phân bố observation bên trong từng bin.
- Random Agent có thể ít thăm những vùng cần thiết cho policy tốt, nhất là khi lưới mịn. Chưa thể đánh giá tác động bằng reward khi thiếu dữ liệu lượt 7.
- Phần số liệu thực nghiệm và biểu đồ chỉ có thể hoàn tất khi lượt 7 cung cấp `results/results.json`; không suy diễn số liệu đo từ các test.
- AI hỗ trợ code, test và bản báo cáo này; đã ghi trong [11-ai-usage.md](../docs/11-ai-usage.md). Thành viên cần tự đọc, kiểm tra và giải thích được nội dung trước khi nộp.
