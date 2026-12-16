# LAB 1 — NỀN TẢNG REINFORCEMENT LEARNING

## MỤC TIÊU

* Hiểu mô hình Agent–Environment
* Làm việc với thư viện Gymnasium
* Phân tích State – Action – Reward – Episode
* Xây dựng Random Agent
* Hiểu cách mô hình hóa bài toán thành MDP
* Áp dụng Dynamic Programming trên MDP rời rạc

---

## BÀI TẬP THỰC HÀNH

### 1. Cài đặt môi trường

Cài đặt các thư viện cần thiết như: `gymnasium`, `numpy`, `matplotlib`.

```bash
pip install gymnasium numpy matplotlib
```

---

### 2. Làm quen môi trường CartPole, MountainCar

* Khởi tạo môi trường `CartPole`, `MountainCar`.
* In ra các thông số:
  * `observation space`
  * `action space`
  * `reward`
  * Điều kiện kết thúc episode
* **Trả lời các câu hỏi:**
  * Observation có bao nhiêu chiều?
  * State space là liên tục hay rời rạc?
  * Action space là rời rạc hay liên tục?
  * Reward được tính như thế nào?
  * Khi nào episode kết thúc?

---

### 3. Tạo Random Agent & Quy trình RL

Sử dụng 2 môi trường `CartPole` và `MountainCar`:

* Viết Random Agent.
* Chạy $\ge 100$ episodes.
* Vẽ learning curve (reward trung bình theo episode).
* **Trả lời các câu hỏi:**
  * Reward trung bình của random agent là bao nhiêu?
  * Có xu hướng tăng theo thời gian không?
  * Random agent có hội tụ không?
  * Vì sao cần một policy học được?

---

### 4. MDP & Dynamic Programming cho CartPole

#### a. Mô hình hóa CartPole dưới dạng MDP

* Xác định các thành phần của MDP:
  * **State ($S$):** 4 biến liên tục
  * **Action ($A$):** $\{0, 1\}$
  * **Reward ($R$):** $+1$ mỗi bước nếu chưa thất bại
  * **Terminal condition:** Điều kiện dừng
* **Câu hỏi:**
  * Vì sao CartPole không phải MDP hữu hạn?
  * Vì sao không thể áp dụng trực tiếp Dynamic Programming?

#### b. Rời rạc hóa trạng thái (State Discretization)

Để áp dụng DP, cần thực hiện:

* Chia mỗi chiều state thành các bins.
* Tạo state space rời rạc.
* Xây dựng bảng chỉ số trạng thái.

*Ví dụ:*

* Cart position $\rightarrow 10$ bins

* Cart velocity $\rightarrow 10$ bins

* Pole angle $\rightarrow 10$ bins

* Pole velocity $\rightarrow 10$ bins

* $\rightarrow$ Tổng số state $= 10^4 = 10,000$

* **Câu hỏi:**

  * Nếu tăng số bins thì điều gì xảy ra?
  * Trade-off giữa độ chính xác và chi phí tính toán?

#### c. Xây dựng Model-Based MDP từ Samples

* Thu thập transitions: $(s, a, r, s')$
* Ước lượng xác suất chuyển trạng thái:

  $$
  \hat{P}(s' \mid s, a) = \frac{\text{count}(s, a, s')}{\text{count}(s, a)}
  $$
* Ước lượng reward:

  $$
  \hat{R}(s, a)
  $$
* **Câu hỏi:**
  * Cần bao nhiêu samples để ước lượng tốt?
  * Model ước lượng có chính xác không?

#### d. Áp dụng Dynamic Programming

* **Value Iteration:**

  $$
  V_{k+1}(s) = \max_a \sum_{s'} \hat{P}(s' \mid s, a) \left[ R(s, a) + \gamma V_k(s') \right]
  $$
* **Policy Iteration:** Policy Evaluation, Policy Improvement.
* **So sánh:**
  * Phương pháp nào hội tụ nhanh hơn?
  * Phương pháp nào tốn tài nguyên hơn?

#### e. Đánh giá và so sánh

* So sánh Policy từ DP với Random Agent.
* Tiêu chí so sánh:
  * Reward trung bình
  * Tốc độ hội tụ
  * Độ ổn định

---

### 5. Phân tích bản chất thuật toán

* Dynamic Programming (DP) có cần environment model không?
* Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?
* Nếu state space rất lớn (ví dụ $100,000$ trạng thái) thì DP còn khả thi không?
* Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?
* Ưu điểm và nhược điểm lớn nhất của model-based DP là gì?