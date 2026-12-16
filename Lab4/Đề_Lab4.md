# Thực hành Chương 4 — DEEP Q-NETWORK (DQN)

## 🎯 Mục tiêu thực hành chương 4

1. Hiểu hạn chế của Q-table trong không gian trạng thái lớn/liên tục
2. Hiểu cơ chế function approximation trong RL
3. Hiểu bản chất của bootstrapping với neural network
4. Nắm được các kỹ thuật ổn định training trong Deep RL
5. Làm nền tảng cho các thuật toán nâng cao (PPO, SAC)

**Sinh viên sẽ lập trình ba thành phần cốt lõi:**

1. Q-function Approximation với Neural Network
2. Experience Replay
3. Target Network (ổn định training)

**Môi trường sử dụng:**

* **Environment:** Gymnasium
* **Môi trường:** `CartPole-v1`, `LunarLander`, `BipedalWalker`
* **Framework Deep Learning:** PyTorch

---

## 4.1 — Q-function Approximation với Neural Network

### Mục tiêu

* Hiểu vì sao cần Deep Learning trong RL
* Xây dựng Q-network
* Thay thế Q-table bằng hàm xấp xỉ

### Ý tưởng chính

* Thay vì: $Q(s, a) \rightarrow \text{bảng}$
* Ta dùng: $Q(s, a) \rightarrow Q_\theta(s, a)$

Trong đó:

* $\theta$: tham số mạng neural
* **Input:** trạng thái $s$
* **Output:** vector Q-value cho tất cả action

### Kiến trúc mạng cơ bản

* **Input:** state vector (CartPole: $4$ chiều)
* **Hidden:** Fully-connected + ReLU
* **Output:** số node = số action

### Yêu cầu thực hiện

1. Xây dựng Q-network bằng PyTorch:
   * Input: `state`
   * Output: `Q-value`
2. Test forward pass

### Câu hỏi cần trả lời

1. Vì sao Q-table không dùng được cho state liên tục?
2. Function approximation trong RL là gì?
3. Vì sao output layer = số action?
4. Vai trò của ReLU là gì?
5. Neural network giúp generalize như thế nào?

---

## 4.2 — Deep Q-Learning (DQN cơ bản)

### Mục tiêu

* Hiểu cách train Q-network
* Áp dụng Bellman Equation trong Deep Learning

### Công thức cập nhật & Hàm mất mát

* **Công thức cập nhật:**

  $$
  Q(s, a) \leftarrow r + \gamma \max_{a} Q(s', a)
  $$
* **Loss function:**

  $$
  L = \left( \text{target} - Q(s, a) \right)^2
  $$

### Yêu cầu thực hiện

1. Viết training loop
2. Implement epsilon-greedy
3. Tính loss và backpropagation
4. Train trên CartPole

### Câu hỏi cần trả lời

1. Vì sao target dùng $\max Q(s', a)$?
2. Bootstrapping trong DQN là gì?
3. Nếu target thay đổi liên tục $\rightarrow$ điều gì xảy ra?
4. So sánh với Q-learning (tabular)

---

## 4.3 — Experience Replay

### Mục tiêu

* Giảm correlation giữa các sample
* Tăng stability

### Ý tưởng

Lưu buffer: $(s, a, r, s', \text{done}) \rightarrow$ Sample random batch để train.

### Yêu cầu thực hiện

1. Cài replay buffer
2. Sample mini-batch
3. Train theo batch

### Câu hỏi cần trả lời

1. Vì sao không train trực tiếp từng bước?
2. Correlation trong RL là gì?
3. Replay buffer giúp gì cho convergence?
4. Buffer size ảnh hưởng thế nào?

---

## 4.4 — Target Network

### Mục tiêu

* Ổn định training
* Giảm oscillation

### Ý tưởng

Có 2 network:

* `Q-network` (train)
* `Target network` (fixed)
* **Update:** `target_net` $\leftarrow$ `q_net` (mỗi $N$ step)

### Yêu cầu thực hiện

1. Tạo target network
2. Update định kỳ
3. So sánh với không dùng target network

### Câu hỏi cần trả lời

1. Vì sao target network giúp ổn định?
2. Nếu không dùng target network thì sao?
3. Update quá thường xuyên $\rightarrow$ ảnh hưởng gì?

---

## 4.5 — Đánh giá & Phân tích

### Yêu cầu thực hiện

* Vẽ:
  * Reward theo episode
  * Loss theo iteration
* So sánh:
  * DQN vs Random agent
  * DQN vs Q-learning

**Để so sánh cần thực hiện các thử nghiệm sau:**

1. Tắt Experience Replay
2. Tắt Target Network
3. Thay đổi:
   * `learning rate`
   * `epsilon decay`
   * `batch size`

### Câu hỏi cần trả lời

1. Khi nào model học tốt (loss)?
2. Khi nào agent đạt policy tốt (reward)?
3. Vì sao Deep RL khó ổn định hơn tabular RL?
4. Overestimation bias là gì?