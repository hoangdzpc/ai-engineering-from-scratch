# Stochastic Processes

> Ngẫu nhiên nhưng có cấu trúc. Nền tảng toán học đằng sau random walk, Markov chain, và diffusion model.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lessons 06-07 (probability, Bayes)
**Time:** ~75 phút

## Learning Objectives

- Mô phỏng random walk 1D và 2D, kiểm chứng độ dịch chuyển scale theo sqrt(n)
- Xây dựng bộ mô phỏng Markov chain và tính stationary distribution của nó bằng eigendecomposition
- Cài đặt Metropolis-Hastings MCMC và Langevin dynamics để lấy mẫu từ target distribution
- Kết nối forward diffusion process với Brownian motion và giải thích cách reverse process sinh ra dữ liệu

## The Problem

Nhiều hệ thống AI chứa yếu tố ngẫu nhiên biến đổi theo thời gian. Không phải ngẫu nhiên tĩnh, mà là ngẫu nhiên có cấu trúc, tuần tự, trong đó mỗi bước phụ thuộc vào bước trước đó.

Language model sinh từng token một. Mỗi token phụ thuộc vào context trước đó. Model xuất ra một probability distribution, lấy mẫu từ đó, rồi tiếp tục. Đó chính là một stochastic process.

Diffusion model thêm noise vào một ảnh từng bước một cho đến khi nó trở thành nhiễu thuần túy. Sau đó chúng đảo ngược quá trình, khử nhiễu từng bước cho đến khi một ảnh mới xuất hiện. Forward process là một Markov chain. Reverse process là một Markov chain đã học chạy ngược lại.

Reinforcement learning agent thực hiện các action trong một environment. Mỗi action dẫn đến một state mới với một xác suất nhất định. Agent tuân theo một policy ngẫu nhiên trong một thế giới ngẫu nhiên. Toàn bộ hệ thống đó là một Markov decision process.

MCMC sampling, trụ cột của Bayesian inference, xây dựng một Markov chain có stationary distribution chính là posterior mà bạn muốn lấy mẫu.

Tất cả những điều trên đều xây trên bốn ý tưởng nền tảng:
1. Random walk, stochastic process đơn giản nhất
2. Markov chain, ngẫu nhiên có cấu trúc với một transition matrix
3. Langevin dynamics, gradient descent kèm noise
4. Metropolis-Hastings, lấy mẫu từ bất kỳ distribution nào

## The Concept

### Random Walks

Bắt đầu tại vị trí 0. Ở mỗi bước, tung một đồng xu công bằng. Ngửa: di chuyển sang phải (+1). Sấp: di chuyển sang trái (-1).

Sau n bước, vị trí của bạn là tổng của n giá trị ngẫu nhiên +/-1. Vị trí kỳ vọng là 0 (walk không bị lệch). Nhưng khoảng cách kỳ vọng tính từ điểm xuất phát lại tăng theo sqrt(n).

Điều này khá phản trực giác. Walk là công bằng, không có drift theo hướng nào cả. Nhưng theo thời gian, nó cứ trôi dạt ngày càng xa điểm bắt đầu. Độ lệch chuẩn sau n bước là sqrt(n).

```
Step 0:  Position = 0
Step 1:  Position = +1 or -1
Step 2:  Position = +2, 0, or -2
...
Step 100: Expected distance from origin ~ 10 (sqrt(100))
Step 10000: Expected distance from origin ~ 100 (sqrt(10000))
```

**Trong 2D**, walk di chuyển lên, xuống, trái, hoặc phải với xác suất bằng nhau. Cùng một quy luật scale theo sqrt(n) áp dụng cho khoảng cách tới điểm xuất phát. Đường đi vẽ ra một pattern giống fractal.

**Tại sao lại là sqrt(n)?** Mỗi bước là +1 hoặc -1 với xác suất bằng nhau. Sau n bước, vị trí S_n = X_1 + X_2 + ... + X_n, trong đó mỗi X_i là +/-1. Variance của mỗi bước là 1, và các bước độc lập với nhau, nên Var(S_n) = n. Độ lệch chuẩn = sqrt(n). Theo central limit theorem, S_n / sqrt(n) hội tụ về một standard normal distribution.

Quy luật scale sqrt(n) này xuất hiện khắp nơi trong ML. Noise của SGD scale theo 1/sqrt(batch_size). Embedding dimension scale theo sqrt(d). Căn bậc hai chính là "dấu hiệu nhận diện" của các phép cộng ngẫu nhiên độc lập.

**Kết nối với Brownian motion.** Lấy một random walk với kích thước bước 1/sqrt(n) và n bước mỗi đơn vị thời gian. Khi n tiến tới vô cực, walk hội tụ về Brownian motion B(t), một continuous-time process trong đó B(t) tuân theo normal distribution với mean 0 và variance t.

Brownian motion là nền tảng toán học của diffusion. Nó mô hình hóa chuyển động rung ngẫu nhiên của các hạt trong chất lỏng, biến động của giá cổ phiếu, và quan trọng nhất là noise process trong diffusion model.

**Gambler's ruin.** Một random walker bắt đầu tại vị trí k, với absorbing barrier tại 0 và N. Xác suất đạt tới N trước khi chạm 0 là bao nhiêu? Với một walk công bằng: P(reach N) = k/N. Kết quả này đơn giản và đẹp đến bất ngờ. Nó kết nối với lý thuyết martingale, fair random walk chính là một martingale (giá trị kỳ vọng tương lai = giá trị hiện tại).

### Markov Chains

Markov chain là một hệ thống chuyển đổi giữa các state theo các xác suất cố định. Tính chất cốt lõi: state tiếp theo chỉ phụ thuộc vào state hiện tại, không phụ thuộc vào lịch sử.

```
P(X_{t+1} = j | X_t = i, X_{t-1} = ...) = P(X_{t+1} = j | X_t = i)
```

Đây gọi là Markov property. Nó có nghĩa là bạn có thể mô tả toàn bộ động lực học bằng một transition matrix P:

```
P[i][j] = probability of going from state i to state j
```

Mỗi hàng của P cộng lại bằng 1 (bạn phải đi đến đâu đó).

**Ví dụ, thời tiết:**

```
States: Sunny (0), Rainy (1), Cloudy (2)

P = [[0.7, 0.1, 0.2],    (if sunny: 70% sunny, 10% rainy, 20% cloudy)
     [0.3, 0.4, 0.3],    (if rainy: 30% sunny, 40% rainy, 30% cloudy)
     [0.4, 0.2, 0.4]]    (if cloudy: 40% sunny, 20% rainy, 40% cloudy)
```

Bắt đầu ở bất kỳ state nào. Sau nhiều lần transition, distribution của các state hội tụ về stationary distribution pi, với pi * P = pi. Đây chính là left eigenvector của P ứng với eigenvalue 1.

Với chain thời tiết này, stationary distribution có thể là [0.53, 0.18, 0.29], nghĩa là về lâu dài, trời nắng 53% thời gian bất kể state bắt đầu là gì.

```mermaid
graph LR
    S["Sunny"] -->|0.7| S
    S -->|0.1| R["Rainy"]
    S -->|0.2| C["Cloudy"]
    R -->|0.3| S
    R -->|0.4| R
    R -->|0.3| C
    C -->|0.4| S
    C -->|0.2| R
    C -->|0.4| C
```

**Tính stationary distribution.** Có hai cách tiếp cận:

1. **Power method**: nhân một distribution ban đầu bất kỳ với P nhiều lần liên tiếp. Sau đủ số lần lặp, nó hội tụ.
2. **Eigenvalue method**: tìm left eigenvector của P ứng với eigenvalue 1. Đây chính là eigenvector của P^T ứng với eigenvalue 1.

Cả hai cách đều yêu cầu chain thỏa mãn các điều kiện hội tụ.

**Điều kiện hội tụ.** Một Markov chain hội tụ về một stationary distribution duy nhất nếu nó là:
- **Irreducible**: mọi state đều có thể đến được từ bất kỳ state nào khác
- **Aperiodic**: chain không tuần hoàn theo một chu kỳ cố định

Hầu hết các chain bạn gặp trong ML đều thỏa cả hai điều kiện này.

**Absorbing state.** Một state được gọi là absorbing nếu một khi đã vào đó, bạn không bao giờ rời đi nữa (P[i][i] = 1). Absorbing Markov chain mô hình hóa các quá trình có terminal state, một trò chơi kết thúc, một khách hàng rời bỏ dịch vụ, một chuỗi token chạm tới end-of-text token.

**Mixing time.** Cần bao nhiêu bước để chain "gần" với stationary distribution? Về mặt hình thức, đó là số bước cho đến khi total variation distance so với stationarity giảm xuống dưới một ngưỡng nào đó. Mixing nhanh = cần ít bước. Spectral gap của P (1 trừ đi eigenvalue lớn thứ hai) quyết định mixing time. Gap càng lớn thì mixing càng nhanh.

### Connection to Language Models

Việc sinh token trong một language model có thể xem gần đúng như một Markov process. Với context hiện tại, model xuất ra một distribution trên token tiếp theo. Temperature điều khiển độ "sắc" của distribution đó:

```
P(token_i) = exp(logit_i / temperature) / sum(exp(logit_j / temperature))
```

- Temperature = 1.0: distribution chuẩn
- Temperature < 1.0: sắc hơn (mang tính deterministic hơn)
- Temperature > 1.0: phẳng hơn (ngẫu nhiên hơn)
- Temperature -> 0: argmax (greedy)

Top-k sampling cắt xuống còn k token có xác suất cao nhất. Top-p (nucleus) sampling cắt xuống tập token nhỏ nhất có tổng xác suất cộng dồn vượt quá p. Cả hai đều thay đổi các transition probability của Markov chain.

### Brownian Motion

Đây là giới hạn continuous-time của random walk. Vị trí B(t) có ba tính chất:
1. B(0) = 0
2. B(t) - B(s) tuân theo normal distribution với mean 0 và variance t - s (với t > s)
3. Các increment trên các khoảng không chồng lấp nhau là độc lập

Brownian motion liên tục nhưng không thể lấy đạo hàm ở bất kỳ điểm nào, nó rung ở mọi scale. Đường đi của nó có fractal dimension bằng 2 trên mặt phẳng.

Khi mô phỏng rời rạc, bạn xấp xỉ Brownian motion bằng:

```
B(t + dt) = B(t) + sqrt(dt) * z,    where z ~ N(0, 1)
```

Quy luật scale sqrt(dt) rất quan trọng. Nó xuất phát từ central limit theorem áp dụng lên random walk.

### Langevin Dynamics

Gradient descent tìm điểm cực tiểu của một hàm. Langevin dynamics tìm probability distribution tỉ lệ với exp(-U(x)/T), trong đó U là một energy function và T là temperature.

```
x_{t+1} = x_t - dt * gradient(U(x_t)) + sqrt(2 * T * dt) * z_t
```

Có hai lực tác động lên hạt:
1. **Gradient force** (-dt * gradient(U)): đẩy về phía năng lượng thấp (giống gradient descent)
2. **Random force** (sqrt(2*T*dt) * z): đẩy theo các hướng ngẫu nhiên (exploration)

Ở temperature T = 0, đây chính là gradient descent thuần túy. Ở temperature cao, nó gần như một random walk. Ở temperature phù hợp, hạt khám phá energy landscape và dành nhiều thời gian hơn ở các vùng năng lượng thấp.

**Kết nối với diffusion model.** Forward process của một diffusion model là:

```
x_t = sqrt(alpha_t) * x_{t-1} + sqrt(1 - alpha_t) * noise
```

Đây là một Markov chain trộn dần dữ liệu với noise. Sau đủ số bước, x_T trở thành nhiễu Gaussian thuần túy.

Reverse process, đi từ noise ngược trở về dữ liệu, cũng là một Markov chain, nhưng transition probability của nó được học bởi một neural network. Network học cách dự đoán noise đã được thêm vào ở mỗi bước, rồi trừ nó đi.

```mermaid
graph LR
    subgraph "Forward Process (add noise)"
        X0["x_0 (data)"] -->|"+ noise"| X1["x_1"]
        X1 -->|"+ noise"| X2["x_2"]
        X2 -->|"..."| XT["x_T (pure noise)"]
    end
    subgraph "Reverse Process (denoise)"
        XT2["x_T (noise)"] -->|"neural net"| XR2["x_{T-1}"]
        XR2 -->|"neural net"| XR1["x_{T-2}"]
        XR1 -->|"..."| XR0["x_0 (generated data)"]
    end
```

### MCMC: Markov Chain Monte Carlo

Đôi khi bạn cần lấy mẫu từ một distribution p(x) mà bạn có thể tính được (sai khác một hằng số) nhưng không thể lấy mẫu trực tiếp. Bayesian posterior là ví dụ kinh điển, bạn biết likelihood nhân với prior, nhưng normalizing constant lại bất khả thi để tính.

**Metropolis-Hastings** xây dựng một Markov chain có stationary distribution chính là p(x):

1. Bắt đầu ở một vị trí x nào đó
2. Đề xuất một vị trí mới x' từ một proposal distribution Q(x'|x)
3. Tính acceptance ratio: a = p(x') * Q(x|x') / (p(x) * Q(x'|x))
4. Chấp nhận x' với xác suất min(1, a). Nếu không thì ở lại x.
5. Lặp lại.

Nếu Q là symmetric (ví dụ Q(x'|x) = Q(x|x') = N(x, sigma^2)), tỉ số này rút gọn thành a = p(x') / p(x). Bạn chỉ cần tỉ số của các xác suất, normalizing constant sẽ tự triệt tiêu.

Chain được đảm bảo hội tụ về p(x) dưới các điều kiện nhẹ. Nhưng hội tụ có thể chậm nếu proposal quá nhỏ (giống random walk) hoặc quá lớn (bị reject nhiều). Tinh chỉnh proposal chính là "nghệ thuật" của MCMC.

**Tại sao nó hoạt động.** Acceptance ratio đảm bảo detailed balance: xác suất đang ở x rồi chuyển sang x' bằng xác suất đang ở x' rồi chuyển sang x. Detailed balance kéo theo việc p(x) chính là stationary distribution của chain. Vì vậy sau đủ số bước, các mẫu thu được sẽ đến từ p(x).

**Các lưu ý thực tế:**
- **Burn-in**: bỏ đi N mẫu đầu tiên. Chain cần thời gian để đạt tới stationary distribution kể từ điểm xuất phát.
- **Thinning**: chỉ giữ lại mỗi mẫu thứ k để giảm autocorrelation.
- **Multiple chains**: chạy nhiều chain từ các điểm xuất phát khác nhau. Nếu chúng hội tụ về cùng một distribution, bạn có bằng chứng về sự hội tụ.
- **Acceptance rate**: với Gaussian proposal trong d chiều, acceptance rate tối ưu vào khoảng 23% (Roberts & Rosenthal, 2001). Quá cao nghĩa là chain hầu như không di chuyển. Quá thấp nghĩa là nó reject gần như mọi thứ.

### Stochastic Processes in AI

| Process | AI Application |
|---------|---------------|
| Random walk | Exploration trong RL, Node2Vec embeddings |
| Markov chain | Sinh văn bản, MCMC sampling |
| Brownian motion | Diffusion model (forward process) |
| Langevin dynamics | Score-based generative model, SGLD |
| Markov decision process | Reinforcement learning |
| Metropolis-Hastings | Bayesian inference, posterior sampling |

```figure
random-walk-diffusion
```

## Build It

### Step 1: Random walk simulator

```python
import numpy as np

def random_walk_1d(n_steps, seed=None):
    rng = np.random.RandomState(seed)
    steps = rng.choice([-1, 1], size=n_steps)
    positions = np.concatenate([[0], np.cumsum(steps)])
    return positions


def random_walk_2d(n_steps, seed=None):
    rng = np.random.RandomState(seed)
    directions = rng.choice(4, size=n_steps)
    dx = np.zeros(n_steps)
    dy = np.zeros(n_steps)
    dx[directions == 0] = 1   # right
    dx[directions == 1] = -1  # left
    dy[directions == 2] = 1   # up
    dy[directions == 3] = -1  # down
    x = np.concatenate([[0], np.cumsum(dx)])
    y = np.concatenate([[0], np.cumsum(dy)])
    return x, y
```

Walk 1D lưu trữ tổng cộng dồn. Mỗi bước là +1 hoặc -1. Sau n bước, vị trí là tổng của các bước đó. Variance tăng tuyến tính theo n, nên độ lệch chuẩn tăng theo sqrt(n).

### Step 2: Markov chain

```python
class MarkovChain:
    def __init__(self, transition_matrix, state_names=None):
        self.P = np.array(transition_matrix, dtype=float)
        self.n_states = len(self.P)
        self.state_names = state_names or [str(i) for i in range(self.n_states)]

    def step(self, current_state, rng=None):
        if rng is None:
            rng = np.random.RandomState()
        probs = self.P[current_state]
        return rng.choice(self.n_states, p=probs)

    def simulate(self, start_state, n_steps, seed=None):
        rng = np.random.RandomState(seed)
        states = [start_state]
        current = start_state
        for _ in range(n_steps):
            current = self.step(current, rng)
            states.append(current)
        return states

    def stationary_distribution(self):
        eigenvalues, eigenvectors = np.linalg.eig(self.P.T)
        idx = np.argmin(np.abs(eigenvalues - 1.0))
        stationary = np.real(eigenvectors[:, idx])
        stationary = stationary / stationary.sum()
        return np.abs(stationary)
```

Stationary distribution chính là left eigenvector của P ứng với eigenvalue 1. Chúng ta tìm nó bằng cách tính eigenvector của P^T (chuyển vị sẽ biến left eigenvector thành right eigenvector).

### Step 3: Langevin dynamics

```python
def langevin_dynamics(grad_U, x0, dt, temperature, n_steps, seed=None):
    rng = np.random.RandomState(seed)
    x = np.array(x0, dtype=float)
    trajectory = [x.copy()]
    for _ in range(n_steps):
        noise = rng.randn(*x.shape)
        x = x - dt * grad_U(x) + np.sqrt(2 * temperature * dt) * noise
        trajectory.append(x.copy())
    return np.array(trajectory)
```

Gradient đẩy x về phía năng lượng thấp. Noise ngăn nó bị mắc kẹt. Ở trạng thái cân bằng, distribution của các mẫu tỉ lệ với exp(-U(x)/temperature).

### Step 4: Metropolis-Hastings

```python
def metropolis_hastings(target_log_prob, proposal_std, x0, n_samples, seed=None):
    rng = np.random.RandomState(seed)
    x = np.array(x0, dtype=float)
    samples = [x.copy()]
    accepted = 0
    for _ in range(n_samples - 1):
        x_proposed = x + rng.randn(*x.shape) * proposal_std
        log_ratio = target_log_prob(x_proposed) - target_log_prob(x)
        if np.log(rng.rand()) < log_ratio:
            x = x_proposed
            accepted += 1
        samples.append(x.copy())
    acceptance_rate = accepted / (n_samples - 1)
    return np.array(samples), acceptance_rate
```

Thuật toán đề xuất một điểm mới, kiểm tra xem nó có xác suất cao hơn không (hoặc chấp nhận với xác suất tỉ lệ với ratio), rồi lặp lại. Acceptance rate nên nằm trong khoảng 23-50% để mixing tốt.

## Use It

Trong thực tế, bạn sẽ dùng các thư viện đã được kiểm chứng cho các thuật toán này. Nhưng hiểu cơ chế bên trong vẫn quan trọng khi debug và tinh chỉnh.

```python
import numpy as np

rng = np.random.RandomState(42)
walk = np.cumsum(rng.choice([-1, 1], size=10000))
print(f"Final position: {walk[-1]}")
print(f"Expected distance: {np.sqrt(10000):.1f}")
print(f"Actual distance: {abs(walk[-1])}")
```

### numpy for transition matrices

```python
import numpy as np

P = np.array([[0.7, 0.1, 0.2],
              [0.3, 0.4, 0.3],
              [0.4, 0.2, 0.4]])

distribution = np.array([1.0, 0.0, 0.0])
for _ in range(100):
    distribution = distribution @ P

print(f"Stationary distribution: {np.round(distribution, 4)}")
```

Nhân distribution ban đầu với P nhiều lần liên tiếp. Sau đủ số lần lặp, nó hội tụ về stationary distribution bất kể bạn xuất phát từ đâu. Đây chính là power method để tìm dominant left eigenvector.

### Connections to real frameworks

- **PyTorch diffusion:** `DDPMScheduler` trong Hugging Face `diffusers` cài đặt các Markov chain forward và reverse
- **NumPyro / PyMC:** Dùng MCMC (NUTS sampler, cải tiến từ Metropolis-Hastings) cho Bayesian inference
- **Gymnasium (RL):** Hàm step của environment định nghĩa một Markov decision process

### Verifying Markov chain convergence

```python
import numpy as np

P = np.array([[0.9, 0.1], [0.3, 0.7]])

eigenvalues = np.linalg.eigvals(P)
spectral_gap = 1 - sorted(np.abs(eigenvalues))[-2]
print(f"Eigenvalues: {eigenvalues}")
print(f"Spectral gap: {spectral_gap:.4f}")
print(f"Approximate mixing time: {1/spectral_gap:.1f} steps")
```

Spectral gap cho bạn biết chain "quên" trạng thái ban đầu nhanh đến mức nào. Gap bằng 0.2 nghĩa là mất khoảng 5 bước để mixing. Gap bằng 0.01 nghĩa là khoảng 100 bước. Luôn kiểm tra điều này trước khi chạy mô phỏng dài, một chain mixing chậm sẽ lãng phí compute.

## Ship It

Lesson này tạo ra:
- `outputs/prompt-stochastic-process-advisor.md`, một prompt giúp xác định framework stochastic process nào phù hợp với một bài toán cho trước

## Connections

| Concept | Where it shows up |
|---------|------------------|
| Random walk | Node2Vec graph embeddings, exploration trong RL |
| Markov chain | Sinh token trong LLM, MCMC sampling |
| Brownian motion | Forward diffusion process trong DDPM, mô hình dựa trên SDE |
| Langevin dynamics | Score-based generative model, stochastic gradient Langevin dynamics (SGLD) |
| Stationary distribution | Đích hội tụ của MCMC, PageRank |
| Metropolis-Hastings | Bayesian posterior sampling, simulated annealing |
| Temperature | LLM sampling, Boltzmann exploration trong RL, simulated annealing |
| Mixing time | Tốc độ hội tụ của MCMC, phân tích spectral gap |
| Absorbing state | End-of-sequence token, terminal state trong RL |
| Detailed balance | Đảm bảo tính đúng đắn cho MCMC sampler |

Diffusion model xứng đáng được chú ý đặc biệt. DDPM (Ho et al., 2020) định nghĩa một forward Markov chain:

```
q(x_t | x_{t-1}) = N(x_t; sqrt(1-beta_t) * x_{t-1}, beta_t * I)
```

trong đó beta_t là một noise schedule. Sau T bước, x_T xấp xỉ N(0, I). Reverse process được tham số hóa bởi một neural network dự đoán noise:

```
p_theta(x_{t-1} | x_t) = N(x_{t-1}; mu_theta(x_t, t), sigma_t^2 * I)
```

Mỗi bước sinh dữ liệu chính là một bước trong một Markov chain đã học. Hiểu Markov chain nghĩa là hiểu cách thức, và lý do, diffusion model sinh ra dữ liệu.

SGLD (Stochastic Gradient Langevin Dynamics) kết hợp mini-batch gradient descent với Langevin noise. Thay vì tính full gradient, bạn dùng một ước lượng stochastic và thêm noise đã được hiệu chỉnh. Khi learning rate giảm dần, SGLD chuyển từ optimization sang sampling, bạn nhận được các mẫu Bayesian posterior xấp xỉ mà không tốn thêm chi phí. Đây là một trong những cách đơn giản nhất để có được uncertainty estimate từ một neural network.

Điểm mấu chốt xuyên suốt tất cả các kết nối này: stochastic process không chỉ là công cụ lý thuyết. Chúng là cơ chế tính toán bên trong các hệ thống AI hiện đại. Khi bạn chỉnh temperature của một LLM, bạn đang điều chỉnh một Markov chain. Khi bạn train một diffusion model, bạn đang học cách đảo ngược một quá trình giống Brownian motion. Khi bạn chạy Bayesian inference, bạn đang xây dựng một chain hội tụ về posterior.

## Exercises

1. **Mô phỏng 1000 random walk, mỗi walk 10000 bước.** Vẽ distribution của các vị trí cuối cùng. Kiểm chứng nó xấp xỉ Gaussian với mean 0 và độ lệch chuẩn sqrt(10000) = 100.

2. **Xây dựng một text generator dùng Markov chain.** Train trên một corpus nhỏ: với mỗi từ, đếm số lần transition sang từ tiếp theo. Xây dựng transition matrix. Sinh câu mới bằng cách lấy mẫu từ chain.

3. **Cài đặt simulated annealing** dùng Metropolis-Hastings. Bắt đầu ở temperature cao (chấp nhận gần như mọi thứ) rồi giảm dần nhiệt độ (chỉ chấp nhận khi cải thiện). Dùng nó để tìm cực tiểu của một hàm có nhiều local minima.

4. **So sánh Langevin dynamics ở các temperature khác nhau.** Lấy mẫu từ một double-well potential U(x) = (x^2 - 1)^2. Ở temperature thấp, các mẫu tập trung vào một well. Ở temperature cao, chúng lan ra cả hai well. Tìm temperature tới hạn nơi chain mixing giữa hai well.

5. **Cài đặt forward diffusion process.** Bắt đầu với một tín hiệu 1D (ví dụ một sóng sine). Thêm noise dần dần qua 100 bước với một linear noise schedule. Cho thấy tín hiệu suy biến thành nhiễu thuần túy như thế nào. Sau đó cài đặt một denoiser đơn giản đảo ngược quá trình (kể cả một denoiser ngây thơ chỉ trừ đi noise ước lượng được).

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Random walk | "Chuyển động kiểu tung đồng xu" | Một process trong đó vị trí thay đổi bằng các bước ngẫu nhiên ở mỗi lần |
| Markov property | "Không có trí nhớ" | Tương lai chỉ phụ thuộc vào state hiện tại, không phụ thuộc vào lịch sử |
| Transition matrix | "Bảng xác suất" | P[i][j] = xác suất chuyển từ state i sang state j |
| Stationary distribution | "Trung bình dài hạn" | Distribution pi thỏa pi*P = pi, trạng thái cân bằng của chain |
| Brownian motion | "Rung động ngẫu nhiên" | Giới hạn continuous-time của một random walk, B(t) ~ N(0, t) |
| Langevin dynamics | "Gradient descent kèm noise" | Update rule kết hợp gradient tất định và nhiễu loạn ngẫu nhiên |
| MCMC | "Đi bộ hướng về đích" | Xây dựng một Markov chain có stationary distribution chính là cái bạn muốn |
| Metropolis-Hastings | "Đề xuất rồi chấp nhận/từ chối" | Thuật toán MCMC dùng acceptance ratio để đảm bảo hội tụ |
| Temperature | "Núm vặn độ ngẫu nhiên" | Tham số điều khiển tradeoff giữa exploration và exploitation |
| Diffusion process | "Nhiễu vào, nhiễu ra" | Forward: thêm noise dần dần. Reverse: loại bỏ nó dần dần. Sinh ra dữ liệu. |

## Further Reading

- **Ho, Jain, Abbeel (2020)**, "Denoising Diffusion Probabilistic Models." Bài báo DDPM khởi động cuộc cách mạng diffusion model. Trình bày rõ ràng cách suy ra các Markov chain forward và reverse.
- **Song & Ermon (2019)**, "Generative Modeling by Estimating Gradients of the Data Distribution." Hướng tiếp cận score-based dùng Langevin dynamics để lấy mẫu.
- **Roberts & Rosenthal (2004)**, "General state space Markov chains and MCMC algorithms." Lý thuyết về khi nào và tại sao MCMC hoạt động.
- **Norris (1997)**, "Markov Chains." Giáo trình chuẩn. Bao quát hội tụ, stationary distribution, và hitting time.
- **Welling & Teh (2011)**, "Bayesian Learning via Stochastic Gradient Langevin Dynamics." Kết hợp SGD với Langevin dynamics cho Bayesian inference có khả năng mở rộng.
