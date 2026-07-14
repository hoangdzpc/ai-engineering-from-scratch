# Sampling Methods

> Sampling là cách AI khám phá không gian các khả năng.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 06-07 (Probability, Bayes' Theorem)
**Time:** ~120 phút

## Learning Objectives

- Tự tay xây dựng inverse CDF, rejection, và importance sampling chỉ từ các số ngẫu nhiên uniform
- Xây dựng temperature, top-k, và top-p (nucleus) sampling cho việc sinh token của language model
- Giải thích reparameterization trick và lý do nó cho phép backpropagation xuyên qua bước sampling trong VAE
- Chạy Metropolis-Hastings MCMC để lấy mẫu từ một unnormalized target distribution

## The Problem

Một language model xử lý xong prompt của bạn và cho ra một vector gồm 50.000 logits, mỗi giá trị ứng với một token trong vocabulary. Giờ nó phải chọn ra một token. Bằng cách nào?

Nếu lúc nào cũng chọn token có xác suất cao nhất, mọi câu trả lời sẽ giống hệt nhau. Deterministic. Nhàm chán. Nếu chọn hoàn toàn ngẫu nhiên đều (uniform), output sẽ là những câu vô nghĩa. Câu trả lời nằm đâu đó giữa hai thái cực này, và "đâu đó" ấy được kiểm soát bởi sampling.

Sampling không chỉ giới hạn ở việc sinh văn bản. Reinforcement learning ước lượng policy gradient bằng cách lấy mẫu các trajectory. VAE học latent representation bằng cách lấy mẫu từ các distribution đã học và backpropagate xuyên qua tính ngẫu nhiên đó. Diffusion model sinh ảnh bằng cách lấy mẫu noise rồi khử nhiễu (denoise) dần dần. Monte Carlo method ước lượng các tích phân không có nghiệm dạng đóng (closed-form). Thuật toán MCMC khám phá các posterior distribution nhiều chiều mà việc liệt kê hết là bất khả thi.

Mọi hệ thống generative AI, về bản chất, đều là một hệ thống sampling. Chiến lược sampling quyết định chất lượng, độ đa dạng, và khả năng kiểm soát của output. Bài học này xây dựng từ đầu mọi phương pháp sampling quan trọng, bắt đầu từ các số ngẫu nhiên uniform và kết thúc ở những kỹ thuật đang vận hành các LLM và generative model hiện đại.

## The Concept

### Vì sao Sampling quan trọng

Sampling xuất hiện ở bốn vai trò nền tảng xuyên suốt AI và machine learning:

**Generation.** Language model, diffusion model, và GAN đều tạo ra output bằng cách sampling. Thuật toán sampling trực tiếp kiểm soát tính sáng tạo, tính mạch lạc, và độ đa dạng. Temperature, top-k, và nucleus sampling là những "nút vặn" mà kỹ sư điều chỉnh hàng ngày.

**Training.** Stochastic gradient descent lấy mẫu các mini-batch. Dropout lấy mẫu các neuron để vô hiệu hóa. Data augmentation lấy mẫu các phép biến đổi ngẫu nhiên. Importance sampling gán lại trọng số cho các mẫu để giảm variance của gradient trong reinforcement learning (PPO, TRPO).

**Estimation.** Nhiều đại lượng trong ML không có nghiệm dạng đóng: expected loss trên một data distribution, partition function của một energy-based model, evidence trong Bayesian inference. Monte Carlo estimation xấp xỉ tất cả những đại lượng này bằng cách lấy trung bình trên các mẫu.

**Exploration.** Thuật toán MCMC khám phá posterior distribution trong Bayesian inference. Evolutionary strategies lấy mẫu các nhiễu loạn (perturbation) tham số. Thompson sampling cân bằng giữa exploration và exploitation trong bài toán bandit.

Thách thức cốt lõi: bạn chỉ có thể lấy mẫu trực tiếp từ các distribution đơn giản (uniform, normal). Với mọi thứ khác, bạn cần một phương pháp để biến các mẫu đơn giản thành mẫu của target distribution mong muốn.

### Uniform Random Sampling

Mọi phương pháp sampling đều bắt đầu từ đây. Một bộ sinh số ngẫu nhiên uniform tạo ra các giá trị trong [0, 1) sao cho mọi khoảng con có độ dài bằng nhau đều có xác suất bằng nhau.

```
U ~ Uniform(0, 1)

P(a <= U <= b) = b - a    for 0 <= a <= b <= 1

Properties:
  E[U] = 0.5
  Var(U) = 1/12
```

Để lấy mẫu uniform từ một tập rời rạc gồm n phần tử, sinh U rồi trả về floor(n * U). Để lấy mẫu từ một khoảng liên tục [a, b], tính a + (b - a) * U.

Ý tưởng mấu chốt: một số ngẫu nhiên uniform duy nhất chứa đúng lượng tính ngẫu nhiên cần thiết để tạo ra một mẫu từ bất kỳ distribution nào. Vấn đề còn lại chỉ là tìm đúng phép biến đổi.

### Inverse CDF Method (Inverse Transform Sampling)

Cumulative distribution function (CDF) ánh xạ giá trị sang xác suất:

```
F(x) = P(X <= x)

Properties:
  F is non-decreasing
  F(-inf) = 0
  F(+inf) = 1
  F maps the real line to [0, 1]
```

Inverse CDF ánh xạ ngược từ xác suất về giá trị. Nếu U ~ Uniform(0, 1), thì X = F_inverse(U) tuân theo target distribution.

```
Algorithm:
  1. Generate u ~ Uniform(0, 1)
  2. Return F_inverse(u)

Why it works:
  P(X <= x) = P(F_inverse(U) <= x) = P(U <= F(x)) = F(x)
```

**Ví dụ với exponential distribution:**

```
PDF: f(x) = lambda * exp(-lambda * x),   x >= 0
CDF: F(x) = 1 - exp(-lambda * x)

Solve F(x) = u for x:
  u = 1 - exp(-lambda * x)
  exp(-lambda * x) = 1 - u
  x = -ln(1 - u) / lambda

Since (1 - U) and U have the same distribution:
  x = -ln(u) / lambda
```

Cách này hoạt động hoàn hảo khi bạn có thể viết F_inverse dưới dạng đóng. Với normal distribution thì không có inverse CDF dạng đóng, nên ta phải dùng phương pháp khác (Box-Muller, hoặc xấp xỉ số).

**Phiên bản rời rạc:** Với các distribution rời rạc, xây dựng CDF dưới dạng tổng tích lũy (cumulative sum), sinh U, rồi tìm chỉ số đầu tiên mà tổng tích lũy vượt qua U. Đây chính là cách `sample_categorical` hoạt động ở Lesson 06.

### Rejection Sampling

Khi bạn không thể lấy nghịch đảo của CDF nhưng có thể tính giá trị target PDF sai khác một hằng số, rejection sampling là lựa chọn phù hợp.

```
Target distribution: p(x)  (can evaluate, possibly unnormalized)
Proposal distribution: q(x)  (can sample from)
Bound: M such that p(x) <= M * q(x) for all x

Algorithm:
  1. Sample x ~ q(x)
  2. Sample u ~ Uniform(0, 1)
  3. If u < p(x) / (M * q(x)), accept x
  4. Otherwise, reject and go to step 1

Acceptance rate = 1/M
```

Bound M càng chặt, tỷ lệ chấp nhận (acceptance rate) càng cao. Ở số chiều thấp (1-3), rejection sampling hoạt động tốt. Ở số chiều cao, acceptance rate giảm theo cấp số nhân vì phần lớn "thể tích" của proposal bị từ chối. Đây chính là curse of dimensionality của rejection sampling.

**Ví dụ: lấy mẫu từ một truncated normal.** Dùng một proposal uniform trên khoảng đã bị cắt (truncated). Envelope M chính là giá trị lớn nhất của normal PDF trong khoảng đó.

**Ví dụ: lấy mẫu từ một semicircle.** Đề xuất (propose) uniform trong hình chữ nhật bao quanh. Chấp nhận nếu điểm rơi vào trong nửa hình tròn. Đây cũng chính là cách Monte Carlo tính pi: acceptance rate bằng tỷ lệ diện tích pi/4.

### Importance Sampling

Đôi khi bạn không cần mẫu từ target distribution p(x). Bạn chỉ cần ước lượng một expectation dưới p(x), trong khi lại chỉ có mẫu từ một distribution khác là q(x).

```
Goal: estimate E_p[f(x)] = integral of f(x) * p(x) dx

Rewrite:
  E_p[f(x)] = integral of f(x) * (p(x)/q(x)) * q(x) dx
            = E_q[f(x) * w(x)]

where w(x) = p(x) / q(x)  are the importance weights.

Estimator:
  E_p[f(x)] ~ (1/N) * sum(f(x_i) * w(x_i))    where x_i ~ q(x)
```

Điều này cực kỳ quan trọng trong reinforcement learning. Trong PPO (Proximal Policy Optimization), bạn thu thập trajectory dưới một policy cũ pi_old nhưng lại muốn tối ưu một policy mới pi_new. Importance weight ở đây là pi_new(a|s) / pi_old(a|s). PPO clip (giới hạn) các weight này để ngăn policy mới lệch quá xa so với policy cũ.

Variance của importance sampling estimator phụ thuộc vào mức độ giống nhau giữa q và p. Nếu q khác p quá nhiều, một vài mẫu sẽ nhận weight cực lớn và chi phối toàn bộ ước lượng. Self-normalized importance sampling chia cho tổng các weight để giảm bớt vấn đề này:

```
E_p[f(x)] ~ sum(w_i * f(x_i)) / sum(w_i)
```

### Monte Carlo Estimation

Monte Carlo estimation xấp xỉ tích phân bằng cách lấy trung bình các mẫu ngẫu nhiên. Law of large numbers đảm bảo sự hội tụ.

```
Goal: estimate I = integral of g(x) dx over domain D

Method:
  1. Sample x_1, ..., x_N uniformly from D
  2. I ~ (Volume of D / N) * sum(g(x_i))

Error: O(1 / sqrt(N))   regardless of dimension
```

Tốc độ hội tụ (error rate) không phụ thuộc vào số chiều. Đây là lý do Monte Carlo method thống trị ở các bài toán nhiều chiều, nơi mà tích phân theo lưới (grid-based integration) là bất khả thi.

**Ước lượng pi:**

```
Sample (x, y) uniformly from [-1, 1] x [-1, 1]
Count how many fall inside the unit circle: x^2 + y^2 <= 1
pi ~ 4 * (count inside) / (total count)
```

**Ước lượng expectation:**

```
E[f(X)] ~ (1/N) * sum(f(x_i))    where x_i ~ p(x)

The sample mean converges to the true expectation.
Variance of the estimator = Var(f(X)) / N
```

### Markov Chain Monte Carlo (MCMC): Metropolis-Hastings

MCMC xây dựng một Markov chain có stationary distribution chính là target distribution p(x). Sau đủ số bước, các mẫu từ chain này (một cách xấp xỉ) chính là mẫu từ p(x).

```
Target: p(x)  (known up to a normalizing constant)
Proposal: q(x'|x)  (how to propose the next state given the current state)

Metropolis-Hastings algorithm:
  1. Start at some x_0
  2. For t = 1, 2, ..., T:
     a. Propose x' ~ q(x'|x_t)
     b. Compute acceptance ratio:
        alpha = [p(x') * q(x_t|x')] / [p(x_t) * q(x'|x_t)]
     c. Accept with probability min(1, alpha):
        - If u < alpha (u ~ Uniform(0,1)): x_{t+1} = x'
        - Otherwise: x_{t+1} = x_t
  3. Discard first B samples (burn-in)
  4. Return remaining samples
```

Với các proposal đối xứng (q(x'|x) = q(x|x')), tỷ lệ này rút gọn còn p(x')/p(x). Đây chính là thuật toán Metropolis gốc.

**Vì sao nó hoạt động.** Quy tắc chấp nhận (acceptance rule) đảm bảo detailed balance: xác suất đang ở x rồi chuyển sang x' bằng xác suất đang ở x' rồi chuyển sang x. Detailed balance kéo theo p(x) chính là stationary distribution của chain.

**Những điểm cần lưu ý khi triển khai thực tế:**
- Burn-in: bỏ đi các mẫu đầu tiên trước khi chain đạt đến trạng thái cân bằng
- Thinning: chỉ giữ lại mỗi mẫu thứ k để giảm autocorrelation
- Proposal scale: quá nhỏ thì chain di chuyển chậm (acceptance cao, khám phá chậm); quá lớn thì phần lớn proposal bị từ chối (acceptance thấp, chain "đứng yên tại chỗ")
- Acceptance rate tối ưu cho một Gaussian proposal ở số chiều cao xấp xỉ 0.234

### Gibbs Sampling

Gibbs sampling là một trường hợp đặc biệt của MCMC dành cho các multivariate distribution. Thay vì đề xuất một bước di chuyển trên tất cả các chiều cùng lúc, nó cập nhật từng biến một, dựa trên conditional distribution của biến đó.

```
Target: p(x_1, x_2, ..., x_d)

Algorithm:
  For each iteration t:
    Sample x_1^{t+1} ~ p(x_1 | x_2^t, x_3^t, ..., x_d^t)
    Sample x_2^{t+1} ~ p(x_2 | x_1^{t+1}, x_3^t, ..., x_d^t)
    ...
    Sample x_d^{t+1} ~ p(x_d | x_1^{t+1}, x_2^{t+1}, ..., x_{d-1}^{t+1})
```

Gibbs sampling đòi hỏi bạn phải lấy mẫu được từ mỗi conditional distribution p(x_i | x_{-i}). Với nhiều model, điều này khá đơn giản:
- Bayesian network: các conditional suy ra trực tiếp từ cấu trúc đồ thị
- Gaussian mixture: các conditional là Gaussian
- Ising model: conditional của mỗi spin chỉ phụ thuộc vào các neighbor của nó

Acceptance rate luôn bằng 1 (mọi proposal đều được chấp nhận) vì việc lấy mẫu từ đúng conditional tự động thỏa mãn detailed balance.

**Hạn chế.** Khi các biến tương quan mạnh với nhau, Gibbs sampling "mix" (trộn, hội tụ) chậm vì việc cập nhật từng biến một không thể tạo ra những bước di chuyển lớn theo đường chéo xuyên qua distribution.

### Temperature Sampling (dùng trong LLM)

Language model xuất ra các logit z_1, ..., z_V cho mỗi token trong vocabulary. Softmax chuyển các giá trị này thành xác suất. Temperature scale lại (rescale) các logit trước khi đưa qua softmax:

```
p_i = exp(z_i / T) / sum(exp(z_j / T))

T = 1.0: standard softmax (original distribution)
T -> 0:  argmax (deterministic, always picks highest logit)
T -> inf: uniform (all tokens equally likely)
T < 1.0: sharpens the distribution (more confident, less diverse)
T > 1.0: flattens the distribution (less confident, more diverse)
```

**Vì sao nó hoạt động.** Chia logit cho T < 1 sẽ khuếch đại sự chênh lệch giữa các logit. Nếu z_1 = 2 và z_2 = 1, chia cho T = 0.5 cho ra z_1/T = 4 và z_2/T = 2, khiến khoảng cách càng lớn hơn. Sau softmax, token có logit cao nhất sẽ chiếm một tỷ trọng lớn hơn nhiều.

**Trong thực tế:**
- T = 0.0: greedy decoding, phù hợp nhất cho Q&A dựa trên sự kiện
- T = 0.3-0.7: hơi sáng tạo, phù hợp cho việc sinh code
- T = 0.7-1.0: cân bằng, phù hợp cho hội thoại thông thường
- T = 1.0-1.5: viết sáng tạo, brainstorming
- T > 1.5: ngày càng ngẫu nhiên, hiếm khi hữu ích

Temperature không thay đổi việc token nào có thể xuất hiện. Nó chỉ thay đổi lượng xác suất phân bổ cho mỗi token.

### Top-k Sampling

Top-k sampling giới hạn tập ứng viên chỉ còn k token có xác suất cao nhất, sau đó chuẩn hóa lại (renormalize) và lấy mẫu từ tập đã bị giới hạn đó.

```
Algorithm:
  1. Compute softmax probabilities for all V tokens
  2. Sort tokens by probability (descending)
  3. Keep only the top k tokens
  4. Renormalize: p_i' = p_i / sum(p_j for j in top-k)
  5. Sample from the renormalized distribution

k = 1:  greedy decoding
k = V:  no filtering (standard sampling)
k = 40: typical setting, removes long tail of unlikely tokens
```

Top-k ngăn model chọn phải những token cực kỳ khó xảy ra (lỗi chính tả, vô nghĩa) nằm ở phần đuôi dài (long tail) của vocabulary distribution. Vấn đề: k là một giá trị cố định bất kể ngữ cảnh. Khi model tự tin (một token có xác suất 95%), k = 40 vẫn cho phép 39 lựa chọn thay thế. Khi model không chắc chắn (xác suất trải đều trên 1000 token), k = 40 lại cắt bỏ mất những lựa chọn hợp lý.

### Top-p (Nucleus) Sampling

Top-p sampling điều chỉnh động kích thước tập ứng viên. Thay vì giữ một số lượng token cố định, nó giữ lại tập token nhỏ nhất sao cho tổng xác suất tích lũy vượt qua p.

```
Algorithm:
  1. Compute softmax probabilities for all V tokens
  2. Sort tokens by probability (descending)
  3. Find smallest k such that sum of top-k probabilities >= p
  4. Keep only those k tokens
  5. Renormalize and sample

p = 0.9:  keeps tokens covering 90% of probability mass
p = 1.0:  no filtering
p = 0.1:  very restrictive, nearly greedy
```

Khi model tự tin, nucleus sampling chỉ giữ lại rất ít token (có thể 2-3 token). Khi model không chắc chắn, nó giữ lại nhiều token hơn (có thể 200). Hành vi thích ứng (adaptive) này là lý do vì sao nucleus sampling nhìn chung cho ra văn bản tốt hơn top-k.

**Các cách kết hợp phổ biến:**
- Temperature 0.7 + top-p 0.9: một thiết lập tốt cho mục đích tổng quát
- Temperature 0.0 (greedy): tốt nhất cho các tác vụ cần tính deterministic
- Temperature 1.0 + top-k 50: thiết lập gốc trong paper của Fan et al. (2018)

Top-k và top-p có thể kết hợp với nhau. Áp dụng top-k trước, rồi mới áp dụng top-p trên tập còn lại.

### Reparameterization Trick (dùng trong VAE)

Variational autoencoder (VAE) học bằng cách encode input thành một distribution trong latent space, lấy mẫu từ distribution đó, rồi decode mẫu ngược trở lại. Vấn đề: bạn không thể backpropagate xuyên qua một phép toán sampling.

```
Standard sampling (not differentiable):
  z ~ N(mu, sigma^2)

  The randomness blocks gradient flow.
  d/d_mu [sample from N(mu, sigma^2)] = ???
```

Reparameterization trick tách phần ngẫu nhiên ra khỏi các tham số:

```
Reparameterized sampling:
  epsilon ~ N(0, 1)          (fixed random noise, no parameters)
  z = mu + sigma * epsilon   (deterministic function of parameters)

  Now z is a deterministic, differentiable function of mu and sigma.
  d(z)/d(mu) = 1
  d(z)/d(sigma) = epsilon

  Gradients flow through mu and sigma.
```

Cách này hoạt động được vì N(mu, sigma^2) có cùng distribution với mu + sigma * N(0, 1). Ý tưởng mấu chốt: chuyển tính ngẫu nhiên sang một nguồn không phụ thuộc tham số (epsilon), rồi biểu diễn mẫu như một phép biến đổi differentiable (khả vi) của các tham số.

**Trong training loop của VAE:**
1. Encoder xuất ra mu và log(sigma^2) cho mỗi input
2. Lấy mẫu epsilon ~ N(0, 1)
3. Tính z = mu + sigma * epsilon
4. Decode z để tái tạo lại input
5. Backpropagate xuyên qua các bước 4, 3, 2, 1 (khả thi vì bước 3 là differentiable)

Nếu không có reparameterization trick, VAE không thể được train bằng backpropagation tiêu chuẩn. Chỉ riêng ý tưởng này đã biến VAE thành khả thi trong thực tế.

### Gumbel-Softmax (Differentiable Categorical Sampling)

Reparameterization trick chỉ hoạt động với các continuous distribution (Gaussian). Với categorical distribution rời rạc, ta cần một cách tiếp cận khác. Gumbel-Softmax cung cấp một xấp xỉ differentiable cho categorical sampling.

**Gumbel-Max trick (không differentiable):**

```
To sample from a categorical distribution with log-probabilities log(p_1), ..., log(p_k):
  1. Sample g_i ~ Gumbel(0, 1) for each category
     (g = -log(-log(u)), where u ~ Uniform(0, 1))
  2. Return argmax(log(p_i) + g_i)

This produces exact categorical samples.
```

**Gumbel-Softmax (xấp xỉ differentiable):**

```
Replace the hard argmax with a soft softmax:
  y_i = exp((log(p_i) + g_i) / tau) / sum(exp((log(p_j) + g_j) / tau))

tau (temperature) controls the approximation:
  tau -> 0:  approaches a one-hot vector (hard categorical)
  tau -> inf: approaches uniform (1/k, 1/k, ..., 1/k)
  tau = 1.0: soft approximation
```

Gumbel-Softmax tạo ra một continuous relaxation (nới lỏng liên tục) của một mẫu rời rạc. Output là một vector xác suất (soft one-hot) thay vì một hard one-hot. Gradient chảy xuyên qua softmax bình thường. Trong forward pass lúc training, bạn có thể dùng "straight-through" estimator: dùng hard argmax cho forward pass nhưng dùng gradient soft của Gumbel-Softmax cho backward pass.

**Ứng dụng:**
- Discrete latent variable trong VAE
- Neural architecture search (chọn các operation rời rạc)
- Cơ chế hard attention
- Reinforcement learning với các action rời rạc

### Stratified Sampling

Monte Carlo sampling tiêu chuẩn có thể để lại những khoảng trống trong sample space do may rủi. Stratified sampling ép buộc độ phủ đều bằng cách chia không gian thành các "tầng" (strata) rồi lấy mẫu từ mỗi tầng.

```
Standard Monte Carlo:
  Sample N points uniformly from [0, 1]
  Some regions may have clusters, others gaps

Stratified sampling:
  Divide [0, 1] into N equal strata: [0, 1/N), [1/N, 2/N), ..., [(N-1)/N, 1)
  Sample one point uniformly within each stratum
  x_i = (i + u_i) / N   where u_i ~ Uniform(0, 1),  i = 0, ..., N-1
```

Stratified sampling luôn có variance thấp hơn hoặc bằng so với Monte Carlo tiêu chuẩn:

```
Var(stratified) <= Var(standard Monte Carlo)

The improvement is largest when f(x) varies smoothly.
For piecewise-constant functions, stratified sampling is exact.
```

**Ứng dụng:**
- Tích phân số (numerical integration, quasi-Monte Carlo)
- Chia tập training data (đảm bảo cân bằng class trong mỗi fold)
- Importance sampling kết hợp stratification (dùng cả hai kỹ thuật cùng lúc)
- NeRF (Neural Radiance Fields) dùng stratified sampling dọc theo các camera ray

### Liên hệ với Diffusion Models

Diffusion model sinh ảnh thông qua một quá trình sampling. Forward process thêm Gaussian noise vào một ảnh qua T bước cho đến khi nó trở thành noise thuần túy. Reverse process học cách khử nhiễu (denoise), khôi phục lại ảnh gốc từng bước một.

```
Forward process (known):
  x_t = sqrt(alpha_t) * x_{t-1} + sqrt(1 - alpha_t) * epsilon
  where epsilon ~ N(0, I)

  After T steps: x_T ~ N(0, I)  (pure noise)

Reverse process (learned):
  x_{t-1} = (1/sqrt(alpha_t)) * (x_t - (1 - alpha_t)/sqrt(1 - alpha_bar_t) * epsilon_theta(x_t, t)) + sigma_t * z
  where z ~ N(0, I)

  Each denoising step is a sampling step.
```

Mối liên hệ với các phương pháp trong bài học này:
- Mỗi bước denoising dùng reparameterization trick (lấy mẫu noise, áp dụng một phép biến đổi deterministic)
- Noise schedule {alpha_t} kiểm soát một dạng temperature annealing (giảm dần temperature theo thời gian)
- Việc training dùng Monte Carlo estimation để xấp xỉ ELBO (evidence lower bound)
- Ancestral sampling trong diffusion model chính là một Markov chain (mỗi bước chỉ phụ thuộc vào trạng thái hiện tại)

Toàn bộ quá trình sinh ảnh chính là sampling lặp lại (iterative): bắt đầu từ noise, và ở mỗi bước, lấy mẫu một phiên bản bớt nhiễu hơn một chút, có điều kiện theo denoising model đã học.

```figure
monte-carlo-pi
```

## Build It

### Step 1: Uniform and inverse CDF sampling

```python
import math
import random

def sample_uniform(a, b):
    return a + (b - a) * random.random()

def sample_exponential_inverse_cdf(lam):
    u = random.random()
    return -math.log(u) / lam
```

Sinh 10.000 mẫu exponential và kiểm chứng mean bằng 1/lambda.

### Step 2: Rejection sampling

```python
def rejection_sample(target_pdf, proposal_sample, proposal_pdf, M):
    while True:
        x = proposal_sample()
        u = random.random()
        if u < target_pdf(x) / (M * proposal_pdf(x)):
            return x
```

Dùng rejection sampling để lấy mẫu từ một truncated normal distribution. Kiểm chứng hình dạng bằng cách vẽ histogram của các mẫu.

### Step 3: Importance sampling

```python
def importance_sampling_estimate(f, target_pdf, proposal_pdf, proposal_sample, n):
    total = 0
    for _ in range(n):
        x = proposal_sample()
        w = target_pdf(x) / proposal_pdf(x)
        total += f(x) * w
    return total / n
```

Ước lượng E[X^2] dưới một normal distribution bằng một proposal uniform. So sánh với đáp số đã biết (mu^2 + sigma^2).

### Step 4: Monte Carlo estimation of pi

```python
def monte_carlo_pi(n):
    inside = 0
    for _ in range(n):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        if x*x + y*y <= 1:
            inside += 1
    return 4 * inside / n
```

### Step 5: Metropolis-Hastings MCMC

```python
def metropolis_hastings(target_log_pdf, proposal_sample, proposal_log_pdf, x0, n_samples, burn_in):
    samples = []
    x = x0
    for i in range(n_samples + burn_in):
        x_new = proposal_sample(x)
        log_alpha = (target_log_pdf(x_new) + proposal_log_pdf(x, x_new)
                     - target_log_pdf(x) - proposal_log_pdf(x_new, x))
        if math.log(random.random()) < log_alpha:
            x = x_new
        if i >= burn_in:
            samples.append(x)
    return samples
```

Lấy mẫu từ một bimodal distribution (mixture của hai Gaussian). Trực quan hóa quỹ đạo (trajectory) của chain.

### Step 6: Gibbs sampling

```python
def gibbs_sampling_2d(conditional_x_given_y, conditional_y_given_x, x0, y0, n_samples, burn_in):
    x, y = x0, y0
    samples = []
    for i in range(n_samples + burn_in):
        x = conditional_x_given_y(y)
        y = conditional_y_given_x(x)
        if i >= burn_in:
            samples.append((x, y))
    return samples
```

### Step 7: Temperature sampling

```python
def softmax(logits):
    max_l = max(logits)
    exps = [math.exp(z - max_l) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def temperature_sample(logits, temperature):
    scaled = [z / temperature for z in logits]
    probs = softmax(scaled)
    return sample_from_probs(probs)
```

Cho thấy temperature làm thay đổi output distribution như thế nào đối với một tập logit của token.

### Step 8: Top-k and top-p sampling

```python
def top_k_sample(logits, k):
    indexed = sorted(enumerate(logits), key=lambda x: -x[1])
    top = indexed[:k]
    top_logits = [l for _, l in top]
    probs = softmax(top_logits)
    idx = sample_from_probs(probs)
    return top[idx][0]

def top_p_sample(logits, p):
    probs = softmax(logits)
    indexed = sorted(enumerate(probs), key=lambda x: -x[1])
    cumsum = 0
    selected = []
    for token_idx, prob in indexed:
        cumsum += prob
        selected.append((token_idx, prob))
        if cumsum >= p:
            break
    sel_probs = [pr for _, pr in selected]
    total = sum(sel_probs)
    sel_probs = [pr / total for pr in sel_probs]
    idx = sample_from_probs(sel_probs)
    return selected[idx][0]
```

### Step 9: Reparameterization trick

```python
def reparam_sample(mu, sigma):
    epsilon = random.gauss(0, 1)
    return mu + sigma * epsilon

def reparam_gradient(mu, sigma, epsilon):
    dz_dmu = 1.0
    dz_dsigma = epsilon
    return dz_dmu, dz_dsigma
```

Chứng minh rằng gradient chảy xuyên qua mẫu đã reparameterize nhưng không chảy qua sampling trực tiếp.

### Step 10: Gumbel-Softmax

```python
def gumbel_sample():
    u = random.random()
    return -math.log(-math.log(u))

def gumbel_softmax(logits, temperature):
    gumbels = [math.log(p) + gumbel_sample() for p in logits]
    return softmax([g / temperature for g in gumbels])
```

Cho thấy việc giảm temperature khiến output tiến gần đến một one-hot vector như thế nào.

Bản triển khai đầy đủ cùng mọi hình trực quan nằm trong `code/sampling.py`.

## Use It

Với NumPy và SciPy, các phiên bản production:

```python
import numpy as np

rng = np.random.default_rng(42)

exponential_samples = rng.exponential(scale=2.0, size=10000)
print(f"Exponential mean: {exponential_samples.mean():.4f} (expected 2.0)")

from scipy import stats
normal = stats.norm(loc=0, scale=1)
print(f"CDF at 1.96: {normal.cdf(1.96):.4f}")
print(f"Inverse CDF at 0.975: {normal.ppf(0.975):.4f}")

logits = np.array([2.0, 1.0, 0.5, 0.1, -1.0])
temperature = 0.7
scaled = logits / temperature
probs = np.exp(scaled - scaled.max()) / np.exp(scaled - scaled.max()).sum()
token = rng.choice(len(logits), p=probs)
print(f"Sampled token index: {token}")
```

Để chạy MCMC ở quy mô lớn, hãy dùng các thư viện chuyên dụng:
- PyMC: mô hình hóa Bayesian đầy đủ với NUTS (adaptive HMC)
- emcee: ensemble MCMC sampler
- NumPyro/JAX: MCMC tăng tốc bằng GPU

Bạn đã tự tay xây dựng những thứ này. Giờ bạn đã hiểu rõ các lệnh gọi thư viện đó thực chất đang làm gì.

## Exercises

1. Triển khai inverse CDF sampling cho Cauchy distribution. CDF là F(x) = 0.5 + arctan(x)/pi. Sinh 10.000 mẫu và vẽ histogram so với PDF thật. Để ý phần đuôi nặng (heavy tail, các giá trị cực đoan nằm xa tâm).

2. Dùng rejection sampling để sinh mẫu từ một Beta(2, 5) distribution bằng một Uniform(0, 1) proposal. Vẽ các mẫu được chấp nhận so với Beta PDF thật. Acceptance rate lý thuyết là bao nhiêu?

3. Ước lượng tích phân của sin(x) từ 0 đến pi bằng Monte Carlo với 1.000, 10.000, và 100.000 mẫu. So sánh sai số ở mỗi mức. Kiểm chứng rằng sai số scale theo O(1/sqrt(N)).

4. Triển khai Metropolis-Hastings để lấy mẫu từ một 2D distribution p(x, y) tỷ lệ với exp(-(x^2 * y^2 + x^2 + y^2 - 8*x - 8*y) / 2). Vẽ các mẫu và quỹ đạo của chain. Thử nghiệm với các proposal standard deviation khác nhau.

5. Xây dựng một demo sinh văn bản hoàn chỉnh: cho một vocabulary gồm 10 từ với các logit, sinh các chuỗi 20 token bằng (a) greedy, (b) temperature=0.7, (c) top-k=3, (d) top-p=0.9. So sánh độ đa dạng của output qua 5 lần chạy.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Sampling | "Lấy các giá trị ngẫu nhiên" | Sinh ra các giá trị theo một probability distribution. Cơ chế đứng sau mọi generative AI |
| Uniform distribution | "Mọi thứ đều có khả năng như nhau" | Mọi giá trị trong [a, b] đều có mật độ xác suất bằng nhau 1/(b-a). Điểm khởi đầu cho mọi phương pháp sampling |
| Inverse CDF | "Phép biến đổi xác suất" | F_inverse(U) chuyển một mẫu uniform thành một mẫu từ bất kỳ distribution nào có CDF đã biết. Chính xác và hiệu quả |
| Rejection sampling | "Đề xuất rồi chấp nhận/từ chối" | Sinh mẫu từ một proposal đơn giản, chấp nhận với xác suất tỷ lệ với tỷ số target/proposal. Chính xác nhưng lãng phí mẫu |
| Importance sampling | "Gán lại trọng số cho mẫu" | Ước lượng expectation dưới p(x) bằng cách dùng mẫu từ q(x), gán trọng số mỗi mẫu bằng p(x)/q(x). Cốt lõi của PPO trong RL |
| Monte Carlo | "Lấy trung bình các mẫu ngẫu nhiên" | Xấp xỉ tích phân bằng trung bình mẫu. Sai số O(1/sqrt(N)) bất kể số chiều |
| MCMC | "Random walk hội tụ dần" | Xây dựng một Markov chain có stationary distribution chính là target. Metropolis-Hastings là thuật toán nền tảng |
| Metropolis-Hastings | "Chấp nhận đi lên, đôi khi cả đi xuống" | Đề xuất các bước di chuyển, chấp nhận dựa trên tỷ số mật độ. Detailed balance đảm bảo hội tụ về target distribution |
| Gibbs sampling | "Từng biến một" | Cập nhật mỗi biến từ conditional distribution của nó, giữ nguyên các biến còn lại. Acceptance rate 100% |
| Temperature | "Nút vặn độ tự tin" | Chia logit cho T trước softmax. T<1 làm sắc nét hơn (tự tin hơn), T>1 làm phẳng hơn (đa dạng hơn) |
| Top-k sampling | "Chỉ giữ k lựa chọn tốt nhất" | Đưa về 0 mọi token trừ k token có xác suất cao nhất, chuẩn hóa lại, lấy mẫu. Kích thước tập ứng viên cố định |
| Nucleus sampling (top-p) | "Chỉ giữ những lựa chọn khả dĩ" | Giữ tập token nhỏ nhất có tổng xác suất tích lũy vượt qua p. Kích thước tập ứng viên thích ứng (adaptive) |
| Reparameterization trick | "Đưa tính ngẫu nhiên ra ngoài" | Viết z = mu + sigma * epsilon với epsilon ~ N(0,1). Khiến sampling trở nên differentiable. Thiết yếu cho việc training VAE |
| Gumbel-Softmax | "Categorical sampling kiểu mềm" | Xấp xỉ differentiable cho categorical sampling, dùng Gumbel noise cộng với softmax có temperature |
| Stratified sampling | "Ép buộc độ phủ đều" | Chia sample space thành các strata, lấy mẫu từ mỗi strata. Luôn có variance thấp hơn Monte Carlo thông thường |
| Burn-in | "Giai đoạn khởi động" | Các mẫu MCMC ban đầu bị bỏ đi trước khi chain đạt đến stationary distribution |
| Detailed balance | "Điều kiện khả nghịch" | p(x) * T(x->y) = p(y) * T(y->x). Điều kiện đủ để p là stationary distribution của một Markov chain |
| Diffusion sampling | "Khử nhiễu lặp lại" | Sinh dữ liệu bằng cách bắt đầu từ noise rồi áp dụng các bước denoising đã học. Mỗi bước là một phép sampling có điều kiện |

## Further Reading

- [Holbrook (2023): The Metropolis-Hastings Algorithm](https://arxiv.org/abs/2304.07010) - tutorial chi tiết về nền tảng của MCMC
- [Jang, Gu, Poole (2017): Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144) - paper gốc về Gumbel-Softmax
- [Holtzman et al. (2020): The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) - paper về nucleus (top-p) sampling
- [Kingma & Welling (2014): Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) - paper VAE giới thiệu reparameterization trick
- [Ho, Jain, Abbeel (2020): Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) - DDPM, liên hệ sampling với việc sinh ảnh
