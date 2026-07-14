# Probability and Distributions

> Probability là ngôn ngữ mà AI dùng để diễn đạt sự bất định (uncertainty).

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-04
**Time:** ~75 phút

## Learning Objectives

- Tự tay xây dựng PMF và PDF cho các phân phối Bernoulli, categorical, Poisson, uniform và normal
- Tính expected value, variance, và dùng Central Limit Theorem để giải thích tại sao phân phối Gaussian xuất hiện khắp nơi
- Xây dựng hàm softmax và log-softmax với mẹo ổn định số học (trừ đi max logit)
- Tính cross-entropy loss từ logits và liên hệ nó với negative log-likelihood

## The Problem

Một classifier trả về `[0.03, 0.91, 0.06]`. Một language model chọn từ tiếp theo trong số 50,000 ứng viên. Một diffusion model tạo ảnh bằng cách sample từ các phân phối đã học. Tất cả những điều này đều là probability đang hoạt động.

Mọi dự đoán mà một model đưa ra đều là một probability distribution. Mọi loss function đo khoảng cách giữa phân phối dự đoán và phân phối thật. Mọi bước training đều điều chỉnh tham số để một phân phối trông giống phân phối kia hơn. Nếu không hiểu probability, bạn không thể đọc nổi một bài paper ML nào, không debug nổi một model nào, và không hiểu tại sao training loss của mình lại ra NaN.

## The Concept

### Events, Sample Spaces, and Probability

Sample space S là tập hợp tất cả các kết quả (outcome) có thể xảy ra. Một event là một tập con của sample space. Probability ánh xạ các event thành các số nằm giữa 0 và 1.

```
Coin flip:
  S = {H, T}
  P(H) = 0.5,  P(T) = 0.5

Single die roll:
  S = {1, 2, 3, 4, 5, 6}
  P(even) = P({2, 4, 6}) = 3/6 = 0.5
```

Ba tiên đề (axiom) định nghĩa toàn bộ probability:
1. P(A) >= 0 với mọi event A
2. P(S) = 1 (luôn có điều gì đó xảy ra)
3. P(A or B) = P(A) + P(B) khi A và B không thể cùng xảy ra

Mọi thứ khác (định lý Bayes, expectation, các phân phối) đều suy ra từ ba quy tắc này.

### Conditional Probability and Independence

P(A|B) là xác suất xảy ra A với điều kiện B đã xảy ra.

```
P(A|B) = P(A and B) / P(B)

Example: deck of cards
  P(King | Face card) = P(King and Face card) / P(Face card)
                      = (4/52) / (12/52)
                      = 4/12 = 1/3
```

Hai event là independent (độc lập) khi biết cái này không cho bạn biết thêm gì về cái kia:

```
Independent:   P(A|B) = P(A)
Equivalent to: P(A and B) = P(A) * P(B)
```

Tung đồng xu là các event independent. Rút bài không hoàn lại (without replacement) thì không.

### Probability Mass Functions vs Probability Density Functions

Các biến ngẫu nhiên rời rạc (discrete random variable) có một probability mass function (PMF). Mỗi outcome có một xác suất cụ thể mà bạn có thể đọc trực tiếp.

```
PMF: P(X = k)

Fair die:
  P(X = 1) = 1/6
  P(X = 2) = 1/6
  ...
  P(X = 6) = 1/6

  Sum of all probabilities = 1
```

Các biến ngẫu nhiên liên tục (continuous random variable) có một probability density function (PDF). Density tại một điểm duy nhất không phải là một probability. Probability có được từ việc lấy tích phân density trên một khoảng.

```
PDF: f(x)

P(a <= X <= b) = integral of f(x) from a to b

f(x) can be greater than 1 (density, not probability)
integral from -inf to +inf of f(x) dx = 1
```

Sự khác biệt này quan trọng trong ML. Output của classification là PMF (lựa chọn rời rạc). Latent space của VAE dùng PDF (liên tục).

### Common Distributions

**Bernoulli:** một lần thử, hai outcome. Mô hình hóa binary classification.

```
P(X = 1) = p
P(X = 0) = 1 - p
Mean = p,  Variance = p(1-p)
```

**Categorical:** một lần thử, k outcome. Mô hình hóa multi-class classification (output của softmax).

```
P(X = i) = p_i,  where sum of p_i = 1
Example: P(cat) = 0.7,  P(dog) = 0.2,  P(bird) = 0.1
```

**Uniform:** mọi outcome có khả năng xảy ra như nhau. Dùng cho random initialization.

```
Discrete: P(X = k) = 1/n for k in {1, ..., n}
Continuous: f(x) = 1/(b-a) for x in [a, b]
```

**Normal (Gaussian):** đường cong hình chuông (bell curve). Được tham số hóa bởi mean (mu) và variance (sigma^2).

```
f(x) = (1 / sqrt(2*pi*sigma^2)) * exp(-(x - mu)^2 / (2*sigma^2))

Standard normal: mu = 0, sigma = 1
  68% of data within 1 sigma
  95% within 2 sigma
  99.7% within 3 sigma
```

**Poisson:** đếm số lần xảy ra của các sự kiện hiếm trong một khoảng cố định. Mô hình hóa tần suất sự kiện (event rate).

```
P(X = k) = (lambda^k * e^(-lambda)) / k!
Mean = lambda,  Variance = lambda
```

### Expected Value and Variance

Expected value là trung bình có trọng số (weighted average) của các outcome.

```
Discrete:   E[X] = sum of x_i * P(X = x_i)
Continuous: E[X] = integral of x * f(x) dx
```

Variance đo độ phân tán (spread) quanh mean.

```
Var(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2
Standard deviation = sqrt(Var(X))
```

Trong ML, expected value xuất hiện dưới dạng loss function (trung bình loss trên toàn bộ data distribution). Variance cho bạn biết về độ ổn định của model. Variance cao trong gradient nghĩa là training bị nhiễu (noisy).

### Joint and Marginal Distributions

Một joint distribution P(X, Y) mô tả hai biến ngẫu nhiên cùng lúc.

Ví dụ joint PMF (X = thời tiết, Y = mang ô):

| | Y=0 (no umbrella) | Y=1 (umbrella) | Marginal P(X) |
|---|---|---|---|
| X=0 (sun) | 0.40 | 0.10 | P(X=0) = 0.50 |
| X=1 (rain) | 0.05 | 0.45 | P(X=1) = 0.50 |
| **Marginal P(Y)** | P(Y=0) = 0.45 | P(Y=1) = 0.55 | 1.00 |

Marginal distribution có được bằng cách cộng dồn (sum out) biến còn lại:

```
P(X = x) = sum over all y of P(X = x, Y = y)
```

Tổng theo hàng và tổng theo cột trong bảng trên chính là các marginal.

### Why the Normal Distribution Shows Up Everywhere

Central Limit Theorem: tổng (hoặc trung bình) của nhiều biến ngẫu nhiên independent sẽ hội tụ về một normal distribution, bất kể phân phối gốc là gì.

```
Roll 1 die:  uniform distribution (flat)
Average of 2 dice:  triangular (peaked)
Average of 30 dice: nearly perfect bell curve

This works for ANY starting distribution.
```

Đây là lý do tại sao:
- Sai số đo lường (measurement error) xấp xỉ normal (do nhiều nguồn nhỏ, độc lập cộng lại)
- Việc khởi tạo weight trong neural network dùng normal distribution
- Nhiễu gradient trong SGD xấp xỉ normal (tổng của nhiều sample gradient)
- Normal distribution là phân phối có entropy tối đa (maximum entropy) ứng với một mean và variance cho trước

### Log Probabilities

Xác suất thô (raw probability) gây ra vấn đề số học. Nhân nhiều xác suất nhỏ với nhau rất nhanh sẽ underflow về 0.

```
P(sentence) = P(word1) * P(word2) * ... * P(word_n)
            = 0.01 * 0.003 * 0.02 * ...
            -> 0.0 (underflow after ~30 terms)
```

Log probability khắc phục điều này. Phép nhân trở thành phép cộng.

```
log P(sentence) = log P(word1) + log P(word2) + ... + log P(word_n)
                = -4.6 + -5.8 + -3.9 + ...
                -> finite number (no underflow)
```

Các quy tắc:
- log(a * b) = log(a) + log(b)
- log probability luôn <= 0 (vì 0 < P <= 1)
- Càng âm nghĩa là càng ít khả năng xảy ra
- Cross-entropy loss chính là negative log probability của class đúng

### Softmax as a Probability Distribution

Neural network xuất ra các điểm số thô (logits). Softmax chuyển chúng thành một probability distribution hợp lệ.

```
softmax(z_i) = exp(z_i) / sum(exp(z_j) for all j)

Properties:
  - All outputs are in (0, 1)
  - All outputs sum to 1
  - Preserves relative ordering of inputs
  - exp() amplifies differences between logits
```

Mẹo softmax (softmax trick): trừ đi max logit trước khi lấy exponent để tránh overflow.

```
z = [100, 101, 102]
exp(102) = overflow

z_shifted = z - max(z) = [-2, -1, 0]
exp(0) = 1  (safe)

Same result, no overflow.
```

Log-softmax kết hợp softmax và log để ổn định số học. PyTorch dùng cách này bên trong cho cross-entropy loss.

### Sampling

Sampling nghĩa là rút các giá trị ngẫu nhiên từ một distribution. Trong ML:
- Dropout sample ngẫu nhiên xem neuron nào bị đưa về 0
- Data augmentation sample các phép biến đổi ngẫu nhiên
- Language model sample từ tiếp theo từ phân phối đã dự đoán
- Diffusion model sample nhiễu rồi khử nhiễu (denoise) dần dần

Sampling từ các phân phối bất kỳ đòi hỏi các kỹ thuật như inverse transform sampling, rejection sampling, hoặc reparameterization trick (dùng trong VAE).

```figure
gaussian-pdf
```

## Build It

### Step 1: Probability basics

```python
import math
import random

def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

def combinations(n, k):
    return factorial(n) // (factorial(k) * factorial(n - k))

def conditional_probability(p_a_and_b, p_b):
    return p_a_and_b / p_b

p_king_given_face = conditional_probability(4/52, 12/52)
print(f"P(King | Face card) = {p_king_given_face:.4f}")
```

### Step 2: PMF and PDF from scratch

```python
def bernoulli_pmf(k, p):
    return p if k == 1 else (1 - p)

def categorical_pmf(k, probs):
    return probs[k]

def poisson_pmf(k, lam):
    return (lam ** k) * math.exp(-lam) / factorial(k)

def uniform_pdf(x, a, b):
    if a <= x <= b:
        return 1.0 / (b - a)
    return 0.0

def normal_pdf(x, mu, sigma):
    coeff = 1.0 / (sigma * math.sqrt(2 * math.pi))
    exponent = -0.5 * ((x - mu) / sigma) ** 2
    return coeff * math.exp(exponent)
```

### Step 3: Expected value and variance

```python
def expected_value(values, probabilities):
    return sum(v * p for v, p in zip(values, probabilities))

def variance(values, probabilities):
    mu = expected_value(values, probabilities)
    return sum(p * (v - mu) ** 2 for v, p in zip(values, probabilities))

die_values = [1, 2, 3, 4, 5, 6]
die_probs = [1/6] * 6
mu = expected_value(die_values, die_probs)
var = variance(die_values, die_probs)
print(f"Die: E[X] = {mu:.4f}, Var(X) = {var:.4f}, SD = {var**0.5:.4f}")
```

### Step 4: Sampling from distributions

```python
def sample_bernoulli(p, n=1):
    return [1 if random.random() < p else 0 for _ in range(n)]

def sample_categorical(probs, n=1):
    cumulative = []
    total = 0
    for p in probs:
        total += p
        cumulative.append(total)
    samples = []
    for _ in range(n):
        r = random.random()
        for i, c in enumerate(cumulative):
            if r <= c:
                samples.append(i)
                break
    return samples

def sample_normal_box_muller(mu, sigma, n=1):
    samples = []
    for _ in range(n):
        u1 = random.random()
        u2 = random.random()
        z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        samples.append(mu + sigma * z)
    return samples
```

### Step 5: Softmax and log probabilities

```python
def softmax(logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    exps = [math.exp(z) for z in shifted]
    total = sum(exps)
    return [e / total for e in exps]

def log_softmax(logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    log_sum_exp = max_logit + math.log(sum(math.exp(z) for z in shifted))
    return [z - log_sum_exp for z in logits]

def cross_entropy_loss(logits, target_index):
    log_probs = log_softmax(logits)
    return -log_probs[target_index]
```

### Step 6: Central Limit Theorem demonstration

```python
def demonstrate_clt(dist_fn, n_samples, n_averages):
    averages = []
    for _ in range(n_averages):
        samples = [dist_fn() for _ in range(n_samples)]
        averages.append(sum(samples) / len(samples))
    return averages
```

### Step 7: Visualization

```python
import matplotlib.pyplot as plt

xs = [mu + sigma * (i - 500) / 100 for i in range(1001)]
ys = [normal_pdf(x, mu, sigma) for x, mu, sigma in ...]
plt.plot(xs, ys)
```

Toàn bộ implementation kèm mọi hình vẽ nằm trong `code/probability.py`.

## Use It

Với NumPy và SciPy, tất cả những gì ở trên chỉ gọn trong một dòng:

```python
import numpy as np
from scipy import stats

normal = stats.norm(loc=0, scale=1)
samples = normal.rvs(size=10000)
print(f"Mean: {np.mean(samples):.4f}, Std: {np.std(samples):.4f}")
print(f"P(X < 1.96) = {normal.cdf(1.96):.4f}")

logits = np.array([2.0, 1.0, 0.1])
from scipy.special import softmax, log_softmax
probs = softmax(logits)
log_probs = log_softmax(logits)
print(f"Softmax: {probs}")
print(f"Log-softmax: {log_probs}")
```

Bạn đã tự tay xây dựng những thứ này. Giờ bạn đã biết các lệnh thư viện thực sự đang làm gì bên trong.

## Exercises

1. Cài đặt inverse transform sampling cho exponential distribution. Kiểm chứng bằng cách sample 10,000 giá trị và so sánh histogram với PDF thật.

2. Xây dựng một bảng joint distribution cho hai con xúc xắc bị gian lận (loaded dice). Tính các marginal distribution và kiểm tra xem hai con xúc xắc có independent hay không.

3. Tính cross-entropy loss cho một classifier 5 lớp xuất ra logits `[2.0, 0.5, -1.0, 3.0, 0.1]` khi class đúng là index 3. Sau đó kiểm chứng đáp án bằng `nn.CrossEntropyLoss` của PyTorch.

4. Viết một hàm nhận vào danh sách log probability và trả về chuỗi có khả năng xảy ra cao nhất, tổng log probability, và probability thô tương đương. Kiểm thử với một câu 50 từ, mỗi từ có probability 0.01.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Sample space | "Tất cả các khả năng" | Tập S gồm mọi outcome có thể xảy ra của một phép thử (experiment) |
| PMF | "Hàm xác suất" | Một hàm cho ra xác suất chính xác của mỗi outcome rời rạc, tổng lại bằng 1 |
| PDF | "Đường cong xác suất" | Một hàm density cho biến liên tục. Lấy tích phân trên một khoảng để ra probability |
| Conditional probability | "Xác suất khi biết trước điều gì đó" | P(A\|B) = P(A and B) / P(B). Nền tảng của tư duy Bayesian và định lý Bayes |
| Independence | "Chúng không ảnh hưởng lẫn nhau" | P(A and B) = P(A) * P(B). Biết event này không cho biết thêm gì về event kia |
| Expected value | "Giá trị trung bình" | Tổng có trọng số xác suất của mọi outcome. Loss function chính là một expected value |
| Variance | "Độ phân tán ra sao" | Bình phương độ lệch kỳ vọng so với mean. Variance cao nghĩa là ước lượng nhiễu, không ổn định |
| Normal distribution | "Đường cong hình chuông" | f(x) = (1/sqrt(2*pi*sigma^2)) * exp(-(x-mu)^2/(2*sigma^2)). Xuất hiện khắp nơi nhờ CLT |
| Central Limit Theorem | "Trung bình sẽ thành normal" | Mean của nhiều sample độc lập hội tụ về normal distribution bất kể nguồn gốc phân phối |
| Joint distribution | "Hai biến cùng lúc" | P(X, Y) mô tả xác suất của mọi tổ hợp outcome giữa X và Y |
| Marginal distribution | "Cộng dồn biến còn lại" | P(X) = sum_y P(X, Y). Khôi phục phân phối của một biến từ joint distribution |
| Log probability | "Log của xác suất" | log P(x). Biến phép nhân thành phép cộng, tránh underflow số học trong chuỗi dài |
| Softmax | "Biến điểm số thành xác suất" | softmax(z_i) = exp(z_i) / sum(exp(z_j)). Ánh xạ logits (giá trị thực) thành một probability distribution hợp lệ |
| Cross-entropy | "Hàm loss" | -sum(p_true * log(p_predicted)). Đo mức khác biệt giữa hai distribution. Càng thấp càng tốt |
| Logits | "Output thô của model" | Điểm số chưa chuẩn hóa trước khi qua softmax. Đặt tên theo hàm logistic |
| Sampling | "Rút giá trị ngẫu nhiên" | Sinh ra các giá trị theo một probability distribution. Cách mà model tạo ra output |

## Further Reading

- [3Blue1Brown: But what is the Central Limit Theorem?](https://www.youtube.com/watch?v=zeJD6dqJ5lo) - chứng minh trực quan tại sao trung bình lại trở thành normal
- [Stanford CS229 Probability Review](https://cs229.stanford.edu/section/cs229-prob.pdf) - tài liệu tham khảo súc tích bao quát mọi thứ ở đây và hơn thế nữa
- [The Log-Sum-Exp Trick](https://gregorygundersen.com/blog/2020/02/09/log-sum-exp/) - tại sao ổn định số học lại quan trọng và cách đạt được nó
