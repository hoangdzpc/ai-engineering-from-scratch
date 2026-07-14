# Information Theory (Lý thuyết Thông tin)

> Information theory đo lường độ bất ngờ. Loss function được xây trên nền tảng đó.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lesson 06 (Probability)
**Time:** ~60 phút

## Learning Objectives

- Tính entropy, cross-entropy, và KL divergence từ đầu và giải thích mối quan hệ giữa chúng
- Suy ra tại sao việc tối thiểu hóa cross-entropy loss tương đương với tối đa hóa log-likelihood
- Tính mutual information giữa các feature và target để xếp hạng độ quan trọng của feature
- Giải thích perplexity như kích thước vocabulary hiệu dụng mà một language model chọn từ đó

## The Problem

Bạn gọi `CrossEntropyLoss()` trong mọi classification model bạn train. Bạn thấy "perplexity" trong mọi bài paper về language model. Bạn đọc về KL divergence trong VAE, distillation, và RLHF. Đây không phải là những khái niệm rời rạc. Chúng đều là cùng một ý tưởng, chỉ khoác lớp áo khác nhau.

Information theory cho bạn ngôn ngữ để suy luận về uncertainty (độ bất định), compression (nén dữ liệu), và prediction (dự đoán). Claude Shannon phát minh ra nó năm 1948 để giải quyết các bài toán truyền thông. Hóa ra, việc train một neural network cũng là một bài toán truyền thông: model đang cố truyền nhãn đúng qua một kênh nhiễu chính là các weight đã học được.

Lesson này xây dựng từng công thức từ đầu để bạn thấy chúng đến từ đâu và tại sao chúng hoạt động.

## The Concept

### Information Content (Độ bất ngờ)

Khi một điều gì đó khó xảy ra thực sự xảy ra, nó mang nhiều thông tin hơn. Đồng xu ra mặt ngửa? Không bất ngờ. Trúng số? Rất bất ngờ.

Information content của một event có xác suất p là:

```
I(x) = -log(p(x))
```

Dùng log cơ số 2 cho ra bit. Dùng log tự nhiên cho ra nat. Cùng một ý tưởng, chỉ khác đơn vị.

```
Event              Probability    Surprise (bits)
Fair coin heads    0.5            1.0
Rolling a 6        0.167          2.58
1-in-1000 event    0.001          9.97
Certain event      1.0            0.0
```

Các sự kiện chắc chắn xảy ra mang thông tin bằng 0. Bạn đã biết trước nó sẽ xảy ra.

### Entropy (Độ bất ngờ trung bình)

Entropy là độ bất ngờ kỳ vọng trên tất cả các outcome có thể của một distribution.

```
H(P) = -sum( p(x) * log(p(x)) )  for all x
```

Một đồng xu công bằng (fair coin) có entropy tối đa cho một biến nhị phân: 1 bit. Một đồng xu thiên lệch (99% ngửa) có entropy thấp: 0.08 bit. Bạn đã gần như biết trước kết quả, nên mỗi lần tung gần như không cho bạn thêm thông tin gì.

```
Fair coin:    H = -(0.5 * log2(0.5) + 0.5 * log2(0.5)) = 1.0 bit
Biased coin:  H = -(0.99 * log2(0.99) + 0.01 * log2(0.01)) = 0.08 bits
```

Entropy đo lường độ bất định không thể giảm bớt (irreducible uncertainty) của một distribution. Bạn không thể nén dữ liệu xuống thấp hơn mức này.

### Cross-Entropy (Loss function bạn dùng mỗi ngày)

Cross-entropy đo lường độ bất ngờ trung bình khi bạn dùng distribution Q để encode các event thực ra đến từ distribution P.

```
H(P, Q) = -sum( p(x) * log(q(x)) )  for all x
```

P là true distribution (nhãn thật). Q là dự đoán của model bạn. Nếu Q khớp hoàn hảo với P, cross-entropy bằng entropy. Bất kỳ sự lệch nào cũng làm nó lớn hơn.

Trong classification, P là một one-hot vector (lớp đúng có xác suất 1, mọi lớp khác bằng 0). Điều này đơn giản hóa cross-entropy thành:

```
H(P, Q) = -log(q(true_class))
```

Đó chính là toàn bộ công thức cross-entropy loss cho classification. Tối đa hóa xác suất dự đoán của lớp đúng.

### KL Divergence (Khoảng cách giữa các distribution)

KL divergence đo lường bạn tốn thêm bao nhiêu độ bất ngờ khi dùng Q thay vì P.

```
D_KL(P || Q) = sum( p(x) * log(p(x) / q(x)) )  for all x
             = H(P, Q) - H(P)
```

Cross-entropy bằng entropy cộng KL divergence. Vì entropy của true distribution là hằng số trong suốt quá trình training, tối thiểu hóa cross-entropy cũng chính là tối thiểu hóa KL divergence. Bạn đang đẩy distribution của model tiến gần tới true distribution.

KL divergence không đối xứng: D_KL(P || Q) != D_KL(Q || P). Nó không phải một true distance metric.

### Mutual Information

Mutual information đo lường việc biết một biến cho bạn biết được bao nhiêu về một biến khác.

```
I(X; Y) = H(X) - H(X|Y)
        = H(X) + H(Y) - H(X, Y)
```

Nếu X và Y độc lập, mutual information bằng 0. Biết một biến không cho bạn biết gì về biến kia. Nếu chúng tương quan hoàn hảo, mutual information bằng entropy của bất kỳ biến nào trong hai biến đó.

Trong feature selection, mutual information cao giữa một feature và target nghĩa là feature đó hữu ích. Mutual information thấp nghĩa là đó là noise.

### Conditional Entropy

H(Y|X) đo lường độ bất định còn lại về Y sau khi bạn quan sát được X.

```
H(Y|X) = H(X,Y) - H(X)
```

Hai trường hợp cực đoan:
- Nếu X quyết định hoàn toàn Y, thì H(Y|X) = 0. Biết X loại bỏ toàn bộ độ bất định về Y. Ví dụ: X = nhiệt độ theo Celsius, Y = nhiệt độ theo Fahrenheit.
- Nếu X không cho bạn biết gì về Y, thì H(Y|X) = H(Y). Biết X không giảm độ bất định của bạn chút nào. Ví dụ: X = tung đồng xu, Y = thời tiết ngày mai.

Conditional entropy luôn không âm và không bao giờ vượt quá H(Y):

```
0 <= H(Y|X) <= H(Y)
```

Trong machine learning, conditional entropy xuất hiện trong decision tree. Ở mỗi lần split, thuật toán chọn feature X sao cho tối thiểu hóa H(Y|X), tức feature loại bỏ được nhiều độ bất định nhất về nhãn Y.

### Joint Entropy

H(X,Y) là entropy của joint distribution giữa X và Y cùng nhau.

```
H(X,Y) = -sum sum p(x,y) * log(p(x,y))   for all x, y
```

Tính chất chính:

```
H(X,Y) <= H(X) + H(Y)
```

Dấu bằng xảy ra khi X và Y độc lập. Nếu chúng chia sẻ thông tin với nhau, joint entropy sẽ nhỏ hơn tổng các entropy riêng lẻ. Phần entropy "biến mất" chính là mutual information.

```mermaid
graph TD
    subgraph "Information Venn Diagram"
        direction LR
        HX["H(X)"]
        HY["H(Y)"]
        MI["I(X;Y)<br/>Mutual<br/>Information"]
        HXgY["H(X|Y)<br/>= H(X) - I(X;Y)"]
        HYgX["H(Y|X)<br/>= H(Y) - I(X;Y)"]
        HXY["H(X,Y) = H(X) + H(Y) - I(X;Y)"]
    end

    HXgY --- MI
    MI --- HYgX
    HX -.- HXgY
    HX -.- MI
    HY -.- MI
    HY -.- HYgX
    HXY -.- HXgY
    HXY -.- MI
    HXY -.- HYgX
```

Các mối quan hệ:
- H(X,Y) = H(X) + H(Y|X) = H(Y) + H(X|Y)
- I(X;Y) = H(X) - H(X|Y) = H(Y) - H(Y|X)
- H(X,Y) = H(X) + H(Y) - I(X;Y)

### Mutual Information (Đào sâu)

Mutual information I(X;Y) định lượng việc biết một biến giảm bao nhiêu độ bất định về biến còn lại.

```
I(X;Y) = H(X) - H(X|Y)
       = H(Y) - H(Y|X)
       = H(X) + H(Y) - H(X,Y)
       = sum sum p(x,y) * log(p(x,y) / (p(x) * p(y)))
```

Tính chất:
- I(X;Y) >= 0 luôn đúng. Bạn không bao giờ mất thông tin khi quan sát thêm điều gì đó.
- I(X;Y) = 0 khi và chỉ khi X và Y độc lập.
- I(X;Y) = I(Y;X). Nó đối xứng, khác với KL divergence.
- I(X;X) = H(X). Một biến chia sẻ toàn bộ thông tin của nó với chính nó.

**Mutual information cho feature selection.** Trong ML, bạn muốn các feature mang nhiều thông tin về target. Mutual information cho bạn một cách xếp hạng feature có nguyên tắc rõ ràng:

1. Với mỗi feature X_i, tính I(X_i; Y) trong đó Y là target variable.
2. Xếp hạng các feature theo điểm MI.
3. Giữ lại top k feature.

Cách này hoạt động với bất kỳ mối quan hệ nào giữa feature và target, tuyến tính, phi tuyến, đơn điệu hay không. Correlation chỉ bắt được các mối quan hệ tuyến tính. MI bắt được tất cả.

| Method | Detects | Computational cost | Handles categorical? |
|--------|---------|-------------------|---------------------|
| Pearson correlation | Linear relationships | O(n) | No |
| Spearman correlation | Monotonic relationships | O(n log n) | No |
| Mutual information | Any statistical dependency | O(n log n) with binning | Yes |

### Label Smoothing và Cross-Entropy

Classification tiêu chuẩn dùng hard target: [0, 0, 1, 0]. Lớp đúng nhận xác suất 1, mọi lớp khác nhận 0. Label smoothing thay các target này bằng soft target:

```
soft_target = (1 - epsilon) * hard_target + epsilon / num_classes
```

Với epsilon = 0.1 và 4 class:
- Hard target:  [0, 0, 1, 0]
- Soft target:  [0.025, 0.025, 0.925, 0.025]

Xét từ góc nhìn information theory, label smoothing làm tăng entropy của target distribution. Hard one-hot target có entropy bằng 0, không có độ bất định nào cả. Soft target có entropy dương.

Tại sao cách này giúp ích:
- Ngăn model đẩy logit tới các giá trị cực đoan (cần logit vô hạn mới khớp hoàn hảo một one-hot target dưới cross-entropy)
- Đóng vai trò regularization: model không thể tự tin 100%
- Cải thiện calibration: xác suất dự đoán phản ánh sát hơn độ bất định thật sự
- Giảm khoảng cách giữa hành vi lúc training và lúc inference

Cross-entropy loss với label smoothing trở thành:

```
L = (1 - epsilon) * CE(hard_target, prediction) + epsilon * H_uniform(prediction)
```

Số hạng thứ hai phạt các dự đoán ở xa phân phối uniform, một dạng regularization trực tiếp lên độ tự tin.

### Tại sao Cross-Entropy Là loss function CHUẨN cho classification

Ba góc nhìn, cùng một kết luận.

**Góc nhìn information theory.** Cross-entropy đo lường bạn lãng phí bao nhiêu bit khi dùng distribution của model thay vì true distribution. Tối thiểu hóa nó khiến model trở thành bộ encoder hiệu quả nhất của thực tế.

**Góc nhìn maximum likelihood.** Với N training sample có true class y_i:

```
Likelihood     = product( q(y_i) )
Log-likelihood = sum( log(q(y_i)) )
Negative log-likelihood = -sum( log(q(y_i)) )
```

Dòng cuối chính là cross-entropy loss. Tối thiểu hóa cross-entropy = tối đa hóa likelihood của training data dưới model của bạn.

**Góc nhìn gradient.** Gradient của cross-entropy theo logit đơn giản chỉ là (predicted - true). Gọn, ổn định, và tính nhanh. Đây là lý do nó kết hợp hoàn hảo với softmax.

### Bits vs Nats

Điểm khác biệt duy nhất là cơ số của log.

```
log base 2   -> bits      (information theory tradition)
log base e   -> nats      (machine learning convention)
log base 10  -> hartleys  (rarely used)
```

1 nat = 1/ln(2) bit = 1.4427 bit. PyTorch và TensorFlow mặc định dùng log tự nhiên (nat).

### Perplexity

Perplexity là hàm mũ của cross-entropy. Nó cho bạn biết số lựa chọn hiệu dụng có xác suất bằng nhau mà model đang phân vân giữa chúng.

```
Perplexity = 2^H(P,Q)   (if using bits)
Perplexity = e^H(P,Q)   (if using nats)
```

Một language model có perplexity 50 thì, trung bình, cũng bối rối như khi phải chọn ngẫu nhiên đều giữa 50 token tiếp theo có thể có. Càng thấp càng tốt.

GPT-2 đạt perplexity ~30 trên các benchmark phổ biến. Các model hiện đại đạt mức một chữ số cho các domain được đại diện tốt.

```figure
entropy-kl
```

## Build It

### Step 1: Information content và entropy

```python
import math

def information_content(p, base=2):
    if p <= 0 or p > 1:
        return float('inf') if p <= 0 else 0.0
    return -math.log(p) / math.log(base)

def entropy(probs, base=2):
    return sum(
        p * information_content(p, base)
        for p in probs if p > 0
    )

fair_coin = [0.5, 0.5]
biased_coin = [0.99, 0.01]
fair_die = [1/6] * 6

print(f"Fair coin entropy:   {entropy(fair_coin):.4f} bits")
print(f"Biased coin entropy: {entropy(biased_coin):.4f} bits")
print(f"Fair die entropy:    {entropy(fair_die):.4f} bits")
```

### Step 2: Cross-entropy và KL divergence

```python
def cross_entropy(p, q, base=2):
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            if qi <= 0:
                return float('inf')
            total += pi * (-math.log(qi) / math.log(base))
    return total

def kl_divergence(p, q, base=2):
    return cross_entropy(p, q, base) - entropy(p, base)

true_dist = [0.7, 0.2, 0.1]
good_model = [0.6, 0.25, 0.15]
bad_model = [0.1, 0.1, 0.8]

print(f"Entropy of true dist:     {entropy(true_dist):.4f} bits")
print(f"CE (good model):          {cross_entropy(true_dist, good_model):.4f} bits")
print(f"CE (bad model):           {cross_entropy(true_dist, bad_model):.4f} bits")
print(f"KL divergence (good):     {kl_divergence(true_dist, good_model):.4f} bits")
print(f"KL divergence (bad):      {kl_divergence(true_dist, bad_model):.4f} bits")
```

### Step 3: Cross-entropy như classification loss

```python
def softmax(logits):
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def cross_entropy_loss(true_class, logits):
    probs = softmax(logits)
    return -math.log(probs[true_class])

logits = [2.0, 1.0, 0.1]
true_class = 0

probs = softmax(logits)
loss = cross_entropy_loss(true_class, logits)

print(f"Logits:      {logits}")
print(f"Softmax:     {[f'{p:.4f}' for p in probs]}")
print(f"True class:  {true_class}")
print(f"Loss:        {loss:.4f} nats")
print(f"Perplexity:  {math.exp(loss):.2f}")
```

### Step 4: Cross-entropy bằng negative log-likelihood

```python
import random

random.seed(42)

n_samples = 1000
n_classes = 3
true_labels = [random.randint(0, n_classes - 1) for _ in range(n_samples)]
model_logits = [[random.gauss(0, 1) for _ in range(n_classes)] for _ in range(n_samples)]

ce_loss = sum(
    cross_entropy_loss(label, logits)
    for label, logits in zip(true_labels, model_logits)
) / n_samples

nll = -sum(
    math.log(softmax(logits)[label])
    for label, logits in zip(true_labels, model_logits)
) / n_samples

print(f"Cross-entropy loss:      {ce_loss:.6f}")
print(f"Negative log-likelihood: {nll:.6f}")
print(f"Difference:              {abs(ce_loss - nll):.2e}")
```

### Step 5: Mutual information

```python
def mutual_information(joint_probs, base=2):
    rows = len(joint_probs)
    cols = len(joint_probs[0])

    margin_x = [sum(joint_probs[i][j] for j in range(cols)) for i in range(rows)]
    margin_y = [sum(joint_probs[i][j] for i in range(rows)) for j in range(cols)]

    mi = 0.0
    for i in range(rows):
        for j in range(cols):
            pxy = joint_probs[i][j]
            if pxy > 0:
                mi += pxy * math.log(pxy / (margin_x[i] * margin_y[j])) / math.log(base)
    return mi

independent = [[0.25, 0.25], [0.25, 0.25]]
dependent = [[0.45, 0.05], [0.05, 0.45]]

print(f"MI (independent): {mutual_information(independent):.4f} bits")
print(f"MI (dependent):   {mutual_information(dependent):.4f} bits")
```

## Use It

Cùng những khái niệm đó dùng NumPy, theo cách bạn sẽ dùng trong thực tế:

```python
import numpy as np

def np_entropy(p):
    p = np.asarray(p, dtype=float)
    mask = p > 0
    result = np.zeros_like(p)
    result[mask] = p[mask] * np.log(p[mask])
    return -result.sum()

def np_cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    mask = p > 0
    return -(p[mask] * np.log(q[mask])).sum()

def np_kl_divergence(p, q):
    return np_cross_entropy(p, q) - np_entropy(p)

true = np.array([0.7, 0.2, 0.1])
pred = np.array([0.6, 0.25, 0.15])
print(f"Entropy:    {np_entropy(true):.4f} nats")
print(f"Cross-ent:  {np_cross_entropy(true, pred):.4f} nats")
print(f"KL div:     {np_kl_divergence(true, pred):.4f} nats")
```

Bạn vừa tự xây từ đầu chính xác những gì `torch.nn.CrossEntropyLoss()` làm bên trong. Giờ bạn đã biết tại sao loss giảm dần trong quá trình training: distribution mà model dự đoán đang tiến gần hơn tới true distribution, đo bằng số nat thông tin bị lãng phí.

## Exercises

1. Tính entropy của bảng chữ cái tiếng Anh giả sử phân phối uniform (26 chữ cái). Sau đó ước lượng lại bằng tần suất chữ cái thực tế. Cái nào cao hơn và tại sao?

2. Một model xuất ra logit [5.0, 2.0, 0.5] cho một sample có true class là 1. Tính cross-entropy loss bằng tay, rồi kiểm chứng bằng hàm `cross_entropy_loss` của bạn. Logit nào sẽ cho loss bằng 0?

3. Chứng minh KL divergence không đối xứng. Chọn hai distribution P và Q và tính D_KL(P || Q) và D_KL(Q || P). Giải thích tại sao chúng khác nhau.

4. Xây một hàm tính perplexity cho một chuỗi các dự đoán token. Cho một danh sách các cặp (true_token_index, predicted_logits), trả về perplexity của chuỗi đó.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Information content | "Độ bất ngờ" | Số bit (hoặc nat) cần để encode một event: -log(p) |
| Entropy | "Độ ngẫu nhiên" | Độ bất ngờ trung bình trên tất cả outcome của một distribution. Đo độ bất định không thể giảm bớt. |
| Cross-entropy | "Loss function" | Độ bất ngờ trung bình khi dùng model distribution Q để encode các event đến từ true distribution P. |
| KL divergence | "Khoảng cách giữa các distribution" | Số bit thừa lãng phí khi dùng Q thay vì P. Bằng cross-entropy trừ entropy. Không đối xứng. |
| Mutual information | "X và Y liên quan tới nhau ra sao" | Mức giảm độ bất định về X khi biết Y. Bằng 0 nghĩa là độc lập. |
| Softmax | "Chuyển logit thành xác suất" | Lấy exponent rồi chuẩn hóa. Ánh xạ bất kỳ vector số thực nào thành một distribution xác suất hợp lệ. |
| Perplexity | "Model đang bối rối tới đâu" | Hàm mũ của cross-entropy. Kích thước vocabulary hiệu dụng mà model đang chọn từ đó ở mỗi bước. |
| Bits | "Đơn vị của Shannon" | Thông tin đo bằng log cơ số 2. Một bit giải quyết một lần tung đồng xu công bằng. |
| Nats | "Đơn vị của ML" | Thông tin đo bằng log tự nhiên. Được PyTorch và TensorFlow dùng mặc định. |
| Negative log-likelihood | "NLL loss" | Giống hệt cross-entropy loss với nhãn one-hot. Tối thiểu hóa nó tức tối đa hóa xác suất của các dự đoán đúng. |

## Further Reading

- [Shannon 1948: A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), bài paper gốc, vẫn dễ đọc
- [Visual Information Theory (Chris Olah)](https://colah.github.io/posts/2015-09-Visual-Information/), giải thích trực quan hay nhất về entropy và KL divergence
- [PyTorch CrossEntropyLoss docs](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), cách framework triển khai những gì bạn vừa tự xây
