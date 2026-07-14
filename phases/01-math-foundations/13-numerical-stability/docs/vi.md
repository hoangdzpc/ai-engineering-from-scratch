# Numerical Stability (Tính ổn định số học)

> Floating point là một "leaky abstraction" (lớp trừu tượng bị rò rỉ). Nó sẽ cắn bạn ngay giữa lúc training, và bạn sẽ không thấy nó đến trước.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-04
**Time:** ~120 phút

## Learning Objectives

- Implement softmax và log-sum-exp ổn định về mặt số học bằng kỹ thuật max-subtraction
- Nhận diện overflow, underflow, và catastrophic cancellation trong các phép tính floating-point
- Kiểm chứng gradient giải tích (analytical gradient) bằng gradient số học (numerical gradient) sử dụng centered finite differences
- Giải thích vì sao bfloat16 được ưu tiên hơn float16 khi training, và loss scaling ngăn gradient underflow như thế nào

## The Problem

Model của bạn train được ba tiếng, rồi loss đột nhiên thành NaN. Bạn thêm một print statement. Logits vẫn ổn ở step 9,000. Đến step 9,001 chúng đã thành `inf`. Đến step 9,002 mọi gradient đều là `nan` và training coi như chết.

Hoặc: model của bạn train xong hoàn chỉnh nhưng accuracy kém hơn paper 2%. Bạn kiểm tra mọi thứ. Architecture khớp. Hyperparameter khớp. Data khớp. Vấn đề là paper dùng float32 còn bạn dùng float16 mà không scale đúng cách. Ba mươi hai bit rounding error tích lũy âm thầm ăn mất accuracy của bạn.

Hoặc: bạn tự implement cross-entropy loss từ đầu. Nó chạy tốt với logits nhỏ. Khi logits vượt quá 100, nó trả về `inf`. Softmax bị overflow vì `exp(100)` lớn hơn mức float32 có thể biểu diễn. Mọi ML framework đều xử lý chuyện này bằng một mẹo hai dòng. Bạn chưa từng biết mẹo đó tồn tại.

Numerical stability không phải là mối lo mang tính lý thuyết. Nó là ranh giới giữa một lần training thành công và một lần training âm thầm thất bại. Mọi bug ML nghiêm trọng mà bạn sẽ phải debug, cuối cùng đều quy về floating point.

## The Concept

### IEEE 754: Máy tính lưu trữ số thực như thế nào

Máy tính lưu số thực dưới dạng giá trị floating point theo chuẩn IEEE 754. Một float gồm ba phần: sign bit (bit dấu), exponent (số mũ), và mantissa (significand, phần định trị).

```
Float32 layout (32 bits total):
[1 sign] [8 exponent] [23 mantissa]

Value = (-1)^sign * 2^(exponent - 127) * 1.mantissa
```

Mantissa quyết định precision (bao nhiêu chữ số có nghĩa). Exponent quyết định range (số có thể lớn hay nhỏ đến đâu).

```
Format     Bits   Exponent  Mantissa  Decimal digits  Range (approx)
float64    64     11        52        ~15-16          +/- 1.8e308
float32    32     8         23        ~7-8            +/- 3.4e38
float16    16     5         10        ~3-4            +/- 65,504
bfloat16   16     8         7         ~2-3            +/- 3.4e38
```

float32 cho bạn khoảng 7 chữ số thập phân precision. Nghĩa là nó phân biệt được 1.0000001 với 1.0000002, nhưng không phân biệt được 1.00000001 với 1.00000002. Qua khỏi 7 chữ số, mọi thứ chỉ còn là rounding noise (nhiễu do làm tròn).

float16 cho bạn khoảng 3 chữ số. Số lớn nhất nó biểu diễn được là 65,504. Con số này nhỏ đến mức đáng lo trong ML, vì logits, gradients, và activations thường xuyên vượt qua ngưỡng này.

bfloat16 là câu trả lời của Google cho vấn đề range của float16. Nó có cùng 8-bit exponent như float32 (cùng range, lên tới 3.4e38) nhưng chỉ có 7 mantissa bit (ít precision hơn float16). Khi training neural network, range quan trọng hơn precision, nên bfloat16 thường thắng thế.

### Vì sao 0.1 + 0.2 != 0.3

Số 0.1 không thể biểu diễn chính xác trong binary floating point. Ở hệ cơ số 2, nó là một phân số tuần hoàn:

```
0.1 in binary = 0.0001100110011001100110011... (repeating forever)
```

Float32 cắt ngắn số này còn 23 bit mantissa. Giá trị được lưu xấp xỉ 0.100000001490116. Tương tự, 0.2 được lưu xấp xỉ 0.200000002980232. Tổng của chúng là 0.300000004470348, không phải 0.3.

```
In Python:
>>> 0.1 + 0.2
0.30000000000000004

>>> 0.1 + 0.2 == 0.3
False
```

Điều này quan trọng với ML vì:

1. So sánh loss kiểu `if loss < threshold` có thể cho kết quả sai
2. Cộng dồn nhiều giá trị nhỏ (gradient update qua hàng ngàn step) sẽ trôi dần khỏi tổng thật
3. Checksum và test reproducibility sẽ fail nếu bạn so sánh float bằng `==`

Cách sửa: đừng bao giờ so sánh float bằng `==`. Dùng `abs(a - b) < epsilon` hoặc `math.isclose()`.

### Catastrophic Cancellation

Khi bạn trừ hai số floating point gần bằng nhau, các chữ số có nghĩa triệt tiêu lẫn nhau, để lại rounding noise bị "thăng cấp" thành các chữ số dẫn đầu.

```
a = 1.0000001    (stored as 1.00000011920929 in float32)
b = 1.0000000    (stored as 1.00000000000000 in float32)

True difference:  0.0000001
Computed:         0.00000011920929

Relative error: 19.2%
```

Đó là 19% relative error chỉ từ một phép trừ. Trong ML, chuyện này xảy ra bất cứ khi nào bạn:

- Tính variance của data có mean lớn: `E[x^2] - E[x]^2` khi E[x] lớn
- Trừ hai log-probability gần bằng nhau
- Tính finite-difference gradient với epsilon quá nhỏ

Cách sửa: sắp xếp lại công thức để tránh trừ hai số lớn, gần bằng nhau. Với variance, dùng Welford algorithm hoặc center data trước. Với log-probability, làm việc hoàn toàn trong log-space.

### Overflow và Underflow

Overflow xảy ra khi kết quả quá lớn để biểu diễn. Underflow xảy ra khi kết quả quá nhỏ (gần 0 hơn số dương nhỏ nhất có thể biểu diễn).

```
Float32 boundaries:
  Maximum:  3.4028235e+38
  Minimum positive (normal): 1.175e-38
  Minimum positive (denorm): 1.401e-45
  Overflow:  anything > 3.4e38 becomes inf
  Underflow: anything < 1.4e-45 becomes 0.0
```

Hàm `exp()` là nguồn overflow chính trong ML:

```
exp(88.7)  = 3.40e+38   (barely fits in float32)
exp(89.0)  = inf         (overflow)
exp(-87.3) = 1.18e-38   (barely above underflow)
exp(-104)  = 0.0         (underflow to zero)
```

Hàm `log()` lại gặp vấn đề theo chiều ngược lại:

```
log(0.0)   = -inf
log(-1.0)  = nan
log(1e-45) = -103.3      (fine)
log(1e-46) = -inf        (input underflowed to 0, then log(0) = -inf)
```

Trong ML, `exp()` xuất hiện trong softmax, sigmoid, và các phép tính xác suất. `log()` xuất hiện trong cross-entropy, log-likelihood, và KL divergence. Kết hợp `log(exp(x))` là một bãi mìn nếu thiếu đúng mẹo xử lý.

### The Log-Sum-Exp Trick

Tính trực tiếp `log(sum(exp(x_i)))` rất nguy hiểm về mặt số học. Nếu bất kỳ `x_i` nào lớn, `exp(x_i)` sẽ overflow. Nếu tất cả `x_i` đều rất âm, mọi `exp(x_i)` sẽ underflow về 0 và `log(0)` là `-inf`.

Mẹo xử lý: trừ đi giá trị lớn nhất trước khi lấy exponential.

```
log(sum(exp(x_i))) = max(x) + log(sum(exp(x_i - max(x))))
```

Vì sao cách này hiệu quả: sau khi trừ `max(x)`, exponent lớn nhất là `exp(0) = 1`. Không thể xảy ra overflow. Ít nhất một số hạng trong tổng bằng 1, nên tổng ít nhất bằng 1, và `log(1) = 0`. Không thể underflow về `-inf`.

Chứng minh:

```
log(sum(exp(x_i)))
= log(sum(exp(x_i - c + c)))                    (add and subtract c)
= log(sum(exp(x_i - c) * exp(c)))               (exp(a+b) = exp(a)*exp(b))
= log(exp(c) * sum(exp(x_i - c)))               (factor out exp(c))
= c + log(sum(exp(x_i - c)))                    (log(a*b) = log(a) + log(b))
```

Đặt `c = max(x)` là overflow bị loại bỏ.

Mẹo này xuất hiện khắp nơi trong ML:
- Chuẩn hóa softmax
- Tính cross-entropy loss
- Cộng log-probability trong sequence models
- Mixture of Gaussians
- Variational inference

### Vì sao Softmax cần Max-Subtraction Trick

Softmax chuyển logits thành probabilities:

```
softmax(x_i) = exp(x_i) / sum(exp(x_j))
```

Không dùng mẹo này, logits [100, 101, 102] sẽ gây overflow:

```
exp(100) = 2.69e43
exp(101) = 7.31e43
exp(102) = 1.99e44
sum      = 2.99e44

These overflow float32 (max ~3.4e38)? No, 2.69e43 < 3.4e38? Actually:
exp(88.7) is already at the float32 limit.
exp(100) = inf in float32.
```

Với mẹo này, trừ đi max(x) = 102:

```
exp(100 - 102) = exp(-2) = 0.135
exp(101 - 102) = exp(-1) = 0.368
exp(102 - 102) = exp(0)  = 1.000
sum = 1.503

softmax = [0.090, 0.245, 0.665]
```

Kết quả probability giống hệt nhau. Phép tính an toàn. Đây không phải là một tối ưu hóa. Đây là một yêu cầu bắt buộc để có kết quả đúng.

### NaN và Inf: Phát hiện và Phòng ngừa

`nan` (Not a Number) và `inf` (infinity) lan truyền như virus xuyên suốt quá trình tính toán. Chỉ một `nan` trong một gradient update sẽ khiến weight thành `nan`, kéo theo mọi output tiếp theo cũng thành `nan`. Training chết chỉ sau một step.

`inf` xuất hiện như thế nào:
- `exp()` của một số dương rất lớn
- Chia cho 0: `1.0 / 0.0`
- `float32` overflow khi accumulate

`nan` xuất hiện như thế nào:
- `0.0 / 0.0`
- `inf - inf`
- `inf * 0`
- `sqrt()` của một số âm
- `log()` của một số âm
- Bất kỳ phép tính nào liên quan tới một `nan` có sẵn

Phát hiện:

```python
import math

math.isnan(x)       # True if x is nan
math.isinf(x)       # True if x is +inf or -inf
math.isfinite(x)    # True if x is neither nan nor inf
```

Chiến lược phòng ngừa:

1. Clamp input trước khi đưa vào `exp()`: `exp(clamp(x, -80, 80))`
2. Cộng thêm epsilon vào mẫu số: `x / (y + 1e-8)`
3. Cộng thêm epsilon bên trong `log()`: `log(x + 1e-8)`
4. Dùng các implementation ổn định (log-sum-exp, stable softmax)
5. Gradient clipping để ngăn weight nổ tung
6. Kiểm tra `nan`/`inf` sau mỗi forward pass khi debug

### Numerical Gradient Checking

Analytical gradient (tính từ backpropagation) có thể chứa bug. Numerical gradient checking kiểm chứng chúng bằng cách tính gradient qua finite differences.

Công thức centered difference:

```
df/dx ~= (f(x + h) - f(x - h)) / (2h)
```

Công thức này chính xác ở bậc O(h^2), tốt hơn nhiều so với forward difference `(f(x+h) - f(x)) / h` vốn chỉ chính xác ở bậc O(h).

Chọn h: quá lớn thì phép xấp xỉ sai. Quá nhỏ thì catastrophic cancellation phá hỏng kết quả. `h = 1e-5` đến `1e-7` là mức thường dùng.

Kiểm chứng: tính relative difference giữa analytical gradient và numerical gradient.

```
relative_error = |grad_analytical - grad_numerical| / max(|grad_analytical|, |grad_numerical|, 1e-8)
```

Quy tắc kinh nghiệm:
- relative_error < 1e-7: hoàn hảo, gradient đúng
- relative_error < 1e-5: chấp nhận được, khả năng cao là đúng
- relative_error > 1e-3: có gì đó sai
- relative_error > 1: gradient sai hoàn toàn

Luôn kiểm chứng gradient khi implement một layer hoặc loss function mới. PyTorch cung cấp `torch.autograd.gradcheck()` cho việc này.

### Mixed Precision Training

GPU hiện đại có phần cứng chuyên biệt (Tensor Cores) tính phép nhân ma trận float16 nhanh hơn float32 từ 2 đến 8 lần. Mixed precision training tận dụng điều này:

```
1. Maintain float32 master copy of weights
2. Forward pass in float16 (fast)
3. Compute loss in float32 (prevents overflow)
4. Backward pass in float16 (fast)
5. Scale gradients to float32
6. Update float32 master weights
```

Vấn đề của việc train thuần float16: gradient thường rất nhỏ (1e-8 hoặc nhỏ hơn). Float16 sẽ underflow về 0 bất cứ giá trị nào dưới ~6e-8. Model của bạn ngừng học vì mọi gradient update đều bằng 0.

Cách sửa là loss scaling:

```
1. Multiply loss by a large scale factor (e.g., 1024)
2. Backward pass computes gradients of (loss * 1024)
3. All gradients are 1024x larger (pushed above float16 underflow)
4. Divide gradients by 1024 before updating weights
5. Net effect: same update, but no underflow
```

Dynamic loss scaling tự động điều chỉnh scale factor. Bắt đầu với một giá trị lớn (65536). Nếu gradient overflow thành `inf`, giảm một nửa. Nếu qua N step không xảy ra overflow, tăng gấp đôi.

### bfloat16 vs float16: Vì sao bfloat16 thắng thế khi Training

```
float16:   [1 sign] [5 exponent]  [10 mantissa]
bfloat16:  [1 sign] [8 exponent]  [7 mantissa]
```

float16 có precision cao hơn (10 mantissa bit so với 7) nhưng range hạn chế (max ~65,504). bfloat16 có precision thấp hơn nhưng cùng range với float32 (max ~3.4e38).

Khi training neural network:

- Activations và logits thường xuyên vượt 65,504 trong các đợt training spike. float16 sẽ overflow; bfloat16 xử lý được.
- Loss scaling là bắt buộc với float16 nhưng thường không cần thiết với bfloat16 vì range của nó bao phủ toàn bộ dải magnitude của gradient.
- bfloat16 chỉ đơn giản là truncate float32: bỏ đi 16 bit thấp nhất của mantissa. Việc convert rất đơn giản và không mất mát ở phần exponent.

float16 được ưu tiên cho inference, nơi giá trị bị giới hạn và precision quan trọng hơn. bfloat16 được ưu tiên cho training, nơi range quan trọng hơn. Đây là lý do TPU và các GPU NVIDIA hiện đại (A100, H100) hỗ trợ bfloat16 gốc.

### Gradient Clipping

Exploding gradient xảy ra khi gradient tăng theo cấp số nhân qua nhiều layer (thường gặp ở RNN, mạng sâu, và transformer). Chỉ một gradient lớn có thể phá hỏng toàn bộ weight chỉ trong một step.

Hai kiểu clipping:

**Clip by value:** clamp từng phần tử gradient một cách độc lập.

```
grad = clamp(grad, -max_val, max_val)
```

Đơn giản nhưng có thể làm thay đổi hướng của gradient vector.

**Clip by norm:** scale toàn bộ gradient vector sao cho norm của nó không vượt quá một ngưỡng.

```
if ||grad|| > max_norm:
    grad = grad * (max_norm / ||grad||)
```

Giữ nguyên hướng của gradient. Đây là những gì `torch.nn.utils.clip_grad_norm_()` thực hiện. Đây là lựa chọn tiêu chuẩn.

Giá trị thường dùng: `max_norm=1.0` cho transformer, `max_norm=0.5` cho RL, `max_norm=5.0` cho các mạng đơn giản hơn.

Gradient clipping không phải là một "hack". Đây là một cơ chế bảo vệ. Không có nó, chỉ một batch dữ liệu bất thường cũng có thể sinh ra gradient đủ lớn để phá hỏng công sức training nhiều tuần.

### Normalization Layer như một cơ chế ổn định số học

Batch normalization, layer normalization, và RMS normalization thường được trình bày như các regularizer giúp training hội tụ. Chúng còn là các cơ chế ổn định số học.

Không có normalization, activation có thể tăng hoặc giảm theo cấp số nhân qua các layer:

```
Layer 1: values in [0, 1]
Layer 5: values in [0, 100]
Layer 10: values in [0, 10,000]
Layer 50: values in [0, inf]
```

Normalization tái căn giữa (recenter) và rescale activation ở mỗi layer:

```
LayerNorm(x) = (x - mean(x)) / (std(x) + epsilon) * gamma + beta
```

`epsilon` (thường là 1e-5) ngăn chia cho 0 khi mọi activation giống hệt nhau. Các tham số học được `gamma` và `beta` cho phép mạng khôi phục lại bất kỳ scale nào nó cần.

Điều này giữ giá trị nằm trong vùng an toàn về mặt số học xuyên suốt mạng, ngăn cả overflow ở forward pass lẫn gradient explosion ở backward pass.

### Các bug số học ML thường gặp

**Bug: Loss thành NaN sau vài epoch.**
Nguyên nhân: logits tăng quá lớn, softmax bị overflow. Hoặc learning rate quá cao khiến weight phân kỳ.
Cách sửa: dùng stable softmax (max subtraction), giảm learning rate, thêm gradient clipping.

**Bug: Loss bị kẹt ở log(num_classes).**
Nguyên nhân: output của model gần như là xác suất đồng đều (uniform). Thường có nghĩa là gradient đang vanish hoặc model hoàn toàn không học được gì.
Cách sửa: kiểm tra label dữ liệu có đúng không, kiểm chứng loss function, kiểm tra dead ReLU.

**Bug: Validation accuracy thấp hơn kỳ vọng 1-3%.**
Nguyên nhân: mixed precision mà không có loss scaling đúng cách. Gradient underflow âm thầm đưa các update nhỏ về 0.
Cách sửa: bật dynamic loss scaling, hoặc chuyển sang bfloat16.

**Bug: Gradient norm bằng 0.0 ở một vài layer.**
Nguyên nhân: dead ReLU neuron (mọi input đều âm), hoặc float16 underflow.
Cách sửa: dùng LeakyReLU hoặc GELU, dùng gradient scaling, kiểm tra weight initialization.

**Bug: Model chạy đúng trên một GPU nhưng cho kết quả khác trên GPU khác.**
Nguyên nhân: thứ tự cộng dồn floating point không xác định (non-deterministic). Các phép reduction song song trên GPU cộng theo thứ tự khác nhau tùy phần cứng, và phép cộng floating point không có tính kết hợp (not associative).
Cách sửa: chấp nhận sai khác nhỏ (1e-6), hoặc set `torch.use_deterministic_algorithms(True)` và chấp nhận cái giá về tốc độ.

**Bug: `exp()` trả về `inf` khi tính loss.**
Nguyên nhân: logits thô được đưa thẳng vào `exp()` mà không qua max-subtraction trick.
Cách sửa: dùng `torch.nn.functional.log_softmax()`, hàm này implement log-sum-exp bên trong.

**Bug: Training phân kỳ sau khi chuyển từ float32 sang float16.**
Nguyên nhân: float16 không thể biểu diễn gradient magnitude dưới 6e-8 hoặc activation trên 65,504.
Cách sửa: dùng mixed precision kèm loss scaling (AMP), hoặc dùng bfloat16 thay thế.

```figure
logsumexp-stability
```

## Build It

### Step 1: Demonstrate floating point precision limits

```python
print("=== Floating Point Precision ===")
print(f"0.1 + 0.2 = {0.1 + 0.2}")
print(f"0.1 + 0.2 == 0.3? {0.1 + 0.2 == 0.3}")
print(f"Difference: {(0.1 + 0.2) - 0.3:.2e}")
```

### Step 2: Implement naive vs stable softmax

```python
import math

def softmax_naive(logits):
    exps = [math.exp(z) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def softmax_stable(logits):
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

safe_logits = [2.0, 1.0, 0.1]
print(f"Naive:  {softmax_naive(safe_logits)}")
print(f"Stable: {softmax_stable(safe_logits)}")

dangerous_logits = [100.0, 101.0, 102.0]
print(f"Stable: {softmax_stable(dangerous_logits)}")
# softmax_naive(dangerous_logits) would return [nan, nan, nan]
```

### Step 3: Implement stable log-sum-exp

```python
def logsumexp_naive(values):
    return math.log(sum(math.exp(v) for v in values))

def logsumexp_stable(values):
    c = max(values)
    return c + math.log(sum(math.exp(v - c) for v in values))

safe = [1.0, 2.0, 3.0]
print(f"Naive:  {logsumexp_naive(safe):.6f}")
print(f"Stable: {logsumexp_stable(safe):.6f}")

large = [500.0, 501.0, 502.0]
print(f"Stable: {logsumexp_stable(large):.6f}")
# logsumexp_naive(large) returns inf
```

### Step 4: Implement stable cross-entropy

```python
def cross_entropy_naive(true_class, logits):
    probs = softmax_naive(logits)
    return -math.log(probs[true_class])

def cross_entropy_stable(true_class, logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    log_sum_exp = math.log(sum(math.exp(s) for s in shifted))
    log_prob = shifted[true_class] - log_sum_exp
    return -log_prob

logits = [2.0, 5.0, 1.0]
true_class = 1
print(f"Naive:  {cross_entropy_naive(true_class, logits):.6f}")
print(f"Stable: {cross_entropy_stable(true_class, logits):.6f}")
```

### Step 5: Gradient checking

```python
def numerical_gradient(f, x, h=1e-5):
    grad = []
    for i in range(len(x)):
        x_plus = x[:]
        x_minus = x[:]
        x_plus[i] += h
        x_minus[i] -= h
        grad.append((f(x_plus) - f(x_minus)) / (2 * h))
    return grad

def check_gradient(analytical, numerical, tolerance=1e-5):
    for i, (a, n) in enumerate(zip(analytical, numerical)):
        denom = max(abs(a), abs(n), 1e-8)
        rel_error = abs(a - n) / denom
        status = "OK" if rel_error < tolerance else "FAIL"
        print(f"  param {i}: analytical={a:.8f} numerical={n:.8f} "
              f"rel_error={rel_error:.2e} [{status}]")

def f(params):
    x, y = params
    return x**2 + 3*x*y + y**3

def f_grad(params):
    x, y = params
    return [2*x + 3*y, 3*x + 3*y**2]

point = [2.0, 1.0]
analytical = f_grad(point)
numerical = numerical_gradient(f, point)
check_gradient(analytical, numerical)
```

## Use It

### Mixed precision simulation

```python
import struct

def float32_to_float16_round(x):
    packed = struct.pack('f', x)
    f32 = struct.unpack('f', packed)[0]
    packed16 = struct.pack('e', f32)
    return struct.unpack('e', packed16)[0]

def simulate_bfloat16(x):
    packed = struct.pack('f', x)
    as_int = int.from_bytes(packed, 'little')
    truncated = as_int & 0xFFFF0000
    repacked = truncated.to_bytes(4, 'little')
    return struct.unpack('f', repacked)[0]
```

### Gradient clipping

```python
def clip_by_norm(gradients, max_norm):
    total_norm = math.sqrt(sum(g**2 for g in gradients))
    if total_norm > max_norm:
        scale = max_norm / total_norm
        return [g * scale for g in gradients]
    return gradients

grads = [10.0, 20.0, 30.0]
clipped = clip_by_norm(grads, max_norm=5.0)
print(f"Original norm: {math.sqrt(sum(g**2 for g in grads)):.2f}")
print(f"Clipped norm:  {math.sqrt(sum(g**2 for g in clipped)):.2f}")
print(f"Direction preserved: {[c/clipped[0] for c in clipped]} == {[g/grads[0] for g in grads]}")
```

### NaN/Inf detection

```python
def check_tensor(name, values):
    has_nan = any(math.isnan(v) for v in values)
    has_inf = any(math.isinf(v) for v in values)
    if has_nan or has_inf:
        print(f"WARNING {name}: nan={has_nan} inf={has_inf}")
        return False
    return True

check_tensor("good", [1.0, 2.0, 3.0])
check_tensor("bad",  [1.0, float('nan'), 3.0])
check_tensor("ugly", [1.0, float('inf'), 3.0])
```

Xem `code/numerical.py` để có implementation đầy đủ với mọi edge case được minh họa.

## Ship It

Lesson này tạo ra:
- `code/numerical.py` với stable softmax, log-sum-exp, cross-entropy, gradient checking, và mixed precision simulation
- `outputs/prompt-numerical-debugger.md` để chẩn đoán NaN/Inf và các vấn đề số học trong training

Những implementation ổn định này sẽ xuất hiện lại ở Phase 3 khi xây training loop, và ở Phase 4 khi implement attention mechanism.

## Exercises

1. **Catastrophic cancellation.** Tính variance của [1000000.0, 1000001.0, 1000002.0] bằng công thức naive `E[x^2] - E[x]^2` trong float32. Sau đó tính lại bằng Welford's online algorithm. So sánh sai số so với variance thật (0.6667).

2. **Precision hunt.** Tìm giá trị float32 dương nhỏ nhất `x` sao cho `1.0 + x == 1.0` trong Python. Đây chính là machine epsilon. Kiểm chứng nó khớp với `numpy.finfo(numpy.float32).eps`.

3. **Log-sum-exp edge cases.** Test hàm `logsumexp_stable` của bạn với: (a) mọi giá trị bằng nhau, (b) một giá trị lớn hơn hẳn phần còn lại, (c) mọi giá trị rất âm (-1000). Kiểm chứng nó cho kết quả đúng ở những trường hợp mà bản naive thất bại.

4. **Gradient checking a neural network layer.** Implement một linear layer đơn `y = Wx + b` cùng analytical backward pass của nó. Dùng `numerical_gradient` để kiểm chứng độ đúng cho một weight matrix 3x2.

5. **Loss scaling experiment.** Mô phỏng training với float16: tạo gradient ngẫu nhiên trong khoảng [1e-9, 1e-3], convert sang float16, và đo tỷ lệ giá trị nào trở thành 0. Sau đó áp dụng loss scaling (nhân với 1024), convert sang float16, scale ngược lại, và đo lại tỷ lệ về 0.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| IEEE 754 | "The float standard" | Chuẩn quốc tế định nghĩa các định dạng binary floating point, quy tắc làm tròn, và các giá trị đặc biệt (inf, nan). Mọi CPU và GPU hiện đại đều implement chuẩn này. |
| Machine epsilon | "The precision limit" | Giá trị e nhỏ nhất sao cho 1.0 + e != 1.0 trong một định dạng float cho trước. Với float32, giá trị này khoảng 1.19e-7. |
| Catastrophic cancellation | "Precision loss from subtraction" | Khi trừ hai số floating point gần bằng nhau, các chữ số có nghĩa triệt tiêu lẫn nhau và rounding noise chi phối kết quả. |
| Overflow | "Number too big" | Một kết quả vượt quá giá trị tối đa có thể biểu diễn và trở thành inf. exp(89) gây overflow float32. |
| Underflow | "Number too small" | Một kết quả gần 0 hơn số dương nhỏ nhất có thể biểu diễn và trở thành 0.0. exp(-104) gây underflow float32. |
| Log-sum-exp trick | "Subtract the max first" | Tính log(sum(exp(x))) bằng cách tách riêng exp(max(x)) để ngăn overflow và underflow. Dùng trong softmax, cross-entropy, và các phép toán log-probability. |
| Stable softmax | "Softmax that does not explode" | Trừ max(logits) trước khi lấy exponential. Kết quả giống hệt về mặt số học, nhưng không thể overflow. |
| Gradient checking | "Verify your backprop" | So sánh analytical gradient từ backpropagation với numerical gradient từ finite differences để bắt bug implementation. |
| Mixed precision | "Float16 forward, float32 backward" | Dùng float precision thấp cho các phép toán cần tốc độ, và float precision cao cho các phép toán nhạy cảm về mặt số học. Tốc độ tăng điển hình là 2-3 lần. |
| Loss scaling | "Prevent gradient underflow" | Nhân loss với một hằng số lớn trước backprop để gradient nằm trong dải biểu diễn được của float16, rồi chia lại cho cùng hằng số đó trước khi update weight. |
| bfloat16 | "Brain floating point" | Định dạng 16-bit của Google với 8 exponent bit (cùng range với float32) và 7 mantissa bit (ít precision hơn float16). Được ưu tiên cho training. |
| Gradient clipping | "Cap the gradient norm" | Scale gradient vector sao cho norm của nó không vượt quá một ngưỡng. Ngăn exploding gradient phá hỏng weight. |
| NaN | "Not a Number" | Giá trị float đặc biệt sinh ra từ các phép toán không xác định (0/0, inf-inf, sqrt(-1)). Lan truyền qua mọi phép tính tiếp theo. |
| Inf | "Infinity" | Giá trị float đặc biệt sinh ra từ overflow hoặc chia cho 0. Có thể kết hợp để tạo ra NaN (inf - inf, inf * 0). |
| Numerical gradient | "Brute force derivative" | Xấp xỉ đạo hàm bằng cách tính f(x+h) và f(x-h) rồi chia cho 2h. Chậm nhưng đáng tin cậy để kiểm chứng. |

## Further Reading

- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (Goldberg 1991)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) -- tài liệu tham khảo kinh điển, dày đặc nhưng đầy đủ
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740) -- paper của NVIDIA giới thiệu loss scaling cho float16 training
- [AMP: Automatic Mixed Precision (PyTorch docs)](https://pytorch.org/docs/stable/amp.html) -- hướng dẫn thực hành mixed precision trong PyTorch
- [bfloat16 format (Google Cloud TPU docs)](https://cloud.google.com/tpu/docs/bfloat16) -- vì sao Google chọn định dạng này cho TPU
- [Kahan Summation (Wikipedia)](https://en.wikipedia.org/wiki/Kahan_summation_algorithm) -- thuật toán giảm rounding error khi cộng floating point
