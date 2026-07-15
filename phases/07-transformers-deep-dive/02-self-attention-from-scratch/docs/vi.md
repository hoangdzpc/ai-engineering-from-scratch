# Self-Attention from Scratch

> Attention là một bảng tra cứu (lookup table) nơi mỗi từ tự hỏi "ai quan trọng với tôi?" - và học ra câu trả lời.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Phase 3 (Deep Learning Core), Phase 5 Lesson 10 (Sequence-to-Sequence)
**Thời lượng:** ~90 phút

## Learning Objectives

- Cài đặt scaled dot-product self-attention từ đầu chỉ bằng NumPy, bao gồm các phép chiếu query/key/value và tổng có trọng số dùng softmax
- Xây dựng một lớp multi-head attention biết tách head, tính attention song song trên từng head, rồi ghép (concatenate) kết quả lại
- Theo dõi cách ma trận attention nắm bắt quan hệ giữa các token, và giải thích vì sao việc scale bằng sqrt(d_k) giúp tránh softmax bị bão hòa (saturation)
- Áp dụng causal masking để biến attention hai chiều thành attention autoregressive (kiểu decoder)

## The Problem

RNN xử lý chuỗi từng token một. Đến khi bạn xử lý tới token thứ 50, thông tin từ token 1 đã bị ép qua 50 bước nén. Các phụ thuộc tầm xa (long-range dependencies) bị nghiền vào một hidden state kích thước cố định - một nút thắt cổ chai mà dù có bao nhiêu gating của LSTM cũng không giải quyết triệt để.

Bài báo Bahdanau attention năm 2014 đã chỉ ra hướng khắc phục: để decoder nhìn lại toàn bộ các vị trí của encoder và tự quyết định vị trí nào quan trọng cho bước hiện tại. Nhưng cơ chế đó vẫn chỉ được gắn thêm vào một RNN. Bài báo "Attention Is All You Need" năm 2017 đặt ra một câu hỏi sắc bén hơn: nếu attention là cơ chế *duy nhất* thì sao? Không recurrence. Không convolution. Chỉ có attention.

Self-attention cho phép mọi vị trí trong chuỗi chú ý (attend) đến mọi vị trí khác chỉ trong một bước song song duy nhất. Đó là điều khiến transformer trở nên nhanh, có khả năng mở rộng (scalable), và chiếm ưu thế.

## The Concept

### The Database Lookup Analogy

Hãy hình dung attention như một phép tra cứu cơ sở dữ liệu "mềm":

```
Traditional database:
  Query: "capital of France"  -->  exact match  -->  "Paris"

Attention:
  Query: "capital of France"  -->  similarity to ALL keys  -->  weighted blend of ALL values
```

Mỗi token tạo ra ba vector:
- **Query (Q)**: "Tôi đang tìm kiếm điều gì?"
- **Key (K)**: "Tôi chứa đựng điều gì?"
- **Value (V)**: "Tôi cung cấp thông tin gì nếu được chọn?"

Tích vô hướng (dot product) giữa một query và toàn bộ key tạo ra các điểm số attention (attention scores). Điểm số cao nghĩa là "key này khớp với query của tôi". Những điểm số đó dùng để gán trọng số cho các value. Output là tổng có trọng số của các value.

### Q, K, V Computation

Mỗi embedding của token được chiếu qua ba ma trận weight đã học:

```
Input embeddings (sequence of n tokens, each d-dimensional):

  X = [x1, x2, x3, ..., xn]       shape: (n, d)

Three weight matrices:

  Wq  shape: (d, dk)
  Wk  shape: (d, dk)
  Wv  shape: (d, dv)

Projections:

  Q = X @ Wq    shape: (n, dk)      each token's query
  K = X @ Wk    shape: (n, dk)      each token's key
  V = X @ Wv    shape: (n, dv)      each token's value
```

Về mặt hình ảnh, với một token:

```
             Wq
  x_i ------[*]------> q_i    "What am I looking for?"
       |
       |     Wk
       +----[*]------> k_i    "What do I contain?"
       |
       |     Wv
       +----[*]------> v_i    "What do I offer?"
```

### The Attention Matrix

Khi đã có Q, K, V cho tất cả các token, các điểm số attention tạo thành một ma trận:

```
Scores = Q @ K^T    shape: (n, n)

              k1    k2    k3    k4    k5
        +-----+-----+-----+-----+-----+
   q1   | 2.1 | 0.3 | 0.1 | 0.8 | 0.2 |   <- how much q1 attends to each key
        +-----+-----+-----+-----+-----+
   q2   | 0.4 | 1.9 | 0.7 | 0.1 | 0.3 |
        +-----+-----+-----+-----+-----+
   q3   | 0.2 | 0.6 | 2.3 | 0.5 | 0.1 |
        +-----+-----+-----+-----+-----+
   q4   | 0.9 | 0.1 | 0.4 | 1.7 | 0.6 |
        +-----+-----+-----+-----+-----+
   q5   | 0.1 | 0.3 | 0.2 | 0.5 | 2.0 |
        +-----+-----+-----+-----+-----+

Each row: one token's attention over the entire sequence
```

Hãy quan sát từng query một lượt qua các key: mỗi hàng chấm điểm cho mọi token, softmax biến các điểm số đó thành trọng số, và context vector chính là tổng có trọng số của các value.

```figure
attention-matrix
```

### Why Scale?

Tích vô hướng tăng lên theo số chiều dk. Nếu dk = 64, tích vô hướng có thể rơi vào khoảng hàng chục, đẩy softmax vào vùng mà gradient bị biến mất (vanish). Cách khắc phục: chia cho sqrt(dk).

```
Scaled scores = (Q @ K^T) / sqrt(dk)
```

Điều này giữ giá trị nằm trong khoảng mà softmax vẫn tạo ra gradient hữu ích.

### Softmax Turns Scores into Weights

Softmax biến các điểm số thô thành một phân phối xác suất trên mỗi hàng:

```
Raw scores for q1:   [2.1, 0.3, 0.1, 0.8, 0.2]
                            |
                         softmax
                            |
Attention weights:   [0.52, 0.09, 0.07, 0.14, 0.08]   (sums to ~1.0)
```

Giờ mỗi token có một tập trọng số cho biết nên chú ý bao nhiêu đến mọi token khác.

### Weighted Sum of Values

Output cuối cùng cho mỗi token là tổng có trọng số của toàn bộ vector value:

```
output_i = sum( attention_weight[i][j] * v_j  for all j )

For token 1:
  output_1 = 0.52 * v1 + 0.09 * v2 + 0.07 * v3 + 0.14 * v4 + 0.08 * v5
```

### Full Pipeline

```mermaid
flowchart LR
  X["X (input)"] --> Q["Q = X · Wq"]
  X --> K["K = X · Wk"]
  X --> V["V = X · Wv"]
  Q --> S["Q · Kᵀ / √dk"]
  K --> S
  S --> SM["softmax"]
  SM --> WS["weighted sum"]
  V --> WS
  WS --> O["output"]
```

Công thức gói gọn trong một dòng:

```
Attention(Q, K, V) = softmax( Q @ K^T / sqrt(dk) ) @ V
```

```figure
softmax-attention-scaling
```

## Build It

### Step 1: Softmax from scratch

Softmax biến các logit thô thành xác suất. Trừ đi giá trị max để đảm bảo ổn định số học (numerical stability).

```python
import numpy as np

def softmax(x):
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

logits = np.array([2.0, 1.0, 0.1])
print(f"logits:  {logits}")
print(f"softmax: {softmax(logits)}")
print(f"sum:     {softmax(logits).sum():.4f}")
```

### Step 2: Scaled dot-product attention

Hàm cốt lõi. Nhận vào các ma trận Q, K, V và trả về output attention cùng với ma trận trọng số.

```python
def scaled_dot_product_attention(Q, K, V):
    dk = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(dk)
    weights = softmax(scores)
    output = weights @ V
    return output, weights
```

### Step 3: Self-attention class with learned projections

Một module self-attention hoàn chỉnh với các ma trận weight Wq, Wk, Wv được khởi tạo theo kiểu scaling giống Xavier.

```python
class SelfAttention:
    def __init__(self, d_model, dk, dv, seed=42):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (d_model + dk))
        self.Wq = rng.normal(0, scale, (d_model, dk))
        self.Wk = rng.normal(0, scale, (d_model, dk))
        scale_v = np.sqrt(2.0 / (d_model + dv))
        self.Wv = rng.normal(0, scale_v, (d_model, dv))
        self.dk = dk

    def forward(self, X):
        Q = X @ self.Wq
        K = X @ self.Wk
        V = X @ self.Wv
        output, weights = scaled_dot_product_attention(Q, K, V)
        return output, weights
```

### Step 4: Run it on a sentence

Tạo embedding giả cho một câu và quan sát trọng số attention.

```python
sentence = ["The", "cat", "sat", "on", "the", "mat"]
n_tokens = len(sentence)
d_model = 8
dk = 4
dv = 4

rng = np.random.default_rng(42)
X = rng.normal(0, 1, (n_tokens, d_model))

attn = SelfAttention(d_model, dk, dv, seed=42)
output, weights = attn.forward(X)

print("Attention weights (each row: where that token looks):\n")
print(f"{'':>6}", end="")
for token in sentence:
    print(f"{token:>6}", end="")
print()

for i, token in enumerate(sentence):
    print(f"{token:>6}", end="")
    for j in range(n_tokens):
        w = weights[i][j]
        print(f"{w:6.3f}", end="")
    print()
```

### Step 5: Visualize attention with ASCII heatmap

Ánh xạ trọng số attention sang ký tự để có một hình dung nhanh.

```python
def ascii_heatmap(weights, tokens, chars=" ░▒▓█"):
    n = len(tokens)
    print(f"\n{'':>6}", end="")
    for t in tokens:
        print(f"{t:>6}", end="")
    print()

    for i in range(n):
        print(f"{tokens[i]:>6}", end="")
        for j in range(n):
            level = int(weights[i][j] * (len(chars) - 1) / weights.max())
            level = min(level, len(chars) - 1)
            print(f"{'  ' + chars[level] + '   '}", end="")
        print()

ascii_heatmap(weights, sentence)
```

## Use It

`nn.MultiheadAttention` của PyTorch làm chính xác những gì chúng ta vừa xây, cộng thêm việc tách multi-head và phép chiếu output:

```python
import torch
import torch.nn as nn

d_model = 8
n_heads = 2
seq_len = 6

mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)

X_torch = torch.randn(1, seq_len, d_model)

output, attn_weights = mha(X_torch, X_torch, X_torch)

print(f"Input shape:            {X_torch.shape}")
print(f"Output shape:           {output.shape}")
print(f"Attention weight shape: {attn_weights.shape}")
print(f"\nAttn weights (averaged over heads):")
print(attn_weights[0].detach().numpy().round(3))
```

Khác biệt then chốt: multi-head attention chạy song song nhiều hàm attention, mỗi hàm có phép chiếu Q, K, V riêng với kích thước dk = d_model / n_heads, rồi ghép kết quả lại. Điều này cho phép model chú ý đến nhiều loại quan hệ khác nhau cùng một lúc.

## Ship It

Lesson này tạo ra:
- `outputs/prompt-attention-explainer.md` - một prompt để giải thích attention thông qua ẩn dụ tra cứu cơ sở dữ liệu

## Exercises

1. Sửa `scaled_dot_product_attention` để nhận thêm một ma trận mask tùy chọn, đặt một số vị trí nhất định thành âm vô cực trước khi đưa vào softmax (đây chính là cách causal/decoder masking hoạt động)
2. Cài đặt multi-head attention từ đầu: tách Q, K, V thành `n_heads` phần, chạy attention trên từng phần, ghép lại, rồi chiếu qua một ma trận weight cuối Wo
3. Lấy hai câu khác nhau có cùng độ dài, đưa qua cùng một instance SelfAttention, và so sánh các pattern attention của chúng. Điều gì thay đổi? Điều gì giữ nguyên?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Query (Q) | "Vector câu hỏi" | Một phép chiếu đã học của input, đại diện cho thông tin mà token này đang tìm kiếm |
| Key (K) | "Vector nhãn" | Một phép chiếu đã học đại diện cho thông tin mà token này chứa đựng, được so khớp với các query |
| Value (V) | "Vector nội dung" | Một phép chiếu đã học mang thông tin thực sự, được tổng hợp lại dựa trên điểm số attention |
| Scaled dot-product attention | "Công thức attention" | softmax(QK^T / sqrt(dk)) @ V - việc scale giúp tránh softmax bị bão hòa ở số chiều cao |
| Self-attention | "Token nhìn vào chính nó và các token khác" | Attention mà Q, K, V đều đến từ cùng một chuỗi, cho phép mọi vị trí chú ý đến mọi vị trí khác |
| Attention weights | "Mức độ tập trung" | Một phân phối xác suất trên các vị trí, được tạo ra bởi softmax trên các tích vô hướng đã scale |
| Multi-head attention | "Attention chạy song song" | Chạy nhiều hàm attention với các phép chiếu khác nhau, rồi ghép kết quả lại để có biểu diễn phong phú hơn |

## Further Reading

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) - bài báo transformer gốc
- [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/) - bài viết minh họa trực quan tốt nhất về toàn bộ kiến trúc
- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/) - cài đặt PyTorch từng dòng kèm giải thích
