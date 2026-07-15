# Multi-Head Attention

> Một attention head chỉ học được một mối quan hệ tại một thời điểm. Tám heads học được tám. Heads gần như miễn phí. Cứ dùng nhiều hơn.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 7 · 02 (Self-Attention from Scratch)
**Thời gian:** ~75 phút

## Vấn Đề

Một self-attention head duy nhất chỉ tính ra một attention matrix. Ma trận đó chỉ nắm bắt được một loại quan hệ, thường là loại giúp giảm loss nhiều nhất theo tín hiệu huấn luyện. Nếu dữ liệu của bạn có subject-verb agreement, co-reference, discourse tầm xa, và syntactic chunking đan xen với nhau, một head duy nhất sẽ trộn lẫn tất cả vào một phân phối soft-max, làm mất đi một nửa tín hiệu.

Giải pháp từ paper Vaswani năm 2017: chạy song song nhiều attention function, mỗi cái có Q, K, V projection riêng, rồi ghép (concatenate) các output lại. Mỗi head hoạt động trong một subspace nhỏ hơn với số chiều `d_model / n_heads`. Tổng số tham số không đổi. Khả năng biểu diễn (expressive power) thì tăng lên.

Multi-head attention là mặc định mà mọi transformer năm 2026 đều dùng. Điều còn phải bàn cãi chỉ là *bao nhiêu* heads và liệu keys với values có chia sẻ projection hay không (Grouped-Query Attention, Multi-Query Attention, Multi-head Latent Attention).

## Khái Niệm

![Multi-head attention splits, attends, concatenates](../assets/multi-head-attention.svg)

**Split (Tách).** Lấy `X` có shape `(N, d_model)`. Project ra Q, K, V, mỗi cái có shape `(N, d_model)`. Reshape thành `(N, n_heads, d_head)` với `d_head = d_model / n_heads`. Transpose thành `(n_heads, N, d_head)`.

**Attend song song.** Chạy scaled dot-product attention bên trong từng head. Mỗi head cho ra `(N, d_head)`. Các heads hoạt động trên các subspace khác nhau của embedding và không hề "nói chuyện" với nhau trong suốt quá trình tính attention.

**Concatenate và project.** Xếp các heads lại thành `(N, d_model)` rồi nhân với một learned output matrix `W_o` có shape `(d_model, d_model)`. `W_o` chính là nơi các heads được trộn lại với nhau.

**Tại sao nó hoạt động.** Mỗi head có thể chuyên biệt hóa mà không phải cạnh tranh với các head khác về "ngân sách" biểu diễn. Các nghiên cứu probing từ 2019-2024 cho thấy các head có vai trò khác biệt rõ rệt: positional heads, head chỉ chú ý vào token trước đó, copy heads, named-entity heads, induction heads (thứ nằm bên dưới khả năng in-context learning).

**Dòng chảy các biến thể năm 2026:**

| Biến thể | Q heads | K/V heads | Được dùng bởi |
|---------|---------|-----------|---------|
| Multi-head (MHA) | N | N | GPT-2, BERT, T5 |
| Multi-query (MQA) | N | 1 | PaLM, Falcon |
| Grouped-query (GQA) | N | G (ví dụ N/8) | Llama 2 70B, Llama 3+, Qwen 2+, Mistral |
| Multi-head latent (MLA) | N | nén xuống low-rank | DeepSeek-V2, V3 |

GQA là lựa chọn mặc định hiện đại vì nó cắt giảm bộ nhớ KV-cache đi một hệ số `N/G` trong khi vẫn giữ chất lượng gần như nguyên vẹn. MLA đi xa hơn bằng cách nén K/V vào một latent space, rồi project ngược lại tại thời điểm tính toán, tốn thêm FLOPs nhưng tiết kiệm bộ nhớ nhiều hơn hẳn.

```figure
multihead-split
```

## Xây Dựng

### Bước 1: tách heads từ single-head attention đã có sẵn

Lấy `SelfAttention` từ Bài 02 và bọc nó với một cặp split/concat. Xem `code/main.py` để có phần triển khai bằng numpy; logic như sau:

```python
def split_heads(X, n_heads):
    n, d = X.shape
    d_head = d // n_heads
    return X.reshape(n, n_heads, d_head).transpose(1, 0, 2)  # (heads, n, d_head)

def combine_heads(H):
    h, n, d_head = H.shape
    return H.transpose(1, 0, 2).reshape(n, h * d_head)
```

Chỉ một reshape và một transpose. Không cần vòng lặp. Đây chính xác là những gì PyTorch làm bên trong `nn.MultiheadAttention`.

### Bước 2: chạy scaled-dot-product attention cho từng head

Mỗi head nhận một lát cắt (slice) riêng của Q, K, V. Attention trở thành một phép matmul theo batch:

```python
def mha_forward(X, W_q, W_k, W_v, W_o, n_heads):
    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v
    Qh = split_heads(Q, n_heads)         # (heads, n, d_head)
    Kh = split_heads(K, n_heads)
    Vh = split_heads(V, n_heads)
    scores = Qh @ Kh.transpose(0, 2, 1) / np.sqrt(Qh.shape[-1])
    weights = softmax(scores, axis=-1)
    out = weights @ Vh                    # (heads, n, d_head)
    concat = combine_heads(out)
    return concat @ W_o, weights
```

Trên phần cứng thật, `Qh @ Kh.transpose(...)` là một phép `bmm` duy nhất. GPU nhìn thấy một phép batched matmul duy nhất có shape `(heads, N, d_head) × (heads, d_head, N) -> (heads, N, N)`. Thêm heads gần như không tốn thêm chi phí.

### Bước 3: biến thể Grouped-Query Attention

Chỉ có key và value projection thay đổi. Q vẫn có `n_heads` groups; còn K và V chỉ có `n_kv_heads < n_heads` groups và được lặp lại (repeat) để khớp với Q:

```python
def gqa_project(X, W, n_kv_heads, n_heads):
    kv = split_heads(X @ W, n_kv_heads)       # (kv_heads, n, d_head)
    repeat = n_heads // n_kv_heads
    return np.repeat(kv, repeat, axis=0)      # (n_heads, n, d_head)
```

Ở giai đoạn inference, cách này tiết kiệm bộ nhớ vì chỉ có `n_kv_heads` bản sao tồn tại trong KV cache, thay vì `n_heads`. Llama 3 70B dùng 64 query heads với chỉ 8 KV heads, tức là thu nhỏ cache đi 8 lần.

### Bước 4: dò xem mỗi head đã học được gì

Chạy MHA trên một câu ngắn với 4 heads. Với mỗi head, in ra attention matrix có shape `(N, N)`. Bạn sẽ thấy các heads khác nhau bắt được các cấu trúc khác nhau ngay cả khi khởi tạo ngẫu nhiên, điều này một phần là tín hiệu thật, một phần là do tính đối xứng xoay (rotational symmetry) trong các subspace.

## Sử Dụng

Trong PyTorch, phiên bản một dòng:

```python
import torch.nn as nn

mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
```

GQA kể từ PyTorch 2.5+:

```python
from torch.nn.functional import scaled_dot_product_attention

# scaled_dot_product_attention tự động dispatch sang Flash Attention trên CUDA.
# Với GQA, truyền Q có shape (B, n_heads, N, d_head) và K,V có shape
# (B, n_kv_heads, N, d_head). PyTorch tự xử lý việc repeat.
out = scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
```

**Nên dùng bao nhiêu heads?** Quy tắc thực nghiệm (rules of thumb) từ các mô hình production năm 2026:

| Kích thước mô hình | d_model | n_heads | d_head |
|------------|---------|---------|--------|
| Small (~125M) | 768 | 12 | 64 |
| Base (~350M) | 1024 | 16 | 64 |
| Large (~1B) | 2048 | 16 | 128 |
| Frontier (~70B) | 8192 | 64 | 128 |

`d_head` gần như luôn rơi vào 64 hoặc 128. Đây chính là đơn vị đo lường một head có thể "nhìn thấy" được bao nhiêu. Xuống dưới 32 thì các heads bắt đầu "đánh nhau" với hệ số scaling `sqrt(d_head)`; vượt trên 256 thì bạn mất đi lợi ích của việc có "nhiều chuyên gia nhỏ".

## Triển Khai

Xem `outputs/skill-mha-configurator.md`. Skill này gợi ý số lượng heads, số lượng kv-head, và chiến lược projection cho một transformer mới dựa trên ngân sách tham số, độ dài chuỗi (sequence length), và mục tiêu triển khai (deployment target).

## Bài Tập

1. **Dễ.** Lấy MHA từ `code/main.py` và đổi `n_heads` từ 1 lên 16 trong khi giữ cố định `d_model=64`. Vẽ đồ thị loss của một mô hình one-layer nhỏ trên một synthetic copy task. Nhiều heads hơn thì giúp ích, đạt ngưỡng bão hòa (plateau), hay làm hại?
2. **Trung bình.** Triển khai MQA (một KV head dùng chung cho tất cả query heads). Đo xem số lượng tham số giảm bao nhiêu so với MHA đầy đủ. Tính xem kích thước KV-cache thu nhỏ bao nhiêu tại thời điểm inference với N=2048.
3. **Khó.** Triển khai một phiên bản thu nhỏ của Multi-head Latent Attention: nén K,V thành một latent hạng-`r` (rank-`r`), lưu latent đó trong KV cache, giải nén (decompress) tại thời điểm tính attention. Với giá trị `r` nào thì bộ nhớ cache tụt xuống dưới 1/8 so với MHA đầy đủ trong khi chất lượng vẫn nằm trong khoảng 1 bit so với validation ppl?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Head | "Một attention circuit đơn lẻ" | Một Q/K/V projection có số chiều `d_head = d_model / n_heads` với attention matrix riêng của nó. |
| d_head | "Head dimension" | Độ rộng hidden riêng của mỗi head; trong production gần như luôn là 64 hoặc 128. |
| Split / combine | "Các thủ thuật reshape" | Reshape+transpose `(N, d_model) ↔ (n_heads, N, d_head)` xung quanh attention. |
| W_o | "Output projection" | Ma trận `(d_model, d_model)` được áp dụng sau khi ghép các heads lại; nơi các heads được trộn với nhau. |
| MQA | "Một KV head" | Multi-Query Attention: một K/V projection dùng chung duy nhất. KV cache nhỏ nhất, mất một chút chất lượng. |
| GQA | "Mặc định kể từ Llama 2" | Grouped-Query Attention với `n_kv_heads < n_heads`; lặp lại để khớp với Q. |
| MLA | "Chiêu của DeepSeek" | Multi-head Latent Attention: K,V được nén thành latent hạng thấp (low-rank), giải nén tại thời điểm attend. |
| Induction head | "Circuit đứng sau in-context learning" | Một cặp heads phát hiện các lần xuất hiện trước đó và copy lại phần theo sau chúng. |

## Đọc Thêm

- [Vaswani et al. (2017). Attention Is All You Need §3.2.2](https://arxiv.org/abs/1706.03762), đặc tả gốc về multi-head.
- [Shazeer (2019). Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150), paper về MQA.
- [Ainslie et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245), cách chuyển đổi MHA sang GQA sau khi huấn luyện.
- [DeepSeek-AI (2024). DeepSeek-V2 Technical Report](https://arxiv.org/abs/2405.04434), về MLA và lý do nó vượt trội hơn MHA/GQA về bộ nhớ cache.
- [Olsson et al. (2022). In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html), cái nhìn cơ chế học (mechanistic) về những gì các heads thực sự làm.
