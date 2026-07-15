# Positional Encoding — Sinusoidal, RoPE, ALiBi

> Attention vốn permutation-invariant (bất biến với hoán vị). "The cat sat on the mat" và "mat the on sat cat the" sẽ cho ra cùng một output nếu không có tín hiệu vị trí. Ba thuật toán khắc phục vấn đề này, mỗi thuật toán đặt cược theo một cách hiểu khác nhau về "vị trí" là gì.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 7 · 02 (Self-Attention), Phase 7 · 03 (Multi-Head Attention)
**Time:** ~45 phút

## Vấn Đề

Scaled dot-product attention vốn không quan tâm đến thứ tự. Ma trận attention `softmax(Q K^T / √d) V` được tính từ độ tương đồng giữa các cặp (pairwise similarities). Xáo trộn các hàng của `X`, thì các hàng của output cũng bị xáo trộn tương ứng. Không có thành phần nào bên trong attention quan tâm đến vị trí cả.

Đây không phải là lỗi nếu ta chỉ cần một mô hình dạng bag-of-words. Nhưng với ngôn ngữ, code, audio, video, tức bất kỳ thứ gì mà thứ tự mang ý nghĩa, đây lại là vấn đề chí mạng.

Giải pháp là phải đưa thông tin vị trí vào embedding bằng cách nào đó. Có ba giai đoạn giải pháp:

1. **Absolute sinusoidal** (Vaswani 2017). Cộng thêm `sin/cos` của vị trí vào embedding. Đơn giản, không cần học, nhưng extrapolate (ngoại suy) kém khi vượt quá độ dài đã huấn luyện.
2. **RoPE, Rotary Position Embeddings** (Su 2021). Xoay các vector Q và K theo một góc tỷ lệ với vị trí. Mã hóa vị trí *tương đối* (relative) trực tiếp vào dot product. Là lựa chọn thống trị vào năm 2026.
3. **ALiBi, Attention with Linear Biases** (Press 2022). Bỏ hẳn embedding; thay vào đó cộng thêm một penalty tuyến tính theo từng head vào attention score, dựa trên khoảng cách. Khả năng extrapolate độ dài rất tốt.

Tính đến năm 2026, hầu như mọi frontier open model đều dùng RoPE: Llama 2/3/4, Qwen 2/3, Mistral, Mixtral, DeepSeek-V3, Kimi. Một số ít mô hình long-context dùng ALiBi hoặc các biến thể hiện đại của nó. Absolute sinusoidal giờ chỉ còn mang tính lịch sử.

## Khái Niệm

![Sinusoidal absolute vs RoPE rotations vs ALiBi distance bias](../assets/positional-encoding.svg)

### Absolute sinusoidal

Tính trước một ma trận cố định `PE` có shape `(max_len, d_model)`:

```
PE[pos, 2i]   = sin(pos / 10000^(2i / d_model))
PE[pos, 2i+1] = cos(pos / 10000^(2i / d_model))
```

Sau đó `X' = X + PE[:N]` trước khi đưa vào attention. Mỗi dimension là một sinusoid ở một tần số khác nhau. Model sẽ học cách đọc vị trí từ pattern pha (phase pattern) này. Cách này thất bại khi vượt quá `max_len`: chẳng có gì cho model biết chuyện gì xảy ra ở vị trí 2048 khi nó chỉ từng thấy các vị trí 0 đến 2047.

### RoPE

Xoay các vector Q và K (không phải embedding). Với mỗi cặp dimension `(2i, 2i+1)`:

```
[q'_2i    ]   [ cos(pos·θ_i)  -sin(pos·θ_i) ] [q_2i   ]
[q'_2i+1  ] = [ sin(pos·θ_i)   cos(pos·θ_i) ] [q_2i+1 ]

θ_i = base^(-2i / d_head),  base = 10000 mặc định
```

Áp dụng cùng phép xoay đó lên key với vị trí `pos_k`. Dot product `q'_m · k'_n` khi đó trở thành một hàm chỉ phụ thuộc vào `(m - n)`. Nói cách khác: **attention score chỉ phụ thuộc vào khoảng cách tương đối**, mặc dù phép xoay được xác định dựa trên vị trí tuyệt đối. Một mẹo rất đẹp.

Mở rộng RoPE: `base` có thể được scale (NTK-aware, YaRN, LongRoPE) để extrapolate sang context dài hơn mà không cần huấn luyện lại. Llama 3 đã mở rộng context từ 8K lên 128K bằng cách này.

### ALiBi

Bỏ hẳn cách dùng embedding. Thêm bias trực tiếp vào attention score:

```
attn_score[i, j] = (q_i · k_j) / √d  -  m_h · |i - j|
```

Trong đó `m_h` là một slope (độ dốc) riêng cho từng head (ví dụ `1 / 2^(8·h/H)`). Các token gần nhau được tăng điểm; token xa bị phạt. Không tốn thêm chi phí lúc huấn luyện. Bài báo cho thấy khả năng extrapolate độ dài của ALiBi vượt trội hơn sinusoidal, và ngang bằng RoPE ở đúng độ dài đã huấn luyện gốc.

### Nên chọn gì vào năm 2026

| Variant | Extrapolation | Chi phí huấn luyện | Được dùng bởi |
|---------|---------------|---------------|---------|
| Absolute sinusoidal | kém | miễn phí | transformer nguyên bản, BERT thời kỳ đầu |
| Learned absolute | không có | rất nhỏ | GPT-2, GPT-3 |
| RoPE | tốt nếu có scaling | miễn phí | Llama 2/3/4, Qwen 2/3, Mistral, DeepSeek-V3, Kimi |
| RoPE + YaRN | xuất sắc | cần fine-tune stage | Qwen2-1M, Llama 3.1 128K |
| ALiBi | xuất sắc | miễn phí | BLOOM, MPT, Baichuan |

RoPE thắng thế vì nó gắn thẳng vào attention mà không cần thay đổi kiến trúc, mã hóa được vị trí tương đối, và hyperparameter `base` của nó cho một "núm vặn" (knob) rất gọn để fine-tune cho long-context.

```figure
rope-explorer
```

## Tự Xây Dựng

### Bước 1: sinusoidal encoding

Xem `code/main.py`. Chỉ cần 4 dòng tính toán:

```python
def sinusoidal(N, d):
    pe = [[0.0] * d for _ in range(N)]
    for pos in range(N):
        for i in range(d // 2):
            theta = pos / (10000 ** (2 * i / d))
            pe[pos][2 * i]     = math.sin(theta)
            pe[pos][2 * i + 1] = math.cos(theta)
    return pe
```

Cộng kết quả này vào ma trận embedding trước lớp attention đầu tiên.

### Bước 2: áp dụng RoPE lên Q, K

RoPE hoạt động in-place trên Q và K. Với mỗi cặp dimension:

```python
def apply_rope(x, pos, base=10000):
    d = len(x)
    out = list(x)
    for i in range(d // 2):
        theta = pos / (base ** (2 * i / d))
        c, s = math.cos(theta), math.sin(theta)
        a, b = x[2 * i], x[2 * i + 1]
        out[2 * i]     = a * c - b * s
        out[2 * i + 1] = a * s + b * c
    return out
```

Điểm mấu chốt: áp dụng cùng một hàm này lên Q tại vị trí `m` và K tại vị trí `n`. Dot product giữa chúng khi đó sẽ mang một hệ số `cos((m-n)·θ_i)` trên mỗi cặp tọa độ. Attention học được vị trí tương đối mà không tốn thêm chi phí nào.

### Bước 3: slope và bias của ALiBi

```python
def alibi_bias(n_heads, seq_len):
    # slope_h = 2 ** (-8 * h / n_heads) for h = 1..n_heads
    slopes = [2 ** (-8 * (h + 1) / n_heads) for h in range(n_heads)]
    bias = []
    for m in slopes:
        row = [[-m * abs(i - j) for j in range(seq_len)] for i in range(seq_len)]
        bias.append(row)
    return bias  # cộng vào attention scores trước softmax
```

Cộng `bias[h]` vào ma trận attention score `(seq_len, seq_len)` của head `h`, rồi mới softmax.

### Bước 4: kiểm chứng tính chất relative-distance của RoPE

Chọn hai vector ngẫu nhiên `a, b`. Xoay chúng theo `(pos_a, pos_b)`. Rồi xoay lại theo `(pos_a + k, pos_b + k)`. Cả hai dot product phải khớp nhau trong sai số floating-point. Tính chất này chính là điểm cốt lõi của RoPE: nó bất biến với offset tuyệt đối, chỉ khoảng cách tương đối mới quan trọng.

## Ứng Dụng Thực Tế

PyTorch 2.5+ cung cấp sẵn các tiện ích RoPE trong `torch.nn.functional`. Phần lớn code production dùng `flash_attn` hoặc `xformers`, nơi RoPE được áp dụng ngay bên trong attention kernel.

```python
from transformers import AutoModel
model = AutoModel.from_pretrained("meta-llama/Llama-3.2-3B")
# model.config.rope_scaling → {"type": "yarn", "factor": 32.0, "original_max_position_embeddings": 8192}
```

**Các mẹo long-context năm 2026:**

- **NTK-aware interpolation.** Rescale `base` thành `base * (scale_factor)^(d/(d-2))` khi mở rộng từ 4K lên 16K+.
- **YaRN.** Cách interpolation thông minh hơn, giữ được attention entropy trên context dài. Llama 3.1 128K dùng phương pháp này.
- **LongRoPE.** Phương pháp năm 2024 của Microsoft, dùng evolutionary search để chọn scale factor cho từng dimension. Phi-3-Long dùng phương pháp này.
- **Position interpolation + fine-tuning.** Chỉ cần thu nhỏ position theo hệ số mở rộng rồi fine-tune với 1 đến 5 tỷ token. Hiệu quả đến bất ngờ.

## Triển Khai (Ship It)

Xem `outputs/skill-positional-encoding-picker.md`. Skill này chọn ra chiến lược encoding cho một model mới, dựa trên độ dài context mục tiêu, nhu cầu extrapolation, và ngân sách huấn luyện.

## Bài Tập

1. **Dễ.** Vẽ heatmap của ma trận sinusoidal `PE` với `max_len=512, d=128`. Xác nhận pattern "các sọc rộng dần khi chỉ số dimension tăng".
2. **Trung bình.** Cài đặt NTK-aware RoPE scaling. Huấn luyện một LM nhỏ trên các sequence dài 256, rồi test ở độ dài 1024 với và không có scaling. Đo perplexity.
3. **Khó.** Cài đặt cả ALiBi và RoPE trong cùng một attention module. Huấn luyện một transformer 4 lớp trên tác vụ copy với sequence dài 512. Extrapolate lên 2048 lúc test. So sánh mức độ suy giảm chất lượng.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Positional encoding | "Cho attention biết về thứ tự" | Bất kỳ tín hiệu nào được thêm vào embedding hoặc attention để mã hóa vị trí. |
| Sinusoidal | "Cái nguyên bản" | `sin/cos` ở các tần số dạng cấp số nhân, cộng vào embedding; không extrapolate được. |
| RoPE | "Rotary embeddings" | Xoay Q, K theo một góc phụ thuộc vị trí; dot product mã hóa khoảng cách tương đối. |
| ALiBi | "Mẹo linear bias" | Cộng thêm `-m·\|i-j\|` vào attention score; không cần embedding, extrapolate rất tốt. |
| base | "Núm vặn của RoPE" | Hệ số scale tần số trong RoPE; tăng lên để mở rộng context lúc inference. |
| NTK-aware | "Một mẹo scaling của RoPE" | Rescale `base` để các dimension tần số cao không bị nén lại khi context mở rộng. |
| YaRN | "Cái phiên bản xịn" | Interpolation + extrapolation theo từng dimension, giữ được attention entropy. |
| Extrapolation | "Hoạt động được ngoài độ dài đã huấn luyện" | Cơ chế vị trí có cho ra output đúng khi vượt quá `max_len` đã thấy lúc huấn luyện không? |

## Đọc Thêm

- [Vaswani et al. (2017). Attention Is All You Need §3.5](https://arxiv.org/abs/1706.03762), sinusoidal nguyên bản.
- [Su et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), bài báo về RoPE.
- [Press, Smith, Lewis (2021). Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409), ALiBi.
- [Peng et al. (2023). YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071), phương pháp scaling RoPE hiện đại nhất.
- [Chen et al. (2023). Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595), bài báo long-context Llama 2 của Meta.
- [Ding et al. (2024). LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753), phương pháp của Microsoft, được Phi-3-Long dùng và được nhắc đến trong phần Ứng Dụng Thực Tế.
- [HuggingFace Transformers — `modeling_rope_utils.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py), các cài đặt cấp production cho mọi kiểu RoPE scaling (default, linear, dynamic, YaRN, LongRoPE, Llama-3).
