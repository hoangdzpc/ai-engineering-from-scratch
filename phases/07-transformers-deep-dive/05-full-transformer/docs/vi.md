# Transformer Đầy Đủ, Encoder + Decoder

> Attention là ngôi sao của buổi diễn. Mọi thứ còn lại, residual, normalization, feed-forward, cross-attention, chỉ là phần khung sườn giúp bạn xếp chồng (stack) nó thật sâu.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 7 · 02 (Self-Attention), Phase 7 · 03 (Multi-Head Attention), Phase 7 · 04 (Positional Encoding)
**Thời lượng:** ~75 phút

## Vấn Đề

Một lớp attention đơn lẻ chỉ là một feature extractor, không phải một model. Một phép matmul mỗi lớp là không đủ capacity cho ngôn ngữ. Bạn cần độ sâu (depth), và độ sâu sẽ gãy nếu thiếu đúng hệ thống ống dẫn (plumbing) hỗ trợ.

Bài báo Vaswani năm 2017 đã đóng gói sáu quyết định thiết kế, biến một lớp attention thành một block có thể xếp chồng được. Mọi transformer ra đời sau đó, encoder-only (BERT), decoder-only (GPT), encoder-decoder (T5), đều kế thừa cùng một bộ khung (skeleton). Đến năm 2026, các block đã được tinh chỉnh (RMSNorm, SwiGLU, pre-norm, RoPE) nhưng bộ khung thì vẫn y hệt.

Bài học này chính là bộ khung đó. Các bài sau sẽ chuyên biệt hóa nó, bài 06 cho encoder, bài 07 cho decoder, bài 08 cho encoder-decoder.

## Khái Niệm

![Cấu trúc bên trong của encoder và decoder block, đã được nối dây](../assets/full-transformer.svg)

### Sáu thành phần

1. **Embedding + tín hiệu vị trí.** Token → vector. Vị trí được đưa vào qua RoPE (hiện đại) hoặc sinusoidal (cổ điển).
2. **Self-attention.** Mỗi vị trí attend tới mọi vị trí khác. Bị masked trong decoder.
3. **Feed-forward network (FFN).** MLP hai lớp áp dụng theo từng vị trí (position-wise): `W_2 · activation(W_1 · x)`. Tỉ lệ mở rộng mặc định là 4×.
4. **Residual connection.** `x + sublayer(x)`. Không có residual, gradient sẽ vanish (biến mất) sau khoảng ~6 lớp.
5. **Layer normalization.** `LayerNorm` hoặc `RMSNorm` (hiện đại). Giúp ổn định luồng residual (residual stream).
6. **Cross-attention (chỉ có ở decoder).** Query đến từ decoder, còn key và value đến từ output của encoder.

Hãy theo dõi một vector chảy qua một block: attention trộn lẫn (mix) thông tin giữa các vị trí, residual mang nó tiếp tục về phía trước, FFN biến đổi nó, và norm giữ cho luồng dữ liệu ổn định.

```figure
transformer-block
```

### Encoder block (dùng trong BERT, encoder của T5)

```
x → LN → MHA(self) → + → LN → FFN → + → out
                     ^              ^
                     |              |
                     └── residual ──┘
```

Encoder có tính hai chiều (bidirectional). Không có masking. Mọi vị trí đều thấy tất cả các vị trí khác.

### Decoder block (dùng trong GPT, decoder của T5)

```
x → LN → MHA(masked self) → + → LN → MHA(cross to encoder) → + → LN → FFN → + → out
```

Decoder có ba sublayer trong mỗi block. Sublayer ở giữa, cross-attention, là nơi duy nhất thông tin chảy từ encoder sang decoder. Trong kiến trúc decoder-only thuần túy (GPT), cross-attention bị lược bỏ và bạn chỉ còn lại masked self-attention + FFN.

### Pre-norm so với post-norm

Bài báo gốc: `x + sublayer(LN(x))` so với `LN(x + sublayer(x))`. Post-norm mất dần sự ưa chuộng từ khoảng năm 2019, vì nó khó huấn luyện sâu nếu không có warmup cẩn thận. Pre-norm (đặt `LN` *trước* sublayer) là mặc định của năm 2026: Llama, Qwen, GPT-3 trở lên, Mistral đều dùng nó.

### Block hiện đại hóa của năm 2026

Vaswani 2017 đưa ra LayerNorm + ReLU. Các kiến trúc hiện đại đã thay thế cả hai. Block trong production ngày nay thực chất trông như sau:

| Thành phần | 2017 | 2026 |
|-----------|------|------|
| Normalization | LayerNorm | RMSNorm |
| Activation của FFN | ReLU | SwiGLU |
| Tỉ lệ mở rộng của FFN | 4× | 2.6× (SwiGLU dùng ba ma trận, tổng số tham số vẫn tương đương) |
| Vị trí | Sinusoidal absolute | RoPE |
| Attention | Full MHA | GQA (hoặc MLA) |
| Bias term | Có | Không |

RMSNorm bỏ qua bước căn giữa theo trung bình (mean-centering) của LayerNorm (bớt một phép trừ), nhờ đó tiết kiệm compute và trên thực nghiệm vẫn ổn định ít nhất là ngang bằng. SwiGLU (`Swish(W1 x) ⊙ W3 x`) liên tục vượt trội hơn FFN dùng ReLU/GELU khoảng ~0.5 điểm perplexity (ppl) trong các bài báo Llama, PaLM và Qwen.

### Số lượng tham số

Với một block có `d_model = d` và tỉ lệ mở rộng FFN là `r`:

- MHA: `4 · d²` (các phép chiếu Q, K, V, O)
- FFN (SwiGLU): `3 · d · (r · d)` ≈ `3rd²`
- Norm: không đáng kể

Với `d = 4096, r = 2.6, layers = 32` (xấp xỉ Llama 3 8B), tổng cộng: `32 · (4·4096² + 3·2.6·4096²) ≈ 32 · (16 + 32) M = ~1.5B tham số mỗi lớp × 32 ≈ 7B` (chưa tính embedding và head). Khớp với số liệu đã công bố.

## Xây Dựng Nó

### Bước 1: các khối xây dựng cơ bản

Sử dụng class `Matrix` tối giản từ Bài 03 (được copy vào file này để đảm bảo tính độc lập):

- `layer_norm(x, eps=1e-5)`, trừ đi mean, chia cho std.
- `rms_norm(x, eps=1e-6)`, chia cho RMS. Không trừ mean.
- `gelu(x)` và `silu(x) * W3 x` (SwiGLU).
- `ffn_swiglu(x, W1, W2, W3)`.
- `encoder_block(x, params)` và `decoder_block(x, enc_out, params)`.

Xem `code/main.py` để có phần nối dây (wiring) đầy đủ.

### Bước 2: nối dây một encoder 2 lớp và một decoder 2 lớp

Xếp chồng chúng lại. Đưa output của encoder vào mọi cross-attention của decoder. Thêm một LN cuối cùng trước phép chiếu output.

```python
def encode(tokens, params):
    x = embed(tokens, params.emb) + sinusoidal(len(tokens), params.d)
    for block in params.encoder_blocks:
        x = encoder_block(x, block)
    return x

def decode(target_tokens, encoder_out, params):
    x = embed(target_tokens, params.emb) + sinusoidal(len(target_tokens), params.d)
    for block in params.decoder_blocks:
        x = decoder_block(x, encoder_out, block)
    return x
```

### Bước 3: chạy forward trên một ví dụ đồ chơi (toy)

Đưa một chuỗi nguồn 6 token và một chuỗi target 5 token đi qua model. Kiểm tra shape của output là `(5, vocab)`. Không có training, bài học này nói về kiến trúc, không phải về loss.

### Bước 4: thay bằng RMSNorm + SwiGLU

Thay LayerNorm và ReLU-FFN bằng RMSNorm và SwiGLU. Xác nhận các shape vẫn khớp. Đây chính là bản hiện đại hóa năm 2026, chỉ với một phép thay thế hàm.

## Sử Dụng Nó

Các implementation tham chiếu trong PyTorch/TF: `nn.TransformerEncoderLayer`, `nn.TransformerDecoderLayer`. Nhưng phần lớn code production năm 2026 tự viết block riêng, vì:

- Flash Attention được gọi bên trong attention, không phải thông qua `nn.MultiheadAttention`.
- GQA / MLA không có trong reference của thư viện chuẩn (stdlib).
- RoPE, RMSNorm, SwiGLU không phải là mặc định của PyTorch.

HF `transformers` có các block tham chiếu rất rõ ràng đáng để đọc: `modeling_llama.py` là block decoder-only chuẩn mực của năm 2026. Nó chỉ khoảng ~500 dòng và đáng để đọc qua một lần.

**Encoder so với decoder so với encoder-decoder, khi nào nên chọn cái nào:**

| Nhu cầu | Nên chọn | Ví dụ |
|------|------|---------|
| Classification, embeddings, QA trên văn bản | Encoder-only | BERT, DeBERTa, ModernBERT |
| Sinh văn bản, chat, code, reasoning | Decoder-only | GPT, Llama, Claude, Qwen |
| Input có cấu trúc → output có cấu trúc (dịch thuật, tóm tắt) | Encoder-decoder | T5, BART, Whisper |

Decoder-only đã chiến thắng trong lĩnh vực ngôn ngữ vì nó scale sạch nhất và xử lý được cả comprehension lẫn generation. Encoder-decoder vẫn là lựa chọn tốt nhất khi input có một "chuỗi nguồn" (source sequence) có danh tính rõ ràng (dịch thuật, nhận dạng giọng nói, các tác vụ có cấu trúc).

## Triển Khai Nó

Xem `outputs/skill-transformer-block-reviewer.md`. Skill này review một implementation transformer block mới dựa trên các mặc định của năm 2026 và gắn cờ những phần còn thiếu (pre-norm, RoPE, RMSNorm, GQA, tỉ lệ mở rộng FFN).

## Bài Tập

1. **Dễ.** Đếm số tham số trong `encoder_block` của bạn với `d_model=512, n_heads=8, ffn_expansion=4, swiglu=True`. Xác nhận bằng cách implement block đó và dùng `sum(p.numel() for p in block.parameters())`.
2. **Trung bình.** Chuyển từ post-norm sang pre-norm. Khởi tạo cả hai và đo activation norm sau 12 lớp xếp chồng trên input ngẫu nhiên. Activation của post-norm sẽ bùng nổ (explode); của pre-norm nên vẫn ở trong giới hạn kiểm soát được.
3. **Khó.** Implement một encoder-decoder 4 lớp trên một tác vụ copy đồ chơi (copy `x` theo thứ tự đảo ngược). Train 100 bước. Báo cáo loss. Sau đó thay bằng RMSNorm + SwiGLU + RoPE, xem loss có giảm không?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Block | "Một layer transformer" | Chồng của norm + attention + norm + FFN, được bọc trong các residual connection. |
| Residual | "Skip connection" | Output dạng `x + f(x)`; cho phép gradient chảy xuyên qua các stack sâu. |
| Pre-norm | "Normalize trước, không phải sau" | Hiện đại: `x + sublayer(LN(x))`. Train sâu hơn mà không cần các thủ thuật warmup phức tạp. |
| RMSNorm | "LayerNorm nhưng bỏ phần mean" | Chia cho RMS; bớt một phép toán, độ ổn định thực nghiệm tương đương. |
| SwiGLU | "FFN mà ai cũng chuyển sang dùng" | `Swish(W1 x) ⊙ W3 x → W2`. Vượt trội hơn ReLU/GELU về ppl của language model. |
| Cross-attention | "Cách decoder nhìn thấy encoder" | MHA với Q từ decoder, K/V từ output của encoder. |
| FFN expansion | "Lớp MLP ở giữa rộng cỡ nào" | Tỉ lệ giữa hidden-size và d_model, thường là 4 (LayerNorm) hoặc 2.6 (SwiGLU). |
| Bias-free | "Bỏ các term +b" | Các kiến trúc hiện đại lược bỏ bias trong linear layer; cải thiện ppl một chút, model nhỏ hơn. |

## Đọc Thêm

- [Vaswani et al. (2017). Attention Is All You Need](https://arxiv.org/abs/1706.03762), đặc tả block gốc.
- [Xiong et al. (2020). On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745), lý do vì sao pre-norm vượt trội hơn post-norm khi ở sâu.
- [Zhang, Sennrich (2019). Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), RMSNorm.
- [Shazeer (2020). GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), bài báo về SwiGLU.
- [HuggingFace `modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py), block decoder-only chuẩn mực của năm 2026.
