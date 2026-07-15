# Xây dựng một Transformer từ Đầu, Bài Tập Lớn Tổng Kết

> Mười ba bài học. Một model. Không đường tắt.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 7, từ bài 01 đến bài 13. Đừng bỏ qua bài nào.
**Thời gian:** ~120 phút

## Vấn Đề

Bạn đã đọc mọi paper. Bạn đã implement attention, multi-head splits, positional encodings, encoder và decoder blocks, BERT và GPT losses, MoE, KV cache. Giờ là lúc làm cho tất cả chúng hoạt động cùng nhau trong một task thực tế.

Bài capstone này: train một decoder-only transformer nhỏ, end-to-end, cho task language modeling ở mức ký tự (character-level). Nó đọc Shakespeare. Nó sinh ra Shakespeare mới. Nó đủ nhỏ để train trên laptop trong chưa đầy 10 phút. Và nó đủ đúng đắn để khi bạn đổi sang một dataset lớn hơn và train lâu hơn, bạn sẽ có một LM thực thụ.

Đây là phiên bản "nanoGPT" của khóa học. Nó không phải là thứ nguyên bản, tutorial nanoGPT năm 2023 của Karpathy chính là reference implementation mà gần như học viên nào cũng viết lại ít nhất một lần. Chúng ta mượn lại cái khung đó và tái cấu trúc nó xoay quanh những gì đã học ở các bài trước.

## Ý Tưởng

![Sơ đồ khối Transformer-from-scratch](../assets/capstone.svg)

Kiến trúc, có chú thích:

```
input tokens (B, N)
   │
   ▼
token embedding + positional embedding  ◀── Bài 04 (tùy chọn RoPE)
   │
   ▼
┌──── block × L ────────────────────┐
│  RMSNorm                          │  ◀── Bài 05
│  MultiHeadAttention (causal)      │  ◀── Bài 03 + 07 (causal mask)
│  residual                         │
│  RMSNorm                          │
│  SwiGLU FFN                       │  ◀── Bài 05
│  residual                         │
└────────────────────────────────── ┘
   │
   ▼
final RMSNorm
   │
   ▼
lm_head (tied to token embedding)
   │
   ▼
logits (B, N, V)
   │
   ▼
shift-by-one cross-entropy            ◀── Bài 07
```

### Những gì chúng ta triển khai

- `GPTConfig`, một nơi duy nhất để cấu hình mọi hyperparameter.
- `MultiHeadAttention`, causal, chạy theo batch, có đường đi kiểu Flash tùy chọn (dùng `scaled_dot_product_attention` của PyTorch).
- `SwiGLUFFN`, FFN kiểu hiện đại.
- `Block`, pre-norm, attention + FFN được bọc trong residual.
- `GPT`, embeddings, các block xếp chồng, LM head, hàm generate().
- Training loop với AdamW, cosine LR, gradient clipping.
- Tokenizer ở mức ký tự (char-level) cho văn bản Shakespeare.

### Những gì chúng ta không triển khai

- RoPE, đã được implement về mặt khái niệm ở Bài 04. Ở đây ta dùng learned positional embeddings cho đơn giản. Phần bài tập sẽ yêu cầu bạn thay bằng RoPE.
- KV cache trong lúc generate, mỗi bước sinh sẽ tính lại attention trên toàn bộ prefix. Chậm hơn nhưng đơn giản hơn. Phần bài tập sẽ yêu cầu bạn thêm KV cache.
- Flash Attention, PyTorch 2.0+ tự động dispatch nếu input phù hợp; ta dùng `F.scaled_dot_product_attention`.
- MoE, mỗi block chỉ có một FFN duy nhất. Bạn đã thấy MoE ở Bài 11.

### Các chỉ số mục tiêu

Trên một laptop Mac M2, một GPT với 4 layer, 4 head, d_model=128, train 2.000 bước trên `tinyshakespeare.txt`:

- Training loss hội tụ từ ~4.2 (ngẫu nhiên) xuống ~1.5 trong khoảng 6 phút.
- Output sinh ra có "dáng dấp" Shakespeare: từ ngữ cổ, xuống dòng, tên riêng như "ROMEO:" xuất hiện.
- Val loss (trên 10% cuối văn bản để dành riêng, held-out) bám sát training loss; ở quy mô và ngân sách tính toán này chưa xảy ra overfitting.

## Xây Dựng Nó

Bài học này dùng PyTorch. Cài `torch` (bản CPU cũng đủ dùng). Xem `code/main.py`. Script này xử lý:

- Tải `tinyshakespeare.txt` nếu chưa có (hoặc đọc từ bản copy local).
- Tokenizer ký tự ở mức byte.
- Chia train/val theo tỉ lệ 90/10.
- Training loop với bf16 autocast trên phần cứng hỗ trợ.
- Sampling sau khi train xong.

### Bước 1: dữ liệu

```python
text = open("tinyshakespeare.txt").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda xs: "".join(itos[x] for x in xs)
```

65 ký tự duy nhất. Vocabulary rất nhỏ. Vừa đủ cho vocab_size 4 byte. Không cần BPE, không phải lo lắng gì về tokenizer.

### Bước 2: model

Xem `code/main.py`. Block này đúng chuẩn sách giáo khoa từ Bài 05, pre-norm, RMSNorm, SwiGLU, causal MHA. Số lượng tham số cho cấu hình 4/4/128 là khoảng 800K.

### Bước 3: training loop

Lấy một batch ngẫu nhiên gồm các window token dài 256. Forward. Shift-by-one cross-entropy. Backward. Bước AdamW. Log. Lặp lại.

```python
for step in range(max_steps):
    x, y = get_batch("train")
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
```

### Bước 4: sample

Với một prompt cho trước, forward lặp đi lặp lại, sample từ top-p logits, nối thêm vào, và tiếp tục. Dừng sau 500 token.

### Bước 5: đọc kết quả

Sau 2.000 bước:

```
ROMEO:
Away and mild will not thy friend, that thou shalt wit:
The chief that well shame and hath been his friends,
...
```

Không phải Shakespeare thật. Nhưng có "dáng dấp" Shakespeare. Một kết quả rõ ràng đáng khích lệ cho ~800K tham số và 6 phút trên laptop.

## Ứng Dụng

Bài capstone này là một kiến trúc tham chiếu (reference architecture). Ba hướng mở rộng để đưa nó thành thứ gì đó thực tế hơn:

1. **Đổi tokenizer.** Dùng BPE (ví dụ `tiktoken.get_encoding("cl100k_base")`). Vocab size nhảy từ 65 lên khoảng 50.000. Capacity của model cần được scale lên tương ứng để bù lại.
2. **Train trên corpus lớn hơn.** Dùng `OpenWebText` hoặc `fineweb-edu` (HuggingFace). 10 tỷ token trên một A100 mất khoảng 24 giờ cho một GPT 125M tham số.
3. **Thêm RoPE + KV cache + Flash Attention.** Phần bài tập bên dưới sẽ hướng dẫn bạn từng bước.

Kết quả cuối cùng là một GPT 125M tham số có thể sinh ra tiếng Anh trôi chảy. Không phải một frontier model. Nhưng đúng cùng một luồng code, chỉ lớn hơn, chính là những gì Karpathy, EleutherAI, và Allen Institute dùng để train các checkpoint nghiên cứu vào năm 2026.

## Đưa Vào Thực Tế

Xem `outputs/skill-transformer-review.md`. Skill này review một implementation transformer-from-scratch để kiểm tra tính đúng đắn xuyên suốt cả 13 bài học trước.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Kiểm chứng val loss ở bước cuối cùng của model bạn train dưới 2.0. Đổi `max_steps` từ 2.000 thành 5.000, val loss có tiếp tục cải thiện không?
2. **Trung bình.** Thay learned positional embeddings bằng RoPE. Áp dụng phép xoay (rotation) lên Q và K bên trong `MultiHeadAttention`. Train và kiểm chứng val loss thấp bằng hoặc thấp hơn.
3. **Trung bình.** Implement một KV cache trong sampling loop. Sinh 500 token có và không có cache. Thời gian thực (wall-clock) phải cải thiện từ 5 đến 20 lần trên laptop.
4. **Khó.** Thêm một head thứ hai vào model để dự đoán token kế-tiếp-nữa (MTP, Multi-Token Prediction từ DeepSeek-V3). Train đồng thời (jointly). Nó có giúp ích không?
5. **Khó.** Thay FFN duy nhất trong mỗi block bằng một MoE 4-expert. Router + top-2 routing. Xem val loss thay đổi thế nào khi so khớp số tham số active.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| nanoGPT | "Repo tutorial của Karpathy" | Code training transformer decoder-only tối giản, khoảng 300 dòng; là reference chuẩn mực. |
| tinyshakespeare | "Corpus toy chuẩn" | Khoảng 1.1 MB văn bản; mọi tutorial character-LM từ năm 2015 đến nay đều dùng nó. |
| Tied embeddings | "Chia sẻ ma trận input/output" | Trọng số LM head bằng transpose của ma trận token embedding; tiết kiệm tham số, cải thiện chất lượng. |
| bf16 autocast | "Mẹo về precision khi train" | Chạy forward/backward ở bf16, giữ optimizer state ở fp32; là chuẩn phổ biến từ 2021. |
| Gradient clipping | "Chặn các cú spike" | Giới hạn global grad norm ở mức 1.0; ngăn training bị nổ (blow up). |
| Cosine LR schedule | "Mặc định của các năm 2020 trở đi" | LR tăng tuyến tính (warmup) rồi giảm dần theo hình cosine xuống còn 10% mức đỉnh. |
| MFU | "Model FLOP Utilization" | FLOPs đạt được / mức đỉnh lý thuyết; 40% cho dense, 30% cho MoE là mức mạnh vào năm 2026. |
| Val loss | "Loss trên tập held-out" | Cross-entropy trên dữ liệu model chưa từng thấy; dùng để phát hiện overfit. |

## Đọc Thêm

- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/), bản implementation có chú giải kinh điển.
