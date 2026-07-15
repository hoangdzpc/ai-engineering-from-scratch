# Attention Mechanism, bước đột phá

> Decoder không còn phải nheo mắt nhìn vào một bản tóm tắt bị nén, mà bắt đầu nhìn thẳng vào toàn bộ nguồn. Mọi thứ sau đây đều là attention cộng với engineering.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 5 · 09 (Sequence-to-Sequence Models)
**Thời gian:** ~45 phút

## Vấn đề

Bài 09 kết thúc với một thất bại đã được đo lường rõ ràng. Một encoder-decoder dùng GRU huấn luyện trên một toy copy task tụt từ 89% accuracy ở length 5 xuống gần mức ngẫu nhiên ở length 80. Nguyên nhân nằm ở cấu trúc, không phải lỗi training: mọi thông tin mà encoder thu thập được đều phải nhồi vào một hidden state có kích thước cố định duy nhất, và decoder không bao giờ nhìn thấy gì khác ngoài nó.

Bahdanau, Cho, và Bengio đã công bố một cách sửa gọn trong ba dòng vào năm 2014. Thay vì chỉ đưa cho decoder final encoder state, hãy giữ lại toàn bộ encoder states. Ở mỗi bước decoder, tính một weighted average của các encoder states, trong đó các trọng số cho biết "decoder cần nhìn vào encoder position `i` này nhiều đến mức nào ngay bây giờ?". Weighted average đó chính là context, và nó thay đổi ở mỗi bước decoder.

Đó là toàn bộ ý tưởng. Transformers đã mở rộng nó. Self-attention áp dụng nó lên một sequence duy nhất. Multi-head attention chạy nó song song. Nhưng phiên bản năm 2014 đã phá vỡ được bottleneck rồi, và một khi đã có nó, bước chuyển sang transformers chỉ còn là engineering, không còn là vấn đề khái niệm nữa.

## Khái niệm

![Bahdanau attention: decoder queries all encoder states](../assets/attention.svg)

Tại mỗi bước decoder `t`:

1. Dùng previous decoder hidden state `s_{t-1}` làm **query**.
2. Tính score nó với từng encoder hidden state `h_1, ..., h_T`. Một scalar cho mỗi encoder position.
3. Softmax các score để có attention weights `α_{t,1}, ..., α_{t,T}` có tổng bằng 1.
4. Context vector `c_t = Σ α_{t,i} * h_i`. Là weighted average của các encoder states.
5. Decoder nhận `c_t` cộng với previous output token, tạo ra token tiếp theo.

Weighted average chính là điểm mấu chốt. Khi decoder cần dịch "Je" thành "I", nó sẽ gán trọng số cao cho encoder state của "Je" và trọng số thấp cho các state còn lại. Khi cần dịch "not", nó gán trọng số cao cho "pas". Context vector được định hình lại ở mỗi bước.

## Shapes (thứ khiến ai cũng bị dính)

Đây là chỗ mà hầu như mọi cài đặt attention đều sai ngay lần đầu. Đọc thật chậm.

| Thứ | Shape | Ghi chú |
|-------|-------|-------|
| Encoder hidden states `H` | `(T_enc, d_h)` | Nếu BiLSTM, `d_h = 2 * d_hidden` |
| Decoder hidden state `s_{t-1}` | `(d_s,)` | Một vector |
| Attention score `e_{t,i}` | scalar | Một cho mỗi encoder position |
| Attention weight `α_{t,i}` | scalar | Sau khi softmax trên toàn bộ `i` |
| Context vector `c_t` | `(d_h,)` | Cùng shape với một encoder state |

**Bahdanau (additive) score.** `e_{t,i} = v_α^T * tanh(W_a * s_{t-1} + U_a * h_i)`.

- `s_{t-1}` có shape `(d_s,)`, `h_i` có shape `(d_h,)`.
- `W_a` có shape `(d_attn, d_s)`. `U_a` có shape `(d_attn, d_h)`.
- Tổng của chúng bên trong tanh có shape `(d_attn,)`.
- `v_α` có shape `(d_attn,)`. Inner product với `v_α` thu gọn về một scalar. **Đây chính là việc `v_α` làm.** Nó không phải phép màu gì cả. Đó chỉ là phép chiếu biến một vector attention-dim thành một scalar score.

**Luong (multiplicative) score.** Ba biến thể:

- `dot`: `e_{t,i} = s_t^T * h_i`. Yêu cầu `d_s == d_h`. Ràng buộc cứng. Bỏ qua nếu encoder của bạn là bidirectional.
- `general`: `e_{t,i} = s_t^T * W * h_i` với `W` có shape `(d_s, d_h)`. Loại bỏ ràng buộc bằng nhau về số chiều.
- `concat`: về cơ bản chính là dạng Bahdanau. Hiếm khi dùng vì hai dạng trên rẻ hơn.

**Một điểm dễ nhầm giữa Bahdanau / Luong đáng nói tới.** Bahdanau dùng `s_{t-1}` (decoder state *trước khi* sinh ra từ hiện tại). Luong dùng `s_t` (state *sau khi* sinh). Nhầm lẫn giữa hai cái này sẽ tạo ra các gradient sai một cách tinh vi, cực kỳ khó debug. Hãy chọn một paper và bám theo convention của nó.

```figure
attention-heatmap
```

## Xây dựng nó

### Bước 1: additive (Bahdanau) attention

```python
import numpy as np


def additive_attention(decoder_state, encoder_states, W_a, U_a, v_a):
    projected_dec = W_a @ decoder_state
    projected_enc = encoder_states @ U_a.T
    combined = np.tanh(projected_enc + projected_dec)
    scores = combined @ v_a
    weights = softmax(scores)
    context = weights @ encoder_states
    return context, weights


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()
```

Đối chiếu shape của bạn với bảng ở trên. `encoder_states` có shape `(T_enc, d_h)`. `projected_enc` có shape `(T_enc, d_attn)`. `projected_dec` có shape `(d_attn,)` và được broadcast. `combined` có shape `(T_enc, d_attn)`. `scores` có shape `(T_enc,)`. `weights` có shape `(T_enc,)`. `context` có shape `(d_h,)`. Ship nó thôi.

### Bước 2: Luong dot và general

```python
def dot_attention(decoder_state, encoder_states):
    scores = encoder_states @ decoder_state
    weights = softmax(scores)
    return weights @ encoder_states, weights


def general_attention(decoder_state, encoder_states, W):
    projected = W.T @ decoder_state
    scores = encoder_states @ projected
    weights = softmax(scores)
    return weights @ encoder_states, weights
```

Mỗi hàm chỉ ba dòng. Đây là lý do paper của Luong được đón nhận. Cùng accuracy trên hầu hết các task, code ít hơn nhiều.

### Bước 3: một ví dụ số cụ thể

Cho ba encoder states (đại khái tương ứng với "cat", "sat", "mat") và một decoder state gần khớp nhất với state đầu tiên, attention distribution sẽ tập trung vào position 0. Nếu decoder state dịch chuyển để khớp với state cuối cùng, attention chuyển sang position 2. Context vector sẽ bám theo sự thay đổi đó.

```python
H = np.array([
    [1.0, 0.0, 0.2],
    [0.5, 0.5, 0.1],
    [0.1, 0.9, 0.3],
])

s_close_to_cat = np.array([0.9, 0.1, 0.2])
ctx, w = dot_attention(s_close_to_cat, H)
print("weights:", w.round(3))
```

```
weights: [0.464 0.305 0.231]
```

Hàng đầu tiên thắng. Sau đó dịch decoder state lại gần encoder state thứ ba hơn và quan sát các weights dịch chuyển. Chỉ đơn giản vậy thôi. Attention là một phép alignment tường minh.

### Bước 4: tại sao đây là cầu nối sang transformers

Chuyển đổi ngôn ngữ ở trên sang Q/K/V:

- **Query** = decoder state `s_{t-1}`
- **Key** = encoder states (thứ ta dùng để tính score)
- **Value** = encoder states (thứ ta gán trọng số rồi cộng lại)

Trong classical attention, keys và values là cùng một thứ. Self-attention tách chúng ra: bạn có thể query một sequence với chính nó, dùng các phép chiếu (learned projections) khác nhau cho K và V. Multi-head attention chạy điều đó song song với các learned projections khác nhau. Transformers xếp chồng cả giai đoạn đó nhiều lần và bỏ hẳn RNNs.

Toán học vẫn như vậy. Shapes vẫn như vậy. Bước nhảy về mặt sư phạm từ Bahdanau attention sang scaled dot-product attention chủ yếu chỉ là vấn đề ký hiệu.

## Sử dụng nó

PyTorch và TensorFlow đã cung cấp sẵn attention.

```python
import torch
import torch.nn as nn

mha = nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)
query = torch.randn(2, 5, 128)
key = torch.randn(2, 10, 128)
value = torch.randn(2, 10, 128)

output, weights = mha(query, key, value)
print(output.shape, weights.shape)
```

```
torch.Size([2, 5, 128]) torch.Size([2, 5, 10])
```

Đó chính là một transformer attention layer. Query batch gồm 5 positions, key/value batch gồm 10 positions, mỗi cái 128 chiều, 8 heads. `output` là các query đã được bổ sung context mới. `weights` là ma trận alignment 5x10 mà bạn có thể visualize.

### Khi nào classical attention vẫn còn giá trị

- Sư phạm giảng dạy. Phiên bản single-head, single-layer, dựa trên RNN giúp mọi khái niệm trở nên trực quan.
- Các sequence task chạy on-device nơi transformers không vừa.
- Bất kỳ paper nào từ 2014-2017. Bạn sẽ đọc sai nó nếu không biết convention của Bahdanau.
- Phân tích alignment chi tiết trong MT (machine translation). Raw attention weights vẫn là một công cụ interpretability ngay cả trên các model transformer, và để đọc chúng bạn cần biết chúng thực sự là gì.

### Cái bẫy coi attention weight như lời giải thích

Attention weights trông có vẻ dễ diễn giải. Chúng là các trọng số có tổng bằng 1 trên các position; bạn có thể vẽ đồ thị chúng; trọng số cao nghĩa là "đã nhìn vào chỗ này". Reviewers rất thích chúng.

Nhưng chúng không dễ diễn giải như vẻ ngoài của chúng. Jain và Wallace (2019) đã chỉ ra rằng attention distributions có thể bị hoán vị và thay thế bằng các phương án tùy ý mà không làm thay đổi model predictions ở một số task. Đừng bao giờ báo cáo attention weights như bằng chứng cho việc "suy luận" nếu không có ablation hoặc counterfactual check đi kèm.

## Ship nó

Lưu thành `outputs/prompt-attention-shapes.md`:

```markdown
---
name: attention-shapes
description: Debug shape bugs in attention implementations.
phase: 5
lesson: 10
---

Given a broken attention implementation, you identify the shape mismatch. Output:

1. Which matrix has the wrong shape. Name the tensor.
2. What its shape should be, derived from (d_s, d_h, d_attn, T_enc, T_dec, batch_size).
3. One-line fix. Transpose, reshape, or project.
4. A test to catch regressions. Typically: assert `output.shape == (batch, T_dec, d_h)` and `weights.shape == (batch, T_dec, T_enc)` and `weights.sum(dim=-1) close to 1`.

Refuse to recommend fixes that silently broadcast. Broadcast-hiding bugs surface later as silent accuracy degradation, the worst kind of attention bug.

For Bahdanau confusion, insist the decoder input is `s_{t-1}` (pre-step state). For Luong, `s_t` (post-step state). For dot-product, flag dimension mismatch between query and key as the most common first-time error.
```

## Bài tập

1. **Dễ.** Cài đặt `softmax` masking sao cho các padding token trong encoder nhận attention weight bằng 0. Kiểm thử trên một batch có các sequence với độ dài khác nhau.
2. **Trung bình.** Thêm multi-head attention vào dạng `general` của Luong. Chia `d_h` thành `n_heads` nhóm, chạy attention trên từng head, rồi ghép lại (concatenate). Kiểm tra xem trường hợp single-head có khớp với cài đặt trước đó của bạn hay không.
3. **Khó.** Huấn luyện một GRU encoder-decoder với Bahdanau attention trên toy copy task ở bài 09. Vẽ đồ thị accuracy theo sequence length. So sánh với baseline không dùng attention. Bạn sẽ thấy khoảng cách nới rộng dần khi length tăng lên, xác nhận rằng attention đã giải quyết được bottleneck.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Attention | Nhìn vào mọi thứ | Weighted average của một value sequence, trọng số được tính từ độ tương đồng giữa query và key. |
| Query, Key, Value | QKV | Ba phép chiếu: Q là bên hỏi, K là thứ để đối chiếu, V là thứ được trả về. |
| Additive attention | Bahdanau | Score kiểu feed-forward: `v^T tanh(W q + U k)`. |
| Multiplicative attention | Luong dot / general | Score là `q^T k` hoặc `q^T W k`. Rẻ hơn, accuracy tương đương trên hầu hết các task. |
| Alignment matrix | Bức tranh đẹp mắt | Attention weights dưới dạng một lưới `(T_dec, T_enc)`. Đọc nó để biết model đã chú ý vào đâu. |

## Đọc thêm

- [Bahdanau, Cho, Bengio (2014). Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473), bài paper gốc.
- [Luong, Pham, Manning (2015). Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025), ba biến thể score và so sánh giữa chúng.
- [Jain and Wallace (2019). Attention is not Explanation](https://arxiv.org/abs/1902.10186), lưu ý về interpretability.
- [Dive into Deep Learning, Bahdanau Attention](https://d2l.ai/chapter_attention-mechanisms-and-transformers/bahdanau-attention.html), hướng dẫn có thể chạy trực tiếp với PyTorch.
