# GPT - Causal Language Modeling

> BERT nhìn được cả hai phía. GPT chỉ nhìn về quá khứ. Triangle mask là dòng code đơn lẻ có ảnh hưởng lớn nhất trong AI hiện đại.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 7 · 02 (Self-Attention), Phase 7 · 05 (Full Transformer), Phase 7 · 06 (BERT)
**Thời gian:** ~75 phút

## Vấn Đề

Một language model chỉ trả lời một câu hỏi duy nhất: cho `t-1` token đầu tiên, phân phối xác suất của token thứ `t` là gì? Train trên tín hiệu đó, tức next-token prediction, ta sẽ có một model có thể generate văn bản tùy ý, từng token một.

Để train end-to-end trên toàn bộ sequence song song, ta cần dự đoán ở mỗi vị trí chỉ phụ thuộc vào các vị trí trước đó. Nếu không, model sẽ "gian lận" một cách hiển nhiên bằng cách nhìn thẳng vào đáp án.

Causal mask chính là công cụ làm việc này. Đó là một ma trận tam giác trên (upper-triangular) chứa toàn giá trị `-inf`, được cộng vào attention scores trước khi qua softmax. Sau softmax, các vị trí đó trở thành 0. Mỗi vị trí chỉ có thể attend tới chính nó và các vị trí trước đó. Và vì mask được áp dụng một lần cho toàn bộ sequence, ta có N dự đoán next-token song song chỉ trong một forward pass.

GPT-1 (2018), GPT-2 (2019), GPT-3 (2020), GPT-4 (2023), GPT-5 (2024), Claude, Llama, Qwen, Mistral, DeepSeek, Kimi, tất cả đều là decoder-only causal transformer với cùng một vòng lặp cốt lõi. Chỉ là chúng lớn hơn, dữ liệu tốt hơn, và RLHF tốt hơn.

## Khái Niệm

![Causal mask tạo ra ma trận attention hình tam giác](../assets/causal-attention.svg)

### Mask

Cho một sequence độ dài `N`, xây dựng một ma trận `N × N`:

```
M[i, j] = 0       if j <= i
M[i, j] = -inf    if j > i
```

Cộng `M` vào attention scores gốc trước khi qua softmax. `exp(-inf) = 0`, nên các vị trí bị mask đóng góp trọng số bằng 0. Mỗi hàng của ma trận attention là một phân phối xác suất chỉ trên các vị trí trước đó.

Chi phí implementation: một lệnh gọi `torch.tril()`. Thời gian tính toán: vài nano giây. Ảnh hưởng lên cả lĩnh vực: mọi thứ.

### Train song song, inference tuần tự

Training: forward-pass toàn bộ sequence `(N, d_model)` một lần, tính N cross-entropy loss (mỗi vị trí một loss), cộng lại, rồi backprop. Song song theo chiều sequence. Đây là lý do GPT training scale được, bạn xử lý 1 triệu token trong một batch chỉ với một lượt chạy GPU.

Inference: bạn generate từng token một. Đưa `[t1, t2, t3]` vào, nhận `t4`. Đưa `[t1, t2, t3, t4]` vào, nhận `t5`. Đưa `[t1, t2, t3, t4, t5]` vào, nhận `t6`. KV cache (Lesson 12) lưu lại hidden state của `t1…tn` để bạn không phải tính lại chúng ở mỗi bước. Nhưng độ sâu tuần tự khi inference bằng đúng độ dài output. Đó chính là "thuế autoregressive" và cũng là lý do decoding là nút thắt latency của mọi LLM.

### Loss, dịch chuyển một bước (shift-by-one)

Cho các token `[t1, t2, t3, t4]`:

- Input: `[t1, t2, t3]`
- Target: `[t2, t3, t4]`

Với mỗi vị trí `i`, tính `-log P(target_i | inputs[:i+1])`. Cộng lại. Đây chính là cross-entropy cho toàn bộ sequence.

Mọi transformer LM bạn từng nghe đến đều train trên loss này. Pre-training, fine-tuning, SFT, đều dùng chung loss, chỉ khác dữ liệu.

### Các chiến lược decoding

Sau khi train xong, lựa chọn cách sample quan trọng hơn nhiều người nghĩ.

| Phương pháp | Cách hoạt động | Khi nào dùng |
|--------|--------------|-------------|
| Greedy | Argmax ở mỗi bước | Task cần tính xác định (deterministic), code completion |
| Temperature | Chia logits cho T rồi sample | Task sáng tạo, T cao hơn = đa dạng hơn |
| Top-k | Chỉ sample trong top-k token | Loại bỏ các đuôi xác suất thấp |
| Top-p (nucleus) | Sample từ tập nhỏ nhất có tổng xác suất tích lũy ≥ p | Mặc định từ 2020 trở đi; thích ứng theo hình dạng phân phối |
| Min-p | Giữ các token có `p > min_p * max_p` | Từ 2024 trở đi; loại bỏ đuôi dài tốt hơn top-p |
| Speculative decoding | Draft model đề xuất N token, model lớn xác minh lại | Giảm 2 đến 3 lần latency với cùng chất lượng |

Năm 2026, min-p kết hợp temperature 0.7 là một mặc định hợp lý cho các model open-weight. Speculative decoding gần như là yêu cầu bắt buộc với mọi hệ thống inference production.

### Điều gì làm nên "công thức GPT"

1. **Decoder-only.** Không có overhead của encoder. Mỗi layer chỉ có một lượt attention + FFN.
2. **Scaling.** 124M → 1.5B → 175B → hàng nghìn tỷ tham số. Chinchilla scaling laws (Lesson 13) cho biết nên phân bổ compute như thế nào.
3. **In-context learning.** Xuất hiện quanh mốc 6B đến 13B tham số. Model có thể học theo few-shot example mà không cần fine-tuning.
4. **RLHF.** Post-training dựa trên preference của con người đã biến văn bản pretrained thô thành các chat assistant.
5. **Pre-norm + RoPE + SwiGLU.** Giúp training ổn định ở quy mô lớn.

Kiến trúc cốt lõi hầu như không thay đổi nhiều kể từ GPT-2. Mọi điều thú vị đều nằm ở dữ liệu, quy mô, và post-training.

```figure
causal-mask
```

## Thực Hành

### Bước 1: causal mask

Xem `code/main.py`. Chỉ một dòng:

```python
def causal_mask(n):
    return [[0.0 if j <= i else float("-inf") for j in range(n)] for i in range(n)]
```

Cộng nó vào attention scores trước khi qua softmax. Đó là toàn bộ cơ chế.

### Bước 2: một model GPT-ish 2 layer

Xếp chồng hai decoder block (masked self-attention + FFN, không có cross-attention). Thêm một token embedding, một positional encoding, và một unembedding (dùng chung trọng số với ma trận token embedding, một mẹo tiêu chuẩn từ GPT-2).

### Bước 3: next-token prediction, end-to-end

Trên một vocab đồ chơi 20 token, tạo ra logits ở mọi vị trí. Tính cross-entropy loss so với target dịch chuyển một bước. Không cần gradient, đây chỉ là bước kiểm tra sanity check bằng forward-pass.

### Bước 4: sampling

Implement greedy, temperature, top-k, top-p, min-p. Chạy từng cái trên một prompt cố định rồi so sánh output. Một hàm sampling chỉ khoảng 10 dòng.

## Ứng Dụng

PyTorch, idiom năm 2026:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

prompt = "Attention is all you need because"
inputs = tok(prompt, return_tensors="pt")
out = model.generate(
    **inputs,
    max_new_tokens=64,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
)
print(tok.decode(out[0]))
```

Bên dưới lớp vỏ, `generate()` chạy forward pass, lấy logits ở vị trí cuối cùng, sample token tiếp theo, nối nó vào chuỗi, rồi lặp lại. Mọi hệ thống inference LLM production (vLLM, TensorRT-LLM, llama.cpp, Ollama, MLX) đều implement đúng vòng lặp này với tối ưu hóa mạnh, gồm batched prefill, continuous batching, KV cache paging, speculative decoding.

**GPT vs BERT, mỗi bên một dòng:** GPT dự đoán `P(x_t | x_{<t})`. BERT dự đoán `P(x_masked | x_unmasked)`. Loss chính là thứ quyết định model có generate được hay không.

## Triển Khai

Xem `outputs/skill-sampling-tuner.md`. Skill này chọn các tham số sampling cho một task generation mới, và cảnh báo khi nào cần decoding có tính xác định (deterministic).

## Bài Tập

1. **Dễ.** Chạy `code/main.py` và kiểm tra ma trận causal attention là lower-triangular sau softmax. Kiểm tra nhanh: hàng số 3 chỉ nên có trọng số ở các cột 0 đến 3.
2. **Trung bình.** Implement beam search với width 4. So sánh perplexity của beam-4 với greedy trên 10 prompt ngắn. Beam có luôn thắng không? (Gợi ý: thường thắng với dịch thuật, nhưng không phải với chat mở.)
3. **Khó.** Implement speculative decoding: dùng một model 2 layer nhỏ làm draft và một model 6 layer làm verifier. Đo tốc độ tăng tốc thực tế (wall-clock speedup) trên 100 completion độ dài 64. Xác nhận output khớp với greedy của verifier.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Causal mask | "Cái tam giác" | Ma trận `-inf` tam giác trên được cộng vào attention scores để vị trí `i` chỉ nhìn thấy các vị trí `≤ i`. |
| Next-token prediction | "Cái loss" | Cross-entropy giữa phân phối của model và token tiếp theo thực sự tại mọi vị trí. |
| Autoregressive | "Generate từng cái một" | Đưa output ngược lại làm input; chỉ song song được khi training, không song song được khi generate. |
| Logits | "Điểm số trước softmax" | Output thô của LM head trước khi qua softmax; việc sampling diễn ra trên các giá trị này. |
| Temperature | "Núm chỉnh sáng tạo" | Chia logits cho T; T→0 là greedy, T→∞ là phân phối đều. |
| Top-p | "Nucleus sampling" | Cắt phân phối xuống tập nhỏ nhất có tổng ≥ p; sample từ phần còn lại. |
| Min-p | "Tốt hơn top-p" | Giữ các token có `p ≥ min_p × max_p`; ngưỡng cắt tự thích ứng theo độ sắc nét của phân phối. |
| Speculative decoding | "Draft rồi verify" | Model rẻ đề xuất N token; model lớn xác minh song song. |
| Teacher forcing | "Mẹo training" | Khi training, đưa vào token trước đó thực sự, không phải dự đoán của model. Là chuẩn mực cho mọi seq2seq LM. |

## Đọc Thêm

- [Radford et al. (2018). Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf), GPT-1.
- [Radford et al. (2019). Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), GPT-2.
- [Brown et al. (2020). Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), GPT-3 và in-context learning.
- [Leviathan, Kalman, Matias (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), bài báo về spec decoding.
- [HuggingFace `modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py), code reference chuẩn cho causal-LM.
