# KV Cache, Flash Attention & Tối ưu Inference

> Training thì song song và bị giới hạn bởi FLOP. Inference thì tuần tự và bị giới hạn bởi memory. Bottleneck khác nhau thì cần thủ thuật khác nhau.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 7 · 02 (Self-Attention), Phase 7 · 05 (Full Transformer), Phase 7 · 07 (GPT)
**Thời gian:** ~75 phút

## Vấn đề

Một decoder autoregressive theo kiểu naive tốn `O(N²)` công sức để sinh ra `N` token: ở mỗi bước, nó tính lại attention trên toàn bộ prefix. Với một response 4K token, đó là 16 triệu phép tính attention, phần lớn trong số đó là dư thừa. Hidden state của một token trong prefix là deterministic một khi đã được tính, bạn chỉ cần chạy query của token mới đối chiếu với key và value đã cache của mọi thứ đứng trước nó.

Thêm vào đó, bản thân attention di chuyển rất nhiều dữ liệu. Attention chuẩn tạo ra một ma trận điểm số N×N, một output softmax N×d, và một output cuối N×d, quá nhiều lượt đọc và ghi vào HBM. Với N≥2K, attention trở thành memory-bound trước khi nó trở thành FLOP-bound. Các attention kernel kiểu cổ điển chỉ sử dụng được 1/4 đến 1/10 hiệu năng của GPU hiện đại.

Hai tối ưu, cả hai đều từ Dao et al., đã đẩy inference ở frontier từ "chậm" sang "nhanh":

1. **KV cache.** Lưu trữ vector K và V của mọi token trong prefix. Attention của mỗi token mới chỉ là một query đối chiếu với các key đã cache. Inference giảm từ `O(N²)` xuống `O(N)` cho mỗi bước sinh.
2. **Flash Attention.** Chia nhỏ (tile) phép tính attention để ma trận N×N đầy đủ không bao giờ chạm vào HBM. Toàn bộ softmax + matmul diễn ra trong SRAM. Tăng tốc wall-clock 2 đến 4 lần trên A100; 5 đến 10 lần trên H100 với FP8.

Đến năm 2026 cả hai đều đã trở thành phổ biến. Mọi production inference stack (vLLM, TensorRT-LLM, SGLang, llama.cpp) đều mặc định có chúng. Mọi model frontier đều được release với Flash Attention bật sẵn.

## Khái niệm

![Sự tăng trưởng của KV cache và tiling của Flash Attention](../assets/kv-cache-flash-attn.svg)

### Toán học của KV cache

Trên mỗi decoder layer, mỗi token, mỗi head:

```
bytes_per_token_per_layer = 2 * d_head * dtype_size
                          ^
                          K và V
```

Với một model 7B có 32 layer, 32 head, d_head=128, fp16:

```
per token per layer = 2 * 128 * 2 = 512 bytes
per token (32 layers) = 16 KB
per 32K context = 512 MB
```

Với Llama 3 70B (80 layer, d_head=128, GQA với 8 KV head):

```
per token per layer = 2 * 8 * 128 * 2 = 4096 bytes (4 KB)
per 32K context = 10.4 GB
```

10 GB đó chính là lý do Llama 3 70B với context 128K cần gần như toàn bộ một A100 40 GB chỉ để chứa KV cache ở batch size 1.

**GQA là điểm thắng lớn cho KV cache.** MHA với 64 head sẽ cần 32 GB. MLA nén còn xa hơn nữa.

Hãy kéo thử các chiều (dimension) và xem kích thước cache thay đổi. Đẩy sequence length hoặc batch lên và xem nó vượt qua giới hạn của một GPU đơn nhanh đến mức nào:

```figure
kv-cache-sizer
```

### Flash Attention, thủ thuật tiling

Attention chuẩn:

```
S = Q @ K^T          (đọc HBM, N×N, ghi HBM)
P = softmax(S)       (đọc HBM, ghi HBM)
O = P @ V            (đọc HBM, ghi HBM)
```

Ba lượt round trip với HBM. Trên H100, băng thông HBM là 3 TB/s; SRAM là 30 TB/s. Mỗi lượt truy cập HBM là một hệ số làm chậm gấp 10 lần so với việc giữ mọi thứ trên chip.

Flash Attention:

```
for each block of Q (tile size ~128 × 128):
    load Q_tile into SRAM
    for each block of K, V:
        load K_tile, V_tile into SRAM
        compute S_tile = Q_tile @ K_tile^T     (SRAM)
        running softmax aggregation             (SRAM)
        accumulate into O_tile                  (SRAM)
    write O_tile to HBM
```

Một lượt truy cập HBM cho mỗi tile. Tổng dung lượng memory footprint giảm từ `O(N²)` xuống `O(N)`. Backward pass tính lại một số giá trị từ forward pass thay vì lưu trữ chúng, thêm một điểm thắng nữa về memory.

**Thủ thuật numerical.** Running softmax duy trì `(max, sum)` qua các tile để phép chuẩn hóa cuối cùng là chính xác. Đây không phải là một phép xấp xỉ, Flash Attention tính ra output giống hệt (bit-identical) với attention chuẩn (trừ sai khác nhỏ do tính không kết hợp của fp16).

**Quá trình tiến hóa qua các phiên bản:**

| Phiên bản | Năm | Thay đổi chính | Tốc độ tăng trên phần cứng tham chiếu |
|---------|------|-----------|-------------------------------|
| Flash 1 | 2022 | Kernel SRAM có tiling | 2x trên A100 |
| Flash 2 | 2023 | Song song hóa tốt hơn, sắp xếp ưu tiên causal | 3x trên A100 |
| Flash 3 | 2024 | Bất đồng bộ trên Hopper, FP8 | 1.5 đến 2x trên H100 (~740 TFLOPs FP16) |
| Flash 4 | 2026 | Pipeline 5 tầng trên Blackwell, thủ thuật software exp2 | Ưu tiên inference (ban đầu chỉ có forward) |

Flash 4 khi ra mắt chỉ hỗ trợ forward pass. Training vẫn dùng Flash 3. Hỗ trợ GQA và varlen cho Flash 4 vẫn đang chờ (giữa năm 2026).

### Speculative decoding, điểm thắng khác về độ trễ

Model rẻ đề xuất N token. Model lớn xác minh cả N token cùng lúc (song song). Nếu bước xác minh chấp nhận k token, bạn chỉ trả giá cho 1 lượt forward pass của model lớn để có k lần sinh. k điển hình là 3 đến 5 với code và văn xuôi.

Mặc định năm 2026:
- **EAGLE 2 / Medusa.** Các draft head được tích hợp, chia sẻ hidden state với model verifier. Tăng tốc 2 đến 3 lần mà không mất chất lượng.
- **Speculative decoding với draft model.** Tăng tốc 2 đến 4 lần trên phần cứng consumer.
- **Lookahead decoding.** Dùng phép lặp Jacobi; không cần draft model. Ít phổ biến nhưng miễn phí.

### Continuous batching

Inference theo batch kiểu cổ điển: chờ sequence chậm nhất hoàn thành, rồi mới bắt đầu batch mới. Lãng phí GPU khi các response ngắn hoàn thành sớm.

Continuous batching (lần đầu xuất hiện trong Orca, giờ có trong vLLM, TensorRT-LLM, SGLang): đưa các request mới vào batch ngay khi những request cũ hoàn thành. Tăng throughput 5 đến 10 lần cho các workload chat điển hình.

### PagedAttention, KV cache như virtual memory

Tính năng nổi bật của vLLM. KV cache được cấp phát theo các block 16 token; một page table ánh xạ vị trí logic sang block vật lý. Điều này cho phép chia sẻ KV giữa các sample song song (beam search, parallel sampling), hot-swap prefix cho prompt caching, và chống phân mảnh memory. Cải thiện throughput 4 lần so với cấp phát liên tục kiểu naive.

```figure
flash-attention-memory
```

## Xây dựng nó

Xem `code/main.py`. Chúng ta cài đặt:

1. Một decoder incremental naive với `O(N²)`.
2. Một decoder có KV cache với `O(N)`.
3. Một softmax dạng tiled mô phỏng thuật toán running-max của Flash Attention.

### Bước 1: KV cache

```python
class KVCache:
    def __init__(self, n_layers, n_heads, d_head):
        self.K = [[[] for _ in range(n_heads)] for _ in range(n_layers)]
        self.V = [[[] for _ in range(n_heads)] for _ in range(n_layers)]

    def append(self, layer, head, k, v):
        self.K[layer][head].append(k)
        self.V[layer][head].append(v)

    def read(self, layer, head):
        return self.K[layer][head], self.V[layer][head]
```

Đơn giản: liên tục thêm vào các list vector K, V theo từng token, phân theo layer và head.

### Bước 2: tiled softmax

```python
def tiled_softmax_dot(q, K, V, tile=4):
    """Flash-attention-style softmax(qK^T)V with running max/sum."""
    m = float("-inf")
    s = 0.0
    out = [0.0] * len(V[0])
    for start in range(0, len(K), tile):
        k_block = K[start:start + tile]
        v_block = V[start:start + tile]
        scores = [sum(qi * ki for qi, ki in zip(q, k)) for k in k_block]
        new_m = max(m, *scores)
        exp_old = math.exp(m - new_m) if m != float("-inf") else 0.0
        exp_new = [math.exp(sc - new_m) for sc in scores]
        s = s * exp_old + sum(exp_new)
        for j in range(len(out)):
            out[j] = out[j] * exp_old + sum(e * v[j] for e, v in zip(exp_new, v_block))
        m = new_m
    return [o / s for o in out]
```

Output giống hệt (bit-identical) với `softmax(qK) V` tính một lần, nhưng tại bất kỳ thời điểm nào, working set chỉ là một block `tile × d_head`, không phải toàn bộ `N × d_head`.

### Bước 3: so sánh decoding naive với decoding có cache trên sinh 100 token

Đếm số phép tính attention. Naive: `O(N²)` = 5050. Có cache: `O(N)` = 100. Code sẽ in ra cả hai.

## Sử dụng nó

```python
# HuggingFace transformers tự động bật KV cache trên generate() của decoder-only.
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B",
    attn_implementation="flash_attention_2",  # dùng FA3 nếu chạy trên Hopper
    torch_dtype="bfloat16",
)
# generate() tự động dùng KV cache
```

vLLM cho production:

```bash
pip install vllm
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --tensor-parallel-size 4 \
    --max-model-len 32768 \
    --enable-prefix-caching \
    --kv-cache-dtype fp8
```

Prefix caching giữa các request là một điểm thắng lớn năm 2026, cùng một system prompt, cùng few-shot example, hay cùng một tài liệu context dài sẽ tái sử dụng lại KV qua các lần gọi. Với các workload dạng agent có tool prompt lặp lại, prefix caching thường mang lại mức tăng throughput 5 lần.

## Triển khai nó

Xem `outputs/skill-inference-optimizer.md`. Skill này chọn attention implementation, chiến lược KV cache, quantization, và speculative decoding cho một deployment inference mới.

## Bài tập

1. **Dễ.** Chạy `code/main.py`. Xác nhận decoder naive và decoder có cache cho ra cùng kết quả; ghi lại sự khác biệt về số phép tính (op-count).
2. **Trung bình.** Cài đặt prefix caching: cho một prompt P và nhiều completion, chạy một lượt forward pass qua P để điền KV cache, rồi rẽ nhánh cho từng completion. Đo mức tăng tốc so với việc mã hóa lại P cho mỗi completion.
3. **Khó.** Cài đặt một PagedAttention thu nhỏ: KV cache theo các block cố định 16 token với một free-list. Khi một sequence hoàn thành, trả lại các block của nó vào pool. Mô phỏng 1.000 chat completion với độ dài khác nhau. So sánh mức độ phân mảnh memory so với cấp phát liên tục.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| KV cache | "Thủ thuật giúp decoding nhanh" | K và V được lưu trữ từ mọi token trong prefix; các query mới attend vào đó thay vì tính lại. |
| HBM | "Bộ nhớ chính của GPU" | High Bandwidth Memory; 80 GB trên H100, 192 GB trên B200. Băng thông ~3 TB/s. |
| SRAM | "Bộ nhớ on-chip" | Bộ nhớ nhanh trên mỗi SM, ~256 KB mỗi SM trên H100. Băng thông ~30 TB/s. |
| Flash Attention | "Kernel attention có tiling" | Tính attention mà không cần tạo ra ma trận N×N trong HBM. |
| Continuous batching | "Batching không chờ đợi" | Đưa các sequence đã hoàn thành ra, đưa cái mới vào, mà không cần làm rỗng cả batch. |
| PagedAttention | "Tính năng nổi bật của vLLM" | KV cache được cấp phát theo block cố định với một page table; loại bỏ phân mảnh. |
| Prefix caching | "Tái sử dụng prompt dài" | Cache KV cho một prefix dùng chung giữa các request; cắt giảm chi phí lớn cho agent. |
| Speculative decoding | "Draft rồi verify" | Model draft rẻ đề xuất token; model lớn xác minh k token trong một lượt. |

## Đọc thêm

- [Dao et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135), Flash 1.
- [Dao (2023). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691), Flash 2.
- [Shah et al. (2024). FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608), Flash 3.
- [FlashAttention-4 release notes (Dao-AILab, 2026)](https://github.com/Dao-AILab/flash-attention), pipeline 5 tầng trên Blackwell và thủ thuật software-exp2; đọc README của repo để biết chi tiết về lưu ý chỉ hỗ trợ forward khi ra mắt được nhắc đến trong bài này.
- [Kwon et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), paper của vLLM.
- [Leviathan et al. (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), spec decoding.
- [Li et al. (2024). EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077), paper EAGLE-1/2 cho hướng tiếp cận integrated-draft được đề cập trong bài.
- [Cai et al. (2024). Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774), phương pháp Medusa được nhắc đến cùng với EAGLE.
- [vLLM docs, PagedAttention](https://docs.vllm.ai/en/latest/design/kernel/paged_attention.html), bài viết chuyên sâu chuẩn mực về thiết kế block 16 token và page-table.
