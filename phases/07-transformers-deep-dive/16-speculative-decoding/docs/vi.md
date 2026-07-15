# Speculative Decoding, Draft, Verify, Repeat

> Autoregressive decoding vốn tuần tự: mỗi token phải chờ token trước đó. Speculative decoding phá vỡ chuỗi phụ thuộc đó, một model rẻ tiền sẽ draft (phác thảo) N token, sau đó model đắt tiền verify (xác minh) toàn bộ N token trong một forward pass duy nhất. Khi bản draft đúng, bạn chỉ phải trả chi phí cho một forward pass lớn để đổi lấy N token được sinh ra.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức tiên quyết:** Phase 7 · 07 (GPT Causal LM), Phase 7 · 12 (KV Cache & Flash Attention)
**Thời gian:** ~60 phút

## Vấn Đề

Một LLM 70B khi sample một token mất khoảng 30 ms trên H100. Một draft model 3B chỉ mất khoảng 3 ms. Nếu ta để model 3B draft trước 5 token, rồi chạy model 70B *đúng một lần* để verify cả 5 token, tổng thời gian là `5×3 + 30 = 45 ms` cho tối đa 5 token được chấp nhận, so với `5×30 = 150 ms` nếu sinh tuần tự thông thường. Đó chính là ý tưởng cốt lõi của speculative decoding: đánh đổi một chút bộ nhớ GPU (cho draft model) để lấy độ trễ decode thấp hơn 2 đến 4 lần.

Điểm mấu chốt là kỹ thuật này phải bảo toàn phân phối xác suất. Speculative sampling, được Leviathan và cộng sự (2023) giới thiệu, cùng lúc với Chen và cộng sự, đảm bảo rằng chuỗi output cuối cùng có phân phối **giống hệt** với phân phối mà model lớn sẽ tạo ra nếu tự nó sinh token. Không đánh đổi chất lượng. Chỉ nhanh hơn.

Bốn nhóm cặp draft-verifier đang thống trị hệ sinh thái inference năm 2026:

1. **Vanilla speculative (Leviathan 2023).** Draft model riêng (ví dụ Llama 3 1B) + verifier riêng (ví dụ Llama 3 70B).
2. **Medusa (Cai 2024).** Nhiều decoding head gắn trên verifier, dự đoán song song các vị trí `t+1..t+k`. Không cần draft model riêng.
3. **EAGLE family (Li 2024, 2025).** Draft nhẹ, tái sử dụng hidden state của verifier; acceptance rate cao hơn vanilla; thường đạt 3 đến 4 lần.
4. **Lookahead decoding (Fu 2024).** Dùng Jacobi iteration; hoàn toàn không cần draft model. Self-speculation. Ít phổ biến nhưng không phụ thuộc thêm thành phần nào.

Mọi inference stack sản xuất năm 2026 đều mặc định tích hợp speculative decoding. vLLM, TensorRT-LLM, SGLang, và llama.cpp đều hỗ trợ ít nhất vanilla + EAGLE-2.

## Khái Niệm

### Thuật toán cốt lõi

Cho một verifier `M_q` và một draft rẻ hơn `M_p`:

1. Gọi `x_1..x_k` là phần prefix đã được decode.
2. **Draft**: dùng `M_p` để tự hồi quy (autoregressive) đề xuất `d_{k+1}, d_{k+2}, ..., d_{k+N}` cùng với xác suất draft `p_1..p_N`.
3. **Verify song song**: chạy `M_q` một lần trên `x_1..x_k, d_{k+1}, ..., d_{k+N}`, thu được xác suất verifier `q_1..q_{N+1}` cho các vị trí `k+1..k+N+1`.
4. **Accept/reject từng draft token theo thứ tự trái sang phải**: với mỗi `i`, chấp nhận với xác suất `min(1, q_i(d_i) / p_i(d_i))`.
5. Khi bị từ chối lần đầu tại vị trí `j`: sample `t_j` từ phân phối "residual" `(q_j - p_j)_+` đã chuẩn hóa. Mọi draft sau `j` bị bỏ.
6. Khi tất cả `N` draft đều được chấp nhận: sample thêm một token bonus `t_{N+1}` từ `q_{N+1}` (token miễn phí).

Kỹ thuật phân phối residual chính là cái hay về mặt toán học giúp phân phối output cuối cùng giống hệt như khi `M_q` tự sample từ đầu.

### Yếu tố quyết định mức tăng tốc

Gọi `α` là acceptance rate kỳ vọng cho mỗi draft token. Gọi `c` là tỉ lệ chi phí draft so với verifier. Với mỗi bước:

- Sinh tuần tự thông thường cần 1 lần gọi model lớn cho mỗi token.
- Speculative decoding chỉ cần 1 lần gọi model lớn cho mỗi `(1 - α^{N+1}) / (1 - α) ≈ 1/(1-α)` token khi `α` cao.

Quy tắc ước lượng thông thường với `α = 0.75` và `N = 5`: giảm 3 lần số lần gọi model lớn. Chi phí draft rẻ hơn 5 lần. Tổng thời gian wall-clock giảm khoảng 2.5 lần.

**α phụ thuộc vào:**

- Draft xấp xỉ verifier tốt đến đâu. Cùng family model / cùng dữ liệu huấn luyện sẽ giúp α tăng đáng kể.
- Chiến lược decode. Greedy draft đối chiếu với greedy verifier: α cao. Temperature sampling: khó khớp hơn, acceptance giảm.
- Loại tác vụ. Code và output có cấu trúc được chấp nhận nhiều hơn (dễ đoán); văn bản sáng tạo tự do được chấp nhận ít hơn.

### Medusa, phác thảo mà không cần draft model

Medusa thay draft model bằng các output head bổ sung ngay trên verifier. Tại vị trí `t`:

```
shared trunk → hidden h_t
    ├── head_0: predict token at t+1  (standard LM head)
    ├── head_1: predict token at t+2
    ├── head_2: predict token at t+3
    ├── head_3: predict token at t+4
```

Mỗi head xuất ra logits riêng. Khi inference, bạn sample từ mỗi head để có được một chuỗi ứng viên, rồi verify bằng một forward pass duy nhất, sử dụng cơ chế tree-attention xét đồng thời mọi phương án tiếp diễn ứng viên.

Ưu điểm: không cần model thứ hai. Nhược điểm: thêm tham số cần huấn luyện; cần một giai đoạn supervised fine-tuning (~1B token); acceptance rate thấp hơn đôi chút so với vanilla speculative khi có draft tốt.

### EAGLE, draft tốt hơn nhờ tái sử dụng hidden state

EAGLE-1/2/3 (Li và cộng sự, 2024 đến 2025) biến draft model thành một transformer rất nhỏ (thường chỉ 1 layer) nhận đầu vào là hidden state ở layer cuối của verifier. Vì draft "nhìn thấy" biểu diễn đặc trưng (feature representation) của verifier, các dự đoán của nó tương quan mạnh với phân phối output của verifier. Acceptance rate tăng từ khoảng 0.6 (vanilla) lên trên 0.85.

EAGLE-3 (2025) bổ sung thêm tree search trên các phương án tiếp diễn ứng viên. vLLM và SGLang mặc định dùng EAGLE-2/3 làm pathway speculative cho Llama 3/4 và Qwen 3.

### Vũ điệu KV cache

Bước verify đưa `N` draft token vào verifier trong một forward pass. Việc này kéo dài KV cache của verifier thêm `N` mục. Nếu một số draft bị từ chối, bạn phải rollback cache về đúng độ dài prefix đã được chấp nhận.

Các implementation production (`--speculative-model` của vLLM, LookaheadDecoder của TensorRT-LLM) xử lý việc này bằng scratch KV buffer: ghi trước, commit khi được chấp nhận. Không khó về mặt khái niệm, nhưng khá lắt léo khi triển khai.

## Thực Hành

Xem `code/main.py`. Chúng ta cài đặt thuật toán speculative-sampling cốt lõi (bước rejection + phân phối residual) với:

- Một "model lớn" là hàm softmax xác định trên một phân phối được mã hóa thủ công (để có thể kiểm chứng toán học acceptance).
- Một "draft model" là bản nhiễu (perturbation) của model lớn.
- Một vòng lặp accept/reject tạo ra phân phối marginal giống hệt như sample trực tiếp.

### Bước 1: bước rejection

```python
def accept_or_reject(q_prob, p_prob, draft_token, u):
    ratio = q_prob / p_prob if p_prob > 0 else float("inf")
    return u < min(1.0, ratio)
```

`u` là một số ngẫu nhiên uniform. `q_prob` là xác suất mà verifier gán cho token được draft. `p_prob` là xác suất từ draft model. Định lý Leviathan chỉ ra rằng quyết định Bernoulli này, cộng với việc sample từ residual khi bị từ chối, bảo toàn chính xác phân phối của verifier.

### Bước 2: phân phối residual

```python
def residual_dist(q, p):
    raw = [max(0.0, qi - pi) for qi, pi in zip(q, p)]
    s = sum(raw)
    return [r / s for r in raw]
```

Lấy `q` trừ `p` theo từng phần tử, cắt các giá trị âm về 0, rồi chuẩn hóa lại. Sample từ phân phối này mỗi khi bị từ chối.

### Bước 3: một bước speculative

```python
def spec_step(prefix, q_model, p_model, N, rng):
    drafts = []
    p_probs = []
    ctx = list(prefix)
    for _ in range(N):
        p_dist = p_model(ctx)
        d = sample(p_dist, rng)
        drafts.append(d)
        p_probs.append(p_dist[d])
        ctx.append(d)

    q_dists = [q_model(prefix + drafts[:i]) for i in range(N + 1)]

    for i, d in enumerate(drafts):
        u = rng.random()
        q_prob = q_dists[i][d]
        p_prob = p_probs[i]
        if u < min(1.0, q_prob / p_prob if p_prob > 0 else float("inf")):
            prefix = prefix + [d]
        else:
            res = residual_dist(q_dists[i], p_model(prefix))
            prefix = prefix + [sample(res, rng)]
            return prefix
    prefix = prefix + [sample(q_dists[N], rng)]
    return prefix
```

Năm token được chấp nhận, cộng thêm một token bonus, tổng cộng sáu token được tạo ra chỉ trong một lần verifier chạy.

### Bước 4: đo acceptance rate

Chạy 10.000 bước speculative với các mức chất lượng draft khác nhau. Vẽ đồ thị acceptance rate theo KL divergence giữa phân phối draft và phân phối verifier. Bạn sẽ thấy một mối quan hệ đơn điệu rõ ràng.

### Bước 5: kiểm chứng sự tương đương phân phối

Về mặt thực nghiệm: biểu đồ histogram của các token do vòng lặp speculative tạo ra phải khớp với histogram khi sample trực tiếp từ verifier. Đây chính là định lý Leviathan trong thực tế. Một kiểm định chi-square sẽ xác nhận sự khớp này trong phạm vi sai số lấy mẫu.

## Ứng Dụng Thực Tế

Production:

```bash
# vLLM with EAGLE
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --speculative-model /models/llama-3.1-eagle-70b \
    --speculative-draft-tensor-parallel-size 1 \
    --num-speculative-tokens 5

# vLLM with vanilla draft model
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --speculative-model meta-llama/Llama-3.2-1B-Instruct \
    --num-speculative-tokens 5
```

TensorRT-LLM có pathway Medusa nhanh nhất tính đến giữa năm 2026. `faster-whisper` bọc speculative decoding cho Whisper-large với một draft nhỏ.

**Chọn draft như thế nào:**

| Chiến lược | Khi nào nên chọn | Mức tăng tốc |
|----------|--------------|---------|
| Vanilla draft (Llama family 1B/3B) | Prototype nhanh, không cần train | 1.8 đến 2.3 lần |
| Medusa heads | Bạn có thể fine-tune verifier | 2 đến 3 lần |
| EAGLE-2 / 3 | Production, cần tốc độ tối đa | 3 đến 4 lần |
| Lookahead | Không cần draft, không cần train, không thêm tham số | 1.3 đến 1.6 lần |

**Khi nào KHÔNG nên dùng spec-decode:**

- Sinh chuỗi đơn lẻ chỉ 1 đến 5 token. Overhead lấn át lợi ích.
- Sampling với temperature cao / mang tính sáng tạo (α giảm).
- Triển khai bị giới hạn bộ nhớ (draft model tốn thêm VRAM).

## Triển Khai

Xem `outputs/skill-spec-decode-picker.md`. Skill này chọn ra chiến lược speculative decoding (vanilla / Medusa / EAGLE / lookahead) và các tham số tinh chỉnh (N, draft temperature) phù hợp cho một workload inference mới.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Xác nhận phân phối token của speculative khớp với phân phối sample trực tiếp từ verifier trên 50.000 token, với chi-square p > 0.05.
2. **Trung bình.** Vẽ đồ thị mức tăng tốc (số token trên mỗi lần forward của model lớn) theo `N` với `α = 0.5, 0.7, 0.85`. Xác định `N` tối ưu cho từng α. (Gợi ý: số token kỳ vọng trên mỗi lần verify = `(1 - α^{N+1}) / (1 - α)`.)
3. **Khó.** Cài đặt một phiên bản Medusa thu nhỏ: lấy GPT capstone từ Bài 14, thêm 3 LM head phụ dự đoán các vị trí t+2, t+3, t+4. Huấn luyện trên tinyshakespeare với một hàm loss multi-head kết hợp. So sánh acceptance rate với một vanilla draft được tạo bằng cách cắt bớt (truncate) cùng model đó.
4. **Khó.** Cài đặt rollback: bắt đầu với một KV cache prefix 10 token, đưa vào 5 draft token, mô phỏng một lần rejection tại vị trí 3. Kiểm chứng rằng cache đọc đúng khớp với "prefix + 2 draft đầu tiên được chấp nhận" ở lượt lặp kế tiếp.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Draft model | "Cái rẻ tiền" | Model nhỏ hơn, đề xuất token ứng viên; thường rẻ hơn verifier từ 10 đến 50 lần. |
| Verifier | "Cái to" | Model đích mà ta muốn bảo toàn phân phối; chạy đúng một lần cho mỗi bước speculative. |
| Acceptance rate (α) | "Draft đúng bao nhiêu lần" | Xác suất mỗi token mà verifier chấp nhận từ draft. Thường trong khoảng 0.7 đến 0.9. |
| Residual distribution | "Phương án dự phòng khi bị từ chối" | `(q - p)_+` đã chuẩn hóa; sample từ đây khi bị từ chối sẽ bảo toàn phân phối của verifier. |
| Bonus token | "Token miễn phí" | Khi cả N draft đều được chấp nhận, sample thêm một token từ phân phối bước kế tiếp của verifier. |
| Medusa | "Speculative không cần draft" | Nhiều LM head trên verifier dự đoán song song các vị trí t+1..t+k. |
| EAGLE | "Draft từ hidden state" | Draft là một transformer rất nhỏ, được điều kiện hóa bởi hidden state ở layer cuối của verifier. |
| Lookahead decoding | "Jacobi iteration" | Self-speculation dùng phép lặp điểm bất động (fixed-point iteration); không cần draft model. |
| Tree attention | "Verify nhiều ứng viên cùng lúc" | Cơ chế verify phân nhánh, xét đồng thời nhiều phương án tiếp diễn của draft. |
| KV rollback | "Hoàn tác các draft bị từ chối" | Scratch KV buffer; commit khi được chấp nhận, bỏ đi khi bị từ chối. |

## Đọc Thêm

- [Leviathan, Kalman, Matias (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), thuật toán cốt lõi và định lý tương đương.
- [Chen et al. (2023). Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318), công bố song song; chứng minh Bernoulli-rejection gọn gàng.
- [Cai et al. (2024). Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774), bài báo Medusa; verify bằng tree-attention.
- [Li et al. (2024). EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077), EAGLE-1; draft được điều kiện hóa bởi hidden state.
- [Li et al. (2024). EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858), EAGLE-2; độ sâu cây draft động.
- [Li et al. (2025). EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840), EAGLE-3.
- [Fu et al. (2024). Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://arxiv.org/abs/2402.02057), cách tiếp cận lookahead, không cần draft.
- [vLLM docs, Speculative Decoding](https://docs.vllm.ai/en/latest/features/spec_decode.html), tài liệu tham chiếu production chuẩn, tích hợp cả bốn chiến lược.
- [SafeAILab / EAGLE reference implementation](https://github.com/SafeAILab/EAGLE), code tham chiếu cho EAGLE-1/2/3.
