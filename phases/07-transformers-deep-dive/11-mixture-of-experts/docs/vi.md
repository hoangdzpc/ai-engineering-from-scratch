# Mixture of Experts (MoE)

> Một transformer dense 70B kích hoạt toàn bộ tham số cho mỗi token. Một MoE 671B chỉ kích hoạt 37B tham số mỗi token nhưng vượt qua nó ở mọi benchmark. Sparsity (tính thưa) là ý tưởng scaling quan trọng nhất của thập kỷ.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 7 · 05 (Full Transformer), Phase 7 · 07 (GPT)
**Thời gian:** ~45 phút

## Vấn Đề

Số FLOPs của một transformer dense khi inference bằng đúng số tham số của nó (nhân 2 cho forward pass). Scale một mô hình dense lên và mỗi token đều phải trả toàn bộ chi phí đó. Đến năm 2024, frontier đã chạm phải bức tường compute: để thông minh hơn một cách đáng kể, cần số FLOPs mỗi token tăng theo cấp số nhân.

Mixture of Experts phá vỡ mối liên kết này. Thay mỗi FFN bằng `E` experts độc lập cộng với một router chọn ra `k` experts cho mỗi token. Tổng số tham số = `E × FFN_size`. Số tham số active mỗi token = `k × FFN_size`. Cấu hình điển hình năm 2026: `E=256`, `k=8`. Dung lượng lưu trữ scale theo `E`, compute scale theo `k`.

Frontier năm 2026 gần như hoàn toàn là MoE: DeepSeek-V3 (671B tổng / 37B active), Mixtral 8×22B, Qwen2.5-MoE, Llama 4, Kimi K2, gpt-oss. Trên leaderboard độc lập của Artificial Analysis, 10 mô hình open-source đứng đầu đều là MoE.

## Khái Niệm

![MoE layer: router selects k of E experts per token](../assets/moe.svg)

### Việc thay thế FFN

Block transformer dense:

```
h = x + attn(norm(x))
h = h + FFN(norm(h))
```

Block MoE:

```
h = x + attn(norm(x))
scores = router(norm(h))              # (N_tokens, E)
top_k = argmax_k(scores)              # pick k of E per token
h = h + sum_{e in top_k}(
        gate(scores[e]) * Expert_e(norm(h))
    )
```

Mỗi expert là một FFN độc lập (thường là SwiGLU). Router là một lớp linear duy nhất. Mỗi token tự chọn `k` experts riêng của mình và nhận kết quả gated mixture từ output của các expert đó.

### Vấn đề load-balancing

Nếu router đưa 90% số token qua expert số 3, các expert còn lại sẽ bị "đói". Đã có ba cách khắc phục được thử nghiệm:

1. **Auxiliary load-balancing loss** (Switch Transformer, Mixtral). Thêm một penalty tỷ lệ với phương sai (variance) trong mức sử dụng expert. Có hiệu quả, nhưng thêm một hyperparameter và một tín hiệu gradient thứ hai.
2. **Expert capacity + token dropping** (Switch phiên bản đầu). Mỗi expert xử lý tối đa `C × N/E` token; các token dư ra sẽ bỏ qua layer đó. Làm giảm chất lượng.
3. **Auxiliary-loss-free balancing** (DeepSeek-V3). Thêm một bias học được cho từng expert để dịch chuyển việc chọn top-k của router. Bias được cập nhật bên ngoài loss huấn luyện. Không có penalty nào lên objective chính. Đây là đột phá lớn của năm 2024.

Cách tiếp cận của DeepSeek-V3: sau mỗi bước huấn luyện, với mỗi expert, kiểm tra xem mức sử dụng của nó cao hơn hay thấp hơn mục tiêu. Điều chỉnh bias theo `±γ`. Việc chọn expert dùng `scores + bias`. Xác suất expert dùng để gating vẫn là `scores` gốc, không đổi. Điều này tách biệt routing khỏi expression (biểu diễn).

### Shared experts

DeepSeek-V2/V3 còn chia experts thành *shared* (chia sẻ) và *routed* (được định tuyến). Mọi token đều đi qua tất cả các shared expert. Các routed expert được chọn qua top-k. Shared expert nắm giữ kiến thức chung; routed expert thì chuyên biệt hóa. V3 chạy 1 shared expert cộng với top-8 trong số 256 routed expert.

### Fine-grained experts

MoE cổ điển (GShard, Switch): mỗi expert rộng bằng cả một FFN đầy đủ. `E` nhỏ (8-64), `k` nhỏ (1-2).

MoE fine-grained hiện đại (DeepSeek-V3, Qwen-MoE): mỗi expert hẹp hơn (bằng 1/8 kích thước FFN). `E` lớn (256+), `k` lớn hơn (8+). Tổng số tham số vẫn vậy, nhưng số tổ hợp scale nhanh hơn nhiều. `C(256, 8) = 400 nghìn tỷ` "expert" khả dĩ cho mỗi token. Chất lượng tăng lên, latency vẫn không đổi.

### Bức tranh chi phí

Trên mỗi token, mỗi layer:

| Config | Tham số active / token | Tổng tham số |
|--------|-----------------------|--------------|
| Mixtral 8×22B | ~39B | 141B |
| Llama 3 70B (dense) | 70B | 70B |
| DeepSeek-V3 | 37B | 671B |
| Kimi K2 (MoE) | ~32B | 1T |

DeepSeek-V3 vượt Llama 3 70B (dense) ở hầu hết mọi benchmark trong khi thực hiện **ít FLOPs active hơn mỗi token**. Nhiều tham số hơn = nhiều kiến thức hơn. Nhiều FLOPs active hơn = nhiều compute hơn mỗi token. MoE tách rời hai yếu tố này.

### Cái giá phải trả: bộ nhớ

Tất cả experts đều nằm trên GPU bất kể expert nào được kích hoạt. Một mô hình 671B cần khoảng 1.3 TB VRAM cho trọng số fp16. Việc triển khai MoE ở frontier đòi hỏi expert parallelism, tức là chia experts ra nhiều GPU, và định tuyến token qua mạng. Latency bị chi phối bởi giao tiếp all-to-all, chứ không phải phép nhân ma trận (matmul).

## Thực Hành

Xem `code/main.py`. Một MoE layer gọn nhẹ viết bằng pure stdlib với:

- `n_experts=8` expert kiểu SwiGLU (mỗi expert một linear, chỉ mang tính minh họa)
- routing top-k=2
- trọng số gating chuẩn hóa bằng softmax
- cân bằng auxiliary-loss-free thông qua bias cho từng expert

### Bước 1: router

```python
def route(hidden, W_router, top_k, bias):
    scores = [sum(h * w for h, w in zip(hidden, W_router[e])) for e in range(len(W_router))]
    biased = [s + b for s, b in zip(scores, bias)]
    top_idx = sorted(range(len(biased)), key=lambda i: -biased[i])[:top_k]
    # softmax over ORIGINAL scores of the chosen experts
    chosen = [scores[i] for i in top_idx]
    m = max(chosen)
    exps = [math.exp(c - m) for c in chosen]
    s = sum(exps)
    gates = [e / s for e in exps]
    return top_idx, gates
```

Bias ảnh hưởng đến việc chọn expert, không ảnh hưởng đến trọng số gate. Đó chính là mẹo của DeepSeek-V3, bias sửa mất cân bằng tải mà không làm lệch hướng dự đoán của mô hình.

### Bước 2: cho 100 token chạy qua router

Theo dõi xem expert nào được kích hoạt bao nhiêu lần. Không có bias, mức sử dụng bị lệch. Với vòng lặp cập nhật bias (`-γ` cho expert dùng quá nhiều, `+γ` cho expert dùng quá ít), mức sử dụng sẽ hội tụ về phân bố đều sau vài lần lặp.

### Bước 3: so sánh số lượng tham số

In ra "phiên bản dense tương đương" của một cấu hình MoE. Theo dạng DeepSeek-V3: 256 routed + 1 shared, 8 active, d_model=7168. Tổng số tham số lớn đến choáng ngợp. Số tham số active chỉ bằng một phần bảy so với Llama 3 70B dense.

## Ứng Dụng

Load bằng HuggingFace:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("mistralai/Mixtral-8x22B-v0.1")
```

Inference production năm 2026: vLLM hỗ trợ routing MoE native. SGLang có đường đi expert-parallel nhanh nhất. Cả hai đều tự động xử lý việc chọn top-k và expert parallelism.

**Khi nào nên chọn MoE:**
- Bạn muốn chất lượng frontier với chi phí inference mỗi token thấp hơn.
- Bạn có VRAM / hạ tầng expert-parallel.
- Workload của bạn nặng về token (chat, code) chứ không nặng về context (tài liệu dài).

**Khi nào KHÔNG nên chọn MoE:**
- Triển khai trên edge, bạn vẫn phải trả toàn bộ chi phí lưu trữ cho bất kỳ FLOP active nào.
- Phục vụ single-user với yêu cầu latency khắt khe, routing expert thêm overhead.
- Mô hình nhỏ (<7B), lợi thế chất lượng của MoE chỉ xuất hiện khi vượt một ngưỡng compute nhất định (~6B tham số active).

## Triển Khai

Xem `outputs/skill-moe-configurator.md`. Skill này chọn E, k, và bố cục shared-expert cho một MoE mới dựa trên ngân sách tham số, số token huấn luyện, và mục tiêu triển khai.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Quan sát cách cập nhật bias auxiliary-loss-free làm cân bằng dần mức sử dụng expert qua 50 lần lặp.
2. **Trung bình.** Thay router học được bằng một router dựa trên hash (deterministic, không học). So sánh chất lượng và độ cân bằng. Tại sao router học được lại tốt hơn?
3. **Khó.** Cài đặt "rollout-matched routing" kiểu GRPO (mẹo của DeepSeek-V3.2): ghi lại expert nào được kích hoạt trong lúc inference, ép dùng cùng routing đó khi tính gradient. Đo hiệu ứng trên một thiết lập policy-gradient đơn giản.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Expert | "Một FFN trong số nhiều FFN" | Một mạng feed-forward độc lập; tham số dành riêng cho một lát cắt thưa của phép tính FFN. |
| Router | "Cái cổng" | Một lớp linear nhỏ chấm điểm mỗi token với từng expert; chọn top-k. |
| Top-k routing | "k expert active mỗi token" | Phép tính FFN của mỗi token đi qua đúng k expert, có trọng số theo gate. |
| Auxiliary loss | "Penalty cân bằng tải" | Một số hạng loss thêm vào để phạt việc sử dụng expert bị lệch. |
| Auxiliary-loss-free | "Mẹo của DeepSeek-V3" | Cân bằng qua bias cho từng expert chỉ tác động lên việc chọn của router; không thêm gradient. |
| Shared expert | "Luôn bật" | Expert phụ mà mọi token đều đi qua; nắm giữ kiến thức chung. |
| Expert parallelism | "Chia theo expert" | Phân phối các expert khác nhau tới các GPU khác nhau; định tuyến token qua mạng. |
| Sparsity | "Tham số active < tổng tham số" | Tỷ lệ `k × expert_size / (E × expert_size)`; 37/671 ≈ 5.5% với DeepSeek-V3. |

## Đọc Thêm

- [Shazeer et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538), ý tưởng gốc.
- [Fedus, Zoph, Shazeer (2022). Switch Transformer: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961), Switch, MoE cổ điển.
- [Jiang et al. (2024). Mixtral of Experts](https://arxiv.org/abs/2401.04088), Mixtral 8×7B.
- [DeepSeek-AI (2024). DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), MLA + MoE auxiliary-loss-free + MTP.
- [Wang et al. (2024). Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664), bài báo về cân bằng dựa trên bias.
- [Dai et al. (2024). DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066), phần chia fine-grained + shared-expert mà router trong bài học này sử dụng.
- [Kim et al. (2022). DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training](https://arxiv.org/abs/2201.05596), bài báo gốc về shared-expert.
