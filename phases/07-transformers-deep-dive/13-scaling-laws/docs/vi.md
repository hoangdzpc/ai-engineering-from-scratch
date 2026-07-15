# Scaling Laws

> Paper Kaplan năm 2020 nói: model càng lớn, loss càng thấp. Paper Hoffmann năm 2022 nói: bạn đã under-training. Compute được chia vào hai nhóm, parameters và tokens, và tỷ lệ chia không hề hiển nhiên.

**Loại:** Học
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 7 · 05 (Full Transformer), Phase 7 · 07 (GPT)
**Thời gian:** ~45 phút

## Vấn Đề

Khi bạn có C FLOPs compute cho training và muốn có model tốt nhất, bạn phải cân nhắc hai biến số:

1. **Bao nhiêu parameters (N)?** Model càng lớn, capacity càng cao.
2. **Bao nhiêu training tokens (D)?** Data càng nhiều, capacity được tận dụng càng tốt.

FLOPs tỷ lệ xấp xỉ theo `6 × N × D`. Bạn có thể đẩy N lên và giảm D xuống, hoặc ngược lại. Vậy cách nào tốt hơn?

Trước năm 2022, câu trả lời là "đẩy N lên mạnh." GPT-3 (2020) có 175B parameters, được train trên khoảng 300B tokens. Tỷ lệ khoảng 1.7 tokens mỗi parameter. Các scaling laws của Kaplan ủng hộ cách làm này.

Hoffmann et al. (2022), khi train một họ model nhỏ gọi là Chinchilla, phát hiện ra điều khác biệt: tỷ lệ tối ưu gần hơn với **20 tokens mỗi parameter**. GPT-3 đã bị under-train tới 10 lần. Chinchilla (70B params, 1.4T tokens) vượt qua GPT-3 (175B, 300B tokens) trên mọi benchmark, trong khi chi phí inference chỉ bằng 1/2.5 lần.

Năm 2026 vẫn là thế giới của Chinchilla, nhưng có một điểm xoay chuyển quan trọng. Llama 3 8B được train trên 15 nghìn tỷ tokens, tỷ lệ 1,875 tokens mỗi parameter. Gấp 94 lần mức Chinchilla-optimal. Chi phí inference quan trọng hơn chi phí training đối với các model sẽ được dùng ở quy mô lớn, vì vậy over-training (vượt quá mức Chinchilla) để có một footprint nhỏ hơn, dễ deploy hơn, đã trở thành mặc định của năm 2026.

## Khái Niệm

![Chinchilla curves: loss vs compute at various N/D ratios](../assets/scaling-laws.svg)

### Định luật Hoffmann

Theo paper Chinchilla, loss tuân theo công thức:

```
L(N, D) = A / N^α + B / D^β + E
```

- `N` = parameters (không tính embedding).
- `D` = training tokens.
- `α ≈ 0.34`, `β ≈ 0.28` (gần như đối xứng).
- `E ≈ 1.69`, mức loss sàn không thể giảm thêm (irreducible loss ceiling).
- `A ≈ 406`, `B ≈ 411`.

Hai số hạng này đánh đổi lẫn nhau khi bạn scale lên. Lấy đạo hàm theo `N` với compute cố định (C = 6ND) rồi giải phương trình:

```
N_opt ≈ 0.6 × (C/6)^0.5
D_opt ≈ 0.6 × (C/6)^0.5
D_opt / N_opt ≈ 20
```

Compute-optimal: 20 tokens mỗi parameter.

### Vì sao vẫn nên over-training

Chinchilla-optimal tối thiểu hoá training loss trên mỗi training FLOP. Nhưng bạn chỉ trả chi phí training một lần; còn chi phí inference thì trả mãi mãi.

Với một chatbot phục vụ hàng nghìn tỷ tokens mỗi tháng, inference chiếm phần lớn tổng chi phí. Cách tiếp cận của Llama: train model nhỏ hơn, lâu hơn. 8B với 15T tokens được tối ưu sâu cho inference:

- Vừa với GPU tiêu dùng phổ thông (consumer GPU).
- Latency chỉ bằng một phần nhỏ so với model 70B Chinchilla-optimal.
- Chất lượng đủ tốt cho hầu hết các task.

Paper năm 2024 của DeepMind ("Over-training is the new optimal") đã hệ thống hoá ý tưởng này. Với các workload mà inference chiếm ưu thế, tỷ lệ hợp lý gần với 100 đến 500 tokens mỗi parameter, tuỳ vào khối lượng phục vụ (serving volume).

### Emergence và tính smooth

Nhận định: một số khả năng nhất định (số học, suy luận nhiều bước, chain-of-thought) "xuất hiện" (emerge) đột ngột ở một quy mô nào đó.

Schaeffer et al. (2023) lập luận rằng đây thực chất là một sản phẩm phụ của cách đo lường (measurement artifact): các metric mang tính "emergent" thường dùng cách chấm điểm không liên tục (exact match, accuracy tại một ngưỡng), điều này che giấu mất sự cải thiện mượt mà đang diễn ra bên dưới ở các logit. Các metric liên tục (cross-entropy) lại cho thấy đường cong mượt.

Đến năm 2026, đồng thuận chung là: dự đoán dựa trên continuous loss đáng tin cậy hơn. Các cú nhảy vọt trên benchmark thường chỉ là sản phẩm phụ của cách chấm điểm. Nên lập kế hoạch ngân sách (budget) dựa trên các metric liên tục.

### Bức tranh năm 2026

Scaling laws vẫn đúng, nhưng:

| Factor | Changed how |
|--------|-------------|
| Data quality | Chọn lọc "good" tokens (theo kiểu Phi) dịch chuyển đường cong tương đương với hơn 2× effective compute |
| MoE | Total params tách rời khỏi active FLOPs; scaling laws tính theo per-active-FLOP |
| Post-training | Một số khả năng (instruction following, code) thay đổi nhiều theo SFT+RLHF hơn là theo pretraining |
| Multimodality | Image token và text token scale cùng nhau; mỗi modality có đường cong riêng |
| Synthetic data | Model tự sinh ra training data; effective compute có thể tích luỹ (compound) |

Optimizer Muon (Kimi Moonlight, 2024) cho thấy mức tăng effective-compute khoảng 2× so với AdamW khi so sánh ở cùng lượng data. Một số training run năm 2026 đã dùng Muon làm mặc định. Điều này làm thay đổi hằng số tuyệt đối trong scaling law, chứ không làm thay đổi hình dạng (shape) của nó.

```figure
scaling-laws
```

## Thực Hành

Xem `code/main.py`. Chúng ta triển khai công thức Chinchilla loss và giải bài toán tìm `(N, D)` compute-optimal ở nhiều mức compute budget khác nhau.

### Bước 1: Chinchilla loss

```python
def chinchilla_loss(N, D, A=406.4, B=410.7, alpha=0.34, beta=0.28, E=1.69):
    return A / N ** alpha + B / D ** beta + E
```

Vẽ `L` dưới dạng contour trên mặt phẳng `(N, D)` với `C = 6ND` cố định. Tìm điểm cực tiểu.

### Bước 2: đường biên compute-optimal

Với các compute budget từ `1e17` đến `1e25` FLOPs, tìm `(N, D)` tối thiểu hoá loss với ràng buộc `6ND = C`. Kiểm chứng lại tỷ lệ `D/N ≈ 20`.

### Bước 3: chi phí của over-training

Tính phần loss phát sinh thêm khi train một model nhỏ hơn 10 lần (1/10 của N tối ưu, gấp 10 lần D tối ưu). Báo cáo lượng FLOP inference tiết kiệm được (tỷ lệ thuận với N) để đổi lại.

### Bước 4: so sánh với các model thực tế

Đưa vào các cặp `(N, D)` đã biết của GPT-3, Chinchilla, Llama 3 8B, DeepSeek-V3 (active params), rồi so sánh loss dự đoán với loss được công bố.

## Ứng Dụng

Nhiều khả năng bạn sẽ không tự train một frontier model. Nhưng scaling laws vẫn cho bạn biết:

1. **Fine-tune của bạn đã đủ data chưa.** Nếu lượng data task-specific của bạn dưới 20 tokens mỗi param của base model, hãy chờ đợi loss sẽ bão hoà (saturation) ở một mức sàn nào đó.
2. **Có nên chọn base model lớn hơn không.** Nếu phần lớn budget của bạn dồn vào inference, hãy ưu tiên một model nhỏ hơn nhưng được train lâu hơn.
3. **Điểm mà lợi ích bắt đầu giảm dần.** Vượt quá 1000× mức Chinchilla-optimal, thay đổi ở log-loss gần như chỉ còn là nhiễu (noise).

**Hướng nghiên cứu năm 2026:**

- **Chế độ bị giới hạn bởi data (data-constrained regime).** Web chỉ có một lượng hữu hạn các token chất lượng cao (khoảng 5-10 nghìn tỷ tokens tiếng Anh sau khi lọc). Frontier pretraining đang tiến gần đến mức trần này. Synthetic data, đa ngôn ngữ (multilingual), đa phương thức (multimodal), và fine-tuning scale theo RLHF là các đòn bẩy tiếp theo.
- **Các thủ thuật nhân hệ số compute (compute-multiplier).** Optimizer Muon, MoE, chọn lọc data tốt hơn, mỗi thứ đều làm dịch chuyển các hằng số tuyệt đối, chứ không dịch chuyển đường tiệm cận (asymptote).
- **Scaling laws cho RL.** Vẫn là câu hỏi mở. Bằng chứng sơ bộ cho thấy có quan hệ power-law theo số lượng RL sample, nhưng với các số mũ khác rất nhiều so với pretraining.

## Triển Khai

Xem `outputs/skill-training-budget-estimator.md`. Skill này chọn ra `(N, D, hours, GPU)` cho một training run mới, dựa trên compute budget, các ràng buộc về deployment, và loss mục tiêu.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. In ra Chinchilla-optimal `(N, D)` cho các compute budget `1e20`, `1e22`, `1e24`. So sánh với bảng model thực tế.
2. **Trung bình.** Triển khai đường cong Hoffmann loss như một hàm của compute. Vẽ loss theo `log10(C)` cho đường biên compute-optimal. Xác định khi nào định luật này dự đoán rằng chúng ta cần hơn `10^28` FLOPs để giảm thêm 0.1 cross-entropy.
3. **Khó.** Tự fit scaling law của riêng bạn trên 5 model rất nhỏ (từ 100K đến 10M params), train trên cùng một dataset. Ước lượng `α` và `E`. Các số mũ của bạn khớp với số liệu đã công bố đến mức nào?

## Thuật Ngữ Chính

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| Parameters (N) | "Kích thước model" | Số weight không tính embedding; quyết định capacity. |
| Tokens (D) | "Training data" | Số training tokens đã thấy; quyết định các parameter được tận dụng tốt đến đâu. |
| Compute (C) | "FLOPs đã chi" | Xấp xỉ `6 × N × D` với một transformer chuẩn. |
| Chinchilla-optimal | "D/N ≈ 20" | Tỷ lệ tối thiểu hoá loss trên mỗi FLOP pretraining. |
| Over-training | "Vượt quá Chinchilla" | Chi thêm training FLOPs để tiết kiệm inference FLOPs; D/N >> 20. |
| Irreducible loss | "Mức sàn" | Số hạng `E` trong scaling law; entropy vốn có của chính data. |
| Emergent capability | "Bước nhảy đột ngột theo quy mô" | Thường chỉ là sản phẩm phụ của cách chấm điểm; continuous loss thì mượt. |
| Effective compute | "Hệ số nhân hiệu suất training" | Data / optimizer / architecture tốt hơn sẽ nhân lên hiệu quả của mỗi FLOP. |

## Đọc Thêm

- [Kaplan et al. (2020). Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361), paper scaling law đầu tiên, còn under-trained.
- [Hoffmann et al. (2022). Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), Chinchilla.
- [Schaeffer et al. (2023). Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004), emergence như một sản phẩm phụ của cách đo lường.
- [Sardana, Frankle (2024). Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448), vì sao over-training của Llama là hợp lý cho workload của nó.
- [Jordan et al. (2024). Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/), hệ số nhân compute gấp 2×.
