# Fine-Tuning with LoRA & QLoRA

> Full fine-tuning một model 7B cần 56GB VRAM. Bạn không có ngần đó. Phần lớn công ty cũng không. LoRA cho phép bạn fine-tune cùng một model đó chỉ với 6GB bằng cách chỉ train chưa tới 1% số parameters. Đây không phải một sự đánh đổi, chất lượng của nó ngang bằng full fine-tuning trên hầu hết các task. Toàn bộ hệ sinh thái fine-tuning mã nguồn mở vận hành dựa trên đúng một mẹo này.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Phase 10, Lesson 06 (Instruction Tuning / SFT)
**Thời lượng:** ~75 phút
**Liên quan:** Phase 10 xây dựng các vòng lặp SFT/DPO từ đầu. Lesson này cắm những kiến thức đó vào các bộ công cụ PEFT của năm 2026 (PEFT, TRL, Unsloth, Axolotl, LLaMA-Factory).

## Learning Objectives

- Cài đặt LoRA bằng cách chèn các ma trận adapter hạng thấp (low-rank, A và B) vào các lớp attention của một pretrained model
- Tính toán mức tiết kiệm parameter của LoRA so với full fine-tuning: rank r với d_model chiều sẽ train 2*r*d parameters thay vì d^2
- Fine-tune một model bằng QLoRA (base model lượng tử hóa 4-bit + LoRA adapters) để vừa trong bộ nhớ của GPU tiêu dùng
- Merge trọng số LoRA trở lại vào base model để deploy, và so sánh tốc độ inference khi có và không có adapter

## The Problem

Bạn có một base model. Llama 3 8B. Bạn muốn nó trả lời các ticket hỗ trợ khách hàng theo đúng phong cách (voice) của công ty bạn. SFT chính là câu trả lời. Nhưng SFT có vấn đề về chi phí.

Full fine-tuning cập nhật mọi parameter trong model. Llama 3 8B có 8 tỷ parameters. Ở fp16, mỗi parameter chiếm 2 byte. Vậy là đã tốn 16GB chỉ để load trọng số. Trong lúc training, bạn còn cần gradients (16GB), optimizer states cho Adam (32GB cho momentum + variance), và activations. Tổng cộng: khoảng 56GB VRAM cho một model 8B duy nhất.

Một chiếc A100 80GB gần như chỉ vừa đủ chứa. Hai chiếc A100 có giá $3-4/giờ trên các nhà cung cấp cloud. Training 3 epoch trên 50.000 mẫu mất 6-10 giờ. Vậy là $30-40 cho mỗi thí nghiệm. Chạy 10 thí nghiệm để tìm ra hyperparameter đúng và bạn đã tốn $400 trước khi deploy bất cứ thứ gì.

Scale chuyện này lên Llama 3 70B và các con số trở nên phi lý. 140GB chỉ riêng cho trọng số. Bạn cần cả một cụm máy (cluster). Hơn $100 cho mỗi thí nghiệm.

Còn có một vấn đề sâu xa hơn. Full fine-tuning chỉnh sửa mọi trọng số trong model. Nếu bạn fine-tune trên dữ liệu hỗ trợ khách hàng, bạn có thể làm suy giảm các khả năng tổng quát của model. Hiện tượng này gọi là catastrophic forgetting (quên thảm khốc). Model trở nên giỏi hơn ở task của bạn nhưng tệ hơn ở mọi thứ khác.

Bạn cần một phương pháp train ít parameter hơn, dùng ít bộ nhớ hơn, và không phá hủy kiến thức sẵn có của model.

## The Concept

### LoRA: Low-Rank Adaptation

Edward Hu và các cộng sự tại Microsoft công bố LoRA vào tháng 6/2021. Insight của bài báo: các cập nhật trọng số trong lúc fine-tuning có hạng nội tại (intrinsic rank) thấp. Bạn không cần cập nhật toàn bộ 16,7 triệu parameters trong một ma trận trọng số 4096x4096. Thông tin hữu ích trong cập nhật đó có thể được nắm bắt bằng một ma trận có rank 16 hoặc 32.

Đây là phần toán học. Một linear layer chuẩn tính toán như sau:

```
y = Wx
```

Trong đó W là ma trận d_out x d_in. Với một phép chiếu attention 4096x4096, đó là 16.777.216 parameters.

LoRA đóng băng (freeze) W và thêm vào một phân rã hạng thấp (low-rank decomposition):

```
y = Wx + BAx
```

Trong đó B có kích thước (d_out x r) và A có kích thước (r x d_in). Rank r nhỏ hơn nhiều so với d, thường là 8, 16, hoặc 32.

Với r=16 trên một layer 4096x4096:
- Parameters gốc: 4096 x 4096 = 16.777.216
- Parameters LoRA: (4096 x 16) + (16 x 4096) = 65.536 + 65.536 = 131.072
- Mức giảm: 131.072 / 16.777.216 = 0,78%

Bạn đang train 0,78% số parameters và đạt được 95-100% chất lượng.

```mermaid
graph LR
    X["Input x"] --> W["Frozen W (d x d)"]
    X --> A["A (r x d)"]
    A --> B["B (d x r)"]
    W --> Plus["+ (merge)"]
    B --> Plus
    Plus --> Y["Output y"]

    style W fill:#1a1a2e,stroke:#e94560,color:#fff
    style A fill:#0f3460,stroke:#16213e,color:#fff
    style B fill:#0f3460,stroke:#16213e,color:#fff
```

A được khởi tạo bằng một Gaussian ngẫu nhiên. B được khởi tạo bằng 0. Điều này nghĩa là đóng góp của LoRA bắt đầu từ 0, model bắt đầu training từ đúng hành vi gốc của nó và dần dần học được sự thích nghi (adaptation).

### The Scaling Factor: Alpha

LoRA giới thiệu một hệ số scaling gọi là alpha, kiểm soát mức độ ảnh hưởng của cập nhật hạng thấp lên output:

```
y = Wx + (alpha / r) * BAx
```

Khi alpha = r, hệ số scaling là 1x. Khi alpha = 2r (giá trị mặc định phổ biến), hệ số scaling là 2x. Hyperparameter này kiểm soát "learning rate" của nhánh LoRA một cách độc lập với learning rate gốc.

Hướng dẫn thực tế:
- alpha = 2 * rank là một quy ước phổ biến trong cộng đồng (bài báo gốc dùng alpha = rank trong hầu hết thí nghiệm)
- alpha = rank cho ra hệ số scaling 1x, thận trọng nhưng ổn định
- Alpha càng cao nghĩa là các cập nhật mỗi bước càng lớn, có thể giúp hội tụ nhanh hơn hoặc gây mất ổn định

### Where to Apply LoRA

Một transformer có rất nhiều linear layer. Bạn không cần thêm LoRA vào tất cả chúng. Bài báo gốc đã thử nghiệm nhiều kết hợp khác nhau:

| Target Layers | Trainable Params (7B) | Quality |
|--------------|----------------------|---------|
| Chỉ q_proj | 4.7M | Tốt |
| q_proj + v_proj | 9.4M | Tốt hơn |
| q_proj + k_proj + v_proj + o_proj | 18.9M | Tốt nhất cho attention |
| Toàn bộ linear (attention + MLP) | 37.7M | Lợi ích không nhiều, gấp đôi params |

Điểm tối ưu (sweet spot) cho hầu hết các task: q_proj + v_proj. Cách này nhắm vào các phép chiếu query và value trong self-attention, những thứ kiểm soát model chú ý vào đâu và trích xuất thông tin gì. Thêm các lớp MLP giúp ích cho các task phức tạp như sinh code, nhưng lại làm tăng gấp đôi số parameter cho lợi ích ngày càng nhỏ (diminishing returns) ở các task đơn giản hơn.

### Rank Selection

Rank r kiểm soát khả năng biểu diễn (expressiveness) của sự thích nghi:

| Rank | Trainable Params (mỗi layer) | Phù hợp nhất cho |
|------|---------------------------|----------|
| 4 | 32.768 | Phân loại đơn giản, sentiment |
| 8 | 65.536 | Q&A một domain, tóm tắt |
| 16 | 131.072 | Task đa domain, instruction following |
| 32 | 262.144 | Reasoning phức tạp, sinh code |
| 64 | 524.288 | Lợi ích giảm dần với hầu hết task |
| 128 | 1.048.576 | Hiếm khi cần thiết |

Hu và cộng sự đã chỉ ra rằng r=4 đã nắm bắt được phần lớn sự thích nghi cho các task đơn giản. r=8 và r=16 là lựa chọn phổ biến nhất trong thực tế. Vượt quá r=64 hiếm khi cải thiện chất lượng và bắt đầu đánh mất lợi thế về bộ nhớ của LoRA.

### QLoRA: 4-Bit Quantization + LoRA

Tim Dettmers và các cộng sự tại University of Washington công bố QLoRA vào tháng 5/2023. Ý tưởng: lượng tử hóa (quantize) base model đã đóng băng xuống độ chính xác 4-bit, sau đó gắn các LoRA adapter ở fp16 lên trên.

Điều này thay đổi phương trình bộ nhớ một cách đáng kể:

| Phương pháp | Bộ nhớ trọng số (7B) | Bộ nhớ training (7B) | GPU cần thiết |
|--------|-------------------|---------------------|-------------|
| Full fine-tune (fp16) | 14GB | ~56GB | 1x A100 80GB |
| LoRA (base fp16) | 14GB | ~18GB | 1x A100 40GB |
| QLoRA (base 4-bit) | 3.5GB | ~6GB | 1x RTX 3090 24GB |

QLoRA có ba đóng góp kỹ thuật:

**NF4 (Normal Float 4-bit)**: Một kiểu dữ liệu mới được thiết kế riêng cho trọng số neural network. Trọng số neural network xấp xỉ theo phân phối chuẩn (normal distribution). NF4 đặt 16 mức lượng tử hóa của nó tại các quantile của một phân phối chuẩn tiêu chuẩn. Điều này tối ưu về mặt lý thuyết thông tin đối với dữ liệu phân phối chuẩn. Nó mất ít thông tin hơn so với lượng tử hóa 4-bit đều (uniform, INT4) hay Float4 tiêu chuẩn.

**Double quantization**: Bản thân các hằng số lượng tử hóa (quantization constants) cũng chiếm bộ nhớ. Mỗi block 64 trọng số cần một hệ số scale fp32 (4 byte). Với một model 7B, đó là thêm 0.4GB. Double quantization lượng tử hóa các hằng số này xuống fp8, giảm chi phí phụ trội xuống còn 0.1GB. Nhỏ nhưng cộng dồn lại thì đáng kể.

**Paged optimizers**: Trong lúc training, optimizer states (momentum và variance của Adam) có thể vượt quá bộ nhớ GPU với các sequence dài. Paged optimizers dùng unified memory của NVIDIA để tự động paging (chuyển trang) optimizer states sang CPU RAM khi bộ nhớ GPU cạn kiệt, và chuyển ngược lại khi cần. Điều này ngăn crash do OOM (out of memory) với cái giá là giảm một phần throughput.

### The Quality Question

Việc giảm parameter hoặc lượng tử hóa base model có ảnh hưởng chất lượng không? Kết quả từ nhiều bài báo:

| Phương pháp | MMLU (5-shot) | MT-Bench | HumanEval |
|--------|--------------|----------|-----------|
| Full fine-tune (Llama 2 7B) | 48.3 | 6.72 | 14.6 |
| LoRA r=16 | 47.9 | 6.68 | 14.0 |
| QLoRA r=16 (NF4) | 47.5 | 6.61 | 13.4 |
| QLoRA r=64 (NF4) | 48.1 | 6.70 | 14.2 |

LoRA ở r=16 chỉ chênh lệch dưới 1% so với full fine-tuning trên hầu hết benchmark. QLoRA ở r=16 mất thêm một phần nhỏ phần trăm nữa. QLoRA ở r=64 gần như ngang bằng full fine-tuning trong khi dùng ít hơn 90% bộ nhớ.

### Real-World Costs

Fine-tune Llama 3 8B trên 50.000 mẫu (3 epoch):

| Phương pháp | GPU | Thời gian | Chi phí |
|--------|-----|------|------|
| Full fine-tune | 2x A100 80GB | 8 giờ | ~$32 |
| LoRA r=16 | 1x A100 40GB | 4 giờ | ~$8 |
| QLoRA r=16 | 1x RTX 4090 24GB | 6 giờ | ~$5 |
| QLoRA r=16 (Unsloth) | 1x RTX 4090 24GB | 2.5 giờ | ~$2 |
| QLoRA r=16 | 1x T4 16GB | 12 giờ | ~$4 |

QLoRA trên một GPU tiêu dùng duy nhất tốn chi phí ít hơn một bữa trưa. Đây là lý do tại sao cộng đồng fine-tuning open-weight bùng nổ vào năm 2023, và tại sao mọi framework training dưới đây đều đi kèm QLoRA mặc định vào năm 2026.

### The 2026 PEFT stack

| Framework | Đó là gì | Chọn khi nào |
|-----------|-----------|-----------|
| **Hugging Face PEFT** | Thư viện chuẩn cho LoRA/QLoRA/DoRA/IA3 | Bạn muốn kiểm soát ở mức thấp và training loop của bạn đã dựa trên `transformers.Trainer` |
| **TRL** | Các trainer reinforcement-from-feedback của HF (SFT, DPO, GRPO, PPO, ORPO) | Bạn cần DPO/GRPO sau SFT; được xây trên nền PEFT |
| **Unsloth** | Bản viết lại forward/backward pass bằng Triton kernel | Bạn muốn tăng tốc 2-5x + giảm một nửa VRAM mà không mất độ chính xác; nhóm model Llama/Mistral/Qwen |
| **Axolotl** | Lớp bọc cấu hình YAML trên PEFT + TRL + DeepSpeed + Unsloth | Bạn muốn các lần training có thể tái lập, được quản lý phiên bản (version-controlled) |
| **LLaMA-Factory** | GUI/CLI/API trên nền PEFT + TRL | Bạn muốn fine-tune không cần viết code; hỗ trợ hơn 100 dòng model |
| **torchtune** | Các recipe PyTorch thuần, không phụ thuộc `transformers` | Bạn muốn ít dependency nhất và tổ chức của bạn đã chuẩn hóa trên PyTorch |

Quy tắc chung: dùng cho nghiên cứu hoặc thí nghiệm một lần thì dùng PEFT. Pipeline production có thể lặp lại thì dùng Axolotl với các kernel Unsloth được bật. Prototyping dùng một lần rồi bỏ thì dùng LLaMA-Factory.

### Merging Adapters

Sau khi training, bạn có hai thứ: base model đã đóng băng và một LoRA adapter nhỏ (thường 10-100MB). Bạn có thể chọn:

1. **Giữ chúng tách biệt**: Load base model, load adapter lên trên. Đổi qua lại các adapter cho các task khác nhau. Đây là cách bạn phục vụ (serve) nhiều biến thể fine-tuned từ một base model duy nhất.

2. **Merge chúng vĩnh viễn**: Tính W' = W + (alpha/r) * BA và lưu kết quả như một model đầy đủ mới. Model đã merge có cùng kích thước với model gốc. Không có overhead khi inference. Không cần quản lý adapter.

Với việc phục vụ nhiều task (adapter hỗ trợ khách hàng, adapter code, adapter dịch thuật), hãy giữ chúng tách biệt. Với việc deploy một model chuyên biệt duy nhất, hãy merge.

Các kỹ thuật merging nâng cao để kết hợp nhiều adapter:

- **TIES-Merging** (Yadav và cộng sự, 2023): Cắt bỏ các parameter có biên độ nhỏ, giải quyết xung đột về dấu, rồi mới merge. Giảm hiện tượng nhiễu (interference) giữa các adapter.
- **DARE** (Yu và cộng sự, 2023): Loại bỏ ngẫu nhiên các parameter của adapter trước khi merge và rescale phần còn lại. Hiệu quả một cách bất ngờ khi kết hợp nhiều khả năng.
- **Task arithmetic**: Đơn giản là cộng hoặc trừ các trọng số adapter. Cộng một adapter "code" với một adapter "math" thường tạo ra một model giỏi cả hai.

### When NOT to Fine-Tune

Fine-tuning là lựa chọn thứ ba, không phải lựa chọn đầu tiên.

**Thứ nhất: prompt engineering.** Viết một system prompt tốt hơn. Thêm các few-shot example. Dùng chain-of-thought. Cách này không tốn gì và chỉ mất vài phút. Nếu prompting đã đưa bạn đi được 80% chặng đường, có lẽ bạn không cần fine-tune.

**Thứ hai: RAG.** Nếu model cần biết về dữ liệu riêng của bạn (tài liệu, knowledge base, danh mục sản phẩm), retrieval rẻ hơn và dễ bảo trì hơn so với việc "nướng" (bake) nó vào trong trọng số. Xem Lesson 06.

**Thứ ba: fine-tuning.** Dùng cách này khi bạn cần model áp dụng một phong cách, định dạng, hoặc pattern reasoning cụ thể mà không thể đạt được bằng prompting. Khi bạn cần output có cấu trúc nhất quán. Khi bạn cần chưng cất (distill) một model lớn hơn thành một model nhỏ hơn. Khi độ trễ (latency) là vấn đề quan trọng và bạn không đủ khả năng chi trả số token phụ trội từ few-shot prompting.

```mermaid
graph TD
    Start["Need better model behavior?"] --> PE["Try prompt engineering"]
    PE -->|"Works"| Done["Ship it"]
    PE -->|"Not enough"| RAG["Need external knowledge?"]
    RAG -->|"Yes"| RAGBuild["Build RAG pipeline"]
    RAG -->|"No, need style/format change"| FT["Fine-tune with LoRA/QLoRA"]
    RAGBuild -->|"Works"| Done
    RAGBuild -->|"Also need style change"| FT
    FT --> Done

    style Start fill:#1a1a2e,stroke:#e94560,color:#fff
    style Done fill:#0f3460,stroke:#16213e,color:#fff
```

```figure
lora-params
```

## Build It

Chúng ta sẽ cài đặt LoRA từ đầu bằng PyTorch thuần. Không dùng thư viện. Không có gì "ma thuật". Bạn sẽ xây dựng LoRA layer, chèn nó vào một model, train nó, và merge trọng số trở lại.

### Step 1: The LoRA Layer

```python
import torch
import torch.nn as nn
import math

class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=8, alpha=16):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.A = nn.Parameter(torch.randn(in_features, rank) * (1 / math.sqrt(rank)))
        self.B = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x):
        return (x @ self.A @ self.B) * self.scaling
```

A được khởi tạo bằng các giá trị ngẫu nhiên đã scale. B được khởi tạo bằng 0. Tích BA bắt đầu bằng 0, vì vậy model bắt đầu với đúng hành vi gốc của nó.

### Step 2: LoRA-Wrapped Linear Layer

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank=8, alpha=16):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

        for param in self.linear.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.linear(x) + self.lora(x)
```

Linear layer gốc được đóng băng. Chỉ các parameter của LoRA (A và B) là trainable.

### Step 3: Inject LoRA into a Model

```python
def inject_lora(model, target_modules, rank=8, alpha=16):
    for param in model.parameters():
        param.requires_grad = False

    lora_layers = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(t in name for t in target_modules):
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                parent = dict(model.named_modules())[parent_name]
                lora_linear = LinearWithLoRA(module, rank, alpha)
                setattr(parent, child_name, lora_linear)
                lora_layers[name] = lora_linear
    return lora_layers
```

Trước tiên, đóng băng mọi parameter trong model. Sau đó duyệt qua cây model, tìm các linear layer khớp với tên target của bạn, và thay thế chúng bằng các phiên bản đã được bọc LoRA. Các ma trận A và B của LoRA là các parameter trainable duy nhất trong toàn bộ model.

### Step 4: Count Parameters

```python
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_pct": 100 * trainable / total if total > 0 else 0
    }
```

### Step 5: Merge Weights Back

```python
def merge_lora_weights(model):
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            with torch.no_grad():
                merged = (
                    module.lora.A @ module.lora.B
                ) * module.lora.scaling
                module.linear.weight.data += merged.T
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            if parent_name:
                parent = dict(model.named_modules())[parent_name]
            else:
                parent = model
            setattr(parent, child_name, module.linear)
```

Sau khi merge, các LoRA layer biến mất. Model có cùng kích thước với model gốc, với sự thích nghi đã được "nướng" vào trọng số. Không có overhead khi inference.

### Step 6: Simulated QLoRA Quantization

```python
def quantize_to_nf4(tensor, block_size=64):
    blocks = tensor.reshape(-1, block_size)
    scales = blocks.abs().max(dim=1, keepdim=True).values / 7.0
    scales = torch.clamp(scales, min=1e-8)
    quantized = torch.round(blocks / scales).clamp(-8, 7).to(torch.int8)
    return quantized, scales

def dequantize_from_nf4(quantized, scales, original_shape):
    dequantized = quantized.float() * scales
    return dequantized.reshape(original_shape)
```

Đoạn code này mô phỏng lượng tử hóa 4-bit bằng cách ánh xạ trọng số vào 16 mức rời rạc trong các block kích thước 64. QLoRA trong production dùng thư viện bitsandbytes để có NF4 thực sự trên GPU.

### Step 7: Training Loop

```python
def train_lora(model, data, epochs=5, lr=1e-3, batch_size=4):
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    criterion = nn.MSELoss()

    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        indices = torch.randperm(len(data["inputs"]))

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i:i + batch_size]
            x = data["inputs"][batch_idx]
            y = data["targets"][batch_idx]

            output = model(x)
            loss = criterion(output, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)

    return losses
```

### Step 8: Full Demo

```python
def demo():
    torch.manual_seed(42)
    d_model = 256
    n_classes = 10

    model = nn.Sequential(
        nn.Linear(d_model, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, n_classes),
    )

    n_samples = 500
    x = torch.randn(n_samples, d_model)
    y = torch.randint(0, n_classes, (n_samples,))
    y_onehot = torch.zeros(n_samples, n_classes).scatter_(1, y.unsqueeze(1), 1.0)

    data = {"inputs": x, "targets": y_onehot}

    params_before = count_parameters(model)

    lora_layers = inject_lora(
        model, target_modules=["0", "2"], rank=8, alpha=16
    )

    params_after = count_parameters(model)

    losses = train_lora(model, data, epochs=20, lr=1e-3)

    merge_lora_weights(model)
    params_merged = count_parameters(model)

    return {
        "params_before": params_before,
        "params_after": params_after,
        "params_merged": params_merged,
        "losses": losses,
    }
```

Demo này tạo một model nhỏ, chèn LoRA vào hai layer, train nó, và merge trọng số trở lại. Số lượng parameter giảm từ toàn bộ trainable xuống còn ~1% trainable trong lúc training LoRA, rồi quay trở lại kiến trúc gốc sau khi merge.

## Use It

Với hệ sinh thái Hugging Face, dùng LoRA trên một model thực tế chỉ mất khoảng 20 dòng:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

Với QLoRA, thêm lượng tử hóa bitsandbytes:

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=bnb_config,
    device_map="auto",
)

model = get_peft_model(model, lora_config)
```

Vậy là xong. Cùng một training loop. Cùng một data pipeline. Base model giờ sống ở dạng 4-bit, các LoRA adapter train ở fp16, và toàn bộ vừa trong 6GB.

Để training với Hugging Face Trainer:

```python
from transformers import TrainingArguments, Trainer
from datasets import load_dataset

dataset = load_dataset("tatsu-lab/alpaca", split="train[:5000]")

training_args = TrainingArguments(
    output_dir="./lora-llama",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    optim="paged_adamw_8bit",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()

model.save_pretrained("./lora-adapter")
```

Adapter đã lưu chỉ nặng 10-100MB. Base model không hề bị đụng vào. Bạn có thể chia sẻ adapter trên Hugging Face Hub mà không cần phân phối lại toàn bộ model.

## Ship It

Lesson này tạo ra:
- `outputs/prompt-lora-advisor.md`, một prompt giúp bạn quyết định LoRA rank, target modules, và hyperparameter cho task cụ thể của bạn
- `outputs/skill-fine-tuning-guide.md`, một skill dạy cho agent cây quyết định về khi nào và cách nào để fine-tune

## Exercises

1. **Rank ablation study.** Chạy demo với các rank 2, 4, 8, 16, 32, và 64. Vẽ đồ thị loss cuối cùng theo rank. Tìm điểm mà lợi ích bắt đầu giảm dần (diminishing returns), nơi việc gấp đôi rank không còn giảm một nửa loss nữa. Với một task phân loại đơn giản trên feature 256 chiều, điểm này thường ở khoảng r=8-16.

2. **Target module comparison.** Sửa inject_lora để chỉ nhắm vào layer "0", chỉ layer "2", chỉ layer "4", và cả ba. Train mỗi biến thể trong 20 epoch. So sánh tốc độ hội tụ và loss cuối cùng. Điều này phản ánh đúng quyết định thực tế giữa việc nhắm vào q_proj, v_proj, hay toàn bộ linear layer.

3. **Quantization error analysis.** Lấy ma trận trọng số của model đã train trước và sau quantize_to_nf4 / dequantize_from_nf4. Tính mean squared error, max absolute error, và tương quan (correlation) giữa trọng số gốc và trọng số tái tạo. Thử nghiệm với các giá trị block_size là 32, 64, 128, và 256.

4. **Multi-adapter serving.** Train hai LoRA adapter trên hai tập con dữ liệu khác nhau (chỉ số chẵn so với chỉ số lẻ). Lưu cả hai adapter. Load base model một lần, sau đó đổi qua lại các adapter và kiểm tra rằng mỗi adapter cho ra output khác nhau trên cùng một input. Đây là cách các hệ thống production phục vụ nhiều model đã fine-tune từ một base model.

5. **Merge vs. unmerged inference.** So sánh output của model LoRA trước và sau merge_lora_weights trên cùng 100 input. Kiểm tra rằng output giống hệt nhau (trong sai số dấu phẩy động 1e-5). Sau đó benchmark tốc độ inference của cả hai, bản đã merge nên nhanh hơn một chút vì đó là một phép nhân ma trận duy nhất thay vì hai phép.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| LoRA | "Fine-tuning hiệu quả" | Low-Rank Adaptation: đóng băng trọng số base, train hai ma trận nhỏ A và B mà tích của chúng xấp xỉ toàn bộ cập nhật trọng số |
| QLoRA | "Fine-tune trên laptop" | Quantized LoRA: load base model ở dạng 4-bit NF4, train LoRA adapter ở fp16 lên trên, cho phép fine-tune model 7B chỉ với 6GB VRAM |
| Rank (r) | "Model có thể học được bao nhiêu" | Chiều bên trong (inner dimension) của ma trận A và B; kiểm soát sự đánh đổi giữa khả năng biểu diễn và số lượng parameter |
| Alpha | "Learning rate của LoRA" | Hệ số scaling áp dụng lên output của LoRA; alpha/r scale mức đóng góp của sự thích nghi vào output cuối cùng |
| NF4 | "Lượng tử hóa 4-bit" | Normal Float 4: một kiểu dữ liệu 4-bit với các mức lượng tử hóa nằm tại các quantile của phân phối chuẩn, tối ưu cho trọng số neural network |
| Adapter | "Phần nhỏ đã train" | Các ma trận A và B của LoRA được lưu thành một file riêng (10-100MB), có thể load lên trên bất kỳ bản sao nào của base model |
| Target modules | "Layer nào sẽ được LoRA hóa" | Các linear layer cụ thể (q_proj, v_proj, v.v.) nơi các LoRA adapter được chèn vào |
| Merging | "Nướng nó vào" | Tính W + (alpha/r) * BA và thay thế trọng số gốc, loại bỏ overhead của adapter khi inference |
| Paged optimizers | "Đừng OOM lúc training" | Chuyển các optimizer states (momentum, variance của Adam) sang CPU khi bộ nhớ GPU cạn kiệt |
| Catastrophic forgetting | "Fine-tuning làm hỏng mọi thứ khác" | Khi việc cập nhật toàn bộ trọng số khiến model mất đi các khả năng đã học trước đó |

## Further Reading

- Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021), bài báo gốc giới thiệu phương pháp phân rã hạng thấp, được thử nghiệm trên GPT-3 175B với rank thấp tới mức 4
- Dettmers et al., "QLoRA: Efficient Finetuning of Quantized Language Models" (2023), giới thiệu NF4, double quantization, và paged optimizers, cho phép fine-tune model 65B trên một GPU 48GB duy nhất
- Tài liệu thư viện PEFT (huggingface.co/docs/peft), thư viện chuẩn cho LoRA, QLoRA, và các phương pháp parameter-efficient khác trong hệ sinh thái Hugging Face
- Yadav et al., "TIES-Merging: Resolving Interference When Merging Models" (2023), các kỹ thuật để kết hợp nhiều LoRA adapter mà không làm suy giảm chất lượng
- [Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (NeurIPS 2023)](https://arxiv.org/abs/2305.18290), cách suy ra DPO; giai đoạn preference-tuning diễn ra sau SFT, không cần reward model.
- [Tài liệu TRL](https://huggingface.co/docs/trl/), tham khảo chính thức cho `SFTTrainer`, `DPOTrainer`, `KTOTrainer`, và bề mặt tích hợp với PEFT/bitsandbytes/Unsloth.
- [Tài liệu Unsloth](https://docs.unsloth.ai/), các fused kernel giúp tăng gấp đôi throughput fine-tuning và giảm một nửa bộ nhớ; lớp hiệu năng bên dưới TRL.
- [Tài liệu Axolotl](https://axolotl-ai-cloud.github.io/axolotl/), trainer SFT/DPO/QLoRA đa GPU được cấu hình bằng YAML; giải pháp thay thế dạng config-as-code cho các script viết tay.
