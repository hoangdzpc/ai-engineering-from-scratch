# Diffusion Transformers & Rectified Flow

> U-Net không phải là bí mật của diffusion. Thay nó bằng một transformer, đổi noise schedule bằng một flow đường thẳng, và bất ngờ bạn có được SD3, FLUX, và mọi model text-to-image của 2026.

**Loại:** Learn + Build
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 4 Lesson 10 (Diffusion DDPM), Phase 4 Lesson 14 (ViT), Phase 7 Lesson 02 (Self-Attention)
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Theo dõi quá trình tiến hóa từ U-Net DDPM (Lesson 10) đến Diffusion Transformer (DiT), MMDiT (SD3), và DiT single+double-stream (FLUX)
- Giải thích rectified flow: vì sao một quỹ đạo đường thẳng giữa noise và data cho phép model sample trong 20 bước thay vì 1000 bước
- Cài đặt một DiT block nhỏ và một training loop rectified-flow, cả hai đều dưới 100 dòng
- Phân biệt các biến thể model (SD3, FLUX.1-dev, FLUX.1-schnell, Z-Image, Qwen-Image) theo kiến trúc, số lượng tham số, và giấy phép sử dụng

## Vấn đề

Lesson 10 đã xây dựng một DDPM với bộ denoiser là U-Net. Công thức đó thống trị giai đoạn 2020-2023: U-Net + beta schedule + noise-prediction loss. Nó tạo ra Stable Diffusion 1.5, 2.1, và DALL-E 2.

Mọi model text-to-image state-of-the-art của 2026 đều đã bỏ qua nó. Stable Diffusion 3, FLUX, SD4, Z-Image, Qwen-Image, Hunyuan-Image, không model nào dùng U-Net cả. Chúng dùng Diffusion Transformer (DiT). SD3 và FLUX còn thay noise schedule kiểu DDPM bằng rectified flow, giúp làm thẳng đường đi từ noise đến data và cho phép inference chỉ trong 1-4 bước với các biến thể consistency hoặc distilled.

Sự chuyển dịch này quan trọng vì đây chính là lý do khiến việc sinh ảnh bằng diffusion trở nên dễ kiểm soát, bám sát prompt hơn (SD3/SD4 đã giải quyết được vấn đề render text), và nhanh đến mức đưa vào production được. Hiểu DiT + rectified flow chính là hiểu về stack sinh ảnh của 2026.

## Khái niệm

### Từ U-Net đến transformer

```mermaid
flowchart LR
    subgraph UNET["DDPM U-Net (2020)"]
        U1["Conv encoder"] --> U2["Conv bottleneck"] --> U3["Conv decoder"]
    end
    subgraph DIT["DiT (2023)"]
        D1["Patch embed"] --> D2["Transformer blocks"] --> D3["Unpatchify"]
    end
    subgraph MMDIT["MMDiT (SD3, 2024)"]
        M1["Text stream"] --> M3["Joint attention<br/>(separate weights per modality)"]
        M2["Image stream"] --> M3
    end
    subgraph FLUX["FLUX (2024)"]
        F1["Double-stream blocks<br/>(text + image separate)"] --> F2["Single-stream blocks<br/>(concat + shared weights)"]
    end

    style UNET fill:#e5e7eb,stroke:#6b7280
    style DIT fill:#dbeafe,stroke:#2563eb
    style MMDIT fill:#fef3c7,stroke:#d97706
    style FLUX fill:#dcfce7,stroke:#16a34a
```

- **DiT** (Peebles & Xie, 2023), thay U-Net bằng một transformer kiểu ViT chạy trên các patch của latent. Conditioning thực hiện qua adaptive layer norm (AdaLN).
- **MMDiT** (SD3, Esser et al., 2024), hai stream với trọng số riêng cho token text và token image, cùng chia sẻ một joint attention.
- **FLUX** (Black Forest Labs, 2024), N block đầu là double-stream giống SD3, các block sau ghép lại và dùng chung trọng số (single-stream) để tăng hiệu quả khi độ sâu lớn hơn.
- **Z-Image** (2025), một DiT single-stream hiệu quả với 6B tham số, thách thức tư duy "scale bằng mọi giá".

### Rectified flow trong một đoạn

DDPM định nghĩa quá trình forward như một SDE nhiễu, trong đó `x_t` bị làm nhiễu dần. Quá trình reverse được học là một SDE thứ hai, giải bằng 1000 bước nhỏ.

Rectified flow định nghĩa một phép nội suy **đường thẳng** giữa data sạch và noise thuần túy:

```
x_t = (1 - t) * x_0 + t * epsilon,     t in [0, 1]
```

Huấn luyện một mạng để dự đoán velocity `v_theta(x_t, t) = epsilon - x_0`, tức hướng đi tiến dọc theo đường thẳng từ data sạch đến noise (`dx_t/dt`). Khi sample, ta tích phân velocity này theo chiều ngược để đi từ noise về phía data. ODE thu được gần với một đường thẳng hơn nhiều, nên cần ít bước tích phân hơn hẳn để sample.

SD3 gọi đây là **Rectified Flow Matching**. FLUX, Z-Image, và hầu hết model 2026 dùng cùng một objective. Inference điển hình: 20-30 bước Euler (deterministic) so với 50+ bước DDIM ở chế độ DDPM cũ. Các biến thể distilled / turbo / schnell / LCM đưa con số này xuống còn 1-4 bước.

### Conditioning kiểu AdaLN

DiT thực hiện conditioning theo timestep và class/text qua **adaptive layer norm**: dự đoán `scale` và `shift` từ vector conditioning rồi áp dụng chúng sau LayerNorm. Cách này gọn hơn nhiều so với kiểu modulation FiLM trong U-Net, và là lựa chọn mặc định trong mọi DiT hiện đại.

```
cond -> MLP -> (scale, shift, gate)
norm(x) * (1 + scale) + shift, then residual add * gate
```

### Text encoder trong SD3 và FLUX

- **SD3** dùng ba text encoder: hai model CLIP + T5-XXL. Các embedding được nối lại và đưa vào image stream như điều kiện text.
- **FLUX** dùng một CLIP-L + T5-XXL.
- Các biến thể **Qwen-Image / Z-Image** dùng text encoder tự phát triển, đồng bộ với base LLM riêng của chúng.

Text encoder là một phần lớn lý do vì sao SD3/FLUX hiểu prompt tốt hơn hẳn SD1.5. Riêng T5-XXL đã có 4.7B tham số.

### Classifier-free guidance vẫn còn hiệu lực

Rectified flow chỉ thay đổi sampler, không thay đổi conditioning. Classifier-free guidance (bỏ text với xác suất 10% khi training, trộn dự đoán conditional và unconditional khi inference) hoạt động y hệt với rectified flow. Hầu hết model 2026 dùng guidance scale 3.5-5, thấp hơn mức 7.5 của SD1.5 vì các model rectified-flow mặc định đã bám prompt chặt hơn.

### Consistency, Turbo, Schnell, LCM

Bốn cái tên cho cùng một ý tưởng: distil một model chậm nhiều bước thành một model nhanh ít bước.

- **LCM (Latent Consistency Model)**, huấn luyện một student dự đoán `x_0` cuối cùng từ bất kỳ `x_t` trung gian nào chỉ trong một bước.
- **SDXL Turbo / FLUX schnell**, model 1-4 bước huấn luyện bằng adversarial diffusion distillation.
- **SD Turbo**, Consistency Model kiểu OpenAI được điều chỉnh cho latent diffusion.

Khi đưa một model mới ra production, người ta thường phát hành cả checkpoint "full quality" lẫn biến thể "turbo / schnell". Schnell (nghĩa là "nhanh" trong tiếng Đức, theo quy ước của Black Forest Labs) chạy trong 1-4 bước và phù hợp với các pipeline thời gian thực.

### Bức tranh các model năm 2026

| Model | Kích thước | Kiến trúc | Giấy phép |
|-------|------|--------------|---------|
| Stable Diffusion 3 Medium | 2B | MMDiT | SAI Community |
| Stable Diffusion 3.5 Large | 8B | MMDiT | SAI Community |
| FLUX.1-dev | 12B | Double + Single Stream DiT | non-commercial |
| FLUX.1-schnell | 12B | tương tự, đã distill | Apache 2.0 |
| FLUX.2 | -- | phiên bản mới của FLUX.1 | mixed |
| Z-Image | 6B | S3-DiT (Scalable Single-Stream) | permissive |
| Qwen-Image | ~20B | DiT + Qwen text tower | Apache 2.0 |
| Hunyuan-Image-3.0 | ~80B | DiT | research |
| SD4 Turbo | 3B | DiT + distillation | SAI Commercial |

FLUX.1-schnell là lựa chọn mặc định mã nguồn mở của 2026. Z-Image dẫn đầu về hiệu quả. FLUX.2 và SD4 là những cái tên hàng đầu về chất lượng hiện nay.

### Vì sao bước chuyển pha này quan trọng

DDPM + U-Net vẫn hoạt động tốt. Nhưng DiT + rectified flow hoạt động **tốt hơn, nhanh hơn, và scale gọn gàng hơn nhiều**. Sự chuyển dịch này giống hệt bước chuyển từ RNN sang transformer trong NLP: cả hai kiến trúc đều giải cùng một bài toán, nhưng transformer scale tốt hơn nên giờ chiếm ưu thế. Mọi paper 2026 về sinh ảnh, video, hay 3D đều dùng một denoiser dạng DiT và thường kèm theo objective rectified flow. U-Net DDPM giờ chủ yếu chỉ còn giá trị giảng dạy (Lesson 10).

## Thực hành

### Bước 1: Một DiT block với AdaLN

```python
import torch
import torch.nn as nn


class AdaLNZero(nn.Module):
    """
    Adaptive LayerNorm with a gate. Predicts (scale, shift, gate) from the conditioning.
    Init such that the whole block starts as identity ("zero init").
    """

    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Linear(cond_dim, dim * 3)
        nn.init.zeros_(self.mlp.weight)
        nn.init.zeros_(self.mlp.bias)

    def forward(self, x, cond):
        scale, shift, gate = self.mlp(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return h, gate.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim=192, heads=3, mlp_ratio=4, cond_dim=192):
        super().__init__()
        self.adaln1 = AdaLNZero(dim, cond_dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.adaln2 = AdaLNZero(dim, cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x, cond):
        h, gate1 = self.adaln1(x, cond)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate1 * a
        h, gate2 = self.adaln2(x, cond)
        x = x + gate2 * self.mlp(h)
        return x
```

`AdaLNZero` khởi đầu như một identity mapping vì trọng số MLP của nó được khởi tạo bằng 0. Quá trình training sẽ dần đẩy block ra khỏi trạng thái identity; điều này giúp ổn định đáng kể các model diffusion transformer sâu.

### Bước 2: Một TinyDiT nhỏ gọn

```python
def timestep_embedding(t, dim):
    import math
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class TinyDiT(nn.Module):
    def __init__(self, image_size=16, patch_size=2, in_channels=3, dim=96, depth=4, heads=3):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.pos = nn.Parameter(torch.zeros(1, self.num_patches, dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, cond_dim=dim) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.head = nn.Linear(dim, patch_size * patch_size * in_channels)

    def forward(self, x, t):
        n = x.size(0)
        x = self.patch(x)
        x = x.flatten(2).transpose(1, 2) + self.pos
        t_emb = self.time_mlp(timestep_embedding(t, self.pos.size(-1)))
        for blk in self.blocks:
            x = blk(x, t_emb)
        x = self.norm_out(x)
        x = self.head(x)
        return self._unpatchify(x, n)

    def _unpatchify(self, x, n):
        p = self.patch_size
        h = w = int(self.num_patches ** 0.5)
        x = x.view(n, h, w, p, p, -1).permute(0, 5, 1, 3, 2, 4).reshape(n, -1, h * p, w * p)
        return x
```

### Bước 3: Training với rectified flow

```python
import torch.nn.functional as F

def rectified_flow_train_step(model, x0, optimizer, device):
    model.train()
    x0 = x0.to(device)
    n = x0.size(0)
    t = torch.rand(n, device=device)
    epsilon = torch.randn_like(x0)
    x_t = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * epsilon

    target_velocity = epsilon - x0
    pred_velocity = model(x_t, t)

    loss = F.mse_loss(pred_velocity, target_velocity)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

So sánh với noise-prediction loss của DDPM (Lesson 10): cùng cấu trúc, nhưng khác target. Thay vì dự đoán noise `epsilon`, ta dự đoán **velocity** `epsilon - x_0`, hướng từ data đến noise dọc theo phép nội suy đường thẳng.

### Bước 4: Euler sampler

Rectified flow là một ODE. Phương pháp Euler là cách đơn giản nhất, và với một model rectified-flow đã huấn luyện tốt, nó gần như chính xác bằng các solver bậc cao hơn khi dùng từ 20 bước trở lên.

```python
@torch.no_grad()
def rectified_flow_sample(model, shape, steps=20, device="cpu"):
    model.eval()
    x = torch.randn(shape, device=device)
    dt = 1.0 / steps
    t = torch.ones(shape[0], device=device)
    for _ in range(steps):
        v = model(x, t)
        x = x - dt * v
        t = t - dt
    return x
```

20 bước. Trên một model đã huấn luyện, kết quả này cho ra sample tương đương với DDPM 1000 bước.

### Bước 5: Smoke test end-to-end

```python
import numpy as np

def synthetic_blobs(num=200, size=16, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((num, 3, size, size), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    for i in range(num):
        cx, cy = rng.uniform(4, size - 4, size=2)
        r = rng.uniform(2, 4)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        colour = rng.uniform(-1, 1, size=3)
        for c in range(3):
            out[i, c][mask] = colour[c]
    return torch.from_numpy(out)
```

Huấn luyện một `TinyDiT` trên dữ liệu này bằng rectified flow. Sau 500 bước, output sample ra nên trông giống những đốm màu mờ.

## Sử dụng

Để sinh ảnh thực tế với FLUX / SD3 / Z-Image, thư viện `diffusers` cung cấp mọi model trên một API thống nhất:

```python
from diffusers import FluxPipeline, StableDiffusion3Pipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16,
).to("cuda")

out = pipe(
    prompt="a golden retriever surfing a tsunami, hyperrealistic, studio lighting",
    guidance_scale=0.0,           # schnell was trained without CFG
    num_inference_steps=4,
    max_sequence_length=256,
).images[0]
out.save("surf.png")
```

Chỉ ba dòng. `FLUX.1-schnell` chạy trong bốn bước. Đổi model id sang `black-forest-labs/FLUX.1-dev` để có chất lượng cao hơn với 20-30 bước và CFG.

Với SD3:

```python
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.bfloat16,
).to("cuda")
out = pipe(prompt, guidance_scale=3.5, num_inference_steps=28).images[0]
```

## Sản phẩm bàn giao

Lesson này tạo ra:

- `outputs/prompt-dit-model-picker.md`, chọn giữa SD3, FLUX.1-dev, FLUX.1-schnell, Z-Image, SD4 Turbo dựa trên ràng buộc về chất lượng, độ trễ, và giấy phép.
- `outputs/skill-rectified-flow-trainer.md`, viết một training loop hoàn chỉnh cho rectified flow với AdaLN DiT và Euler sampling.

## Bài tập

1. **(Dễ)** Huấn luyện TinyDiT ở trên trên tập dữ liệu blob tổng hợp trong 500 bước. So sánh sample sinh ra với 10, 20, và 50 bước Euler.
2. **(Trung bình)** Thêm text conditioning bằng cách nối một learned class embedding vào time embedding (10 "class" blob theo màu). Sample với class 0, 5, và 9 rồi kiểm tra màu sắc có khớp không.
3. **(Khó)** Tính Fréchet distance (FID proxy) giữa các sample sinh ra từ phiên bản rectified-flow và phiên bản DDPM của cùng một mạng cùng kích thước, huấn luyện trên cùng dữ liệu với cùng số bước. Báo cáo phiên bản nào hội tụ nhanh hơn.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| DiT | "Diffusion transformer" | Transformer thay thế U-Net làm bộ denoiser của diffusion; hoạt động trên các latent đã được patchify |
| AdaLN | "Adaptive layer norm" | Conditioning theo timestep/text qua scale, shift, gate học được, áp dụng sau LayerNorm; là chuẩn mặc định trong mọi DiT hiện đại |
| MMDiT | "Multi-modal DiT (SD3)" | Các stream trọng số riêng cho token text và token image, cùng chia sẻ một self-attention chung |
| Single-stream / double-stream | "Thủ thuật của FLUX" | N block đầu là double-stream (trọng số riêng theo từng modality), các block sau là single-stream (nối lại + dùng chung trọng số) để tăng hiệu quả |
| Rectified flow | "Đường thẳng noise-to-data" | Phép nội suy tuyến tính giữa data và noise; mạng dự đoán velocity; cần ít bước ODE hơn khi inference |
| Velocity target | "epsilon - x_0" | Target hồi quy trong rectified flow; hướng từ data sạch đến noise |
| CFG guidance | "classifier-free guidance" | Trộn dự đoán conditional và unconditional; vẫn được dùng trong các model rectified-flow |
| Schnell / turbo / LCM | "Distillation 1-4 bước" | Các biến thể ít bước được distill từ model full-quality; dùng cho production thời gian thực |

## Đọc thêm

- [Scalable Diffusion Models with Transformers (Peebles & Xie, 2023)](https://arxiv.org/abs/2212.09748), paper gốc về DiT
- [Scaling Rectified Flow Transformers (Esser et al., paper SD3)](https://arxiv.org/abs/2403.03206), MMDiT và rectified-flow ở quy mô lớn
- [FLUX.1 model card and technical report (Black Forest Labs)](https://huggingface.co/black-forest-labs/FLUX.1-dev), chi tiết về double + single-stream
- [Z-Image: Efficient Image Generation Foundation Model (2025)](https://arxiv.org/html/2511.22699v1), DiT single-stream ở 6B tham số
- [Elucidating the Design Space of Diffusion (Karras et al., 2022)](https://arxiv.org/abs/2206.00364), tài liệu tham chiếu cho mọi đánh đổi thiết kế trong diffusion
- [Latent Consistency Models (Luo et al., 2023)](https://arxiv.org/abs/2310.04378), cách LCM-LoRA cho phép inference 4 bước
