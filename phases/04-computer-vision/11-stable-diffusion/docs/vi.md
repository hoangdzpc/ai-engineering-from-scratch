# Stable Diffusion, Kiến trúc & Fine-Tuning

> Stable Diffusion là một DDPM chạy trong latent space của một VAE đã pretrained, được conditioning bằng text qua cross-attention, sample bằng một ODE solver deterministic nhanh, và điều khiển bởi classifier-free guidance.

**Loại:** Learn + Use
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 4 Lesson 10 (Diffusion), Phase 7 Lesson 02 (Self-Attention)
**Thời gian:** ~75 phút

## Learning Objectives

- Truy vết năm thành phần của một pipeline Stable Diffusion: VAE, text encoder, U-Net, scheduler, safety checker, và mỗi thành phần thực sự làm gì
- Giải thích latent diffusion và vì sao train trong một latent space 4x64x64 (thay vì một ảnh 3x512x512) giảm compute đi 48 lần mà không mất chất lượng
- Dùng `diffusers` để generate ảnh, chạy image-to-image, inpainting, và generation có ControlNet dẫn hướng
- Fine-tune Stable Diffusion bằng LoRA trên một dataset nhỏ tự chọn và load LoRA adapter đó lúc inference

## The Problem

Train một DDPM trực tiếp trên ảnh RGB 512x512 rất tốn kém. Mỗi bước training phải backprop qua một U-Net nhìn thấy 3x512x512 = 786.432 giá trị input, và sampling cần 50+ forward pass qua chính U-Net đó. Ở mức chất lượng của Stable Diffusion 1.5 (ra mắt 2022), diffusion trên pixel-space sẽ cần khoảng 256 GPU-tháng để training và 10-30 giây cho mỗi ảnh trên một GPU tiêu dùng.

Mẹo đã biến text-to-image mã nguồn mở thành khả thi là **latent diffusion** (Rombach et al., CVPR 2022). Train một VAE ánh xạ một ảnh 3x512x512 thành một latent tensor 4x64x64 và ngược lại, rồi thực hiện diffusion trong latent space đó. Compute giảm đi `(3*512*512)/(4*64*64) = 48 lần`. Sampling giảm từ vài chục giây xuống dưới hai giây trên cùng một GPU.

Gần như mọi mô hình image-generation hiện đại, SDXL, SD3, FLUX, HunyuanDiT, Wan-Video, đều là một latent diffusion model với các biến thể về autoencoder, denoiser (U-Net hoặc DiT), và text conditioning. Học Stable Diffusion tức là bạn đã học được cái template chung này.

## The Concept

### Pipeline

```mermaid
flowchart LR
    TXT["Text prompt"] --> TE["Text encoder<br/>(CLIP-L or T5)"]
    TE --> CT["Text<br/>embedding"]

    NOISE["Noise<br/>4x64x64"] --> UNET["UNet<br/>(denoiser with<br/>cross-attention<br/>to text)"]
    CT --> UNET

    UNET --> SCHED["Scheduler<br/>(DPM-Solver++,<br/>Euler)"]
    SCHED --> LATENT["Clean latent<br/>4x64x64"]
    LATENT --> VAE["VAE decoder"]
    VAE --> IMG["512x512<br/>RGB image"]

    style TE fill:#dbeafe,stroke:#2563eb
    style UNET fill:#fef3c7,stroke:#d97706
    style SCHED fill:#fecaca,stroke:#dc2626
    style IMG fill:#dcfce7,stroke:#16a34a
```

- **VAE**, autoencoder bị đóng băng (frozen). Encoder biến ảnh thành latent (dùng cho img2img và training). Decoder biến latent trở lại thành ảnh.
- **Text encoder**, CLIP text encoder (SD 1.x/2.x), CLIP-L + CLIP-G (SDXL), hoặc T5-XXL (SD3/FLUX). Tạo ra một chuỗi token embedding.
- **U-Net**, chính là denoiser. Có các cross-attention layer attend từ latent sang text embedding ở mọi resolution level.
- **Scheduler**, thuật toán sampling (DDIM, Euler, DPM-Solver++). Chọn sigma, blend noise dự đoán trở lại vào latent.
- **Safety checker**, bộ lọc NSFW / nội dung phi pháp tuỳ chọn trên ảnh output.

### Classifier-free guidance (CFG)

Text conditioning thông thường học `epsilon_theta(x_t, t, c)` cho mọi prompt `c`. CFG train cùng network đó nhưng với `c` bị drop 10% thời gian (thay bằng một empty embedding), tạo ra một model duy nhất dự đoán được cả noise có điều kiện lẫn noise không điều kiện. Lúc inference:

```
eps = eps_uncond + w * (eps_cond - eps_uncond)
```

`w` là guidance scale. `w=0` là unconditional, `w=1` là conditional thuần, `w>1` đẩy output theo hướng "conditioned mạnh hơn vào prompt" đổi lại là mất diversity. Mặc định của SD là `w=7.5`.

CFG là lý do vì sao text-to-image hoạt động ở mức chất lượng production. Không có nó, prompt chỉ chi phối output một cách yếu ớt; có nó, prompt gần như chi phối hoàn toàn.

### Hình học của latent space

Latent 4-channel của VAE không đơn thuần là một ảnh nén. Đó là một manifold nơi các phép toán số học tương ứng gần đúng với các chỉnh sửa mang tính ngữ nghĩa (cả prompt engineering lẫn interpolation đều sống ở đây), và là nơi diffusion U-Net đã được train để dồn toàn bộ ngân sách modelling của nó vào. Decode một latent 4x64x64 ngẫu nhiên không cho ra một ảnh trông ngẫu nhiên, nó cho ra rác, vì chỉ một submanifold cụ thể của các latent mới decode thành ảnh hợp lệ.

Hai hệ quả:

1. **Img2img** = encode ảnh thành latent, thêm một phần noise, chạy denoiser, decode. Cấu trúc ảnh được giữ lại vì encoding gần như invertible; nội dung thay đổi theo prompt.
2. **Inpainting** = giống img2img nhưng denoiser chỉ update các vùng được mask; các vùng không mask được giữ nguyên ở latent đã encode.

### Kiến trúc U-Net

U-Net của SD là một bản phóng to của TinyUNet ở Lesson 10, cộng thêm ba thứ:

- **Transformer block** ở mọi spatial resolution, chứa self-attention + cross-attention sang text embedding.
- **Time embedding** qua MLP trên sinusoidal encoding.
- **Skip connection** giữa encoder và decoder ở các resolution tương ứng.

Tổng số parameter của SD 1.5: ~860M. SDXL: ~2,6B. FLUX: ~12B. Phần tăng vọt về parameter chủ yếu nằm ở các attention layer.

### LoRA fine-tuning

Full fine-tuning Stable Diffusion cần 20+ GB VRAM và update 860M parameter. LoRA (Low-Rank Adaptation) giữ base model đóng băng và chèn thêm các ma trận rank-decomposition nhỏ vào các attention layer. Một LoRA adapter cho SD thường chỉ 10-50 MB, train trong 10-60 phút trên một GPU tiêu dùng đơn lẻ, và load lúc inference như một chỉnh sửa drop-in.

```
Original: W_q : (d_in, d_out)   frozen
LoRA:     W_q + alpha * (A @ B)   where A : (d_in, r), B : (r, d_out)

r is typically 4-32.
```

LoRA là cách mà gần như mọi community fine-tune được phân phối. CivitAI và Hugging Face host hàng triệu LoRA như vậy.

### Các scheduler bạn sẽ gặp

- **DDIM**, deterministic, ~50 step, đơn giản.
- **Euler ancestral**, stochastic, 30-50 step, sample sáng tạo hơn một chút.
- **DPM-Solver++ 2M Karras**, deterministic, 20-30 step, mặc định cho production.
- **LCM / TCD / Turbo**, consistency model và các biến thể distilled; 1-4 step đổi lại là mất một phần chất lượng.

Đổi scheduler chỉ là một dòng code trong `diffusers` và đôi khi sửa được các vấn đề về sample mà không cần retrain gì cả.

## Build It

Bài học này dùng `diffusers` xuyên suốt thay vì rebuild Stable Diffusion từ đầu. Các thành phần bạn cần rebuild (VAE, text encoder, U-Net, scheduler) là chủ đề của các bài học riêng; ở đây mục tiêu là làm chủ được production API.

### Bước 1: Text-to-image

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
).to("cuda")

image = pipe(
    prompt="a dog riding a skateboard in tokyo, studio ghibli style",
    guidance_scale=7.5,
    num_inference_steps=25,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("dog.png")
```

`float16` giảm một nửa VRAM mà không mất chất lượng thấy được. `num_inference_steps=25` với DPM-Solver++ mặc định cho kết quả tương đương `num_inference_steps=50` với DDIM.

### Bước 2: Đổi scheduler

```python
from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler

pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
```

Scheduler state tách rời khỏi U-Net weight. Bạn có thể train trên DDPM và sample bằng bất kỳ scheduler nào.

### Bước 3: Image-to-image

```python
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
).to("cuda")

init_image = Image.open("dog.png").convert("RGB").resize((512, 512))
out = img2img(
    prompt="a dog riding a skateboard, oil painting",
    image=init_image,
    strength=0.6,
    guidance_scale=7.5,
).images[0]
```

`strength` là lượng noise được thêm vào trước khi denoise (0.0 = giữ nguyên, 1.0 = generate lại hoàn toàn). 0.5-0.7 là khoảng chuẩn cho style transfer.

### Bước 4: Inpainting

```python
from diffusers import StableDiffusionInpaintPipeline

inpaint = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float16,
).to("cuda")

image = Image.open("dog.png").convert("RGB").resize((512, 512))
mask = Image.open("dog_mask.png").convert("L").resize((512, 512))

out = inpaint(
    prompt="a cat",
    image=image,
    mask_image=mask,
    guidance_scale=7.5,
).images[0]
```

Pixel trắng trong mask là vùng cần generate lại. Pixel đen được giữ nguyên.

### Bước 5: Load LoRA

```python
pipe.load_lora_weights("sayakpaul/sd-lora-ghibli")
pipe.fuse_lora(lora_scale=0.8)

image = pipe(prompt="a village square in ghibli style").images[0]
```

`lora_scale` điều khiển độ mạnh; 0.0 = không có tác dụng, 1.0 = tác dụng đầy đủ. `fuse_lora` bake adapter thẳng vào weight tại chỗ để tăng tốc độ, nhưng khiến bạn không thể đổi adapter được nữa. Gọi `pipe.unfuse_lora()` trước khi load một adapter khác.

### Bước 6: Train LoRA (phác thảo)

Việc train LoRA thực tế nằm trong `peft` hoặc `diffusers.training`. Dàn ý:

```python
# Pseudocode
for step, batch in enumerate(dataloader):
    images, prompts = batch
    latents = vae.encode(images).latent_dist.sample() * 0.18215

    t = torch.randint(0, num_train_timesteps, (batch_size,))
    noise = torch.randn_like(latents)
    noisy_latents = scheduler.add_noise(latents, noise, t)

    text_emb = text_encoder(tokenizer(prompts))

    pred_noise = unet(noisy_latents, t, text_emb)  # LoRA weights injected here

    loss = F.mse_loss(pred_noise, noise)
    loss.backward()
    optimizer.step()
```

Chỉ các ma trận LoRA nhận gradient; base U-Net, VAE, và text encoder đều bị đóng băng. Với batch size 1 và gradient checkpointing, việc này chạy vừa trong 8 GB VRAM.

## Use It

Trong production, các quyết định bạn thực sự phải đưa ra:

- **Model family**: SD 1.5 cho các community fine-tune mã nguồn mở, SDXL cho độ trung thực cao hơn, SD3 / FLUX cho state of the art và yêu cầu license nghiêm ngặt.
- **Scheduler**: DPM-Solver++ 2M Karras cho 20-30 step, LCM-LoRA khi latency phải dưới 1 giây.
- **Precision**: `float16` trên 4080/4090, `bfloat16` trên A100 trở lên, `int8` (qua `bitsandbytes` hoặc `compel`) khi VRAM eo hẹp.
- **Conditioning**: text thuần vẫn hoạt động tốt; muốn kiểm soát mạnh hơn, thêm ControlNet (canny, depth, pose) lên trên pipeline gốc.

Với batch generation, `AUTO1111` / `ComfyUI` là các công cụ của cộng đồng; với production API, dùng `diffusers` + `accelerate` hoặc `optimum-nvidia` với TensorRT compilation.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-sd-pipeline-planner.md`, một prompt chọn SD 1.5 / SDXL / SD3 / FLUX cùng scheduler và precision dựa trên latency budget, mục tiêu fidelity, và ràng buộc license.
- `outputs/skill-lora-training-setup.md`, một skill viết ra một cấu hình LoRA training đầy đủ cho một dataset tự chọn, bao gồm caption, rank, batch size, và learning rate.

## Exercises

1. **(Dễ)** Generate cùng một prompt với `guidance_scale` trong `[1, 3, 5, 7.5, 10, 15]`. Mô tả ảnh thay đổi như thế nào. Ở giá trị guidance nào thì artefact bắt đầu xuất hiện?
2. **(Trung bình)** Lấy một ảnh chụp thật bất kỳ, chạy nó qua `StableDiffusionImg2ImgPipeline` với `strength` trong `[0.2, 0.4, 0.6, 0.8, 1.0]`. Strength nào giữ được composition trong khi vẫn đổi được style? Vì sao 1.0 bỏ qua input hoàn toàn?
3. **(Khó)** Train một LoRA trên 10-20 ảnh của một subject duy nhất (một con thú cưng, một logo, một nhân vật) và generate các cảnh mới có subject đó xuất hiện. Báo cáo LoRA rank và số training step cho ra kết quả giữ được identity tốt nhất mà không bị overfit vào các ảnh input.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Latent diffusion | "Diffuse trong latent" | Chạy toàn bộ DDPM trong latent space của VAE (4x64x64) thay vì pixel space (3x512x512); tiết kiệm compute 48 lần |
| VAE scale factor | "0.18215" | Hằng số rescale latent gốc của VAE về gần variance đơn vị; được hardcode trong mọi pipeline SD |
| Classifier-free guidance | "CFG" | Trộn noise prediction có điều kiện và không điều kiện; knob quan trọng nhất lúc inference |
| Scheduler | "Sampler" | Thuật toán biến noise + model prediction thành một quỹ đạo latent đã denoise |
| LoRA | "Low-rank adapter" | Các ma trận rank-decomposition nhỏ fine-tune attention layer mà không đụng đến base weight |
| Cross-attention | "Text-image attention" | Attention từ latent token sang text token; bơm thông tin prompt vào mọi level của U-Net |
| ControlNet | "Structure conditioning" | Một adapter được train riêng, dẫn hướng SD bằng một input phụ (canny, depth, pose, segmentation) |
| DPM-Solver++ | "Scheduler mặc định" | ODE solver deterministic bậc hai; chất lượng tốt nhất ở số step thấp (20-30) tính đến 2026 |

## Further Reading

- [High-Resolution Image Synthesis with Latent Diffusion (Rombach et al., 2022)](https://arxiv.org/abs/2112.10752), bài báo Stable Diffusion; bao gồm mọi ablation lý giải cho các quyết định thiết kế
- [Classifier-Free Diffusion Guidance (Ho & Salimans, 2022)](https://arxiv.org/abs/2207.12598), bài báo về CFG
- [LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)](https://arxiv.org/abs/2106.09685), LoRA vốn ra đời trong NLP; nó chuyển sang SD gần như không cần thay đổi gì
- [diffusers documentation](https://huggingface.co/docs/diffusers), tài liệu tham khảo cho mọi pipeline SD / SDXL / SD3 / FLUX
