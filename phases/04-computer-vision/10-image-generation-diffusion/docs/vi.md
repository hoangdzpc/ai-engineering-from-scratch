# Image Generation - Diffusion Models

> Một diffusion model học cách khử nhiễu (denoise). Huấn luyện nó loại bỏ một chút nhiễu nhỏ khỏi ảnh nhiễu, lặp lại quá trình này ngược lại hàng nghìn lần, và bạn có một bộ sinh ảnh.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 4 Lesson 07 (U-Net), Phase 1 Lesson 06 (Probability), Phase 3 Lesson 06 (Optimizers)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Suy ra quá trình thêm nhiễu tiến (forward noising process) `x_0 -> x_1 -> ... -> x_T` và giải thích tại sao công thức dạng đóng `q(x_t | x_0)` đúng với mọi t
- Cài đặt hàm mục tiêu huấn luyện kiểu DDPM để hồi quy (regress) lượng nhiễu được thêm vào ở mỗi bước, và một sampler đi ngược từ nhiễu thuần túy về ảnh
- Xây dựng một U-Net có điều kiện theo thời gian (time-conditioned, đủ nhỏ để huấn luyện trên CPU) dự đoán nhiễu cho bất kỳ timestep nào
- Giải thích sự khác biệt giữa DDPM và DDIM sampling, và khi nào nên dùng loại nào (Lesson 23 sẽ đi sâu vào flow matching và rectified flow)

## Vấn đề

GAN sinh ảnh theo kiểu one-shot: đưa nhiễu vào, ảnh ra, một lượt forward pass duy nhất. Chúng nhanh nhưng khó huấn luyện. Diffusion model sinh ảnh theo kiểu lặp: bắt đầu từ nhiễu thuần túy, khử nhiễu qua từng bước nhỏ, ảnh dần hiện ra. Chúng chậm nhưng dễ huấn luyện. Trong năm năm qua, đặc tính thứ hai đã chiếm ưu thế: bất kỳ nhóm nhỏ nào cũng có thể huấn luyện một diffusion model và có được kết quả sample hợp lý; trong khi huấn luyện GAN là một kỹ nghệ (craft) bạn phải học qua nhiều năm chạy thất bại.

Ngoài tính ổn định khi huấn luyện, cấu trúc lặp của diffusion chính là điều mở khóa mọi thứ mà việc sinh ảnh hiện đại làm được: điều kiện hóa theo văn bản (text conditioning), inpainting, chỉnh sửa ảnh, siêu phân giải (super-resolution), phong cách có thể kiểm soát. Mỗi bước trong vòng lặp sampling là một điểm có thể chèn thêm một ràng buộc mới. Chính cái "móc" (hook) đó là lý do vì sao Stable Diffusion, Imagen, DALL-E 3, Midjourney, và mọi mô hình sinh ảnh có thể kiểm soát mà bạn sẽ dùng đều dựa trên diffusion.

Bài học này xây dựng phiên bản DDPM tối giản: thêm nhiễu tiến, khử nhiễu ngược, vòng lặp huấn luyện. Bài tiếp theo (Stable Diffusion) sẽ nối nó vào một hệ thống production hoàn chỉnh gồm VAE, text encoder, và classifier-free guidance.

## Khái niệm

### Quá trình tiến (forward process)

Lấy một ảnh `x_0`. Thêm một lượng nhiễu Gaussian rất nhỏ để được `x_1`. Thêm thêm một chút nữa để được `x_2`. Tiếp tục như vậy trong T bước cho đến khi `x_T` gần như không phân biệt được với nhiễu Gaussian thuần túy.

```
q(x_t | x_{t-1}) = N(x_t; sqrt(1 - beta_t) * x_{t-1},  beta_t * I)
```

`beta_t` là một lịch trình phương sai (variance schedule) nhỏ, thường tăng tuyến tính từ 0.0001 đến 0.02 qua T=1000 bước. Mỗi bước làm co lại một chút tín hiệu (signal) và bơm thêm nhiễu mới.

### Bước nhảy dạng đóng (closed-form)

Việc thêm nhiễu từng bước một là một chuỗi Markov (Markov chain), nhưng phần toán học có thể gấp gọn lại: bạn có thể sample `x_t` trực tiếp từ `x_0` chỉ trong một bước.

```
Define alpha_t = 1 - beta_t
Define alpha_bar_t = prod_{s=1..t} alpha_s

Then:
  q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0,  (1 - alpha_bar_t) * I)

Equivalently:
  x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
  where epsilon ~ N(0, I)
```

Chính phương trình này là toàn bộ lý do khiến diffusion khả thi trong thực tế. Trong lúc huấn luyện, bạn chọn một `t` ngẫu nhiên, sample `x_t` trực tiếp từ `x_0`, và huấn luyện trong một bước, không cần mô phỏng toàn bộ chuỗi Markov.

### Quá trình ngược (reverse process)

Quá trình tiến là cố định. Quá trình ngược `p(x_{t-1} | x_t)` mới là thứ mạng neural học. Diffusion model không dự đoán trực tiếp `x_{t-1}`; chúng dự đoán nhiễu `epsilon` đã được thêm vào ở bước t, và phần toán học sẽ suy ra `x_{t-1}` từ đó.

```mermaid
flowchart LR
    X0["x_0<br/>(clean image)"] --> Q1["q(x_t|x_0)<br/>add noise"]
    Q1 --> XT["x_t<br/>(noisy)"]
    XT --> MODEL["model(x_t, t)"]
    MODEL --> EPS["predicted epsilon"]
    EPS --> LOSS["MSE against<br/>true epsilon"]

    XT -.->|sampling| STEP["p(x_{t-1}|x_t)"]
    STEP -.-> XT1["x_{t-1}"]
    XT1 -.->|repeat 1000x| X0S["x_0 (sampled)"]

    style X0 fill:#dcfce7,stroke:#16a34a
    style MODEL fill:#fef3c7,stroke:#d97706
    style LOSS fill:#fecaca,stroke:#dc2626
    style X0S fill:#dbeafe,stroke:#2563eb
```

### Hàm mất mát huấn luyện (training loss)

Với mỗi bước huấn luyện:

1. Sample một ảnh thật `x_0`.
2. Sample một timestep `t` đều (uniformly) từ [1, T].
3. Sample nhiễu `epsilon ~ N(0, I)`.
4. Tính `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon`.
5. Dự đoán `epsilon_theta(x_t, t)` bằng mạng neural.
6. Tối thiểu hóa `|| epsilon - epsilon_theta(x_t, t) ||^2`.

Chỉ vậy thôi. Mạng neural học cách dự đoán nhiễu tại bất kỳ timestep nào. Hàm loss là MSE. Không có trò chơi đối kháng (adversarial game), không sụp đổ (collapse), không dao động (oscillation).

### Sampler (DDPM)

Để sinh ảnh: bắt đầu từ `x_T ~ N(0, I)` và đi ngược từng bước một.

```
for t = T, T-1, ..., 1:
    eps = model(x_t, t)
    x_{t-1} = (1 / sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1 - alpha_bar_t)) * eps) + sqrt(beta_t) * z
    where z ~ N(0, I) if t > 1, else 0
return x_0
```

Điểm mấu chốt là dù phân phối điều kiện ngược (reverse conditional) nói chung không có dạng đóng, nhưng với quá trình tiến Gaussian cụ thể này thì nó có. Những hệ số trông "xấu xí" kia là thứ mà quy tắc Bayes cho ra.

### Vì sao lại là 1000 bước

Lịch trình nhiễu tiến được chọn sao cho mỗi bước chỉ thêm vừa đủ nhiễu để bước ngược gần như là Gaussian. Nếu quá ít bước, bước ngược sẽ khác xa phân phối Gaussian, mạng không thể mô hình hóa tốt. Nếu quá nhiều bước, việc sampling trở nên tốn kém trong khi lợi ích tăng thêm giảm dần. T=1000 với lịch trình tuyến tính là mặc định của DDPM.

### DDIM: sampling nhanh hơn 20 lần

Việc huấn luyện vẫn giữ nguyên. Sampling thì thay đổi. DDIM (Song et al., 2020) định nghĩa một quá trình ngược tất định (deterministic) có thể bỏ qua các timestep mà không cần huấn luyện lại. Sampling với 50 bước bằng DDIM cho chất lượng gần tương đương DDPM 1000 bước. Mọi hệ thống production đều dùng DDIM hoặc một biến thể còn nhanh hơn (DPM-Solver, Euler ancestral).

### Điều kiện hóa theo thời gian (time conditioning)

Mạng `epsilon_theta(x_t, t)` cần biết nó đang khử nhiễu ở timestep nào. Các diffusion model hiện đại đưa `t` vào thông qua sinusoidal time embeddings (cùng ý tưởng với positional encoding trong transformer), được cộng vào feature map ở mỗi tầng của U-Net.

```
t_embedding = sinusoidal(t)
feature_map += MLP(t_embedding)
```

Nếu không có time conditioning, mạng phải tự đoán mức độ nhiễu từ chính bản thân ảnh, việc này vẫn hoạt động nhưng kém hiệu quả hơn nhiều về mặt số lượng sample cần thiết (sample-efficient).

## Xây dựng (Build It)

### Bước 1: Noise schedule

```python
import torch

def linear_beta_schedule(T=1000, beta_start=1e-4, beta_end=2e-2):
    return torch.linspace(beta_start, beta_end, T)


def precompute_schedule(betas):
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod),
        "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
        "sqrt_recip_alphas": torch.sqrt(1.0 / alphas),
    }

schedule = precompute_schedule(linear_beta_schedule(T=1000))
```

Tính trước (precompute) một lần, lấy ra (gather) theo chỉ số trong lúc huấn luyện và sampling.

### Bước 2: Forward diffusion (q_sample)

```python
def q_sample(x0, t, noise, schedule):
    sqrt_a = schedule["sqrt_alphas_cumprod"][t].view(-1, 1, 1, 1)
    sqrt_one_minus_a = schedule["sqrt_one_minus_alphas_cumprod"][t].view(-1, 1, 1, 1)
    return sqrt_a * x0 + sqrt_one_minus_a * noise
```

Một dòng công thức đóng (closed form) duy nhất. `t` là một batch các timestep, mỗi ảnh trong batch một giá trị.

### Bước 3: Một U-Net nhỏ có điều kiện theo thời gian

```python
import torch.nn as nn
import torch.nn.functional as F
import math

def timestep_embedding(t, dim=64):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([args.sin(), args.cos()], dim=-1)
    return emb


class TinyUNet(nn.Module):
    def __init__(self, img_channels=3, base=32, t_dim=64):
        super().__init__()
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, base * 4),
            nn.SiLU(),
            nn.Linear(base * 4, base * 4),
        )
        self.t_dim = t_dim
        self.enc1 = nn.Conv2d(img_channels, base, 3, padding=1)
        self.enc2 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)
        self.mid = nn.Conv2d(base * 2, base * 2, 3, padding=1)
        self.dec1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)
        self.dec2 = nn.Conv2d(base * 2, img_channels, 3, padding=1)
        self.time_proj = nn.Linear(base * 4, base * 2)

    def forward(self, x, t):
        t_emb = timestep_embedding(t, self.t_dim)
        t_emb = self.t_mlp(t_emb)
        t_proj = self.time_proj(t_emb)[:, :, None, None]

        h1 = F.silu(self.enc1(x))
        h2 = F.silu(self.enc2(h1)) + t_proj
        h3 = F.silu(self.mid(h2))
        d1 = F.silu(self.dec1(h3))
        d2 = torch.cat([d1, h1], dim=1)
        return self.dec2(d2)
```

Một U-Net hai tầng (two-level) với time conditioning được chèn vào tại bottleneck. Hãy mở rộng độ sâu và độ rộng cho ảnh thật.

### Bước 4: Vòng lặp huấn luyện

```python
def train_step(model, x0, schedule, optimizer, device, T=1000):
    model.train()
    x0 = x0.to(device)
    bs = x0.size(0)
    t = torch.randint(0, T, (bs,), device=device)
    noise = torch.randn_like(x0)
    x_t = q_sample(x0, t, noise, schedule)
    pred = model(x_t, t)
    loss = F.mse_loss(pred, noise)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

Đó là toàn bộ vòng lặp huấn luyện. Không có trò chơi GAN, không có loss chuyên biệt, chỉ một lệnh MSE.

### Bước 5: Sampler (DDPM)

```python
@torch.no_grad()
def sample(model, schedule, shape, T=1000, device="cpu"):
    model.eval()
    x = torch.randn(shape, device=device)
    betas = schedule["betas"].to(device)
    sqrt_one_minus_a = schedule["sqrt_one_minus_alphas_cumprod"].to(device)
    sqrt_recip_alphas = schedule["sqrt_recip_alphas"].to(device)

    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t, dtype=torch.long, device=device)
        eps = model(x, t_batch)
        coef = betas[t] / sqrt_one_minus_a[t]
        mean = sqrt_recip_alphas[t] * (x - coef * eps)
        if t > 0:
            x = mean + torch.sqrt(betas[t]) * torch.randn_like(x)
        else:
            x = mean
    return x
```

1000 lượt forward pass để tạo ra một batch mẫu. Trong code thực tế bạn sẽ thay cái này bằng một DDIM sampler 50 bước.

### Bước 6: DDIM sampler (tất định, nhanh hơn ~20 lần)

```python
@torch.no_grad()
def sample_ddim(model, schedule, shape, steps=50, T=1000, device="cpu", eta=0.0):
    model.eval()
    x = torch.randn(shape, device=device)
    alphas_cumprod = schedule["alphas_cumprod"].to(device)

    ts = torch.linspace(T - 1, 0, steps + 1).long()
    for i in range(steps):
        t = ts[i]
        t_prev = ts[i + 1]
        t_batch = torch.full((shape[0],), t, dtype=torch.long, device=device)
        eps = model(x, t_batch)
        a_t = alphas_cumprod[t]
        a_prev = alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
        x0_pred = (x - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        sigma = eta * torch.sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev))
        dir_xt = torch.sqrt(1 - a_prev - sigma ** 2) * eps
        noise = sigma * torch.randn_like(x) if eta > 0 else 0
        x = torch.sqrt(a_prev) * x0_pred + dir_xt + noise
    return x
```

`eta=0` là hoàn toàn tất định (deterministic, cùng một nhiễu đầu vào luôn cho cùng một kết quả). `eta=1` đưa về đúng DDPM.

## Sử dụng (Use It)

Cho công việc production, hãy dùng `diffusers`:

```python
from diffusers import DDPMScheduler, UNet2DModel

unet = UNet2DModel(sample_size=32, in_channels=3, out_channels=3, layers_per_block=2)
scheduler = DDPMScheduler(num_train_timesteps=1000)
```

Thư viện này cung cấp sẵn các scheduler (DDPM, DDIM, DPM-Solver, Euler, Heun), các U-Net có thể cấu hình, các pipeline cho text-to-image và image-to-image, và các công cụ hỗ trợ fine-tuning bằng LoRA.

Cho mục đích nghiên cứu, `k-diffusion` (Katherine Crowson) có các cài đặt tham chiếu (reference implementation) trung thực nhất và các biến thể sampling tốt nhất.

## Sản phẩm (Ship It)

Bài học này tạo ra:

- `outputs/prompt-diffusion-sampler-picker.md`, một prompt chọn DDPM / DDIM / DPM-Solver / Euler dựa trên mục tiêu chất lượng, ngân sách độ trễ (latency budget), và loại điều kiện hóa (conditioning type).
- `outputs/skill-noise-schedule-designer.md`, một skill tạo ra lịch trình beta dạng tuyến tính, cosine, hoặc sigmoid dựa trên T và mức độ nhiễu (corruption level) mục tiêu, kèm theo các biểu đồ chẩn đoán tỉ lệ tín hiệu trên nhiễu (signal-to-noise ratio) theo thời gian.

## Bài tập

1. **(Dễ)** Trực quan hóa quá trình tiến: lấy một ảnh và vẽ `x_t` tại `t in [0, 100, 250, 500, 750, 1000]`. Kiểm chứng rằng `x_1000` trông giống nhiễu Gaussian thuần túy.
2. **(Trung bình)** Huấn luyện TinyUNet trên bộ dữ liệu synthetic-circles trong 20 epoch và sample 16 hình tròn. So sánh sampling DDPM (1000 bước) và DDIM (50 bước), chúng có cho ra ảnh tương tự nhau từ cùng một seed nhiễu không?
3. **(Khó)** Cài đặt lịch trình nhiễu cosine (Nichol & Dhariwal, 2021): `alpha_bar_t = cos^2((t/T + s) / (1 + s) * pi / 2)`. Huấn luyện cùng một mô hình với lịch trình tuyến tính và cosine, và chỉ ra rằng cosine cho kết quả sample tốt hơn khi số bước ít.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Forward process | "Thêm nhiễu theo thời gian" | Chuỗi Markov cố định làm hỏng (corrupt) một ảnh thành nhiễu Gaussian qua T bước |
| Reverse process | "Khử nhiễu từng bước" | Phân phối được học, đi ngược từ nhiễu về ảnh |
| Epsilon prediction | "Dự đoán nhiễu" | Mục tiêu huấn luyện: `epsilon_theta(x_t, t)` dự đoán nhiễu được thêm vào ở bước t |
| Beta schedule | "Lượng nhiễu" | Chuỗi T phương sai nhỏ xác định lượng nhiễu được thêm vào mỗi bước |
| alpha_bar_t | "Hệ số giữ lại tích lũy" | Tích của (1 - beta_s) tính đến thời điểm t; t càng lớn thì tín hiệu còn lại càng ít |
| DDPM sampler | "Ancestral, ngẫu nhiên (stochastic)" | Sample từng x_{t-1} từ phân phối Gaussian điều kiện của nó; 1000 bước |
| DDIM sampler | "Tất định, nhanh" | Viết lại sampling thành một ODE tất định; 20-100 bước với chất lượng tương đương |
| Time conditioning | "Cho mô hình biết t nào" | Sinusoidal embedding của t được chèn vào U-Net để mô hình biết mức độ nhiễu |

## Đọc thêm

- [Denoising Diffusion Probabilistic Models (Ho et al., 2020)](https://arxiv.org/abs/2006.11239), bài báo đã biến diffusion thành khả thi và vượt qua GAN về chỉ số FID
- [Improved DDPM (Nichol & Dhariwal, 2021)](https://arxiv.org/abs/2102.09672), lịch trình cosine và v-parameterisation
- [DDIM (Song, Meng, Ermon, 2020)](https://arxiv.org/abs/2010.02502), sampler tất định đã giúp việc inference thời gian thực trở nên khả thi
- [Elucidating the Design Space of Diffusion (Karras et al., 2022)](https://arxiv.org/abs/2206.00364), một góc nhìn thống nhất về mọi lựa chọn thiết kế trong diffusion; tài liệu tham khảo tốt nhất hiện nay
