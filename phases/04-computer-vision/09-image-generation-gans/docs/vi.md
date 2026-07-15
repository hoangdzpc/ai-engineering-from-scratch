# Image Generation - GANs

> Một GAN là hai neural network chơi chung một trò chơi cố định. Một mạng vẽ, một mạng phê bình. Cả hai cùng giỏi lên cho tới khi bản vẽ đủ tốt để đánh lừa được người phê bình.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 4 Lesson 03 (CNNs), Phase 3 Lesson 06 (Optimizers), Phase 3 Lesson 07 (Regularization)
**Thời gian:** ~75 phút

## Learning Objectives

- Giải thích trò chơi minimax giữa generator và discriminator, và vì sao điểm cân bằng (equilibrium) tương ứng với p_model = p_data
- Cài đặt một DCGAN bằng PyTorch và khiến nó sinh ra ảnh 32x32 tổng hợp có tính nhất quán, chỉ trong chưa tới 60 dòng code
- Ổn định hoá quá trình training GAN bằng ba mẹo tiêu chuẩn: non-saturating loss, spectral norm, TTUR (two-timescale update rule)
- Đọc được training curve để phân biệt hội tụ khoẻ mạnh với mode collapse, dao động (oscillation), và tình trạng discriminator thắng tuyệt đối

## The Problem

Classification dạy một network ánh xạ ảnh sang nhãn. Generation lật ngược bài toán: sample ra những ảnh mới trông như thể chúng đến từ cùng một phân phối. Không có "output đúng" nào để bạn diff vào; chỉ có một phân phối mà bạn muốn bắt chước.

Các hàm loss tiêu chuẩn (MSE, cross-entropy) không thể đo được "mẫu này có đến từ phân phối thật hay không". Việc tối thiểu hoá sai số theo từng pixel chỉ tạo ra những giá trị trung bình mờ nhạt, chứ không phải mẫu thực tế. Bước đột phá là học chính hàm loss đó: huấn luyện một mạng thứ hai với nhiệm vụ phân biệt thật với giả, rồi dùng phán đoán của nó để đẩy generator đi đúng hướng.

GAN (Goodfellow et al., 2014) đã định nghĩa ra khung sườn đó. Đến năm 2018, StyleGAN đã tạo ra được những khuôn mặt 1024x1024 không thể phân biệt được với ảnh chụp thật. Diffusion model từ đó đã soán ngôi về chất lượng và khả năng kiểm soát, nhưng mọi mẹo giúp diffusion trở nên thực dụng, từ lựa chọn normalization, latent space, cho tới feature loss, đều được hiểu ra lần đầu trên GAN.

## The Concept

### The two networks

```mermaid
flowchart LR
    Z["z ~ N(0, I)<br/>noise"] --> G["Generator<br/>transposed convs"]
    G --> FAKE["Fake image"]
    REAL["Real image"] --> D["Discriminator<br/>conv classifier"]
    FAKE --> D
    D --> OUT["P(real)"]

    style G fill:#dbeafe,stroke:#2563eb
    style D fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

**Generator** G nhận một vector nhiễu `z` và xuất ra một ảnh. **Discriminator** D nhận một ảnh và xuất ra một scalar duy nhất: xác suất ảnh đó là thật.

### The game

G muốn D đoán sai. D muốn đoán đúng. Viết theo dạng công thức:

```
min_G max_D  E_x[log D(x)] + E_z[log (1 - D(G(z)))]
```

Đọc từ phải sang trái: D đang tối đa hoá độ chính xác trên ảnh thật (`log D(real)`) và ảnh giả (`log (1 - D(fake))`). G đang tối thiểu hoá độ chính xác của D trên ảnh giả, tức là muốn `D(G(z))` càng cao càng tốt.

Goodfellow đã chứng minh rằng bài toán minimax này có một điểm cân bằng toàn cục nơi `p_G = p_data`, D xuất ra 0.5 ở mọi nơi, và Jensen-Shannon divergence giữa phân phối sinh ra và phân phối thật bằng 0. Phần khó là làm sao đạt tới đó.

### Non-saturating loss

Dạng công thức ở trên không ổn định về mặt số học. Ở giai đoạn đầu training, `D(G(z))` gần bằng 0 với mọi ảnh giả, nên `log(1 - D(G(z)))` có gradient gần như biến mất (vanishing gradient) đối với G. Cách khắc phục: đảo ngược loss của G.

```
L_D = -E_x[log D(x)] - E_z[log(1 - D(G(z)))]
L_G = -E_z[log D(G(z))]                          # non-saturating
```

Bây giờ khi `D(G(z))` gần bằng 0, loss của G lớn và gradient của nó mang thông tin hữu ích. Mọi GAN hiện đại đều training bằng biến thể này.

### DCGAN architecture rules

Radford, Metz, Chintala (2015) đã chắt lọc nhiều năm thử nghiệm thất bại thành năm quy tắc giúp training GAN ổn định:

1. Thay pooling bằng strided conv (ở cả hai mạng).
2. Dùng batch norm ở cả generator lẫn discriminator, ngoại trừ output của G và input của D.
3. Bỏ các lớp fully connected ở những kiến trúc sâu hơn.
4. G dùng ReLU ở mọi lớp trừ lớp output (tanh cho output trong khoảng [-1, 1]).
5. D dùng LeakyReLU (negative_slope=0.2) ở mọi lớp.

Mọi conv-based GAN hiện đại (StyleGAN, BigGAN, GigaGAN) vẫn xuất phát từ những quy tắc này rồi thay từng phần một.

### Failure modes and their signatures

```mermaid
flowchart LR
    M1["Mode collapse<br/>G produces a narrow<br/>set of outputs"] --> S1["D loss low,<br/>G loss oscillating,<br/>sample variety drops"]
    M2["Vanishing gradients<br/>D wins completely"] --> S2["D accuracy ~100%,<br/>G loss huge and static"]
    M3["Oscillation<br/>G and D keep trading<br/>wins forever"] --> S3["Both losses swing<br/>wildly with no downward trend"]

    style M1 fill:#fecaca,stroke:#dc2626
    style M2 fill:#fecaca,stroke:#dc2626
    style M3 fill:#fecaca,stroke:#dc2626
```

- **Mode collapse**: G tìm ra một ảnh đủ để đánh lừa D và chỉ sinh ra mỗi ảnh đó. Cách khắc phục: thêm minibatch discrimination, spectral norm, hoặc label-conditioning.
- **Discriminator wins**: D trở nên quá mạnh quá nhanh, gradient của G biến mất. Cách khắc phục: dùng D nhỏ hơn, hạ learning rate của D, hoặc áp dụng label smoothing lên nhãn thật.
- **Oscillation**: hai mạng thay nhau thắng thua mà không bao giờ tiến gần tới điểm cân bằng. Cách khắc phục: TTUR (D học nhanh hơn G theo hệ số 2-4), hoặc chuyển sang Wasserstein loss.

### Evaluation

GAN không có ground truth, vậy làm sao biết chúng đang hoạt động tốt?

- **Sample inspection** - chỉ cần nhìn 64 mẫu vào cuối mỗi epoch. Bắt buộc phải làm.
- **FID (Fréchet Inception Distance)** - khoảng cách giữa phân phối feature của Inception-v3 trên tập ảnh thật và tập ảnh sinh ra. Càng thấp càng tốt. Là chuẩn mực chung của cộng đồng.
- **Inception Score** - cũ hơn, dễ bị sai lệch hơn; nên ưu tiên dùng FID.
- **Precision/Recall for generative models** - đo chất lượng (precision) và độ bao phủ (recall) một cách riêng biệt. Cho nhiều thông tin hơn so với chỉ dùng FID.

Với một lần chạy trên dữ liệu tổng hợp quy mô nhỏ, sample inspection là đủ.

## Build It

### Step 1: Generator

Một generator DCGAN nhỏ, nhận noise 64 chiều và sinh ra ảnh 32x32.

```python
import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim=64, img_channels=3, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, feat * 4, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(feat * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat * 4, feat * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat * 2, feat, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat, img_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))
```

Bốn lớp transposed conv, mỗi lớp dùng `kernel_size=4, stride=2, padding=1` để nhân đôi kích thước không gian một cách gọn gàng. Activation của output nằm trong [-1, 1] nhờ tanh.

### Step 2: Discriminator

Ảnh gương của generator. LeakyReLU, strided conv, kết thúc bằng một logit dạng scalar.

```python
class Discriminator(nn.Module):
    def __init__(self, img_channels=3, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, feat, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat, feat * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat * 2, feat * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat * 4, 1, kernel_size=4, stride=1, padding=0),
        )

    def forward(self, x):
        return self.net(x).view(-1)
```

Lớp conv cuối cùng thu gọn feature map `4x4` xuống còn `1x1`. Output là một scalar duy nhất cho mỗi ảnh; chỉ áp dụng sigmoid khi tính loss.

### Step 3: Training step

Luân phiên: cập nhật D một lần, rồi G một lần, ở mỗi batch.

```python
import torch.nn.functional as F

def train_step(G, D, real, z, opt_g, opt_d, device):
    real = real.to(device)
    bs = real.size(0)

    # D step
    opt_d.zero_grad()
    d_real = D(real)
    d_fake = D(G(z).detach())
    loss_d = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
              + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
    loss_d.backward()
    opt_d.step()

    # G step
    opt_g.zero_grad()
    d_fake = D(G(z))
    loss_g = F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
    loss_g.backward()
    opt_g.step()

    return loss_d.item(), loss_g.item()
```

`G(z).detach()` trong bước D là điều bắt buộc: ta không muốn gradient chảy ngược vào G trong lúc cập nhật D. Quên mất chi tiết này là lỗi kinh điển của người mới bắt đầu.

### Step 4: Full training loop on synthetic shapes

```python
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

def synthetic_images(num=2000, size=32, seed=0):
    rng = np.random.default_rng(seed)
    imgs = np.zeros((num, 3, size, size), dtype=np.float32) - 1.0
    for i in range(num):
        r = rng.uniform(6, 12)
        cx, cy = rng.uniform(r, size - r, size=2)
        yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        color = rng.uniform(-0.5, 1.0, size=3)
        for c in range(3):
            imgs[i, c][mask] = color[c]
    return torch.from_numpy(imgs)

device = "cuda" if torch.cuda.is_available() else "cpu"
data = synthetic_images()
loader = DataLoader(TensorDataset(data), batch_size=64, shuffle=True)

G = Generator(z_dim=64, img_channels=3, feat=32).to(device)
D = Discriminator(img_channels=3, feat=32).to(device)
opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

for epoch in range(10):
    for (batch,) in loader:
        z = torch.randn(batch.size(0), 64, device=device)
        ld, lg = train_step(G, D, batch, z, opt_g, opt_d, device)
    print(f"epoch {epoch}  D {ld:.3f}  G {lg:.3f}")
```

`Adam(lr=2e-4, betas=(0.5, 0.999))` là cấu hình mặc định của DCGAN, beta1 thấp giúp thành phần momentum không "ổn định hoá" trò chơi đối kháng này quá mức.

### Step 5: Sampling

```python
@torch.no_grad()
def sample(G, n=16, z_dim=64, device="cpu"):
    G.eval()
    z = torch.randn(n, z_dim, device=device)
    imgs = G(z)
    imgs = (imgs + 1) / 2
    return imgs.clamp(0, 1)
```

Luôn chuyển sang chế độ eval trước khi sample. Với DCGAN điều này quan trọng vì batch norm sẽ dùng running stats thay vì stats của batch hiện tại.

### Step 6: Spectral normalisation

Một phương án thay thế trực tiếp cho BN trong discriminator, đảm bảo mạng là 1-Lipschitz. Khắc phục hầu hết các trường hợp lỗi "D thắng quá mạnh".

```python
from torch.nn.utils import spectral_norm

def build_sn_discriminator(img_channels=3, feat=64):
    return nn.Sequential(
        spectral_norm(nn.Conv2d(img_channels, feat, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat, feat * 2, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat * 2, feat * 4, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat * 4, 1, 4, 1, 0)),
    )
```

Thay `Discriminator` bằng `build_sn_discriminator()` và thường thì bạn sẽ không cần đến mẹo TTUR nữa. Spectral norm là nâng cấp về độ ổn định đơn lẻ dễ áp dụng nhất.

## Use It

Với các bài toán generation nghiêm túc, hãy dùng pretrained weight hoặc chuyển sang diffusion. Hai thư viện tiêu chuẩn:

- `torch_fidelity` tính FID / IS trên generator của bạn mà không cần viết code eval tuỳ chỉnh.
- `pytorch-gan-zoo` (legacy) và `StudioGAN` cung cấp các cài đặt đã được kiểm thử của DCGAN, WGAN-GP, SN-GAN, StyleGAN, và BigGAN.

Vào năm 2026, GAN vẫn là lựa chọn tốt nhất cho: sinh ảnh thời gian thực (độ trễ <10 ms), style transfer, chuyển đổi ảnh sang ảnh với độ kiểm soát chính xác (Pix2Pix, CycleGAN). Diffusion thắng thế về độ chân thực (photorealism) và khả năng điều kiện hoá theo text.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-gan-training-triage.md` - một prompt đọc mô tả training curve rồi xác định failure mode (mode collapse, D-wins, oscillation) cùng với một cách khắc phục được khuyến nghị duy nhất.
- `outputs/skill-dcgan-scaffold.md` - một skill viết ra khung DCGAN từ `z_dim`, `image_size` mục tiêu, và `num_channels`, bao gồm cả training loop và bộ lưu sample.

## Exercises

1. **(Dễ)** Huấn luyện DCGAN ở trên trên bộ dữ liệu hình tròn tổng hợp và lưu một lưới 16 mẫu vào cuối mỗi epoch. Đến epoch thứ mấy thì các hình tròn được sinh ra trở nên rõ ràng là hình tròn?
2. **(Trung bình)** Thay batch norm của discriminator bằng spectral norm. Huấn luyện cả hai phiên bản song song. Phiên bản nào hội tụ nhanh hơn? Phiên bản nào có phương sai thấp hơn qua ba seed khác nhau?
3. **(Khó)** Cài đặt một conditional DCGAN: đưa nhãn lớp vào cả G lẫn D (concat one-hot vào noise trong G, concat một kênh class embedding trong D). Huấn luyện trên bộ dữ liệu "circles vs squares" tổng hợp từ lesson 7 và chứng minh class conditioning hoạt động bằng cách sample với các nhãn cụ thể.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Generator (G) | "Cái mạng vẽ ra thứ gì đó" | Ánh xạ noise thành ảnh; được huấn luyện để đánh lừa discriminator |
| Discriminator (D) | "Người phê bình" | Bộ phân loại nhị phân; được huấn luyện để phân biệt ảnh thật với ảnh sinh ra |
| Minimax | "Trò chơi" | min theo G, max theo D của một adversarial loss; điểm cân bằng là p_G = p_data |
| Non-saturating loss | "Phiên bản hợp lý về mặt số học" | Loss của G là -log(D(G(z))) thay vì log(1 - D(G(z))) để tránh vanishing gradient ở giai đoạn đầu training |
| Mode collapse | "Generator chỉ tạo ra một thứ" | G chỉ sinh ra một tập con nhỏ của phân phối dữ liệu; khắc phục bằng SN, minibatch discrimination, hoặc batch lớn hơn |
| TTUR | "Hai learning rate" | D học nhanh hơn G, thường theo hệ số 2-4; giúp ổn định training |
| Spectral norm | "Lớp 1-Lipschitz" | Một cách chuẩn hoá weight giới hạn Lipschitz constant của mỗi lớp; ngăn D trở nên dốc một cách tuỳ tiện |
| FID | "Fréchet Inception Distance" | Khoảng cách giữa phân phối feature của Inception-v3 trên tập ảnh thật và tập ảnh sinh ra; là metric đánh giá chuẩn mực |

## Further Reading

- [Generative Adversarial Networks (Goodfellow et al., 2014)](https://arxiv.org/abs/1406.2661) - bài báo khởi nguồn cho tất cả
- [DCGAN (Radford, Metz, Chintala, 2015)](https://arxiv.org/abs/1511.06434) - những quy tắc kiến trúc đã khiến GAN có thể huấn luyện được
- [Spectral Normalization for GANs (Miyato et al., 2018)](https://arxiv.org/abs/1802.05957) - mẹo ổn định hoá hữu ích nhất tính đến hiện tại
- [StyleGAN3 (Karras et al., 2021)](https://arxiv.org/abs/2106.12423) - GAN state-of-the-art; đọc như một album tổng hợp mọi mẹo hay nhất của cả thập kỷ
