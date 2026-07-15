# 3D Gaussian Splatting from Scratch

> Một scene là một đám mây gồm hàng triệu 3D Gaussian. Mỗi Gaussian có một vị trí, một hướng xoay, một scale, một opacity, và một màu sắc phụ thuộc vào hướng nhìn. Rasterise chúng, backprop xuyên qua bước rasterisation, xong.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 4 Lesson 13 (3D Vision & NeRF), Phase 1 Lesson 12 (Tensor Operations), Phase 4 Lesson 10 (Diffusion basics, không bắt buộc)
**Thời lượng:** ~90 phút

## Mục tiêu học tập

- Giải thích vì sao 3D Gaussian Splatting đã thay thế NeRF để trở thành lựa chọn mặc định trong production cho việc tái tạo 3D photorealistic vào năm 2026
- Nêu được sáu tham số của mỗi Gaussian (position, rotation quaternion, scale, opacity, spherical harmonics colour, feature tùy chọn) và mỗi tham số đóng góp bao nhiêu float
- Triển khai một 2D Gaussian splatting rasterizer từ đầu bằng phép compositing `alpha`, sau đó cho thấy trường hợp 3D chiếu (project) về cùng một vòng lặp như thế nào
- Dùng `nerfstudio`, `gsplat`, hoặc `SuperSplat` để tái tạo một scene từ 20-50 bức ảnh và export sang extension `KHR_gaussian_splatting` của glTF hoặc schema `UsdVolParticleField3DGaussianSplat` của OpenUSD 26.03

## Vấn đề

Một NeRF lưu một scene dưới dạng trọng số của một MLP. Mỗi pixel được render là kết quả của hàng trăm lượt query MLP dọc theo một ray. Training mất hàng giờ, render mất vài giây, và trọng số thì không thể chỉnh sửa được, nếu bạn muốn di chuyển một cái ghế bên trong scene, bạn phải train lại từ đầu.

3D Gaussian Splatting (Kerbl, Kopanas, Leimkühler, Drettakis, SIGGRAPH 2023) đã thay thế toàn bộ điều đó. Một scene là một tập hợp tường minh (explicit) các 3D Gaussian. Render là rasterisation trên GPU với tốc độ trên 100 fps. Training chỉ mất vài phút. Chỉnh sửa thì trực tiếp: dịch chuyển một tập con các Gaussian là bạn đã di chuyển cái ghế. Đến năm 2026, Khronos Group đã phê chuẩn một extension glTF cho Gaussian splats, OpenUSD 26.03 đã có sẵn một schema Gaussian splat, Zillow và Apartments.com dùng nó để render bất động sản, và phần lớn các bài báo nghiên cứu mới về tái tạo 3D đều là các biến thể của ý tưởng cốt lõi 3DGS.

Mô hình tư duy (mental model) thì đơn giản, nhưng phần toán có đủ nhiều chi tiết chuyển động khiến hầu hết các bài giới thiệu bắt đầu ngay từ rasterisation và bỏ qua phần projection cũng như spherical harmonics. Bài học này xây dựng toàn bộ, một phiên bản 2D trước, sau đó mở rộng sang 3D.

## Khái niệm

### Một Gaussian mang theo những gì

Một 3D Gaussian là một khối (blob) tham số trong không gian với các thuộc tính sau:

```
position         mu         (3,)    centre in world coordinates
rotation         q          (4,)    unit quaternion encoding orientation
scale            s          (3,)    log-scales per axis (exponentiated at render time)
opacity          alpha      (1,)    post-sigmoid opacity [0, 1]
SH coefficients  c_lm       (3 * (L+1)^2,)   view-dependent colour
```

Rotation kết hợp với scale tạo nên một covariance 3x3: `Sigma = R S S^T R^T`. Đó chính là hình dạng của Gaussian trong không gian 3D. Spherical harmonics cho phép màu sắc thay đổi theo hướng nhìn, tức là các specular highlight, ánh sáng lấp lánh tinh tế, hiệu ứng phát sáng phụ thuộc góc nhìn, mà không cần lưu texture riêng cho từng góc nhìn. Với SH degree 3 bạn có 16 hệ số cho mỗi kênh màu, tổng cộng 48 float cho mỗi Gaussian chỉ riêng cho màu sắc.

Một scene thường có từ 1 đến 5 triệu Gaussian. Mỗi Gaussian lưu khoảng 60 float (3 + 4 + 3 + 1 + 48 + phần khác). Vậy là 240 MB cho một scene năm triệu Gaussian, nhỏ hơn nhiều so với một point cloud tương đương có texture riêng cho từng điểm, và nhỏ hơn cả một bậc độ lớn so với trọng số MLP của NeRF khi render lại ở độ phân giải cao.

### Rasterisation, không phải ray marching

```mermaid
flowchart LR
    SCENE["Millions of 3D Gaussians<br/>(position, rotation, scale,<br/>opacity, SH colour)"] --> PROJ["Project to 2D<br/>(camera extrinsics + intrinsics)"]
    PROJ --> TILES["Assign to tiles<br/>(16x16 screen-space)"]
    TILES --> SORT["Depth-sort<br/>per tile"]
    SORT --> ALPHA["Alpha-composite<br/>front-to-back"]
    ALPHA --> PIX["Pixel colour"]

    style SCENE fill:#dbeafe,stroke:#2563eb
    style ALPHA fill:#fef3c7,stroke:#d97706
    style PIX fill:#dcfce7,stroke:#16a34a
```

Năm bước, tất cả đều thân thiện với GPU. Không có lượt query MLP nào cho mỗi pixel. Một chiếc RTX 3080 Ti duy nhất render 6 triệu splat với tốc độ 147 fps.

### Bước projection

3D Gaussian tại vị trí thế giới thực `mu` với covariance 3D `Sigma` được chiếu thành một 2D Gaussian tại vị trí màn hình `mu'` với covariance 2D `Sigma'`:

```
mu' = project(mu)
Sigma' = J W Sigma W^T J^T          (2 x 2)

W = viewing transform (rotation + translation of camera)
J = Jacobian of the perspective projection at mu'
```

Vùng phủ (footprint) của Gaussian 2D là một hình ellipse có các trục chính là các eigenvector của `Sigma'`. Mọi pixel bên trong hình ellipse đó sẽ nhận được đóng góp từ Gaussian, với trọng số `exp(-0.5 * (p - mu')^T Sigma'^-1 (p - mu'))`.

### Quy tắc alpha-compositing

Với một pixel, các Gaussian bao phủ nó được sắp xếp từ sau ra trước (back-to-front) (hoặc tương đương, từ trước ra sau với công thức đảo ngược). Màu sắc được compositing bằng đúng phương trình mà mọi rasteriser bán trong suốt (semi-transparent) đã dùng từ những năm 1980:

```
C_pixel = sum_i alpha_i * T_i * c_i

T_i = prod_{j < i} (1 - alpha_j)       transmittance up to i
alpha_i = opacity_i * exp(-0.5 * d^T Sigma'^-1 d)   local contribution
c_i = eval_SH(SH_i, view_direction)    view-dependent colour
```

Đây chính **là cùng một phương trình với volumetric render của NeRF**, chỉ khác là tính trên một tập hợp Gaussian rời rạc, tường minh thay vì các mẫu dày đặc dọc theo một ray. Sự tương đồng này chính là lý do chất lượng render của 3DGS ngang bằng NeRF, cả hai đều đang tích phân cùng một phương trình radiance-field.

### Vì sao điều này khả vi (differentiable)

Mọi bước, từ projection, tile assignment, alpha compositing, cho đến SH evaluation, đều khả vi theo các tham số của Gaussian. Cho một ảnh ground-truth, tính loss trên pixel được render, backprop xuyên qua rasteriser, cập nhật toàn bộ `(mu, q, s, alpha, c_lm)` bằng gradient descent. Qua khoảng 30.000 iteration, các Gaussian tìm được vị trí, scale, và màu sắc đúng của chúng.

### Densification và pruning

Một tập Gaussian cố định không thể bao phủ một scene phức tạp. Quá trình training bao gồm hai cơ chế thích ứng:

- **Clone** một Gaussian tại vị trí hiện tại của nó khi độ lớn gradient cao nhưng scale lại nhỏ, tức là phần tái tạo cần thêm chi tiết ở đây.
- **Split** một Gaussian có scale lớn thành hai Gaussian nhỏ hơn khi gradient của nó cao, vì một Gaussian lớn quá mượt để khớp với vùng đó.
- **Prune** các Gaussian có opacity rơi xuống dưới một ngưỡng, vì chúng không còn đóng góp gì nữa.

Densification chạy sau mỗi N iteration. Một scene thường tăng trưởng từ khoảng 100 nghìn Gaussian ban đầu (khởi tạo từ các điểm SfM) lên đến 1-5 triệu vào cuối quá trình training.

### Spherical harmonics trong một đoạn văn

Màu sắc phụ thuộc góc nhìn là một hàm `c(direction)` trên mặt cầu đơn vị. Spherical harmonics chính là cơ sở Fourier của mặt cầu. Cắt cụt (truncate) ở degree `L`, bạn có `(L+1)^2` hàm cơ sở cho mỗi kênh màu. Tính màu cho một góc nhìn mới là một phép tích vô hướng (dot product) giữa các hệ số SH đã học và cơ sở được tính tại hướng nhìn đó. Degree 0 = một hệ số = màu không đổi. Degree 3 = 16 hệ số = đủ để bắt được Lambertian shading, specular, và phản xạ nhẹ. Các bài báo về 3D Gaussian Splatting thường dùng degree 3 làm mặc định.

### Production stack năm 2026

```
1. Capture         smartphone / DJI drone / handheld scanner
2. SfM / MVS       COLMAP or GLOMAP derives camera poses + sparse points
3. Train 3DGS      nerfstudio / gsplat / inria official / PostShot (~10-30 min on RTX 4090)
4. Edit            SuperSplat / SplatForge (clean floaters, segment)
5. Export          .ply -> glTF KHR_gaussian_splatting or .usd (OpenUSD 26.03)
6. View            Cesium / Unreal / Babylon.js / Three.js / Vision Pro
```

### Các biến thể 4D và generative

- **4D Gaussian Splatting** — các Gaussian là hàm theo thời gian; dùng cho volumetric video (Superman 2026, "Helicopter" của A$AP Rocky).
- **Generative splats** — các mô hình text-to-splat (Marble của World Labs) có thể "ảo giác" (hallucinate) ra toàn bộ scene.
- **3D Gaussian Unscented Transform** — biến thể của NVIDIA NuRec dành cho mô phỏng lái xe tự hành.

## Build It

### Bước 1: Một 2D Gaussian

Trước tiên chúng ta xây dựng một rasteriser 2D. Trường hợp 3D sẽ quy về nó sau bước projection.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def eval_2d_gaussian(means, covs, points):
    """
    means:  (G, 2)      centres
    covs:   (G, 2, 2)   covariance matrices
    points: (H, W, 2)   pixel coordinates
    returns: (G, H, W)  density at every pixel for every Gaussian
    """
    G = means.size(0)
    H, W, _ = points.shape
    flat = points.view(-1, 2)
    inv = torch.linalg.inv(covs)
    diff = flat[None, :, :] - means[:, None, :]
    d = torch.einsum("gpi,gij,gpj->gp", diff, inv, diff)
    density = torch.exp(-0.5 * d)
    return density.view(G, H, W)
```

`einsum` thực hiện dạng toàn phương (quadratic form) `diff^T Sigma^-1 diff` cho mọi cặp (Gaussian, pixel).

### Bước 2: 2D splatting rasteriser

Alpha-compositing từ trước ra sau (front-to-back). Depth trong 2D không có ý nghĩa gì, vì vậy chúng ta dùng một scalar đã học riêng cho mỗi Gaussian để xác định thứ tự.

```python
def rasterise_2d(means, covs, colours, opacities, depths, image_size):
    """
    means:     (G, 2)
    covs:      (G, 2, 2)
    colours:   (G, 3)
    opacities: (G,)     in [0, 1]
    depths:    (G,)     per-Gaussian scalar used for ordering
    image_size: (H, W)
    returns:   (H, W, 3) rendered image
    """
    H, W = image_size
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=means.device),
        torch.arange(W, dtype=torch.float32, device=means.device),
        indexing="ij",
    )
    points = torch.stack([xx, yy], dim=-1)

    densities = eval_2d_gaussian(means, covs, points)
    alphas = opacities[:, None, None] * densities
    alphas = alphas.clamp(0.0, 0.99)

    order = torch.argsort(depths)
    alphas = alphas[order]
    colours_sorted = colours[order]

    T = torch.ones(H, W, device=means.device)
    out = torch.zeros(H, W, 3, device=means.device)
    for i in range(means.size(0)):
        a = alphas[i]
        out += (T * a)[..., None] * colours_sorted[i][None, None, :]
        T = T * (1.0 - a)
    return out
```

Không nhanh, một triển khai thực tế sẽ dùng các CUDA kernel dựa trên tile, nhưng đây là đúng phần toán và hoàn toàn khả vi.

### Bước 3: Một 2D splat scene có thể train được

```python
class Splats2D(nn.Module):
    def __init__(self, num_splats=128, image_size=64, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        H, W = image_size, image_size
        self.means = nn.Parameter(torch.rand(num_splats, 2, generator=g) * torch.tensor([W, H]))
        self.log_scale = nn.Parameter(torch.ones(num_splats, 2) * math.log(2.0))
        self.rot = nn.Parameter(torch.zeros(num_splats))  # single angle in 2D
        self.colour_logits = nn.Parameter(torch.randn(num_splats, 3, generator=g) * 0.5)
        self.opacity_logit = nn.Parameter(torch.zeros(num_splats))
        self.depth = nn.Parameter(torch.rand(num_splats, generator=g))

    def covs(self):
        s = torch.exp(self.log_scale)
        c, si = torch.cos(self.rot), torch.sin(self.rot)
        R = torch.stack([
            torch.stack([c, -si], dim=-1),
            torch.stack([si, c], dim=-1),
        ], dim=-2)
        S = torch.diag_embed(s ** 2)
        return R @ S @ R.transpose(-1, -2)

    def forward(self, image_size):
        covs = self.covs()
        colours = torch.sigmoid(self.colour_logits)
        opacities = torch.sigmoid(self.opacity_logit)
        return rasterise_2d(self.means, covs, colours, opacities, self.depth, image_size)
```

`log_scale`, `opacity_logit`, và `colour_logits` đều là các tham số không ràng buộc (unconstrained), được ánh xạ qua đúng activation tại thời điểm render. Đây là pattern chuẩn cho mọi triển khai 3DGS.

### Bước 4: Fit các 2D Gaussian vào một ảnh mục tiêu

```python
import math
import numpy as np

def make_target(size=64):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    img = np.zeros((size, size, 3), dtype=np.float32)
    # Red circle
    mask = (xx - 20) ** 2 + (yy - 20) ** 2 < 10 ** 2
    img[mask] = [1.0, 0.2, 0.2]
    # Blue square
    mask = (np.abs(xx - 45) < 8) & (np.abs(yy - 40) < 8)
    img[mask] = [0.2, 0.3, 1.0]
    return torch.from_numpy(img)


target = make_target(64)
model = Splats2D(num_splats=64, image_size=64)
opt = torch.optim.Adam(model.parameters(), lr=0.05)

for step in range(200):
    pred = model((64, 64))
    loss = F.mse_loss(pred, target)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 40 == 0:
        print(f"step {step:3d}  mse {loss.item():.4f}")
```

Qua 200 bước, 64 Gaussian sẽ tự sắp xếp thành hai hình dạng đó. Đó chính là toàn bộ ý tưởng, gradient descent trên các primitive hình học tường minh.

### Bước 5: Từ 2D sang 3D

Phần mở rộng 3D giữ nguyên vòng lặp như cũ. Những điểm bổ sung:

1. Rotation của mỗi Gaussian là một quaternion thay vì một góc đơn.
2. Covariance là `R S S^T R^T` với `R` được dựng từ quaternion và `S = diag(exp(log_scale))`.
3. Phép projection `(mu, Sigma) -> (mu', Sigma')` dùng camera extrinsics và Jacobian của phép chiếu phối cảnh (perspective projection) tại `mu`.
4. Màu sắc trở thành một khai triển spherical harmonics; ta tính giá trị tại hướng nhìn.
5. Depth-sort dựa trên z thực trong không gian camera thay vì một scalar đã học.

Mọi triển khai production (`gsplat`, `inria/gaussian-splatting`, `nerfstudio`) đều thực hiện đúng như vậy trên GPU với các CUDA kernel dựa trên tile.

### Bước 6: Tính spherical harmonics

Cơ sở SH đến degree 3 có 16 số hạng cho mỗi kênh. Tính toán:

```python
def eval_sh_degree_3(sh_coeffs, dirs):
    """
    sh_coeffs: (..., 16, 3)   last dim is RGB channels
    dirs:      (..., 3)       unit vectors
    returns:   (..., 3)
    """
    C0 = 0.282094791773878
    C1 = 0.488602511902920
    C2 = [1.092548430592079, 1.092548430592079,
          0.315391565252520, 1.092548430592079,
          0.546274215296039]
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    x2, y2, z2 = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z

    result = C0 * sh_coeffs[..., 0, :]
    result = result - C1 * y[..., None] * sh_coeffs[..., 1, :]
    result = result + C1 * z[..., None] * sh_coeffs[..., 2, :]
    result = result - C1 * x[..., None] * sh_coeffs[..., 3, :]

    result = result + C2[0] * xy[..., None] * sh_coeffs[..., 4, :]
    result = result + C2[1] * yz[..., None] * sh_coeffs[..., 5, :]
    result = result + C2[2] * (2.0 * z2 - x2 - y2)[..., None] * sh_coeffs[..., 6, :]
    result = result + C2[3] * xz[..., None] * sh_coeffs[..., 7, :]
    result = result + C2[4] * (x2 - y2)[..., None] * sh_coeffs[..., 8, :]

    # degree 3 terms omitted here for brevity; full 16-coefficient version in the code file
    return result
```

Các `sh_coeffs` đã học lưu "màu sắc theo mọi hướng" của Gaussian đó. Tại thời điểm render, bạn tính giá trị này theo hướng nhìn hiện tại và nhận được một vector RGB 3 chiều.

## Use It

Để làm việc thực tế với 3DGS, hãy dùng `gsplat` (Meta) hoặc `nerfstudio`:

```bash
pip install nerfstudio gsplat
ns-download-data example
ns-train splatfacto --data path/to/data
```

`splatfacto` là bộ trainer 3DGS của nerfstudio. Quá trình chạy mất 10-30 phút trên một RTX 4090 cho một scene điển hình.

Các tùy chọn export quan trọng vào năm 2026:

- `.ply` — Gaussian cloud thô (portable, file lớn nhất).
- `.splat` — định dạng đã lượng tử hóa (quantised) của PlayCanvas / SuperSplat.
- glTF `KHR_gaussian_splatting` — chuẩn Khronos, portable trên nhiều viewer (Feb 2026 RC).
- OpenUSD `UsdVolParticleField3DGaussianSplat` — USD-native, dành cho pipeline NVIDIA Omniverse và Vision Pro.

Đối với scene 4D / động (dynamic), `4DGS` và `Deformable-3DGS` mở rộng cùng bộ máy này với means và opacities biến thiên theo thời gian.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-3dgs-capture-planner.md` — một prompt lên kế hoạch cho một buổi chụp ảnh (số lượng ảnh, đường đi của camera, ánh sáng) cho một loại scene cho trước.
- `outputs/skill-3dgs-export-router.md` — một skill chọn đúng định dạng export (`.ply` / `.splat` / glTF / USD) tùy theo viewer hoặc engine ở khâu sau.

## Bài tập

1. **(Dễ)** Chạy bộ trainer 2D splat ở trên với một ảnh tổng hợp (synthetic) khác. Thay đổi `num_splats` trong `[16, 64, 256]` và vẽ đồ thị MSE theo step cho mỗi trường hợp. Xác định điểm mà lợi ích thu được bắt đầu giảm dần (diminishing returns).
2. **(Trung bình)** Mở rộng rasteriser 2D để hỗ trợ màu RGB của mỗi Gaussian phụ thuộc vào một scalar "góc nhìn" thông qua một harmonic bậc 2. Train trên một cặp ảnh mục tiêu và kiểm tra xem mô hình có tái tạo được cả hai ảnh hay không.
3. **(Khó)** Clone `nerfstudio` và train `splatfacto` trên một bộ 20 ảnh chụp bất kỳ scene nào bạn có (bàn làm việc, cây cảnh, khuôn mặt, căn phòng). Export sang glTF `KHR_gaussian_splatting` và mở nó trong một viewer (Three.js `GaussianSplats3D`, SuperSplat, Babylon.js V9). Báo cáo thời gian training, số lượng Gaussian, và fps khi render.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| 3DGS | "Gaussian splats" | Biểu diễn scene tường minh dưới dạng hàng triệu 3D Gaussian, mỗi Gaussian có position, rotation, scale, opacity, SH colour riêng |
| Covariance | "Hình dạng của Gaussian" | `Sigma = R S S^T R^T`; hướng xoay và scale phi đẳng hướng (anisotropic) của một Gaussian |
| Alpha compositing | "Blend từ sau ra trước" | Cùng phương trình với volumetric render của NeRF, giờ tính trên một tập hợp rời rạc, tường minh |
| Densification | "Clone và split" | Thêm mới các Gaussian một cách thích ứng ở nơi phần tái tạo bị under-fit |
| Pruning | "Xóa những cái có opacity thấp" | Loại bỏ các Gaussian đã suy giảm về gần opacity bằng không trong quá trình training |
| Spherical harmonics | "Màu sắc phụ thuộc góc nhìn" | Cơ sở Fourier trên mặt cầu; lưu màu sắc như một hàm của hướng nhìn |
| Splatfacto | "3DGS của nerfstudio" | Con đường dễ nhất để train 3DGS vào năm 2026 |
| `KHR_gaussian_splatting` | "Chuẩn glTF" | Extension Khronos 2026 giúp 3DGS trở nên portable trên nhiều viewer và engine |

## Đọc thêm

- [3D Gaussian Splatting for Real-Time Radiance Field Rendering (Kerbl et al., SIGGRAPH 2023)](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) — bài báo gốc
- [gsplat (Meta/nerfstudio)](https://github.com/nerfstudio-project/gsplat) — CUDA rasteriser chất lượng production
- [nerfstudio Splatfacto](https://docs.nerf.studio/nerfology/methods/splat.html) — công thức training tham khảo
- [Khronos KHR_gaussian_splatting extension](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md) — định dạng portable của năm 2026
- [OpenUSD 26.03 release notes](https://openusd.org/release/) — schema `UsdVolParticleField3DGaussianSplat`
- [THE FUTURE 3D State of Gaussian Splatting 2026](https://www.thefuture3d.com/blog-0/2026/4/4/state-of-gaussian-splatting-2026) — tổng quan ngành
