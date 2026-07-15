# 3D Vision, Point Clouds & NeRF

> 3D vision có hai kiểu chính. Point cloud là output thô của sensor. NeRF là learned volumetric field. Cả hai đều trả lời câu hỏi "cái gì đang ở đâu trong không gian."

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 4 Lesson 03 (CNN), Phase 1 Lesson 12 (Tensor Operations)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Phân biệt các biểu diễn 3D dạng explicit (point cloud, mesh, voxel) và implicit (signed distance field, NeRF), và biết khi nào dùng loại nào
- Hiểu "chiêu" symmetric-function của PointNet, giúp một neural network trở nên permutation-invariant trên một tập hợp point không có thứ tự
- Truy vết một forward pass của NeRF: ray casting, volumetric rendering, positional encoding, MLP density+colour head
- Dùng `nerfstudio` hoặc `instant-ngp` để tái tạo 3D pretrained từ một bộ nhỏ các ảnh đã posed

## Vấn đề

Một camera cho ra một ảnh 2D. Một LIDAR cho ra một tập hợp point 3D không có thứ tự. Một pipeline structure-from-motion cho ra một cloud thưa gồm các keypoint 3D. Một NeRF tái tạo lại toàn bộ một scene 3D chỉ từ vài tấm ảnh đã posed. Tất cả những thứ này đều là "vision" nhưng không cái nào giống với dense tensor mà một CNN cần.

3D vision quan trọng vì hầu hết các tác vụ robot có giá trị cao đều chạy trong không gian 3D: grasping, tránh vật cản, navigation, AR occlusion, thu nhận nội dung 3D. Một vision engineer chỉ hiểu ảnh 2D sẽ bị khóa khỏi mảng phát triển nhanh nhất của lĩnh vực này (nội dung AR/VR, robotics, các stack lái xe tự động, tái tạo 3D dựa trên NeRF cho bất động sản hoặc xây dựng).

Hai kiểu biểu diễn này chiếm ưu thế vì hai lý do khác nhau. Point cloud là thứ sensor cho bạn miễn phí. NeRF và các phiên bản kế thừa (3D Gaussian splatting, neural SDF) là thứ bạn có được khi yêu cầu một neural network học một scene.

## Khái niệm

### Point cloud

Point cloud là một tập hợp không có thứ tự gồm N point trong R^3, mỗi point có thể kèm thêm feature (colour, intensity, normal).

```
cloud = [
  (x1, y1, z1, r1, g1, b1),
  (x2, y2, z2, r2, g2, b2),
  ...
  (xN, yN, zN, rN, gN, bN),
]
```

Không có grid, không có connectivity. Hai đặc điểm khiến việc này khó với neural network:

- **Permutation invariance**, output không được phụ thuộc vào thứ tự point.
- **Số lượng N thay đổi**, một model duy nhất phải xử lý được cloud với các kích thước khác nhau.

PointNet (Qi và cộng sự, 2017) giải quyết cả hai bằng một ý tưởng duy nhất: áp dụng một shared MLP lên từng point, rồi tổng hợp bằng một symmetric function (max pool). Kết quả là một vector kích thước cố định, không phụ thuộc vào thứ tự.

```
f(P) = max_{p in P} MLP(p)
```

Đây chính là toàn bộ cốt lõi của PointNet. Các biến thể sâu hơn (PointNet++, Point Transformer) bổ sung hierarchical sampling và local aggregation nhưng chiêu symmetric-function vẫn không đổi.

### Kiến trúc PointNet

```mermaid
flowchart LR
    PTS["N points<br/>(x, y, z)"] --> MLP1["shared MLP<br/>(64, 64)"]
    MLP1 --> MLP2["shared MLP<br/>(64, 128, 1024)"]
    MLP2 --> MAX["max pool<br/>(symmetric)"]
    MAX --> FEAT["global feature<br/>(1024,)"]
    FEAT --> FC["MLP classifier"]
    FC --> CLS["class logits"]

    style MLP1 fill:#dbeafe,stroke:#2563eb
    style MAX fill:#fef3c7,stroke:#d97706
    style CLS fill:#dcfce7,stroke:#16a34a
```

"Shared MLP" nghĩa là cùng một MLP chạy độc lập trên từng point. Trong thực tế được cài đặt bằng một 1x1 conv trên chiều point để tăng hiệu quả.

### Neural Radiance Field (NeRF)

NeRF (Mildenhall và cộng sự, 2020) đặt ra câu hỏi "liệu ta có thể tái tạo một scene 3D từ N tấm ảnh không?" và trả lời bằng một neural network chính là scene đó. Network này ánh xạ `(x, y, z, viewing_direction)` thành `(density, colour)`. Render một view mới chính là một vòng lặp ray-casting chạy qua network này.

```
NeRF MLP:  (x, y, z, theta, phi) -> (sigma, r, g, b)

Để render một pixel (u, v) của một view mới:
  1. Bắn một ray từ camera xuyên qua pixel (u, v)
  2. Lấy mẫu các điểm dọc theo ray tại các khoảng cách t_1, t_2, ..., t_N
  3. Truy vấn MLP tại từng điểm
  4. Kết hợp các colour theo trọng số (1 - exp(-sigma * dt))
  5. Tổng các giá trị đó chính là colour của pixel được render
```

Một loss so sánh pixel được render với pixel ground-truth trong các ảnh training. Backprop qua bước rendering sẽ cập nhật MLP. Không cần 3D ground truth, không cần geometry tường minh, scene được lưu trữ trong chính weight của MLP.

### Positional encoding trong NeRF

Một MLP thuần trên `(x, y, z)` không thể biểu diễn các chi tiết tần số cao vì MLP có thiên hướng phổ (spectral bias) về phía tần số thấp. NeRF khắc phục điều này bằng cách encode mỗi coordinate thành một vector Fourier feature trước khi đưa vào MLP:

```
gamma(p) = (sin(2^0 pi p), cos(2^0 pi p), sin(2^1 pi p), cos(2^1 pi p), ...)
```

Lên đến L=10 mức tần số. Đây chính là chiêu mà transformer dùng cho position, và nó xuất hiện lại trong diffusion time conditioning (Lesson 10). Nếu không có nó, NeRF sẽ cho ra kết quả mờ nhòe.

### Volumetric rendering

```
C(r) = sum_i T_i * (1 - exp(-sigma_i * delta_i)) * c_i

T_i  = exp(- sum_{j<i} sigma_j * delta_j)
delta_i = t_{i+1} - t_i
```

`T_i` là transmittance, tức là lượng ánh sáng còn sống sót đến điểm i. `(1 - exp(-sigma_i * delta_i))` là opacity tại điểm i. `c_i` là colour. Pixel cuối cùng là một tổng có trọng số dọc theo ray.

### Cái gì đã thay thế NeRF

NeRF thuần chậm để train (hàng giờ) và chậm để render (vài giây mỗi ảnh). Dòng phát triển kể từ đó:

- **Instant-NGP** (2022), hash-grid encoding thay thế input position của MLP; train trong vài giây.
- **Mip-NeRF 360**, xử lý được scene không giới hạn (unbounded) và anti-aliasing.
- **3D Gaussian Splatting** (2023), thay thế volumetric field bằng hàng triệu Gaussian 3D; train trong vài phút, render real time. Lựa chọn mặc định cho production hiện nay.

Gần như mọi sản phẩm NeRF thực tế năm 2026 thực chất đều là 3D Gaussian splatting. Mental model vẫn là NeRF.

### Datasets và benchmark

- **ShapeNet**, classification và segmentation của các mô hình CAD 3D dưới dạng point cloud.
- **ScanNet**, các bản scan indoor thực tế phục vụ segmentation.
- **KITTI**, point cloud LIDAR ngoài trời cho lái xe tự động.
- **NeRF Synthetic** / **Blended MVS**, các dataset ảnh đã posed dùng cho view synthesis.
- **Mip-NeRF 360** dataset, các scene thực tế không giới hạn.

## Bắt tay vào làm

### Bước 1: PointNet classifier

```python
import torch
import torch.nn as nn

class PointNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1),    nn.BatchNorm1d(64),   nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 1),   nn.BatchNorm1d(64),   nn.ReLU(inplace=True),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 128, 1),  nn.BatchNorm1d(128),  nn.ReLU(inplace=True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512),   nn.BatchNorm1d(512),  nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256),  nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: (N, 3, num_points) — transposed for Conv1d
        x = self.mlp1(x)
        x = self.mlp2(x)
        x = torch.max(x, dim=-1)[0]       # (N, 1024)
        return self.head(x)

pts = torch.randn(4, 3, 1024)
net = PointNet(num_classes=10)
print(f"output: {net(pts).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Khoảng 1.6 triệu parameter. Chạy trên 1,024 point cho mỗi cloud.

### Bước 2: Positional encoding

```python
def positional_encoding(x, L=10):
    """
    x: (..., D) -> (..., D * 2 * L)
    """
    freqs = 2.0 ** torch.arange(L, dtype=x.dtype, device=x.device)
    args = x.unsqueeze(-1) * freqs * 3.141592653589793
    sinc = torch.cat([args.sin(), args.cos()], dim=-1)
    return sinc.reshape(*x.shape[:-1], -1)

x = torch.randn(5, 3)
y = positional_encoding(x, L=10)
print(f"input:  {x.shape}")
print(f"encoded: {y.shape}     # (5, 60)")
```

Nhân với `2^l * pi` cho ra các tần số tăng dần.

### Bước 3: TinyNeRF MLP

```python
class TinyNeRF(nn.Module):
    def __init__(self, L_pos=10, L_dir=4, hidden=128):
        super().__init__()
        self.L_pos = L_pos
        self.L_dir = L_dir
        pos_dim = 3 * 2 * L_pos
        dir_dim = 3 * 2 * L_dir
        self.trunk = nn.Sequential(
            nn.Linear(pos_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
        )
        self.sigma = nn.Linear(hidden, 1)
        self.color = nn.Sequential(
            nn.Linear(hidden + dir_dim, hidden // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 3), nn.Sigmoid(),
        )

    def forward(self, x, d):
        x_enc = positional_encoding(x, self.L_pos)
        d_enc = positional_encoding(d, self.L_dir)
        h = self.trunk(x_enc)
        sigma = torch.relu(self.sigma(h)).squeeze(-1)
        rgb = self.color(torch.cat([h, d_enc], dim=-1))
        return sigma, rgb

nerf = TinyNeRF()
x = torch.randn(128, 3)
d = torch.randn(128, 3)
s, c = nerf(x, d)
print(f"sigma: {s.shape}   rgb: {c.shape}")
```

Nhỏ hơn nhiều so với NeRF gốc (có 2 trunk MLP với depth 8). Đủ để minh họa kiến trúc.

### Bước 4: Volumetric rendering dọc theo một ray

```python
def volumetric_render(sigma, rgb, t_vals):
    """
    sigma: (..., N_samples)
    rgb:   (..., N_samples, 3)
    t_vals: (N_samples,) distances along the ray
    """
    delta = torch.cat([t_vals[1:] - t_vals[:-1], torch.full_like(t_vals[:1], 1e10)])
    alpha = 1.0 - torch.exp(-sigma * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], dim=-1), dim=-1)[..., :-1]
    weights = alpha * trans
    rendered = (weights.unsqueeze(-1) * rgb).sum(dim=-2)
    depth = (weights * t_vals).sum(dim=-1)
    return rendered, depth, weights


N = 64
t_vals = torch.linspace(2.0, 6.0, N)
sigma = torch.rand(N) * 0.5
rgb = torch.rand(N, 3)
rendered, depth, weights = volumetric_render(sigma, rgb, t_vals)
print(f"rendered colour: {rendered.tolist()}")
print(f"depth:           {depth.item():.2f}")
```

Một ray, 64 sample, kết hợp lại thành một pixel RGB duy nhất cùng một giá trị depth.

## Sử dụng nó

Cho công việc thực tế:

- `nerfstudio` (Tancik và cộng sự), thư viện tham chiếu hiện tại cho NeRF / Instant-NGP / Gaussian Splatting. Có command-line kèm web viewer.
- `pytorch3d` (Meta), differentiable rendering, các tiện ích xử lý point cloud, mesh ops.
- `open3d`, xử lý point cloud, registration, visualisation.

Cho việc triển khai, 3D Gaussian splatting phần lớn đã thay thế NeRF thuần vì nó render nhanh hơn 100 lần. Chất lượng tái tạo là tương đương.

## Sản phẩm bàn giao

Lesson này tạo ra:

- `outputs/prompt-3d-task-router.md`, một prompt điều hướng đến đúng biểu diễn 3D (point cloud, mesh, voxel, NeRF, Gaussian splat) dựa trên tác vụ và dữ liệu input.
- `outputs/skill-point-cloud-loader.md`, một skill viết ra một PyTorch `Dataset` cho các file .ply / .pcd / .xyz với normalisation, centring và point sampling đúng cách.

## Bài tập

1. **(Dễ)** Chứng minh rằng PointNet là permutation-invariant: chạy cùng một cloud hai lần, một lần với các point được xáo trộn thứ tự. Kiểm tra xem output có giống hệt nhau (sai lệch chỉ do floating-point noise) hay không.
2. **(Trung bình)** Cài đặt một hàm sinh ray tối giản, cho trước camera intrinsics và pose, sinh ra ray origin và ray direction cho từng pixel của một ảnh H x W.
3. **(Khó)** Train một TinyNeRF trên một dataset tổng hợp gồm các view được render của một khối lập phương màu (được tạo ra bằng differentiable rendering hoặc một ray tracer đơn giản). Báo cáo rendering loss ở epoch 1, 10, và 100. Model bắt đầu cho ra các view có thể nhận diện được từ epoch nào?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Point cloud | "Các điểm 3D từ LIDAR" | Tập hợp không có thứ tự gồm các (x, y, z) kèm feature tùy chọn cho mỗi point |
| PointNet | "Neural net đầu tiên xử lý point cloud" | Shared MLP cho từng point cộng với symmetric (max) pool; permutation-invariant ngay từ cách xây dựng |
| NeRF | "MLP chính là scene" | Network ánh xạ (x, y, z, dir) thành (density, colour); được render bằng ray casting |
| Positional encoding | "Fourier feature" | Encode mỗi coordinate thành sin/cos ở nhiều tần số để khắc phục thiên hướng tần số thấp của MLP |
| Volumetric rendering | "Ray integration" | Kết hợp các sample dọc theo một ray thành một pixel duy nhất bằng transmittance và alpha |
| Instant-NGP | "NeRF dùng hash-grid" | Thay thế coordinate MLP của NeRF bằng một hash grid đa độ phân giải; nhanh hơn 100-1000 lần |
| 3D Gaussian splatting | "Hàng triệu Gaussian" | Scene = tập hợp các Gaussian 3D; render real time, train trong vài phút |
| SDF | "Signed distance field" | Hàm trả về khoảng cách có dấu đến surface gần nhất; một biểu diễn implicit khác |

## Đọc thêm

- [PointNet (Qi và cộng sự, 2017)](https://arxiv.org/abs/1612.00593), bộ classifier permutation-invariant
- [NeRF (Mildenhall và cộng sự, 2020)](https://arxiv.org/abs/2003.08934), bài báo biến việc tái tạo 3D từ ảnh thành một bài toán neural network
- [Instant-NGP (Müller và cộng sự, 2022)](https://arxiv.org/abs/2201.05989), hash grid, tăng tốc 1000 lần
- [3D Gaussian Splatting (Kerbl và cộng sự, 2023)](https://arxiv.org/abs/2308.04079), kiến trúc đã thay thế NeRF trong production
