# Ước lượng Depth & Geometry từ ảnh đơn (Monocular)

> Depth map là một ảnh một kênh, trong đó mỗi pixel là khoảng cách từ camera. Dự đoán nó từ một khung hình RGB duy nhất từng là điều bất khả thi nếu không có stereo hoặc LiDAR. Đến năm 2026, một ViT encoder bị đóng băng (frozen) kết hợp với một head nhẹ đã có thể đạt độ chính xác chỉ sai lệch vài phần trăm so với ground truth.

**Loại:** Build + Use
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 4 Lesson 14 (ViT), Phase 4 Lesson 17 (Self-Supervised Vision), Phase 4 Lesson 07 (U-Net)
**Thời lượng:** ~60 phút

## Mục tiêu học tập

- Phân biệt relative depth và metric depth, xác định mỗi production model (MiDaS, Marigold, Depth Anything V3, ZoeDepth) đang giải quyết loại nào
- Sử dụng Depth Anything V3 (backbone DINOv2) để dự đoán depth cho các ảnh đơn bất kỳ, không cần calibration
- Giải thích tại sao monocular depth lại hoạt động được chỉ từ một ảnh duy nhất (perspective cues, texture gradient, learned priors) và những gì nó không thể khôi phục được (absolute scale, hình học bị che khuất)
- Nâng các detection 2D lên thành điểm 3D bằng depth map và camera intrinsics của mô hình pinhole

## Vấn đề

Depth là trục còn thiếu trong computer vision 2D. Với ảnh RGB, bạn biết vật thể xuất hiện ở đâu trên mặt phẳng ảnh, nhưng không biết chúng ở xa bao nhiêu. Các cảm biến depth (stereo rig, LiDAR, time-of-flight) giải quyết trực tiếp vấn đề này, nhưng lại đắt tiền, dễ hỏng, và giới hạn về tầm hoạt động.

Monocular depth estimation, tức là dự đoán depth từ một khung hình RGB duy nhất, từng chỉ cho ra kết quả mờ nhạt và không đáng tin cậy. Đến năm 2026, các encoder pretrained cỡ lớn đã thay đổi điều đó: Depth Anything V3 dùng backbone DINOv2 bị đóng băng và tạo ra các depth map tổng quát hóa tốt trên nhiều domain, từ trong nhà, ngoài trời, y tế, đến ảnh vệ tinh. Marigold định hình lại bài toán depth như một bài toán conditional diffusion. ZoeDepth thì hồi quy trực tiếp ra khoảng cách metric thực.

Depth cũng chính là cầu nối giữa detection 2D và hiểu biết 3D: nhân các pixel của một bounding box đã detect với depth, bạn sẽ nâng đối tượng 2D đó lên thành một point cloud 3D. Đây chính là cốt lõi của mọi hệ thống occlusion trong AR, mọi pipeline tránh vật cản, và mọi con robot "nhặt cái cốc lên".

## Khái niệm

### Relative depth và metric depth

- **Relative depth** (depth tương đối) - các giá trị `z` được sắp xếp thứ tự nhưng không có đơn vị thực tế. "Pixel A gần hơn pixel B, nhưng tỷ lệ khoảng cách không được neo theo mét."
- **Metric depth** (depth tuyệt đối/theo đơn vị đo) - khoảng cách tuyệt đối tính bằng mét từ camera. Đòi hỏi model phải học được mối quan hệ thống kê giữa các cue trong ảnh và khoảng cách thực tế.

MiDaS và Depth Anything V3 tạo ra relative depth. Marigold cũng tạo ra relative depth. ZoeDepth, UniDepth, và Metric3D tạo ra metric depth. Các metric model nhạy cảm với camera intrinsics; các relative model thì không.

### Mẫu hình encoder-decoder

```mermaid
flowchart LR
    IMG["Image (H x W x 3)"] --> ENC["Frozen ViT encoder<br/>(DINOv2 / DINOv3)"]
    ENC --> FEATS["Dense features<br/>(H/14, W/14, d)"]
    FEATS --> DEC["Depth decoder<br/>(conv upsampler,<br/>DPT-style)"]
    DEC --> DEPTH["Depth map<br/>(H, W, 1)"]

    style ENC fill:#dbeafe,stroke:#2563eb
    style DEC fill:#fef3c7,stroke:#d97706
    style DEPTH fill:#dcfce7,stroke:#16a34a
```

Depth Anything V3 đóng băng encoder và chỉ train phần decoder kiểu DPT. Encoder cung cấp các feature phong phú; decoder sẽ nội suy chúng trở lại độ phân giải ảnh gốc và hồi quy ra depth.

### Tại sao một ảnh đơn lại tạo ra được depth

Một ảnh 2D chứa nhiều monocular cue có tương quan với depth:

- **Perspective (phối cảnh)** - các đường thẳng song song trong không gian 3D sẽ hội tụ khi chiếu lên mặt phẳng 2D.
- **Texture gradient (độ dốc texture)** - các bề mặt ở xa có texture nhỏ hơn và dày đặc hơn.
- **Occlusion order (thứ tự che khuất)** - vật thể gần hơn sẽ che khuất vật thể xa hơn.
- **Size constancy (tính bất biến về kích thước)** - các vật thể quen thuộc (xe hơi, con người) cho biết tỷ lệ xấp xỉ.
- **Atmospheric perspective (phối cảnh khí quyển)** - vật thể ở xa trông mờ ảo và ngả xanh hơn trong các cảnh ngoài trời.

Một ViT được train trên hàng tỷ ảnh sẽ nội hóa (internalise) các cue này. Với đủ dữ liệu và một backbone đủ mạnh, monocular depth đạt độ chính xác hợp lý mà không cần bất kỳ supervision 3D tường minh nào.

### Những gì monocular depth không thể làm được

- **Absolute metric scale** nếu không có intrinsics hoặc một vật thể đã biết kích thước trong cảnh. Network có thể dự đoán "cái cốc xa gấp đôi cái muỗng" mà không biết cái cốc đó cách 1 m hay 10 m.
- **Occluded geometry (hình học bị che khuất)** - mặt sau của một chiếc ghế không được nhìn thấy nên không thể suy luận đáng tin cậy.
- **Bề mặt hoàn toàn không có texture / phản chiếu** - gương, kính, tường đồng nhất. Network vẫn báo ra một giá trị depth trông hợp lý nhưng sai.

### Depth Anything V3 năm 2026

- DINOv2 ViT-L/14 nguyên bản làm encoder (bị đóng băng).
- Decoder kiểu DPT.
- Được train trên các cặp ảnh đã biết pose từ nhiều nguồn đa dạng (không cần supervision depth tường minh, chỉ cần photometric consistency).
- Dự đoán hình học nhất quán về mặt không gian từ **một số lượng bất kỳ các input hình ảnh, có hoặc không có camera pose đã biết**.
- SOTA trên các bài toán monocular depth, any-view geometry, visual rendering, và camera pose estimation.

Đây là model "cắm vào là chạy" nên gọi khi bạn cần depth vào năm 2026.

### Marigold - diffusion cho bài toán depth

Marigold (Ke và cộng sự, CVPR 2024) định hình lại depth estimation như một bài toán conditional image-to-image diffusion. Điều kiện (conditioning): ảnh RGB. Mục tiêu: depth map. Sử dụng một Stable Diffusion 2 U-Net đã pretrain làm backbone. Depth map đầu ra sắc nét bất thường ở các biên vật thể. Đánh đổi: inference chậm hơn so với các feed-forward model (10-50 bước denoising).

### Intrinsics và mô hình camera pinhole

Để nâng một pixel `(u, v)` với depth `d` lên thành một điểm 3D `(X, Y, Z)` trong hệ tọa độ camera:

```
fx, fy, cx, cy = camera intrinsics
X = (u - cx) * d / fx
Y = (v - cy) * d / fy
Z = d
```

Intrinsics có thể lấy từ metadata EXIF, một calibration pattern, hoặc một bộ ước lượng monocular intrinsics (Perspective Fields, UniDepth). Không có intrinsics, bạn vẫn có thể render một point cloud bằng cách giả định FOV 60-70 độ và principal point ở độ phân giải vừa phải, dùng được để hình dung (visualisation) nhưng không dùng để đo đạc chính xác.

### Đánh giá

Hai metric chuẩn:

- **AbsRel** (absolute relative error): `mean(|d_pred - d_gt| / d_gt)`. Càng thấp càng tốt. 0.05-0.1 với các production model.
- **delta < 1.25** (threshold accuracy): tỷ lệ pixel mà `max(d_pred/d_gt, d_gt/d_pred) < 1.25`. Càng cao càng tốt. 0.9+ với các model SOTA.

Với relative depth (Depth Anything V3, MiDaS), việc đánh giá dùng các phiên bản bất biến theo scale và shift (scale-and-shift invariant) của cả hai metric trên.

## Build It

### Bước 1: Các metric đánh giá depth

```python
import torch

def abs_rel_error(pred, target, mask=None):
    if mask is not None:
        pred = pred[mask]
        target = target[mask]
    return (torch.abs(pred - target) / target.clamp(min=1e-6)).mean().item()


def delta_accuracy(pred, target, threshold=1.25, mask=None):
    if mask is not None:
        pred = pred[mask]
        target = target[mask]
    ratio = torch.maximum(pred / target.clamp(min=1e-6), target / pred.clamp(min=1e-6))
    return (ratio < threshold).float().mean().item()
```

Luôn mask các pixel depth không hợp lệ (bằng 0, NaN, bị bão hòa) trước khi đánh giá.

### Bước 2: Căn chỉnh scale và shift

Với các relative-depth model, hãy căn chỉnh prediction với ground truth trước khi tính metric. Fit bình phương tối thiểu (least-squares) theo `a * pred + b = target`:

```python
def align_scale_shift(pred, target, mask=None):
    if mask is not None:
        p = pred[mask]
        t = target[mask]
    else:
        p = pred.flatten()
        t = target.flatten()
    A = torch.stack([p, torch.ones_like(p)], dim=1)
    coeffs, *_ = torch.linalg.lstsq(A, t.unsqueeze(-1))
    a, b = coeffs[:2, 0]
    return a * pred + b
```

Chạy `align_scale_shift` trước `abs_rel_error` khi đánh giá MiDaS / Depth Anything.

### Bước 3: Nâng depth lên thành point cloud

```python
import numpy as np

def depth_to_point_cloud(depth, intrinsics):
    H, W = depth.shape
    fx, fy, cx, cy = intrinsics
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x, y, z], axis=-1)


depth = np.random.uniform(0.5, 4.0, (240, 320))
intr = (320.0, 320.0, 160.0, 120.0)
pc = depth_to_point_cloud(depth, intr)
print(f"point cloud shape: {pc.shape}  (H, W, 3)")
```

Chỉ một hàm duy nhất dùng cho mọi ứng dụng cần nâng lên 3D. Xuất point cloud ra file `.ply` và mở bằng MeshLab hoặc CloudCompare.

### Bước 4: Smoke test với một cảnh depth tổng hợp

```python
def synthetic_depth(size=96):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    # Floor: linear gradient from near (top) to far (bottom)
    depth = 1.0 + (yy / size) * 4.0
    # Box in the middle: closer
    mask = (np.abs(xx - size / 2) < size / 6) & (np.abs(yy - size * 0.6) < size / 6)
    depth[mask] = 2.0
    return depth.astype(np.float32)


gt = torch.from_numpy(synthetic_depth(96))
pred = gt + 0.3 * torch.randn_like(gt)  # simulated prediction
aligned = align_scale_shift(pred, gt)
print(f"before align  absRel = {abs_rel_error(pred, gt):.3f}")
print(f"after align   absRel = {abs_rel_error(aligned, gt):.3f}")
```

### Bước 5: Cách dùng Depth Anything V3 (tham khảo)

```python
import torch
from transformers import pipeline
from PIL import Image

pipe = pipeline(task="depth-estimation", model="LiheYoung/depth-anything-v2-large")

image = Image.open("street.jpg").convert("RGB")
out = pipe(image)
depth_np = np.array(out["depth"])
```

Chỉ ba dòng. `out["depth"]` là một ảnh grayscale kiểu PIL; chuyển sang numpy để tính toán. Với riêng Depth Anything V3, chỉ cần đổi model id ngay khi nó phát hành, API không đổi.

## Use It

- **Depth Anything V3** (Meta AI / ByteDance, 2024-2026) - lựa chọn mặc định cho relative depth. Model backbone ViT-large nhanh nhất đang chạy production.
- **Marigold** (ETH, 2024) - chất lượng hình ảnh cao nhất, nhưng inference chậm.
- **UniDepth** (ETH, 2024) - metric depth kèm ước lượng camera intrinsics.
- **ZoeDepth** (Intel, 2023) - metric depth; cũ hơn nhưng vẫn đáng tin cậy.
- **MiDaS v3.1** - đã cũ nhưng ổn định; là baseline tốt để so sánh.

Mẫu hình tích hợp điển hình:

1. Khung hình RGB đến.
2. Depth model tạo ra depth map.
3. Detector tạo ra các bounding box.
4. Nâng centroid của box qua depth lên thành 3D; hợp nhất với point cloud nếu có.
5. Downstream: occlusion trong AR, path planning, ước lượng kích thước vật thể, thay thế cho stereo.

Để dùng real-time, Depth Anything V2 Small (đã quantise INT8) đạt khoảng 30 fps trên một GPU tiêu dùng ở độ phân giải 518x518.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-depth-model-picker.md` - chọn giữa Depth Anything V3, Marigold, UniDepth, MiDaS dựa trên độ trễ, nhu cầu metric-vs-relative, và loại cảnh.
- `outputs/skill-depth-to-pointcloud.md` - một skill dựng point cloud từ depth map, xử lý intrinsics đúng cách và xuất ra `.ply`.

## Bài tập

1. **(Dễ)** Chạy Depth Anything V2 trên 10 ảnh bàn làm việc của bạn. Lưu depth thành các ảnh PNG grayscale và kiểm tra. Xác định một vật thể có depth dự đoán sai và giải thích tại sao các monocular cue lại thất bại.
2. **(Trung bình)** Với RGB + depth từ Depth Anything V2, nâng lên thành point cloud và render bằng `open3d`. So sánh hai cảnh (trong nhà / ngoài trời) và ghi nhận cảnh nào trông đáng tin hơn.
3. **(Khó)** Lấy năm cặp ảnh chỉ khác nhau ở vị trí của một vật thể đã biết (ví dụ: chai nước được di chuyển gần hơn 30 cm). Dùng UniDepth để dự đoán metric depth trên cả hai ảnh. Báo cáo độ lệch khoảng cách dự đoán so với 30 cm thực tế.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Monocular depth | "Depth từ một ảnh duy nhất" | Ước lượng depth từ một khung hình RGB duy nhất, không cần stereo hay LiDAR |
| Relative depth | "Depth được sắp thứ tự" | Các giá trị z được sắp thứ tự nhưng không có đơn vị thực tế |
| Metric depth | "Khoảng cách tuyệt đối" | Depth tính bằng mét; đòi hỏi calibration hoặc một model được train với metric supervision |
| AbsRel | "Sai số tương đối tuyệt đối" | Trung bình của \|d_pred - d_gt\| / d_gt; metric depth chuẩn |
| Delta accuracy | "delta < 1.25" | Tỷ lệ pixel có prediction nằm trong phạm vi 25% so với ground truth |
| Pinhole camera | "fx, fy, cx, cy" | Mô hình camera dùng để nâng (u, v, d) lên thành (X, Y, Z) |
| DPT | "Dense Prediction Transformer" | Decoder dựa trên conv, dùng trên các frozen ViT encoder để dự đoán depth |
| DINOv2 backbone | "Lý do nó hoạt động được" | Các feature self-supervised tổng quát hóa tốt trên nhiều domain mà không cần depth label |

## Đọc thêm

- [Depth Anything V3 paper page](https://depth-anything.github.io/) - SOTA monocular depth với encoder DINOv2
- [Marigold (Ke và cộng sự, CVPR 2024)](https://marigoldmonodepth.github.io/) - ước lượng depth dựa trên diffusion
- [UniDepth (Piccinelli và cộng sự, 2024)](https://arxiv.org/abs/2403.18913) - metric depth kèm intrinsics
- [MiDaS v3.1 (Intel ISL)](https://github.com/isl-org/MiDaS) - baseline relative-depth kinh điển
- [DINOv3 blog post (Meta)](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) - dòng encoder giúp nâng cao độ chính xác depth
