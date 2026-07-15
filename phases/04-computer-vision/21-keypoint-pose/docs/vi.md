# Keypoint Detection & Pose Estimation

> Một pose là một tập các keypoint có thứ tự. Một keypoint detector là một heatmap regressor. Mọi thứ còn lại chỉ là việc sổ sách (bookkeeping).

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 4 Lesson 06 (Detection), Phase 4 Lesson 07 (U-Net)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Phân biệt pose estimation kiểu top-down và bottom-up, biết khi nào dùng loại nào
- Hồi quy (regress) heatmap cho K keypoint với target dạng Gaussian cho từng keypoint, và trích xuất tọa độ keypoint tại thời điểm inference
- Giải thích Part Affinity Fields (PAF) và cách các pipeline bottom-up liên kết (associate) các keypoint thành từng instance
- Sử dụng MediaPipe Pose hoặc MMPose cho keypoint estimation trong production, và hiểu định dạng output của chúng

## Vấn đề đặt ra

Các bài toán keypoint ẩn mình dưới nhiều cái tên khác nhau: pose người (17 khớp cơ thể), face landmark (68 hoặc 478 điểm), tay (21 điểm), pose động vật, pose vật thể trong robot học, landmark giải phẫu y tế. Tất cả đều có chung một cấu trúc: phát hiện K điểm rời rạc trên một vật thể và xuất ra tọa độ (x, y) của chúng.

Pose estimation là nền tảng của motion capture, ứng dụng fitness, phân tích thể thao, điều khiển bằng cử chỉ (gesture control), animation, thử đồ AR (AR try-on) và cầm nắm bằng robot. Trường hợp 2D đã chín muồi; pose 3D (ước lượng vị trí khớp trong hệ tọa độ thế giới thực từ một camera duy nhất) vẫn là ranh giới nghiên cứu hiện nay.

Câu hỏi kỹ thuật cốt lõi nằm ở quy mô (scale). Pose cho một người trong một ảnh đơn là bài toán 20ms. Pose cho nhiều người trong đám đông ở 30 fps là một bài toán hoàn toàn khác, đòi hỏi kiến trúc khác.

## Khái niệm

### Top-down vs bottom-up

```mermaid
flowchart LR
    subgraph TD["Top-down pipeline"]
        A1["Detect person boxes"] --> A2["Crop each box"]
        A2 --> A3["Per-box keypoint model<br/>(HRNet, ViTPose)"]
    end
    subgraph BU["Bottom-up pipeline"]
        B1["One pass over image"] --> B2["All keypoint heatmaps<br/>+ association field"]
        B2 --> B3["Group keypoints into<br/>instances (greedy matching)"]
    end

    style TD fill:#dbeafe,stroke:#2563eb
    style BU fill:#fef3c7,stroke:#d97706
```

- **Top-down**: phát hiện người trước, sau đó chạy một model keypoint riêng cho từng crop. Độ chính xác cao nhất; chi phí tăng tuyến tính theo số người.
- **Bottom-up**: một lượt forward pass duy nhất dự đoán toàn bộ keypoint cùng với association field, rồi nhóm chúng lại. Thời gian xử lý không đổi (constant time) bất kể quy mô đám đông.

Top-down (HRNet, ViTPose) dẫn đầu về độ chính xác; bottom-up (OpenPose, HigherHRNet) dẫn đầu về throughput trong các cảnh đông người.

### Hồi quy heatmap

Thay vì hồi quy trực tiếp `(x, y)`, hãy dự đoán một heatmap kích thước `H x W` cho mỗi keypoint, với một Gaussian blob tập trung tại vị trí thật.

```
target[k, y, x] = exp(-((x - cx_k)^2 + (y - cy_k)^2) / (2 sigma^2))
```

Tại thời điểm inference, argmax của mỗi heatmap chính là vị trí keypoint được dự đoán.

Tại sao heatmap hoạt động tốt hơn hồi quy trực tiếp: cấu trúc không gian của mạng (feature map dạng conv) khớp một cách tự nhiên với output dạng không gian. Target dạng Gaussian cũng có tác dụng chính quy hóa (regularise) - một sai số định vị nhỏ tạo ra một loss nhỏ, chứ không phải bằng 0.

### Định vị sub-pixel

Argmax cho ra tọa độ số nguyên. Để đạt độ chính xác sub-pixel, hãy tinh chỉnh bằng cách khớp một parabol vào điểm argmax và các điểm lân cận, hoặc dùng offset quen thuộc theo hướng `(dx, dy) = 0.25 * (heatmap[y, x+1] - heatmap[y, x-1], ...)`.

### Part Affinity Fields (PAFs)

Đây là mẹo của OpenPose để liên kết (association) trong pipeline bottom-up. Với mỗi cặp keypoint được nối với nhau (ví dụ vai trái tới khuỷu tay trái), dự đoán một field 2 channel mã hóa vector đơn vị trỏ từ điểm này đến điểm kia. Để liên kết một vai với khuỷu tay tương ứng, hãy tích phân PAF dọc theo đường nối các cặp ứng viên; cặp có tích phân cao nhất sẽ được khớp với nhau.

```
For each connection (limb):
  PAF channels: 2 (unit vector x, y)
  Line integral: sum over sample points of (PAF . line_direction)
  Higher integral = stronger match
```

Cách làm này rất tinh tế và mở rộng tốt cho các đám đông với quy mô bất kỳ mà không cần crop theo từng người.

### COCO keypoints

Đây là dataset pose cơ thể chuẩn: 17 keypoint mỗi người, dùng PCK (Percentage of Correct Keypoints) và OKS (Object Keypoint Similarity) làm chỉ số đánh giá. OKS là phiên bản keypoint tương ứng của IoU và chính là chỉ số mà COCO mAP@OKS báo cáo.

### 2D vs 3D

- **Pose 2D**: tọa độ ảnh; đã đạt chất lượng production (MediaPipe, HRNet, ViTPose).
- **Pose 3D**: tọa độ thế giới thực / camera; vẫn còn là hướng nghiên cứu tích cực. Các cách tiếp cận phổ biến:
  - Nâng (lift) dự đoán 2D lên 3D bằng một MLP nhỏ (VideoPose3D).
  - Hồi quy 3D trực tiếp từ ảnh (PyMAF, MHFormer).
  - Thiết lập đa góc nhìn (multi-view, ví dụ CMU Panoptic) để lấy ground truth.

## Xây dựng

### Bước 1: Target heatmap Gaussian

```python
import numpy as np
import torch

def gaussian_heatmap(size, cx, cy, sigma=2.0):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)).astype(np.float32)

hm = gaussian_heatmap(64, 32, 32, sigma=2.0)
print(f"peak: {hm.max():.3f} at ({hm.argmax() % 64}, {hm.argmax() // 64})")
```

Các heatmap theo từng keypoint được xếp chồng theo trục channel sẽ tạo thành tensor target đầy đủ.

### Bước 2: Keypoint head nhỏ (tiny)

Một model theo kiểu U-Net xuất ra K channel heatmap.

```python
import torch.nn as nn
import torch.nn.functional as F

class TinyKeypointNet(nn.Module):
    def __init__(self, num_keypoints=4, base=16):
        super().__init__()
        self.down1 = nn.Sequential(nn.Conv2d(3, base, 3, 2, 1), nn.ReLU(inplace=True))
        self.down2 = nn.Sequential(nn.Conv2d(base, base * 2, 3, 2, 1), nn.ReLU(inplace=True))
        self.mid = nn.Sequential(nn.Conv2d(base * 2, base * 2, 3, 1, 1), nn.ReLU(inplace=True))
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.up2 = nn.ConvTranspose2d(base, num_keypoints, 2, 2)

    def forward(self, x):
        h1 = self.down1(x)
        h2 = self.down2(h1)
        h3 = self.mid(h2)
        u1 = self.up1(h3)
        return self.up2(u1)
```

Input có shape `(N, 3, H, W)`, output có shape `(N, K, H, W)`. Loss là MSE theo từng pixel so với target Gaussian.

### Bước 3: Inference: trích xuất tọa độ keypoint

```python
def heatmap_to_coords(heatmaps):
    """
    heatmaps: (N, K, H, W)
    returns:  (N, K, 2) float coordinates in image pixels
    """
    N, K, H, W = heatmaps.shape
    hm = heatmaps.reshape(N, K, -1)
    idx = hm.argmax(dim=-1)
    ys = (idx // W).float()
    xs = (idx % W).float()
    return torch.stack([xs, ys], dim=-1)

coords = heatmap_to_coords(torch.randn(2, 4, 32, 32))
print(f"coords: {coords.shape}")  # (2, 4, 2)
```

Chỉ mất một dòng ở thời điểm inference. Để tinh chỉnh sub-pixel, hãy nội suy quanh điểm argmax.

### Bước 4: Dataset keypoint tổng hợp

Đơn giản thôi: vẽ bốn điểm trên một canvas trắng và học cách dự đoán chúng.

```python
def make_synthetic_sample(size=64):
    img = np.ones((3, size, size), dtype=np.float32)
    rng = np.random.default_rng()
    kps = rng.integers(8, size - 8, size=(4, 2))
    for cx, cy in kps:
        img[:, cy - 2:cy + 2, cx - 2:cx + 2] = 0.0
    hms = np.stack([gaussian_heatmap(size, cx, cy) for cx, cy in kps])
    return img, hms, kps
```

Bài toán này đủ dễ để một model nhỏ học được chỉ trong một phút.

### Bước 5: Huấn luyện

```python
model = TinyKeypointNet(num_keypoints=4)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)

for step in range(200):
    batch = [make_synthetic_sample() for _ in range(16)]
    imgs = torch.from_numpy(np.stack([b[0] for b in batch]))
    hms = torch.from_numpy(np.stack([b[1] for b in batch]))
    pred = model(imgs)
    # Upsample pred to full resolution
    pred = F.interpolate(pred, size=hms.shape[-2:], mode="bilinear", align_corners=False)
    loss = F.mse_loss(pred, hms)
    opt.zero_grad(); loss.backward(); opt.step()
```

## Ứng dụng

- **MediaPipe Pose**: bộ ước lượng pose production của Google; đi kèm runtime WebGL + mobile với độ trễ dưới 10ms.
- **MMPose** (OpenMMLab): codebase nghiên cứu toàn diện; đầy đủ mọi kiến trúc SOTA kèm pretrained weight.
- **YOLOv8-pose**: pose thời gian thực nhanh nhất cho nhiều người, chỉ với một lượt forward pass duy nhất.
- **transformers HumanDPT / PoseAnything**: các cách tiếp cận vision-language mới hơn cho pose theo kiểu open-vocabulary (bất kỳ vật thể nào, bất kỳ tập keypoint nào).

## Sản phẩm bàn giao

Bài học này tạo ra:

- `outputs/prompt-pose-stack-picker.md` - một prompt giúp chọn giữa MediaPipe / YOLOv8-pose / HRNet / ViTPose dựa trên độ trễ, quy mô đám đông, và nhu cầu 2D hay 3D.
- `outputs/skill-heatmap-to-coords.md` - một skill viết ra routine chuyển đổi heatmap sang tọa độ sub-pixel, được dùng trong mọi model pose production.

## Bài tập

1. **(Dễ)** Huấn luyện model keypoint nhỏ trên dataset tổng hợp 4 điểm. Báo cáo sai số L2 trung bình giữa keypoint dự đoán và keypoint thật sau 200 bước.
2. **(Trung bình)** Thêm tinh chỉnh sub-pixel: từ vị trí argmax, khớp một parabol 1D dọc theo x và y từ các pixel lân cận. Báo cáo mức cải thiện độ chính xác so với argmax số nguyên.
3. **(Khó)** Xây dựng một dataset tổng hợp 2 người, trong đó mỗi ảnh chứa hai instance của mẫu 4 keypoint. Huấn luyện một pipeline bottom-up với PAF để dự đoán keypoint nào thuộc về instance nào, và đánh giá bằng OKS.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Keypoint | "Một landmark" | Một điểm cụ thể, có thứ tự, trên một vật thể (khớp, góc, đặc trưng) |
| Pose | "Bộ khung xương" | Một tập keypoint có thứ tự thuộc về một instance |
| Top-down | "Phát hiện rồi mới pose" | Pipeline hai giai đoạn: person detector + model keypoint theo từng crop; độ chính xác cao nhất |
| Bottom-up | "Pose trước, nhóm sau" | Dự đoán toàn bộ keypoint trong một lượt, rồi nhóm lại; thời gian xử lý không đổi theo quy mô đám đông |
| Heatmap | "Target Gaussian" | Tensor `H x W` cho mỗi keypoint với đỉnh nằm tại vị trí thật; target hồi quy được ưa chuộng |
| PAF | "Part Affinity Field" | Field vector đơn vị 2 channel mã hóa hướng của chi (limb); dùng để nhóm keypoint thành từng instance |
| OKS | "IoU cho keypoint" | Object Keypoint Similarity; chỉ số của COCO dành cho pose |
| HRNet | "High-Resolution Net" | Kiến trúc keypoint top-down thống trị; giữ nguyên feature độ phân giải cao xuyên suốt |

## Đọc thêm

- [OpenPose (Cao et al., 2017)](https://arxiv.org/abs/1812.08008) - bottom-up với PAF; vẫn là bài viết giải thích cách tiếp cận này hay nhất
- [HRNet (Sun et al., 2019)](https://arxiv.org/abs/1902.09212) - kiến trúc tham chiếu cho top-down
- [ViTPose (Xu et al., 2022)](https://arxiv.org/abs/2204.12484) - ViT thuần làm backbone cho pose; hiện là SOTA trên nhiều benchmark
- [MediaPipe Pose](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker) - pose thời gian thực production; stack triển khai nhanh nhất năm 2026
