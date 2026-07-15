# Video Understanding, Mô hình hóa Thời gian (Temporal Modeling)

> Một video là một chuỗi ảnh cộng với các quy luật vật lý kết nối chúng lại. Mọi video model đều xử lý thời gian theo một trong ba cách: coi nó như một trục bổ sung (3D conv), một chuỗi để attend qua (transformer), hoặc một đặc trưng chỉ cần trích xuất một lần rồi pool lại (2D+pool).

**Loại:** Learn + Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 4 Lesson 03 (CNNs), Phase 4 Lesson 04 (Image Classification)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Phân biệt ba hướng tiếp cận chính trong video modelling (2D+pool, 3D conv, spatio-temporal transformer) và dự đoán được đánh đổi giữa chi phí tính toán và độ chính xác của từng hướng
- Cài đặt frame sampling, temporal pooling, và một baseline classifier kiểu 2D+pool bằng PyTorch
- Giải thích được vì sao các kernel 3D "inflated" của I3D lại transfer tốt từ trọng số ImageNet, và một conv factorised (2+1)D khác biệt ở điểm nào
- Đọc hiểu các dataset và metric chuẩn cho action recognition: Kinetics-400/600, UCF101, Something-Something V2; độ chính xác top-1 ở cấp clip và cấp video

## Vấn đề

Một video 30 giây với 30 fps là 900 ảnh. Nếu làm một cách ngây thơ, video classification chính là image classification chạy 900 lần rồi tổng hợp lại theo một cách nào đó. Cách này hoạt động tốt khi hành động hiện diện rõ ràng ở gần như mọi frame (thể thao, nấu ăn, video tập thể dục), nhưng lại thất bại nặng khi hành động được định nghĩa bởi chính chuyển động: "đẩy một vật từ trái sang phải" trông giống hệt hai vật đứng yên ở mỗi frame riêng lẻ.

Câu hỏi cốt lõi cho mọi kiến trúc video là: cấu trúc thời gian được mô hình hóa khi nào và như thế nào? Câu trả lời này chi phối mọi thứ khác, chi phí tính toán, chiến lược pretraining, khả năng tái sử dụng trọng số ImageNet, dataset nào model được huấn luyện trên đó.

Bài học này cố tình ngắn hơn các bài học về ảnh tĩnh. Phần cơ chế xử lý ảnh cốt lõi đã có sẵn từ trước, và việc hiểu video chủ yếu xoay quanh câu chuyện thời gian: sampling, modelling, và aggregating.

## Khái niệm

### Ba họ kiến trúc chính

```mermaid
flowchart LR
    V["Video clip<br/>(T frames)"] --> A1["2D + pool<br/>run 2D CNN per frame,<br/>average over time"]
    V --> A2["3D conv<br/>convolve over<br/>T x H x W"]
    V --> A3["Spatio-temporal<br/>transformer<br/>attention over<br/>(t, h, w) tokens"]

    A1 --> C["Logits"]
    A2 --> C
    A3 --> C

    style A1 fill:#dbeafe,stroke:#2563eb
    style A2 fill:#fef3c7,stroke:#d97706
    style A3 fill:#dcfce7,stroke:#16a34a
```

### 2D + pool

Lấy một 2D CNN (ResNet, EfficientNet, ViT). Chạy nó độc lập trên từng frame được sample. Lấy trung bình (hoặc max-pool, hoặc attention-pool) các embedding của từng frame. Đưa vector đã pool vào một classifier.

Ưu điểm:
- Pretraining trên ImageNet transfer trực tiếp được.
- Đơn giản nhất để cài đặt.
- Rẻ: chi phí bằng T frame nhân với chi phí inference của một ảnh đơn.

Nhược điểm:
- Không thể mô hình hóa chuyển động. Hành động = tổng hợp của các "vẻ ngoài" (appearance).
- Temporal pooling là order-invariant (bất biến theo thứ tự); "mở cửa" và "đóng cửa" trông giống hệt nhau.

Khi nào dùng: các tác vụ phụ thuộc chủ yếu vào appearance, transfer learning trên các video dataset nhỏ, làm baseline ban đầu.

### 3D convolutions

Thay các kernel 2D (H, W) bằng kernel 3D (T, H, W). Mạng thực hiện convolution trên cả không gian lẫn thời gian. Các họ đời đầu: C3D, I3D, SlowFast.

Mẹo của I3D: lấy một model 2D pretrained trên ImageNet, "inflate" (thổi phồng) mỗi kernel 2D bằng cách copy nó dọc theo một trục thời gian mới. Một conv 2D 3x3 trở thành một conv 3D 3x3x3. Cách này cho model 3D một bộ trọng số pretrained mạnh thay vì phải train từ đầu.

Ưu điểm:
- Mô hình hóa chuyển động trực tiếp.
- I3D inflation cho transfer learning "miễn phí".

Nhược điểm:
- Nhiều hơn T/8 lần FLOPs so với phiên bản 2D tương ứng (với temporal kernel kích thước 3 xếp chồng 3 lần).
- Kernel thời gian nhỏ; chuyển động tầm xa cần một kiến trúc pyramid hoặc dual-stream.

Khi nào dùng: action recognition khi chuyển động chính là tín hiệu (Something-Something V2, Kinetics với các class nặng về chuyển động).

### Spatio-temporal transformer

Token hóa video thành một lưới các patch không gian-thời gian rồi attend qua tất cả chúng. TimeSformer, ViViT, Video Swin, VideoMAE.

Các kiểu attention pattern quan trọng:
- **Joint** — một attention lớn duy nhất trên toàn bộ (t, h, w). Chi phí bậc hai theo `T*H*W`; rất tốn kém.
- **Divided** — hai lượt attention mỗi block: một trên trục thời gian, một trên trục không gian. Scale gần như tuyến tính.
- **Factorised** — attention thời gian xen kẽ với attention không gian giữa các block.

Ưu điểm:
- Đạt độ chính xác SOTA trên mọi benchmark lớn.
- Transfer được từ các image transformer (ViT) qua patch inflation.
- Hỗ trợ video ngữ cảnh dài nhờ sparse attention.

Nhược điểm:
- Ngốn tài nguyên tính toán.
- Cần chọn attention pattern cẩn thận, nếu không runtime sẽ phình to.

Khi nào dùng: dataset lớn, video understanding độ trung thực cao, các tác vụ video+text đa phương thức.

### Frame sampling

Một clip 10 giây với 30 fps là 300 frame; đưa cả 300 frame vào bất kỳ model nào cũng lãng phí. Các chiến lược chuẩn:

- **Uniform sampling** — chọn T frame trải đều trên toàn clip. Mặc định cho 2D+pool.
- **Dense sampling** — một cửa sổ T frame liên tiếp được chọn ngẫu nhiên. Phổ biến với 3D conv vì chuyển động cần các frame liền kề.
- **Multi-clip** — sample nhiều cửa sổ T frame từ cùng một video, phân loại từng cửa sổ, lấy trung bình dự đoán ở test time.

T thường là 8, 16, 32, hoặc 64. T càng cao thì tín hiệu thời gian càng nhiều, nhưng chi phí tính toán cũng càng lớn.

### Đánh giá (Evaluation)

Có hai cấp độ:
- **Clip-level accuracy** — model chỉ nhìn thấy một clip T frame, báo cáo top-k.
- **Video-level accuracy** — lấy trung bình các dự đoán clip-level trên nhiều clip mỗi video; cao hơn và ổn định hơn.

Luôn báo cáo cả hai. Một model đạt 78% clip / 82% video đang phụ thuộc nhiều vào việc lấy trung bình ở test time; một model đạt 80% / 81% thì mạnh mẽ hơn trên từng clip riêng lẻ.

### Các dataset bạn sẽ gặp

- **Kinetics-400 / 600 / 700** — dataset action đa dụng. 400 nghìn clip; URL YouTube (nhiều link giờ đã chết).
- **Something-Something V2** — các hành động được định nghĩa bởi chuyển động ("di chuyển X từ trái sang phải"). Không thể giải quyết được bằng 2D+pool.
- **UCF-101**, **HMDB-51** — cũ hơn, nhỏ hơn, nhưng vẫn được báo cáo trong nghiên cứu.
- **AVA** — action *localisation* trong cả không gian lẫn thời gian; khó hơn classification.

## Xây dựng nó (Build It)

### Bước 1: Frame sampler

Các sampler kiểu uniform và dense hoạt động trên một danh sách frame (hoặc một video tensor).

```python
import numpy as np

def sample_uniform(num_frames_total, T):
    if num_frames_total <= T:
        return list(range(num_frames_total)) + [num_frames_total - 1] * (T - num_frames_total)
    step = num_frames_total / T
    return [int(i * step) for i in range(T)]


def sample_dense(num_frames_total, T, rng=None):
    rng = rng or np.random.default_rng()
    if num_frames_total <= T:
        return list(range(num_frames_total)) + [num_frames_total - 1] * (T - num_frames_total)
    start = int(rng.integers(0, num_frames_total - T + 1))
    return list(range(start, start + T))
```

Cả hai hàm đều trả về `T` chỉ số (index) mà bạn dùng để cắt lấy phần tương ứng trong video tensor.

### Bước 2: Baseline 2D+pool

Chạy một ResNet-18 2D trên từng frame, average-pool các đặc trưng, rồi phân loại.

```python
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class FramePool(nn.Module):
    def __init__(self, num_classes=400, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.features = nn.Sequential(*(list(backbone.children())[:-1]))  # global avg pool kept
        self.head = nn.Linear(512, num_classes)

    def forward(self, x):
        # x: (N, T, 3, H, W)
        N, T = x.shape[:2]
        x = x.view(N * T, *x.shape[2:])
        feats = self.features(x).view(N, T, -1)
        pooled = feats.mean(dim=1)
        return self.head(pooled)

model = FramePool(num_classes=10)
x = torch.randn(2, 8, 3, 224, 224)
print(f"output: {model(x).shape}")
print(f"params: {sum(p.numel() for p in model.parameters()):,}")
```

Mười một triệu tham số, pretrained trên ImageNet, chạy theo từng frame, lấy trung bình, phân loại. Baseline này thường chỉ kém các model 3D "chính hiệu" khoảng 5-10 điểm trên các tác vụ nặng về appearance, đôi khi còn tốt hơn, vì nó tái sử dụng được một backbone ImageNet mạnh hơn.

### Bước 3: Một conv 3D inflated kiểu I3D

Biến một conv 2D đơn thành conv 3D bằng cách lặp lại trọng số dọc theo một trục thời gian mới.

```python
def inflate_2d_to_3d(conv2d, time_kernel=3):
    out_c, in_c, kh, kw = conv2d.weight.shape
    weight_3d = conv2d.weight.data.unsqueeze(2)  # (out, in, 1, kh, kw)
    weight_3d = weight_3d.repeat(1, 1, time_kernel, 1, 1) / time_kernel
    conv3d = nn.Conv3d(in_c, out_c, kernel_size=(time_kernel, kh, kw),
                        padding=(time_kernel // 2, conv2d.padding[0], conv2d.padding[1]),
                        stride=(1, conv2d.stride[0], conv2d.stride[1]),
                        bias=False)
    conv3d.weight.data = weight_3d
    return conv3d

conv2d = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
conv3d = inflate_2d_to_3d(conv2d, time_kernel=3)
print(f"2D weight shape:  {tuple(conv2d.weight.shape)}")
print(f"3D weight shape:  {tuple(conv3d.weight.shape)}")
x = torch.randn(1, 3, 8, 56, 56)
print(f"3D output shape:  {tuple(conv3d(x).shape)}")
```

Phép chia cho `time_kernel` giúp giữ độ lớn của activation gần như không đổi, điều này quan trọng để không phá vỡ các thống kê batch-norm ngay ở lượt chạy đầu tiên.

### Bước 4: Conv (2+1)D factorised

Tách một conv 3D thành một conv 2D (không gian) và một conv 1D (thời gian). Cùng receptive field, ít tham số hơn, và độ chính xác tốt hơn trên một số benchmark.

```python
class Conv2Plus1D(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3):
        super().__init__()
        mid_c = (in_c * out_c * kernel_size * kernel_size * kernel_size) \
                // (in_c * kernel_size * kernel_size + out_c * kernel_size)
        self.spatial = nn.Conv3d(in_c, mid_c, kernel_size=(1, kernel_size, kernel_size),
                                 padding=(0, kernel_size // 2, kernel_size // 2), bias=False)
        self.bn = nn.BatchNorm3d(mid_c)
        self.act = nn.ReLU(inplace=True)
        self.temporal = nn.Conv3d(mid_c, out_c, kernel_size=(kernel_size, 1, 1),
                                  padding=(kernel_size // 2, 0, 0), bias=False)

    def forward(self, x):
        return self.temporal(self.act(self.bn(self.spatial(x))))

c = Conv2Plus1D(3, 64)
x = torch.randn(1, 3, 8, 56, 56)
print(f"(2+1)D output: {tuple(c(x).shape)}")
```

Một mạng R(2+1)D hoàn chỉnh về cơ bản giống hệt một ResNet-18, chỉ khác là mỗi conv 3x3 được thay bằng `Conv2Plus1D`.

## Dùng nó (Use It)

Hai thư viện bao phủ hầu hết công việc video trong production:

- `torchvision.models.video` — R(2+1)D, MViT, Swin3D với trọng số pretrained trên Kinetics. Cùng API như các model ảnh.
- `pytorchvideo` (Meta) — model zoo, data loader cho Kinetics / SSv2 / AVA, các transform chuẩn.

Với các model Vision-Language cho video (video captioning, video QA), dùng `transformers` (`VideoMAE`, `VideoLLaMA`, `InternVideo`).

## Vận dụng nó (Ship It)

Bài học này tạo ra:

- `outputs/prompt-video-architecture-picker.md` — một prompt giúp chọn giữa 2D+pool / I3D / (2+1)D / transformer dựa trên mức độ appearance-vs-motion, kích thước dataset, và ngân sách tính toán.
- `outputs/skill-frame-sampler-auditor.md` — một skill kiểm tra sampler của một video pipeline và phát hiện các lỗi thường gặp: lệch chỉ số off-by-one, sampling không đều khi `num_frames < T`, thiếu crop giữ tỷ lệ khung hình, v.v.

## Bài tập

1. **(Dễ)** Tính FLOPs (xấp xỉ) cho FramePool với T=8 so với một 3D ResNet kiểu I3D cũng với T=8. Giải thích vì sao 2D+pool rẻ hơn 3-5 lần.
2. **(Trung bình)** Tạo một video dataset tổng hợp: các quả bóng di chuyển ngẫu nhiên theo các hướng ngẫu nhiên, gán nhãn theo hướng chuyển động ("trái-sang-phải", "phải-sang-trái", "chéo lên"). Huấn luyện FramePool trên dataset này. Chứng minh rằng nó chỉ đạt độ chính xác gần mức đoán ngẫu nhiên (near-chance), cho thấy chỉ dựa vào appearance là không đủ cho các tác vụ về chuyển động.
3. **(Khó)** Xây dựng một R(2+1)D-18 bằng cách thay mọi Conv2d trong một ResNet-18 bằng `Conv2Plus1D`. Inflate trọng số của conv đầu tiên từ một ResNet-18 pretrained trên ImageNet. Huấn luyện trên video dataset ở bài tập 2 và đạt kết quả tốt hơn FramePool.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| 2D + pool | "Per-frame classifier" | Chạy một 2D CNN trên từng frame được sample, average-pool các đặc trưng theo thời gian, rồi phân loại |
| 3D convolution | "Spatio-temporal kernel" | Kernel thực hiện convolution trên (T, H, W); mô hình hóa chuyển động một cách tự nhiên |
| Inflation | "Nâng trọng số 2D lên 3D" | Khởi tạo trọng số conv 3D bằng cách lặp lại trọng số của một conv 2D dọc theo trục thời gian mới, sau đó chia cho kernel_T để giữ nguyên scale của activation |
| (2+1)D | "Conv factorised" | Tách 3D thành 2D không gian + 1D thời gian; ít tham số hơn, có thêm phi tuyến ở giữa |
| Divided attention | "Time then space" | Block transformer với hai lượt attention mỗi layer: một trên các token cùng frame, một trên các token cùng vị trí |
| Clip | "Cửa sổ T frame" | Một đoạn con gồm T frame được sample; đơn vị mà một video model tiêu thụ |
| Clip vs video accuracy | "Hai cách đánh giá" | Clip = một mẫu mỗi video, video = lấy trung bình trên nhiều clip được sample |
| Kinetics | "ImageNet của video" | 400-700 class hành động, hơn 300 nghìn clip YouTube, corpus pretraining chuẩn cho video |

## Đọc thêm

- [I3D: Quo Vadis, Action Recognition (Carreira & Zisserman, 2017)](https://arxiv.org/abs/1705.07750) — giới thiệu inflation và dataset Kinetics
- [R(2+1)D: A Closer Look at Spatiotemporal Convolutions (Tran et al., 2018)](https://arxiv.org/abs/1711.11248) — conv factorised, vẫn là một baseline mạnh
- [TimeSformer: Is Space-Time Attention All You Need? (Bertasius et al., 2021)](https://arxiv.org/abs/2102.05095) — video transformer mạnh đầu tiên
- [VideoMAE (Tong et al., 2022)](https://arxiv.org/abs/2203.12602) — masked autoencoder pretraining cho video; công thức pretraining chủ đạo hiện nay
