# Semantic Segmentation — U-Net

> Segmentation là bài toán classification thực hiện trên từng pixel. U-Net giải quyết được điều này bằng cách ghép một encoder downsampling với một decoder upsampling, rồi nối chúng lại với nhau bằng các skip connection.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 4 Lesson 03 (CNNs), Phase 4 Lesson 04 (Image Classification)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Phân biệt semantic, instance và panoptic segmentation, chọn đúng loại task cho từng bài toán cụ thể
- Tự xây dựng một U-Net từ đầu bằng PyTorch với các encoder block, bottleneck, decoder dùng transposed convolution, và các skip connection
- Triển khai pixel-wise cross-entropy, Dice loss, và loss kết hợp (combined loss) hiện đang là lựa chọn mặc định cho segmentation trong y tế và công nghiệp
- Đọc hiểu các chỉ số IoU và Dice theo từng class, chẩn đoán được điểm số kém là do recall của vật thể nhỏ, độ chính xác biên (boundary), hay do mất cân bằng class

## Vấn đề đặt ra

Classification cho ra một nhãn cho mỗi ảnh. Detection cho ra một vài bounding box cho mỗi ảnh. Segmentation cho ra một nhãn cho mỗi pixel. Với input kích thước `H x W`, output là một tensor có shape `H x W` (semantic) hoặc `H x W x N_instances` (instance). Đó là hàng triệu dự đoán cho mỗi ảnh, chứ không phải chỉ một.

Chính cấu trúc của segmentation là lý do nó là nền tảng cho hầu hết các sản phẩm computer vision cần dự đoán dày đặc (dense-prediction): imaging y tế (mask khối u), xe tự lái (đường, làn đường, chướng ngại vật), ảnh vệ tinh (ranh giới công trình, ranh giới mùa vụ), phân tích tài liệu (vùng bố cục), robot học (vùng có thể cầm nắm). Không task nào trong số này có thể giải quyết bằng cách vẽ một bounding box quanh vật thể, chúng cần đúng hình dạng (silhouette) chính xác.

Vấn đề kiến trúc thì dễ phát biểu nhưng không dễ giải quyết: bạn cần mạng vừa nhìn thấy ngữ cảnh toàn cục của ảnh (đây là loại cảnh gì), vừa nhìn thấy chi tiết pixel cục bộ (chính xác pixel nào là đường, pixel nào là vỉa hè) cùng một lúc. Một CNN chuẩn nén thông tin không gian để đạt được ngữ cảnh, và việc này làm mất đi chi tiết. U-Net chính là thiết kế đạt được cả hai.

## Khái niệm

### Semantic vs instance vs panoptic

```mermaid
flowchart LR
    IN["Input image"] --> SEM["Semantic<br/>(pixel → class)"]
    IN --> INS["Instance<br/>(pixel → object id,<br/>only foreground classes)"]
    IN --> PAN["Panoptic<br/>(every pixel → class + id)"]

    style SEM fill:#dbeafe,stroke:#2563eb
    style INS fill:#fef3c7,stroke:#d97706
    style PAN fill:#dcfce7,stroke:#16a34a
```

- **Semantic** nói rằng "pixel này là đường, pixel kia là xe hơi." Hai chiếc xe đứng cạnh nhau sẽ gộp lại thành một khối duy nhất.
- **Instance** nói rằng "pixel này là xe #3, pixel kia là xe #5." Bỏ qua các đối tượng nền ("stuff" = bầu trời, đường, cỏ).
- **Panoptic** hợp nhất cả hai: mọi pixel đều có nhãn class, mọi instance đều có id riêng, cả "stuff" lẫn "things" đều được segment.

Bài học này tập trung vào semantic. Bài tiếp theo (Mask R-CNN) sẽ nói về instance.

### Hình dạng của U-Net

```mermaid
flowchart LR
    subgraph ENC["Encoder (contracting)"]
        E1["64<br/>H x W"] --> E2["128<br/>H/2 x W/2"]
        E2 --> E3["256<br/>H/4 x W/4"]
        E3 --> E4["512<br/>H/8 x W/8"]
    end
    subgraph BOT["Bottleneck"]
        B1["1024<br/>H/16 x W/16"]
    end
    subgraph DEC["Decoder (expanding)"]
        D4["512<br/>H/8 x W/8"] --> D3["256<br/>H/4 x W/4"]
        D3 --> D2["128<br/>H/2 x W/2"]
        D2 --> D1["64<br/>H x W"]
    end
    E4 --> B1 --> D4
    E1 -. skip .-> D1
    E2 -. skip .-> D2
    E3 -. skip .-> D3
    E4 -. skip .-> D4
    D1 --> OUT["1x1 conv<br/>classes"]

    style ENC fill:#dbeafe,stroke:#2563eb
    style BOT fill:#fef3c7,stroke:#d97706
    style DEC fill:#dcfce7,stroke:#16a34a
```

Encoder giảm một nửa độ phân giải không gian bốn lần liên tiếp và tăng gấp đôi số channel. Decoder làm ngược lại: tăng gấp đôi độ phân giải không gian bốn lần và giảm một nửa số channel. Các skip connection nối (concatenate) feature của encoder khớp với feature của decoder tại mỗi độ phân giải. Conv 1x1 cuối cùng ánh xạ `64 -> num_classes` ở độ phân giải đầy đủ.

Tại sao skip connection lại cần thiết: đến khi decoder cố gắng cho ra dự đoán ở mức pixel, nó chỉ mới "nhìn thấy" các feature map nhỏ. Nếu không có skip, nó không thể định vị các cạnh (edge) một cách chính xác vì thông tin đó đã bị nén mất trong encoder. Skip connection trao lại cho decoder các feature map độ phân giải cao mà encoder đã tính toán được trên đường đi xuống.

### Transposed vs bilinear upsample

Decoder phải mở rộng các chiều không gian. Có hai lựa chọn:

- **Transposed convolution** (`nn.ConvTranspose2d`) — upsample có thể học được (learnable). Là mặc định lịch sử của U-Net. Có thể tạo ra artifact dạng bàn cờ (checkerboard) nếu stride và kernel size không chia hết cho nhau.
- **Bilinear upsample + conv 3x3** — upsample mượt theo sau bởi một conv. Ít artifact hơn, ít tham số hơn, hiện là lựa chọn mặc định hiện đại.

Cả hai cách đều xuất hiện phổ biến trong thực tế. Với U-Net đầu tiên của bạn, bilinear là lựa chọn an toàn hơn.

### Cross-entropy trên lưới pixel

Với semantic segmentation có C class, output của model là `(N, C, H, W)`. Target là `(N, H, W)` với các class ID dạng số nguyên. Cross-entropy giống hệt như trong bài toán classification, chỉ khác là được áp dụng tại mọi vị trí không gian:

```
Loss = mean over (n, h, w) of -log( softmax(logits[n, :, h, w])[target[n, h, w]] )
```

`F.cross_entropy` trong PyTorch xử lý shape này một cách tự nhiên. Không cần reshape.

### Dice loss và lý do bạn cần nó

Cross-entropy đối xử với mọi pixel như nhau. Điều này sai khi một class chiếm ưu thế trong khung hình (imaging y tế: 99% nền, 1% khối u). Mạng có thể đạt 99% accuracy bằng cách dự đoán toàn bộ là nền, nhưng như vậy thì vô dụng.

Dice loss giải quyết vấn đề này bằng cách tối ưu hóa trực tiếp độ trùng lặp (overlap) giữa mask dự đoán và mask thật:

```
Dice(p, y) = 2 * sum(p * y) / (sum(p) + sum(y) + epsilon)
Dice_loss = 1 - Dice
```

trong đó `p` là bản đồ xác suất sigmoid/softmax cho một class và `y` là mask ground-truth dạng nhị phân. Loss chỉ bằng 0 khi độ trùng lặp là hoàn hảo. Vì nó dựa trên tỷ lệ (ratio), mất cân bằng class không còn là vấn đề.

Trong thực tế, hãy dùng **loss kết hợp (combined loss)**:

```
L = L_cross_entropy + lambda * L_dice       (lambda ~ 1)
```

Cross-entropy cho gradient ổn định ở giai đoạn đầu huấn luyện; Dice tập trung vào giai đoạn cuối của huấn luyện để khớp đúng hình dạng mask. Sự kết hợp này là lựa chọn mặc định trong imaging y tế, và rất khó để vượt qua trên bất kỳ dataset nào mất cân bằng class.

### Các chỉ số đánh giá

- **Pixel accuracy** — phần trăm pixel được dự đoán đúng. Rẻ để tính. Bị "hỏng" trên dữ liệu mất cân bằng, cùng lý do như accuracy trong classification.
- **IoU theo từng class** — intersection over union cho mask của mỗi class; trung bình trên các class = mIoU.
- **Dice (F1 trên pixel)** — tương tự IoU; `Dice = 2 * IoU / (1 + IoU)`. Imaging y tế ưa dùng Dice, cộng đồng xe tự lái ưa dùng IoU; hai chỉ số này có quan hệ đơn điệu (monotonic) với nhau.
- **Boundary F1** — đo mức độ gần của biên dự đoán so với biên ground-truth, phạt cả những dịch chuyển nhỏ. Quan trọng với các task đòi hỏi độ chính xác cao như kiểm tra bán dẫn (semiconductor inspection).

Hãy báo cáo IoU theo từng class, không chỉ mIoU. Mean IoU có thể che giấu một class chỉ đạt 15% trong khi chín class khác đạt 85%.

### Đánh đổi về độ phân giải đầu vào

Encoder của U-Net giảm một nửa độ phân giải bốn lần, nên input phải chia hết cho 16. Ảnh y tế thường có kích thước 512x512 hoặc 1024x1024. Ảnh crop từ xe tự lái là 2048x1024. Chi phí bộ nhớ của U-Net tỷ lệ với `H * W * C_max`, và ở 1024x1024 với 1024 channel ở bottleneck, forward pass đã tốn đến hàng gigabyte VRAM.

Hai giải pháp thay thế tiêu chuẩn:
1. Chia nhỏ (tile) input, xử lý các tile 256x256 có phần chồng lấn (overlap) rồi ghép lại.
2. Thay bottleneck bằng dilated convolution, giữ độ phân giải không gian cao hơn nhưng vẫn mở rộng receptive field (họ kiến trúc DeepLab).

Với model đầu tiên, một input 256x256 với U-Net có base 64 channel huấn luyện thoải mái trên 8 GB VRAM.

## Xây dựng

### Bước 1: Encoder block

Hai conv 3x3 với batch norm và ReLU. Conv đầu tiên thay đổi số channel; conv thứ hai giữ nguyên số channel.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)
```

Block này được tái sử dụng xuyên suốt. `bias=False` vì tham số beta của BN đã đảm nhiệm vai trò của bias.

### Bước 2: Down và up block

```python
class Down(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_c, out_c),
        )

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)
```

Việc kiểm tra shape chỉ trên chiều không gian (`shape[-2:]`) xử lý các input có kích thước không chia hết cho 16; một `F.interpolate` an toàn sẽ căn chỉnh tensor trước khi concat. Nếu so sánh toàn bộ shape thì cũng sẽ bị kích hoạt khi số channel khác nhau, mà trường hợp đó nên là một lỗi rõ ràng, không phải một phép interpolate âm thầm.

### Bước 3: U-Net

```python
class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, base=64):
        super().__init__()
        self.inc = DoubleConv(in_channels, base)
        self.d1 = Down(base, base * 2)
        self.d2 = Down(base * 2, base * 4)
        self.d3 = Down(base * 4, base * 8)
        self.d4 = Down(base * 8, base * 16)
        self.u1 = Up(base * 16 + base * 8, base * 8)
        self.u2 = Up(base * 8 + base * 4, base * 4)
        self.u3 = Up(base * 4 + base * 2, base * 2)
        self.u4 = Up(base * 2 + base, base)
        self.outc = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        x5 = self.d4(x4)
        x = self.u1(x5, x4)
        x = self.u2(x, x3)
        x = self.u3(x, x2)
        x = self.u4(x, x1)
        return self.outc(x)

net = UNet(in_channels=3, num_classes=2, base=32)
x = torch.randn(1, 3, 256, 256)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Output shape `(1, 2, 256, 256)`, cùng kích thước không gian với input, `num_classes` channel. Khoảng 7,7 triệu tham số với `base=32`.

### Bước 4: Các loss

```python
def dice_loss(logits, targets, num_classes, eps=1e-6):
    probs = F.softmax(logits, dim=1)
    targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = (probs * targets_one_hot).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets_one_hot.sum(dim=dims)
    dice = (2 * intersection + eps) / (denom + eps)
    return 1 - dice.mean()


def combined_loss(logits, targets, num_classes, lam=1.0):
    ce = F.cross_entropy(logits, targets)
    dc = dice_loss(logits, targets, num_classes)
    return ce + lam * dc, {"ce": ce.item(), "dice": dc.item()}
```

Dice được tính theo từng class rồi lấy trung bình (macro Dice). `eps` để tránh chia cho 0 khi có class vắng mặt trong batch.

### Bước 5: Chỉ số IoU

```python
@torch.no_grad()
def iou_per_class(logits, targets, num_classes):
    preds = logits.argmax(dim=1)
    ious = torch.zeros(num_classes)
    for c in range(num_classes):
        pred_c = (preds == c)
        true_c = (targets == c)
        inter = (pred_c & true_c).sum().float()
        union = (pred_c | true_c).sum().float()
        ious[c] = (inter / union) if union > 0 else torch.tensor(float("nan"))
    return ious
```

Trả về một vector độ dài C. `nan` đánh dấu các class vắng mặt trong batch, đừng lấy trung bình trên những giá trị đó khi tính mIoU.

### Bước 6: Dataset tổng hợp để kiểm tra end-to-end

Tạo các hình dạng trên nền có màu sắc khác nhau, để mạng phải học hình dạng chứ không phải màu pixel.

```python
import numpy as np
from torch.utils.data import Dataset, DataLoader

def synthetic_segmentation(num_samples=200, size=64, seed=0):
    rng = np.random.default_rng(seed)
    images = np.zeros((num_samples, size, size, 3), dtype=np.float32)
    masks = np.zeros((num_samples, size, size), dtype=np.int64)
    for i in range(num_samples):
        bg = rng.uniform(0, 1, (3,))
        images[i] = bg
        masks[i] = 0
        num_shapes = rng.integers(1, 4)
        for _ in range(num_shapes):
            cls = int(rng.integers(1, 3))
            color = rng.uniform(0, 1, (3,))
            cx, cy = rng.integers(10, size - 10, size=2)
            r = int(rng.integers(4, 12))
            yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
            if cls == 1:
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
            else:
                mask = (np.abs(xx - cx) < r) & (np.abs(yy - cy) < r)
            images[i][mask] = color
            masks[i][mask] = cls
        images[i] += rng.normal(0, 0.02, images[i].shape)
        images[i] = np.clip(images[i], 0, 1)
    return images, masks


class SegDataset(Dataset):
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = torch.from_numpy(self.images[i]).permute(2, 0, 1).float()
        mask = torch.from_numpy(self.masks[i]).long()
        return img, mask
```

Ba class: nền (0), hình tròn (1), hình vuông (2). Mạng phải học phân biệt hình dạng.

### Bước 7: Vòng lặp huấn luyện

```python
def train_one_epoch(model, loader, optimizer, device, num_classes):
    model.train()
    loss_sum, total = 0.0, 0
    iou_sum = torch.zeros(num_classes)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss, _ = combined_loss(logits, y, num_classes)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        iou_sum += iou_per_class(logits, y, num_classes).nan_to_num(0)
    return loss_sum / total, iou_sum / len(loader)
```

Chạy vòng lặp này trong 10-30 epoch trên dataset tổng hợp và xem mIoU tăng vượt 0,9 với các class hình dạng. Lưu ý `nan_to_num(0)` coi các class vắng mặt trong một batch là bằng 0; để có IoU theo từng class chính xác, hãy mask theo sự hiện diện và dùng `torch.nanmean` trên các batch tại thời điểm đánh giá, thay vì lấy trung bình ngay ở đây.

## Ứng dụng

Trong production, `segmentation_models_pytorch` ("smp") bọc sẵn mọi kiến trúc segmentation tiêu chuẩn với bất kỳ backbone nào từ torchvision hoặc timm. Chỉ ba dòng:

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=3,
)
```

Cũng nên biết thêm cho công việc thực tế:
- **DeepLabV3+** thay downsampling dựa trên max-pool bằng dilated conv, để bottleneck vẫn giữ độ phân giải; biên rõ hơn và nhanh hơn trên dữ liệu vệ tinh và xe tự lái.
- **SegFormer** thay encoder dạng conv bằng transformer phân cấp; hiện là SOTA trên nhiều benchmark.
- **Mask2Former** / **OneFormer** hợp nhất semantic, instance và panoptic segmentation trong một kiến trúc duy nhất.

Cả ba đều có thể thay thế trực tiếp (drop-in) trong `smp` hoặc `transformers`, dùng cùng data loader.

## Sản phẩm bàn giao

Bài học này tạo ra:

- `outputs/prompt-segmentation-task-picker.md` — một prompt giúp chọn giữa semantic, instance và panoptic segmentation, và chỉ ra kiến trúc phù hợp cho một task cụ thể.
- `outputs/skill-segmentation-mask-inspector.md` — một skill báo cáo phân bố class, thống kê mask dự đoán, và các class bị dự đoán thiếu (under-predicted) hoặc bị mờ biên (boundary-blurred).

## Bài tập

1. **(Dễ)** Triển khai `bce_dice_loss` cho một task binary segmentation (foreground vs background). Kiểm chứng trên một dataset tổng hợp hai class rằng loss kết hợp hội tụ nhanh hơn BCE đơn thuần khi foreground chỉ chiếm 5% số pixel.
2. **(Trung bình)** Thay up-block `nn.Upsample + conv` bằng up-block `nn.ConvTranspose2d`. Huấn luyện cả hai trên dataset tổng hợp và so sánh mIoU. Quan sát xem artifact dạng bàn cờ xuất hiện ở đâu trong phiên bản dùng transposed-conv.
3. **(Khó)** Lấy một dataset segmentation thực tế (Oxford-IIIT Pets, tập con nhỏ Cityscapes, hoặc một tập con dữ liệu y tế) và huấn luyện U-Net đạt trong khoảng 2 điểm IoU so với `smp.Unet` làm tham chiếu. Báo cáo IoU theo từng class và xác định class nào hưởng lợi nhiều nhất khi thêm Dice vào loss.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Semantic segmentation | "Gán nhãn cho từng pixel" | Phân loại từng pixel vào C class; các instance cùng class gộp lại với nhau |
| Instance segmentation | "Gán nhãn cho từng vật thể" | Phân biệt các instance riêng biệt của cùng một class; chỉ áp dụng cho foreground |
| Panoptic segmentation | "Semantic + instance" | Mọi pixel đều có class; mọi instance của "thing" cũng có một id riêng |
| Skip connection | "Cầu nối U-Net" | Phép concatenation feature của encoder vào feature của decoder ở cùng độ phân giải; giữ lại chi tiết tần số cao |
| Transposed conv | "Deconvolution" | Phép upsampling có thể học được; có thể tạo ra artifact dạng bàn cờ |
| Dice loss | "Overlap loss" | 1 - 2|A ∩ B| / (|A| + |B|); tối ưu trực tiếp độ trùng lặp mask và bền vững trước mất cân bằng class |
| mIoU | "Mean intersection over union" | IoU trung bình trên các class; chỉ số chuẩn được cộng đồng dùng cho segmentation |
| Boundary F1 | "Độ chính xác biên" | Điểm F1 chỉ tính trên các pixel biên; quan trọng với các task đòi hỏi độ chính xác cao |

## Đọc thêm

- [U-Net: Convolutional Networks for Biomedical Image Segmentation (Ronneberger et al., 2015)](https://arxiv.org/abs/1505.04597) — bài báo gốc; hình minh họa mà ai cũng sao chép nằm ở trang 2
- [Fully Convolutional Networks (Long et al., 2015)](https://arxiv.org/abs/1411.4038) — bài báo đầu tiên biến segmentation thành bài toán conv end-to-end
- [segmentation_models_pytorch](https://github.com/qubvel/segmentation_models.pytorch) — tài liệu tham chiếu cho segmentation trong production; mọi kiến trúc chuẩn kèm mọi loss chuẩn
- [Lessons learned from training SOTA segmentation (kaggle.com competitions)](https://www.kaggle.com/code/iafoss/carvana-unet-pytorch) — bài hướng dẫn giải thích tại sao TTA, pseudo-labeling và class weight lại quan trọng trên dữ liệu thực tế
