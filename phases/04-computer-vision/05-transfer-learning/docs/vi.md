# Transfer Learning & Fine-Tuning

> Ai đó đã bỏ ra cả triệu giờ GPU để dạy một network nhận biết edges, textures, và các bộ phận của object trông như thế nào. Bạn nên mượn lại những feature đó trước khi tự train mô hình của mình.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 4 Lesson 03 (CNNs), Phase 4 Lesson 04 (Image Classification)
**Thời gian:** ~75 phút

## Learning Objectives

- Phân biệt feature extraction với fine-tuning và chọn đúng cách tiếp cận dựa trên kích thước dataset, khoảng cách domain, và ngân sách compute
- Load một pretrained backbone, thay thế classifier head của nó, và chỉ train head để có một baseline hoạt động được trong chưa đến 20 dòng code
- Progressively unfreeze các layer với discriminative learning rate để các feature tổng quát ở layer đầu nhận update nhỏ hơn so với các feature đặc thù cho task ở layer cuối
- Chẩn đoán ba lỗi thường gặp: feature drift do LR quá cao trên các block đã unfreeze, BN statistics collapse trên dataset nhỏ, và catastrophic forgetting

## The Problem

Train một ResNet-50 trên ImageNet tốn khoảng 2.000 GPU-hours. Rất ít team có ngân sách đó cho mỗi task mà họ ship. Điều mà gần như mọi team thực sự ship là một pretrained backbone với một head mới, được train trên vài trăm hoặc vài nghìn ảnh đặc thù cho task.

Đây không phải là một shortcut. Conv block đầu tiên của bất kỳ CNN nào train trên ImageNet đều học edges và các filter kiểu Gabor. Vài block tiếp theo học textures và các motif đơn giản. Các block giữa học các bộ phận của object. Các block cuối học các tổ hợp bắt đầu giống với 1.000 category của ImageNet. 90% đầu tiên của hierarchy đó transfer gần như nguyên vẹn sang medical imaging, industrial inspection, satellite data, và mọi vision task khác, vì tự nhiên chỉ có một vốn từ vựng hữu hạn về edges và textures. 10% cuối cùng mới là phần bạn thực sự train.

Làm transfer đúng cách có ba con bug đang chờ sẵn: phá hủy pretrained feature bằng learning rate quá cao, làm mô hình đói thông tin vì freeze quá nhiều, và để running statistics của BatchNorm trôi dạt theo một dataset nhỏ mà phần còn lại của network chưa từng học từ đó. Bài học này sẽ đi qua từng cái một cách có chủ đích.

## The Concept

### Feature extraction vs fine-tuning

Hai chế độ, được chọn dựa trên mức độ bạn tin tưởng pretrained feature và lượng data bạn có.

```mermaid
flowchart TB
    subgraph FE["Feature extraction — backbone frozen"]
        FE1["Pretrained backbone<br/>(no gradient)"] --> FE2["New head<br/>(trained)"]
    end
    subgraph FT["Fine-tuning — end-to-end"]
        FT1["Pretrained backbone<br/>(tiny LR)"] --> FT2["New head<br/>(normal LR)"]
    end

    style FE1 fill:#e5e7eb,stroke:#6b7280
    style FE2 fill:#dcfce7,stroke:#16a34a
    style FT1 fill:#fef3c7,stroke:#d97706
    style FT2 fill:#dcfce7,stroke:#16a34a
```

Quy tắc kinh nghiệm:

| Kích thước dataset | Khoảng cách domain | Công thức |
|--------------|-----------------|--------|
| < 1k ảnh | gần với ImageNet | Freeze backbone, chỉ train head |
| 1k-10k | gần | Freeze 2-3 stage đầu, fine-tune phần còn lại |
| 10k-100k | bất kỳ | Fine-tune end-to-end với discriminative LR |
| 100k+ | xa | Fine-tune toàn bộ; cân nhắc train from scratch nếu domain đủ xa |

"Gần với ImageNet" đại khái nghĩa là ảnh RGB tự nhiên với nội dung giống object. Ảnh CT y tế, ảnh vệ tinh chụp từ trên cao, và microscopy là những domain xa, các feature vẫn giúp ích, nhưng bạn sẽ cần để nhiều layer hơn thích nghi.

### Vì sao freezing lại hiệu quả

Các feature ImageNet mà một CNN học được không chuyên biệt cho 1.000 category. Chúng chuyên biệt cho thống kê của ảnh tự nhiên: edges ở các hướng cụ thể, textures, các pattern contrast, các shape primitive. Những thống kê đó ổn định trên hầu hết mọi domain thị giác mà con người có thể gọi tên. Đó là lý do một mô hình train trên ImageNet và đánh giá zero-shot trên CIFAR-10 chỉ với một linear head mới (không fine-tune backbone) đạt trên 80% accuracy. Head đang học nên weight feature nào trong số các feature đã học từ trước cho task này.

### Discriminative learning rates

Khi bạn unfreeze, các layer đầu nên train chậm hơn các layer cuối. Layer đầu mã hóa các feature tổng quát mà bạn muốn giữ nguyên; layer cuối mã hóa cấu trúc đặc thù cho task mà bạn cần thay đổi nhiều.

```
Công thức điển hình:

  stage 0 (stem + first group): lr = base_lr / 100    (gần như cố định)
  stage 1:                       lr = base_lr / 10
  stage 2:                       lr = base_lr / 3
  stage 3 (last backbone group): lr = base_lr
  head:                          lr = base_lr  (hoặc cao hơn một chút)
```

Trong PyTorch, đây chỉ đơn giản là một danh sách các parameter group truyền vào optimizer. Một mô hình, năm learning rate, không tốn thêm code nào.

### Vấn đề với BatchNorm

Các BN layer giữ buffer `running_mean` và `running_var` được tính trên ImageNet. Nếu task của bạn có phân phối pixel khác, ánh sáng khác, sensor khác, không gian màu khác, thì các buffer đó sai. Ba lựa chọn theo thứ tự ưu tiên:

1. **Fine-tune với BN ở train mode.** Cho BN cập nhật running statistics của nó cùng với mọi thứ khác. Lựa chọn mặc định khi dataset của task ở mức trung bình (>= 5k ví dụ).
2. **Freeze BN ở eval mode.** Giữ nguyên thống kê ImageNet và chỉ train weight. Đúng đắn khi dataset của bạn đủ nhỏ khiến moving average của BN sẽ nhiễu.
3. **Thay BN bằng GroupNorm.** Loại bỏ hoàn toàn vấn đề moving-average. Dùng trong các backbone detection và segmentation nơi batch size mỗi GPU rất nhỏ.

Làm sai điều này âm thầm làm giảm accuracy 5-15%.

### Thiết kế head

Classifier head là 1-3 linear layer cộng với một dropout tùy chọn. Mỗi backbone torchvision đi kèm một head mặc định mà bạn sẽ thay thế:

```
backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)          # ResNet
backbone.classifier[1] = nn.Linear(..., num_classes)                    # EfficientNet, MobileNet
backbone.heads.head = nn.Linear(..., num_classes)                       # torchvision ViT
```

Với dataset nhỏ, một linear layer duy nhất thường là đủ. Thêm một hidden layer (Linear -> ReLU -> Dropout -> Linear) có ích khi phân phối của task cách xa hơn phân phối train của backbone.

### Layer-wise LR decay

Một phiên bản mượt hơn của discriminative LR, được dùng trong các fine-tune hiện đại (BEiT, DINOv2, ViT-B fine-tune). Thay vì nhóm các layer thành các stage, cho mỗi layer một LR nhỏ hơn một chút so với layer phía trên nó:

```
lr_layer_k = base_lr * decay^(L - k)
```

Với decay = 0.75 và L = 12 transformer block, block đầu tiên train ở `0.75^11 ≈ 0.04x` LR của head. Yếu tố này quan trọng hơn với transformer fine-tune so với CNN, nơi các LR nhóm theo stage thường là đủ.

### Cần đánh giá gì

Các lần chạy transfer-learning cần hai con số mà bạn sẽ không track khi train from scratch:

- **Pretrained-only accuracy**, accuracy của head khi backbone bị đóng băng. Đây là sàn (floor) của bạn.
- **Fine-tuned accuracy**, cùng mô hình đó sau khi train end-to-end. Đây là trần (ceiling) của bạn.

Nếu fine-tuned thấp hơn pretrained-only, bạn đang có bug về learning rate hoặc BN. Luôn in cả hai giá trị.

## Build It

### Bước 1: Load một pretrained backbone và kiểm tra nó

```python
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
print(backbone)
print()
print("classifier head:", backbone.fc)
print("feature dim:", backbone.fc.in_features)
```

`ResNet18` có bốn stage (`layer1..layer4`) cộng một stem và một head `fc`. Mọi backbone classification của torchvision đều có cấu trúc tương tự.

### Bước 2: Feature extraction, freeze mọi thứ, thay head

```python
def make_feature_extractor(num_classes=10):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

model = make_feature_extractor(num_classes=10)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"trainable: {trainable:>10,}")
print(f"frozen:    {frozen:>10,}")
```

Chỉ `model.fc` là trainable. Backbone là một feature extractor bị đóng băng.

### Bước 3: Discriminative fine-tuning

Một hàm tiện ích xây dựng các parameter group với learning rate riêng cho từng stage.

```python
def discriminative_param_groups(model, base_lr=1e-3, decay=0.3):
    stages = [
        ["conv1", "bn1"],
        ["layer1"],
        ["layer2"],
        ["layer3"],
        ["layer4"],
        ["fc"],
    ]
    groups = []
    for i, names in enumerate(stages):
        lr = base_lr * (decay ** (len(stages) - 1 - i))
        params = [p for n, p in model.named_parameters()
                  if any(n.startswith(k) for k in names)]
        if params:
            groups.append({"params": params, "lr": lr, "name": "_".join(names)})
    return groups

model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 10)
for p in model.parameters():
    p.requires_grad = True

groups = discriminative_param_groups(model)
for g in groups:
    print(f"{g['name']:>10s}  lr={g['lr']:.2e}  params={sum(p.numel() for p in g['params']):>8,}")
```

`decay=0.3` nghĩa là mỗi stage train ở 30% tốc độ của stage tiếp theo. `fc` nhận `base_lr`, `layer4` nhận `0.3 * base_lr`, `conv1` nhận `0.3^5 * base_lr ≈ 0.00243 * base_lr`. Nghe có vẻ cực đoan, nhưng thực nghiệm cho thấy nó hoạt động.

### Bước 4: Xử lý BatchNorm

Hàm hỗ trợ để freeze running statistics của BN mà không freeze weight của nó.

```python
def freeze_bn_stats(model):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
    return model
```

Gọi hàm này sau khi bạn gọi `model.train()` ở đầu mỗi epoch. `model.train()` chuyển mọi thứ sang training mode; hàm này chỉ đảo ngược lại cho các BN layer.

### Bước 5: Một vòng lặp fine-tuning end-to-end tối giản

```python
from torch.optim import SGD
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn.functional as F

def fine_tune(model, train_loader, val_loader, device, epochs=5, base_lr=1e-3, freeze_bn=False):
    model = model.to(device)
    groups = discriminative_param_groups(model, base_lr=base_lr)
    optimizer = SGD(groups, momentum=0.9, weight_decay=1e-4, nesterov=True)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        if freeze_bn:
            freeze_bn_stats(model)
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            tr_total += x.size(0)
            tr_correct += (logits.argmax(-1) == y).sum().item()
        scheduler.step()

        model.eval()
        va_total, va_correct = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(-1)
                va_total += x.size(0)
                va_correct += (pred == y).sum().item()
        print(f"epoch {epoch}  train {tr_loss/tr_total:.3f}/{tr_correct/tr_total:.3f}  "
              f"val {va_correct/va_total:.3f}")
    return model
```

Năm epoch với công thức trên trên CIFAR-10 đưa `ResNet18-IMAGENET1K_V1` từ ~70% accuracy zero-shot linear-probe lên ~93% accuracy sau fine-tuned. Chỉ riêng head sẽ dừng lại ở khoảng 86% mà không bao giờ đụng vào backbone.

### Bước 6: Progressive unfreezing

Một lịch trình unfreeze một stage mỗi epoch, đi từ cuối về đầu. Giảm feature drift với cái giá là tốn thêm vài epoch.

```python
def progressive_unfreeze_schedule(model):
    stages = ["layer4", "layer3", "layer2", "layer1"]
    yielded = set()

    def start():
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True

    def unfreeze(epoch):
        if epoch < len(stages):
            name = stages[epoch]
            yielded.add(name)
            for n, p in model.named_parameters():
                if n.startswith(name):
                    p.requires_grad = True
            return name
        return None

    return start, unfreeze
```

Gọi `start()` một lần trước epoch đầu tiên. Gọi `unfreeze(epoch)` ở đầu mỗi epoch. Xây dựng lại optimizer mỗi khi tập trainable parameter thay đổi, nếu không các param bị đóng băng vẫn giữ các moment đã cache, gây nhầm lẫn cho optimizer.

## Use It

Với hầu hết task thực tế, `torchvision.models` cộng ba dòng code là đủ. Bộ máy nặng hơn ở trên chỉ quan trọng khi bạn gặp phải các vấn đề mà mặc định của thư viện không thể sửa.

```python
from torchvision.models import resnet50, ResNet50_Weights

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(model.fc.in_features, num_classes)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
```

Hai lựa chọn mặc định khác ở mức production:

- `timm` cung cấp ~800 pretrained vision backbone với một API nhất quán (`timm.create_model("resnet50", pretrained=True, num_classes=10)`). Với bất kỳ fine-tune nào vượt ra ngoài kho của torchvision, đây là lựa chọn chuẩn.
- Với transformer, `transformers.AutoModelForImageClassification.from_pretrained(name, num_labels=N)` cho bạn ViT / BEiT / DeiT với cùng cách load như các model text.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-fine-tune-planner.md`, một prompt chọn giữa feature-extraction, progressive, hay fine-tuning end-to-end dựa trên kích thước dataset, khoảng cách domain, và ngân sách compute.
- `outputs/skill-freeze-inspector.md`, một skill mà khi cho một PyTorch model, báo cáo parameter nào trainable, BatchNorm layer nào đang ở eval mode, và optimizer có thực sự được cấp đúng các trainable parameter hay không.

## Exercises

1. **(Dễ)** Train một `ResNet18` như một linear probe (backbone bị đóng băng) và như một full fine-tune trên cùng một dataset synthetic-CIFAR. Báo cáo cả hai accuracy song song. Giải thích khoảng cách nào cho biết feature transfer tốt và khoảng cách nào cho biết ngược lại.
2. **(Trung bình)** Cố tình đưa vào một bug: đặt `base_lr = 1e-1` cho stage backbone thay vì head. Cho thấy training loss nổ tung, sau đó phục hồi bằng cách áp dụng hàm hỗ trợ `discriminative_param_groups`. Ghi lại LR mà tại đó mỗi stage bắt đầu phân kỳ.
3. **(Khó)** Lấy một dataset medical imaging (ví dụ CheXpert-small, PatchCamelyon, hoặc HAM10000) và so sánh ba chế độ: (a) backbone pretrained trên ImageNet bị đóng băng + linear head; (b) fine-tune end-to-end mô hình pretrained trên ImageNet; (c) train from scratch. Báo cáo accuracy và chi phí compute cho mỗi chế độ. Ở kích thước dataset nào thì train from scratch trở nên cạnh tranh?

## Key Terms

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Feature extraction | "Freeze và train head" | Các parameter của backbone bị đóng băng, chỉ classifier head mới nhận gradient |
| Fine-tuning | "Retrain end-to-end" | Toàn bộ parameter đều trainable, thường với LR nhỏ hơn nhiều so với train from scratch |
| Discriminative LR | "LR nhỏ hơn cho layer đầu" | Các parameter group của optimizer, trong đó LR của stage đầu là một phần nhỏ của LR ở stage cuối |
| Layer-wise LR decay | "Gradient LR mượt" | LR mỗi layer nhân với decay^(L - k); phổ biến trong các fine-tune transformer |
| Catastrophic forgetting | "Mô hình mất ImageNet" | LR quá cao ghi đè lên các pretrained feature trước khi tín hiệu của task mới kịp được học |
| BN statistics drift | "Running mean bị sai" | `running_mean`/`running_var` của BatchNorm được tính trên một phân phối khác với task hiện tại, âm thầm làm giảm accuracy |
| Linear probe | "Backbone bị đóng băng + linear head" | Đánh giá pretrained feature, accuracy của classifier tuyến tính tốt nhất đặt trên representation bị đóng băng |
| Catastrophic collapse | "Mọi thứ đều dự đoán ra một class" | Xảy ra khi fine-tune với LR đủ cao để phá hủy feature trước khi gradient từ head kịp ổn định |

## Further Reading

- [How transferable are features in deep neural networks? (Yosinski et al., 2014)](https://arxiv.org/abs/1411.1792), bài báo định lượng khả năng transfer của feature qua các layer
- [Universal Language Model Fine-tuning (ULMFiT, Howard & Ruder, 2018)](https://arxiv.org/abs/1801.06146), công thức discriminative LR / progressive unfreezing gốc; các ý tưởng này transfer trực tiếp sang vision
- [timm documentation](https://huggingface.co/docs/timm), tài liệu tham chiếu cho các vision backbone hiện đại và các giá trị mặc định fine-tune chính xác mà chúng được train cùng
- [A Simple Framework for Linear-Probe Evaluation (Kornblith et al., 2019)](https://arxiv.org/abs/1805.08974), lý do vì sao linear-probe accuracy quan trọng và cách báo cáo nó đúng đắn
