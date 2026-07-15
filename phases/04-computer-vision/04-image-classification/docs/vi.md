# Image Classification (Phân loại ảnh)

> Một classifier là một hàm ánh xạ từ pixel sang một phân phối xác suất trên các class. Mọi thứ còn lại chỉ là hạ tầng nối dây.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 2 Lesson 09 (Model Evaluation), Phase 3 Lesson 10 (Mini Framework), Phase 4 Lesson 03 (CNNs)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Xây dựng một pipeline image classification end-to-end trên CIFAR-10: dataset, augmentation, model, training loop, evaluation
- Giải thích vai trò của từng thành phần (dataloader, loss, optimizer, scheduler, augmentation) và dự đoán việc phá vỡ bất kỳ thành phần nào sẽ thể hiện ra sao trên loss curve
- Cài đặt mixup, cutout, và label smoothing từ đầu, và giải thích khi nào mỗi kỹ thuật đáng để thêm vào
- Đọc một confusion matrix và bảng precision/recall theo từng class để chẩn đoán các lỗi của dataset và model vượt ra ngoài con số accuracy tổng hợp

## Vấn đề

Mọi vision task được đưa vào production đều quy về image classification ở một mức độ nào đó. Detection phân loại các vùng (region). Segmentation phân loại từng pixel. Retrieval xếp hạng theo độ tương đồng với các centroid của class. Làm đúng classification, tức đúng dataset loop, đúng augmentation policy, đúng loss, đúng evaluation, là kỹ năng chuyển giao (transfer) được sang mọi task khác trong phase này.

Hầu hết các bug về classification không nằm ở model. Chúng nằm trong pipeline: một phép normalisation bị sai, một training set không được shuffle, augmentation làm biến dạng label, một validation split bị nhiễm bởi dữ liệu training, một learning rate âm thầm phân kỳ (diverge) sau epoch 30. Một CNN đáng lẽ đạt 93% trên CIFAR-10 với thiết lập đúng thường chỉ đạt 70-75% với thiết lập sai, và loss curve trông vẫn hợp lý suốt cả quá trình.

Bài học này nối dây toàn bộ pipeline bằng tay để mọi phần đều có thể kiểm tra được. Bạn sẽ không dùng bất cứ thứ gì từ `torchvision.datasets` vì nó có thể che giấu một bug.

## Khái niệm

### Pipeline classification

```mermaid
flowchart LR
    A["Dataset<br/>(images + labels)"] --> B["Augment<br/>(random transforms)"]
    B --> C["Normalise<br/>(mean/std)"]
    C --> D["DataLoader<br/>(batch + shuffle)"]
    D --> E["Model<br/>(CNN)"]
    E --> F["Logits<br/>(N, C)"]
    F --> G["Cross-entropy loss"]
    F --> H["Argmax<br/>at eval"]
    G --> I["Backward"]
    I --> J["Optimizer step"]
    J --> K["Scheduler step"]
    K --> E

    style A fill:#dbeafe,stroke:#2563eb
    style E fill:#fef3c7,stroke:#d97706
    style G fill:#fecaca,stroke:#dc2626
    style H fill:#dcfce7,stroke:#16a34a
```

Mỗi bước trong vòng lặp này đều là nơi có thể xảy ra bug. Cross-entropy nhận vào logits thô, chứ không phải softmax output, vì vậy bất kỳ `model(x).softmax()` nào trước loss sẽ âm thầm tính ra gradient sai. Augmentation chỉ áp dụng lên input, không lên label, ngoại trừ mixup, vốn trộn cả hai. `optimizer.zero_grad()` phải được gọi đúng một lần mỗi step; bỏ qua bước này sẽ khiến gradient tích lũy (accumulate) và trông giống như một learning rate cực kỳ bất ổn. Mỗi bug kể trên đều làm dẹt (flatten) learning curve mà không ném ra lỗi nào.

### Cross-entropy, logits, và softmax

Một classifier tạo ra `C` con số cho mỗi ảnh, gọi là logits. Áp dụng softmax sẽ chuyển chúng thành một phân phối xác suất:

```
softmax(z)_i = exp(z_i) / sum_j exp(z_j)
```

Cross-entropy đo log xác suất âm của class đúng:

```
CE(z, y) = -log( softmax(z)_y )
        = -z_y + log( sum_j exp(z_j) )
```

Dạng vế phải là dạng ổn định về mặt số học (log-sum-exp). `nn.CrossEntropyLoss` của PyTorch gộp softmax + NLL vào một phép toán và nhận trực tiếp logits thô. Tự áp dụng softmax trước hầu như luôn là một bug, bạn sẽ tính ra log(softmax(softmax(z))), một đại lượng vô nghĩa.

### Vì sao augmentation có tác dụng

Một CNN có inductive bias đối với phép tịnh tiến (translation, nhờ weight sharing) nhưng không có sẵn tính bất biến (invariance) với crop, flip, colour jitter, hay occlusion. Cách duy nhất để dạy nó những tính bất biến đó là cho nó thấy các pixel thể hiện chính những biến đổi ấy. Mỗi phép transform ngẫu nhiên trong lúc training là một cách nói: "hai ảnh này có cùng label; hãy học các đặc trưng (feature) bỏ qua sự khác biệt đó."

```
Original crop:  "dog facing left"
Flip:           "dog facing right"       <- same label, different pixels
Rotate(+15):    "dog, slight tilt"
Colour jitter:  "dog in warmer light"
RandomErasing:  "dog with patch missing"
```

Quy tắc: augmentation phải bảo toàn label. Cutout và rotation trên một chữ số có thể biến "6" thành "9"; với dataset đó bạn dùng biên độ rotation nhỏ hơn và chọn các augmentation tôn trọng tính bất biến đặc thù của chữ số.

### Mixup và cutmix

Augmentation thông thường biến đổi pixel nhưng giữ nguyên label dạng one-hot. **Mixup** và **cutmix** phá vỡ điều đó bằng cách nội suy (interpolate) cả hai.

```
Mixup:
  lambda ~ Beta(a, a)
  x = lambda * x_i + (1 - lambda) * x_j
  y = lambda * y_i + (1 - lambda) * y_j

Cutmix:
  paste a random rectangle of x_j into x_i
  y = area-weighted mix of y_i and y_j
```

Vì sao nó có ích: model ngừng học thuộc lòng (memorise) các target one-hot nhọn, và học cách nội suy giữa các class. Training loss tăng lên, test accuracy tăng lên. Đây là bản nâng cấp độ bền vững (robustness) rẻ nhất cho bất kỳ classifier nào.

### Label smoothing

Một họ hàng của mixup. Thay vì train với `[0, 0, 1, 0, 0]`, train với `[eps/C, eps/C, 1-eps, eps/C, eps/C]` cho một `eps` nhỏ như 0.1. Ngăn model tạo ra logits sắc nhọn (sharp) một cách tùy tiện và cải thiện calibration với chi phí gần như bằng không. Đã được tích hợp sẵn trong `nn.CrossEntropyLoss(label_smoothing=0.1)` từ PyTorch 1.10.

### Evaluation vượt ra ngoài accuracy

Accuracy tổng hợp che giấu sự mất cân bằng (imbalance). Một binary classifier 90-10 luôn dự đoán class đa số sẽ đạt 90%. Các công cụ thực sự cho bạn biết chuyện gì đang xảy ra:

- **Per-class accuracy** (accuracy theo từng class), một con số cho mỗi class; lập tức phơi bày các category kém hiệu quả.
- **Confusion matrix** (ma trận nhầm lẫn), lưới C x C với hàng i cột j = số lượng class thật i được dự đoán là class j; đường chéo là đúng, các ô ngoài đường chéo là nơi model của bạn "sống".
- **Top-1 / Top-5**, class đúng có nằm trong top 1 hay top 5 dự đoán không; Top-5 quan trọng với ImageNet vì các class như "Norwich terrier" và "Norfolk terrier" thực sự mập mờ (ambiguous).
- **Calibration (ECE)**, một dự đoán với confidence 0.8 có đúng 80% thời gian không? Các mạng hiện đại thường có xu hướng tự tin quá mức (over-confident) một cách hệ thống; khắc phục bằng temperature scaling hoặc label smoothing.

```figure
receptive-field
```

## Xây dựng nó

### Bước 1: Một dataset tổng hợp có tính xác định (deterministic)

CIFAR-10 nằm trên đĩa. Để bài học này tái lập được (reproducible) và nhanh, chúng ta xây một dataset tổng hợp trông giống CIFAR, ảnh RGB 32x32 với cấu trúc đặc thù cho từng class mà model phải học. Cùng một pipeline y hệt sẽ chạy được không đổi trên CIFAR-10 thật.

```python
import numpy as np
import torch
from torch.utils.data import Dataset


def synthetic_cifar(num_per_class=1000, num_classes=10, seed=0):
    rng = np.random.default_rng(seed)
    X = []
    Y = []
    for c in range(num_classes):
        centre = rng.uniform(0, 1, (3,))
        freq = 2 + c
        for _ in range(num_per_class):
            yy, xx = np.meshgrid(np.linspace(0, 1, 32), np.linspace(0, 1, 32), indexing="ij")
            r = np.sin(xx * freq) * 0.5 + centre[0]
            g = np.cos(yy * freq) * 0.5 + centre[1]
            b = (xx + yy) * 0.5 * centre[2]
            img = np.stack([r, g, b], axis=-1)
            img += rng.normal(0, 0.08, img.shape)
            img = np.clip(img, 0, 1)
            X.append(img.astype(np.float32))
            Y.append(c)
    X = np.stack(X)
    Y = np.array(Y)
    idx = rng.permutation(len(X))
    return X[idx], Y[idx]


class ArrayDataset(Dataset):
    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        img = self.X[i]
        if self.transform is not None:
            img = self.transform(img)
        img = torch.from_numpy(img).permute(2, 0, 1)
        return img, int(self.Y[i])
```

Mỗi class nhận một bảng màu và một pattern tần số riêng, cộng thêm nhiễu Gaussian để buộc model học tín hiệu (signal) thay vì học thuộc lòng pixel. Mười class, một nghìn ảnh mỗi class, đã được permute (xáo trộn).

### Bước 2: Normalisation và augmentation

Hai phép transform mà mọi vision pipeline đều có.

```python
def standardize(mean, std):
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    def _fn(img):
        return (img - mean) / std
    return _fn


def random_hflip(p=0.5):
    def _fn(img):
        if np.random.random() < p:
            return img[:, ::-1, :].copy()
        return img
    return _fn


def random_crop(pad=4):
    def _fn(img):
        h, w = img.shape[:2]
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        y = np.random.randint(0, 2 * pad)
        x = np.random.randint(0, 2 * pad)
        return padded[y:y + h, x:x + w, :]
    return _fn


def compose(*fns):
    def _fn(img):
        for fn in fns:
            img = fn(img)
        return img
    return _fn
```

Reflect-pad trước khi crop, không dùng zero-pad, vì viền đen là một tín hiệu mà model sẽ học cách bỏ qua theo hướng không có ích.

### Bước 3: Mixup

Trộn hai ảnh và hai label ngay bên trong training step. Được cài đặt như một batch transform để nó nằm cạnh forward pass thay vì bên trong dataset.

```python
def mixup_batch(x, y, num_classes, alpha=0.2):
    if alpha <= 0:
        return x, torch.nn.functional.one_hot(y, num_classes).float()
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    x_mixed = lam * x + (1 - lam) * x[idx]
    y_onehot = torch.nn.functional.one_hot(y, num_classes).float()
    y_mixed = lam * y_onehot + (1 - lam) * y_onehot[idx]
    return x_mixed, y_mixed


def soft_cross_entropy(logits, soft_targets):
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()
```

`soft_cross_entropy` là cross-entropy đối chiếu với một phân phối soft-label. Nó rút gọn về đúng trường hợp one-hot thông thường khi target chính xác là one-hot.

### Bước 4: Training loop

Công thức đầy đủ: một lượt qua dữ liệu, gradient tính đúng một lần mỗi batch, scheduler bước đúng một lần mỗi epoch.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

def train_one_epoch(model, loader, optimizer, device, num_classes, use_mixup=True):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if use_mixup:
            x_m, y_soft = mixup_batch(x, y, num_classes)
            logits = model(x_m)
            loss = soft_cross_entropy(logits, y_soft)
        else:
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y, label_smoothing=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        # Training accuracy vs the un-mixed labels `y` is only an approximation
        # when mixup is on (the model saw soft targets, not y). Treat it as a
        # rough progress signal; rely on val accuracy for real performance.
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            correct += (pred == y).sum().item()
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    total, correct = 0, 0
    loss_sum = 0.0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        pred = logits.argmax(dim=-1)
        for t, p in zip(y.cpu(), pred.cpu()):
            cm[t, p] += 1
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        correct += (pred == y).sum().item()
    return loss_sum / total, correct / total, cm
```

Năm bất biến (invariant) bạn cần kiểm tra mỗi lần viết một training loop:

1. `model.train()` trước khi training, `model.eval()` trước khi evaluation, chuyển đổi hành vi của dropout và batchnorm.
2. `.zero_grad()` trước `.backward()`.
3. `.item()` khi tích lũy metric để không giữ computation graph sống mãi.
4. `@torch.no_grad()` trong lúc evaluation, tiết kiệm bộ nhớ và thời gian, ngăn các sự cố tinh vi.
5. Argmax trên logits thô, không phải softmax, kết quả giống nhau, ít hơn một phép toán.

### Bước 5: Ghép lại với nhau

Dùng `TinyResNet` từ bài học trước, train vài epoch, evaluate.

```python
from main import synthetic_cifar, ArrayDataset
from main import standardize, random_hflip, random_crop, compose
from main import mixup_batch, soft_cross_entropy
from main import train_one_epoch, evaluate
# TinyResNet comes from the previous lesson (03-cnns-lenet-to-resnet).
# Adjust the import path to wherever you stored the previous lesson's code.
from cnns_lenet_to_resnet import TinyResNet  # example placeholder

X, Y = synthetic_cifar(num_per_class=500)
split = int(0.9 * len(X))
X_train, Y_train = X[:split], Y[:split]
X_val, Y_val = X[split:], Y[split:]

mean = [0.5, 0.5, 0.5]
std = [0.25, 0.25, 0.25]
train_tf = compose(random_hflip(), random_crop(pad=4), standardize(mean, std))
eval_tf = standardize(mean, std)

train_ds = ArrayDataset(X_train, Y_train, transform=train_tf)
val_ds = ArrayDataset(X_val, Y_val, transform=eval_tf)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = TinyResNet(num_classes=10).to(device)
optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
scheduler = CosineAnnealingLR(optimizer, T_max=10)

for epoch in range(10):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device, 10, use_mixup=True)
    va_loss, va_acc, _ = evaluate(model, val_loader, device, 10)
    scheduler.step()
    print(f"epoch {epoch:2d}  lr {scheduler.get_last_lr()[0]:.4f}  "
          f"train {tr_loss:.3f}/{tr_acc:.3f}  val {va_loss:.3f}/{va_acc:.3f}")
```

Trên dataset tổng hợp, việc này đạt gần như tuyệt đối validation accuracy trong vòng năm epoch, đó chính là ý nghĩa: pipeline là đúng, model có thể học được những gì có thể học. Đổi sang CIFAR-10 thật và cùng vòng lặp đó sẽ train tới ~90% mà không cần thay đổi gì.

### Bước 6: Đọc confusion matrix

Chỉ riêng accuracy không bao giờ cho bạn biết model đang thất bại ở đâu. Confusion matrix thì có.

```python
def print_confusion(cm, labels=None):
    c = cm.shape[0]
    labels = labels or [str(i) for i in range(c)]
    print(f"{'':>6}" + "".join(f"{l:>5}" for l in labels))
    for i in range(c):
        row = cm[i].tolist()
        print(f"{labels[i]:>6}" + "".join(f"{v:>5}" for v in row))
    print()
    tp = cm.diag().float()
    fp = cm.sum(dim=0).float() - tp
    fn = cm.sum(dim=1).float() - tp
    prec = tp / (tp + fp).clamp_min(1)
    rec = tp / (tp + fn).clamp_min(1)
    f1 = 2 * prec * rec / (prec + rec).clamp_min(1e-9)
    for i in range(c):
        print(f"{labels[i]:>6}  prec {prec[i]:.3f}  rec {rec[i]:.3f}  f1 {f1[i]:.3f}")

_, _, cm = evaluate(model, val_loader, device, 10)
print_confusion(cm)
```

Hàng là class thật, cột là dự đoán. Một cụm số đếm ngoài đường chéo giữa class 3 và 5 nghĩa là model nhầm lẫn giữa hai class đó, và cho bạn một điểm khởi đầu để thu thập dữ liệu có mục tiêu hoặc một augmentation dành riêng cho class đó.

## Dùng nó

`torchvision` gói toàn bộ những gì ở trên thành các thành phần idiomatic. Với CIFAR-10 thật, toàn bộ pipeline chỉ gọn trong bốn dòng cộng với một training loop.

```python
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip, ToTensor, Normalize

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)
train_tf = Compose([
    RandomCrop(32, padding=4, padding_mode="reflect"),
    RandomHorizontalFlip(),
    ToTensor(),
    Normalize(mean, std),
])
eval_tf = Compose([ToTensor(), Normalize(mean, std)])

train_ds = CIFAR10(root="./data", train=True,  download=True, transform=train_tf)
val_ds   = CIFAR10(root="./data", train=False, download=True, transform=eval_tf)
```

Hai điều cần lưu ý: mean/std là **đặc thù theo dataset**, được tính trên training set của CIFAR-10, không phải của ImageNet, và reflect pad là chính sách crop mặc định của cộng đồng. Copy-paste số liệu thống kê của ImageNet vào đây là một rò rỉ accuracy khoảng 1% mà không ai phát hiện ra cho tới khi có người profile model.

## Sản phẩm bàn giao

Bài học này tạo ra:

- `outputs/prompt-classifier-pipeline-auditor.md`, một prompt kiểm toán một training script theo năm bất biến ở trên và phơi bày vi phạm đầu tiên.
- `outputs/skill-classification-diagnostics.md`, một skill mà, khi cho trước một confusion matrix và danh sách tên các class, sẽ tóm tắt các thất bại theo từng class và đề xuất một bản sửa (fix) tác động lớn nhất.

## Bài tập

1. **(Dễ)** Train cùng một model có và không có mixup trong năm epoch trên dataset tổng hợp. Vẽ biểu đồ train và val loss cho cả hai. Giải thích vì sao train loss với mixup lại cao hơn nhưng val accuracy vẫn tương đương hoặc tốt hơn.
2. **(Trung bình)** Cài đặt Cutout, tức là xóa về không (zero out) một ô vuông 8x8 ngẫu nhiên trong mỗi ảnh training, và chạy một ablation so sánh giữa không augmentation, hflip+crop, hflip+crop+cutout, hflip+crop+mixup. Báo cáo val accuracy cho từng cấu hình.
3. **(Khó)** Xây dựng một pipeline CIFAR-100 (100 class, cùng kích thước input) và tái lập một lượt training ResNet-34 sao cho đạt trong phạm vi 1% so với accuracy đã công bố. Phần thêm: quét (sweep) ba learning rate và hai weight decay, ghi log vào một file CSV cục bộ, tạo ra bảng top-confusions cuối cùng từ confusion matrix.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Logits | "Raw outputs" | Vector C con số trước softmax cho mỗi ảnh; cross-entropy kỳ vọng nhận vào đúng những giá trị này, không phải giá trị đã qua softmax |
| Cross-entropy | "The loss" | Log xác suất âm của class đúng; gộp log-softmax và NLL vào một phép toán ổn định |
| DataLoader | "The batcher" | Bọc một dataset với shuffling, batching, và (tùy chọn) multi-worker loading; bị đổ lỗi cho một nửa số bug trong training |
| Augmentation | "Random transforms" | Bất kỳ phép biến đổi cấp pixel nào tại thời điểm training mà vẫn bảo toàn label; dạy các tính bất biến mà CNN vốn không có sẵn |
| Mixup / Cutmix | "Mix two images" | Trộn cả input và label để classifier học các phép nội suy mượt thay vì các ranh giới cứng |
| Label smoothing | "Softer targets" | Thay one-hot bằng (1-eps, eps/(C-1), ...); cải thiện calibration và tăng nhẹ accuracy |
| Top-k accuracy | "Top-5" | Class đúng nằm trong k dự đoán có xác suất cao nhất; dùng trên các dataset có class thực sự mập mờ |
| Confusion matrix | "Where errors live" | Bảng C x C nơi entry (i, j) đếm số ảnh của class thật i được dự đoán là j; đường chéo là đúng, ngoài đường chéo cho bạn biết cần sửa gì |

## Đọc thêm

- [CS231n: Training Neural Networks](https://cs231n.github.io/neural-networks-3/), vẫn là bài trình bày rõ ràng nhất về training pipeline trên một trang duy nhất
- [Bag of Tricks for Image Classification (He et al., 2019)](https://arxiv.org/abs/1812.01187), mọi mẹo nhỏ mà khi gộp lại đóng góp thêm 3-4% cho accuracy của ResNet trên ImageNet
- [mixup: Beyond Empirical Risk Minimization (Zhang et al., 2017)](https://arxiv.org/abs/1710.09412), bài báo gốc về mixup; ba trang lý thuyết cộng với các thực nghiệm thuyết phục
- [Why temperature scaling matters (Guo et al., 2017)](https://arxiv.org/abs/1706.04599), bài báo chứng minh các mạng hiện đại bị miscalibrated (hiệu chỉnh sai) và khắc phục bằng một tham số vô hướng duy nhất
