# Giới thiệu PyTorch

> Bạn đã tự chế ra động cơ từ pít-tông và trục khuỷu. Giờ hãy học cái động cơ mà mọi người thực sự lái.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Lesson 03.10 (Build Your Own Mini Framework)
**Thời gian:** ~75 phút

## Learning Objectives

- Xây dựng và train neural network bằng nn.Module, nn.Sequential, và autograd của PyTorch
- Sử dụng tensor của PyTorch, tăng tốc bằng GPU, và training loop chuẩn (zero_grad, forward, loss, backward, step)
- Chuyển đổi các thành phần trong mini framework tự viết (from scratch) của bạn sang phiên bản tương đương trong PyTorch
- Profile và so sánh tốc độ training giữa framework pure-Python của bạn và PyTorch trên cùng một task

## The Problem

Bạn đã có một mini framework hoạt động được. Linear layer, ReLU, dropout, batch norm, Adam, một DataLoader, một training loop. Nó train một network 4 layer trên bài toán phân loại circle (circle classification) bằng pure Python.

Nó cũng chậm hơn PyTorch tới 500 lần trên cùng bài toán đó.

Mini framework của bạn xử lý từng sample một bằng các vòng lặp Python lồng nhau. PyTorch điều phối (dispatch) chính những phép toán đó tới các kernel C++/CUDA đã được tối ưu, chạy trên GPU. Trên một GPU NVIDIA A100 duy nhất, PyTorch train một ResNet-50 (25.6M parameters) trên ImageNet (1.28M ảnh) trong khoảng 6 giờ. Framework của bạn sẽ mất khoảng 3,000 giờ cho cùng task đó, nếu nó không hết bộ nhớ (out of memory) trước.

Tốc độ không phải là khoảng cách (gap) duy nhất. Framework của bạn không hỗ trợ GPU. Không có tính năng tự động đạo hàm (automatic differentiation), bạn phải tự viết tay backward() cho từng module. Không có serialization. Không có distributed training. Không có mixed precision. Không có cách nào để debug gradient flow mà không dùng print statement.

PyTorch lấp đầy mọi khoảng cách đó. Và nó làm được điều này trong khi vẫn giữ nguyên mental model mà bạn đã xây dựng: Module, forward(), parameters(), backward(), optimizer.step(). Các khái niệm chuyển đổi một-đối-một (one-to-one). Cú pháp gần như giống hệt. Khác biệt nằm ở chỗ PyTorch bọc cả một thập kỷ kỹ thuật hệ thống (systems engineering) đằng sau chính cái interface mà bạn đã tự thiết kế from scratch.

## The Concept

### Why PyTorch Won

Vào năm 2015, TensorFlow yêu cầu bạn phải định nghĩa một static computation graph trước khi chạy bất cứ thứ gì. Bạn xây graph, compile nó, rồi đưa dữ liệu chạy qua. Debug có nghĩa là nhìn chằm chằm vào các hình ảnh trực quan hóa graph (graph visualization). Thay đổi architecture có nghĩa là phải xây lại graph từ đầu.

PyTorch ra mắt năm 2017 với một triết lý khác: eager execution. Bạn viết Python. Nó chạy ngay lập tức. `y = model(x)` thực sự tính y ngay tại thời điểm đó, chứ không phải là "thêm một node vào graph để sau này tính y". Điều này có nghĩa là các công cụ debug Python tiêu chuẩn đều hoạt động được. print() hoạt động. pdb hoạt động. if/else trong forward pass của bạn hoạt động.

Đến năm 2020, thị trường đã lên tiếng. Thị phần của PyTorch trong các paper nghiên cứu ML tăng từ 7% (2017) lên hơn 75% (2022). Meta, Google DeepMind, OpenAI, Anthropic, và Hugging Face đều dùng PyTorch làm framework chính. TensorFlow 2.x sau đó cũng áp dụng eager execution để đáp lại, một sự thừa nhận ngầm rằng thiết kế của PyTorch là đúng đắn.

Bài học rút ra: developer experience (trải nghiệm của lập trình viên) tích lũy theo thời gian. Một framework chậm hơn 10% nhưng debug nhanh hơn 50% sẽ luôn chiến thắng.

### Tensors

Một tensor là một mảng đa chiều với ba thuộc tính quan trọng: shape, dtype, và device.

```python
import torch

x = torch.zeros(3, 4)           # shape: (3, 4), dtype: float32, device: cpu
x = torch.randn(2, 3, 224, 224) # batch of 2 RGB images, 224x224
x = torch.tensor([1, 2, 3])     # from a Python list
```

**Shape** là số chiều (dimensionality). Một scalar có shape (), một vector có shape (n,), một matrix có shape (m, n), một batch ảnh có shape (batch, channels, height, width).

**Dtype** kiểm soát độ chính xác (precision) và bộ nhớ.

| dtype | Bits | Range | Use case |
|-------|------|-------|----------|
| float32 | 32 | ~7 chữ số thập phân | Training mặc định |
| float16 | 16 | ~3.3 chữ số thập phân | Mixed precision |
| bfloat16 | 16 | Cùng range với float32, độ chính xác thấp hơn | Training LLM |
| int8 | 8 | -128 đến 127 | Inference đã quantize |

**Device** xác định phép tính diễn ra ở đâu.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(3, 4, device=device)
x = x.to("cuda")
x = x.cpu()
```

Mọi phép toán đều yêu cầu tất cả tensor phải nằm trên cùng một device. Đây là lỗi PyTorch phổ biến số 1 mà người mới hay gặp: `RuntimeError: Expected all tensors to be on the same device`. Khắc phục bằng cách chuyển mọi thứ về cùng một device trước khi tính toán.

**Reshaping** có độ phức tạp hằng số (constant-time), nó chỉ thay đổi metadata, không thay đổi data.

```python
x = torch.randn(2, 3, 4)
x.view(2, 12)      # reshape to (2, 12) -- must be contiguous
x.reshape(6, 4)    # reshape to (6, 4) -- works always
x.permute(2, 0, 1) # reorder dimensions
x.unsqueeze(0)     # add dimension: (1, 2, 3, 4)
x.squeeze()        # remove size-1 dimensions
```

### Autograd

Mini framework của bạn yêu cầu bạn phải tự implement backward() cho từng module. PyTorch thì không. Nó ghi lại mọi phép toán trên tensor vào một directed acyclic graph (computational graph), rồi duyệt ngược graph đó để tự động tính gradient.

```mermaid
graph LR
    x["x (leaf)"] --> mul["*"]
    w["w (leaf, requires_grad)"] --> mul
    mul --> add["+"]
    b["b (leaf, requires_grad)"] --> add
    add --> loss["loss"]
    loss --> |".backward()"| add
    add --> |"grad"| b
    add --> |"grad"| mul
    mul --> |"grad"| w
```

Điểm khác biệt then chốt so với framework của bạn: PyTorch dùng tape-based autodiff. Mỗi phép toán được ghi thêm vào một "tape" (băng ghi) trong lúc forward pass. Gọi `.backward()` sẽ phát lại (replay) tape đó theo chiều ngược.

```python
x = torch.randn(3, requires_grad=True)
y = x ** 2 + 3 * x
z = y.sum()
z.backward()
print(x.grad)  # dz/dx = 2x + 3
```

Ba quy tắc của autograd:

1. Chỉ các leaf tensor có `requires_grad=True` mới tích lũy gradient
2. Gradient tích lũy theo mặc định, gọi `optimizer.zero_grad()` trước mỗi backward pass
3. `torch.no_grad()` tắt việc theo dõi gradient (dùng lúc evaluation)

### nn.Module

`nn.Module` là base class cho mọi thành phần neural network trong PyTorch. Bạn đã xây dựng abstraction này ở Lesson 10 rồi. Phiên bản của PyTorch bổ sung thêm khả năng tự động đăng ký parameter (automatic parameter registration), tự động phát hiện module lồng nhau (recursive module discovery), quản lý device, và serialization qua state dict.

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x
```

Khi bạn gán một `nn.Module` hoặc `nn.Parameter` làm attribute trong `__init__`, PyTorch sẽ tự động đăng ký nó. `model.parameters()` thu thập đệ quy mọi parameter đã đăng ký. Đây là lý do bạn không bao giờ phải tự tay gom weight lại như bạn từng làm trong mini framework.

Các khối xây dựng (building block) chính:

| Module | What it does | Parameters |
|--------|-------------|------------|
| nn.Linear(in, out) | Wx + b | in*out + out |
| nn.Conv2d(in_ch, out_ch, k) | Convolution 2D | in_ch*out_ch*k*k + out_ch |
| nn.BatchNorm1d(features) | Chuẩn hóa activation | 2 * features |
| nn.Dropout(p) | Zero hóa ngẫu nhiên | 0 |
| nn.ReLU() | max(0, x) | 0 |
| nn.GELU() | Gaussian Error Linear Unit | 0 |
| nn.Embedding(vocab, dim) | Bảng tra cứu (lookup table) | vocab * dim |
| nn.LayerNorm(dim) | Chuẩn hóa theo từng sample | 2 * dim |

### Loss Functions and Optimizers

PyTorch cung cấp sẵn các phiên bản production-ready cho mọi thứ bạn đã tự xây dựng.

**Loss function** (từ `torch.nn`):

| Loss | Task | Input |
|------|------|-------|
| nn.MSELoss() | Regression | Shape bất kỳ |
| nn.CrossEntropyLoss() | Phân loại đa lớp (multi-class classification) | Logits (không phải softmax) |
| nn.BCEWithLogitsLoss() | Phân loại nhị phân (binary classification) | Logits (không phải sigmoid) |
| nn.L1Loss() | Regression (robust) | Shape bất kỳ |
| nn.CTCLoss() | Căn chỉnh chuỗi (sequence alignment) | Log probability |

Lưu ý: `CrossEntropyLoss` kết hợp `LogSoftmax` + `NLLLoss` bên trong. Hãy truyền vào logits thô, không phải output đã qua softmax. Đây là lỗi phổ biến khiến gradient sai một cách âm thầm (không báo lỗi).

**Optimizer** (từ `torch.optim`):

| Optimizer | When to use | Typical LR |
|-----------|-------------|-----------|
| SGD(params, lr, momentum) | CNN, pipeline đã tune kỹ | 0.01-0.1 |
| Adam(params, lr) | Điểm khởi đầu mặc định | 1e-3 |
| AdamW(params, lr, weight_decay) | Transformer, fine-tuning | 1e-4-1e-3 |
| LBFGS(params) | Quy mô nhỏ, bậc hai (second-order) | 1.0 |

### The Training Loop

Mọi training loop trong PyTorch đều theo cùng một pattern 5 bước. Bạn đã biết điều này từ Lesson 10 rồi.

```mermaid
sequenceDiagram
    participant D as DataLoader
    participant M as Model
    participant L as Loss fn
    participant O as Optimizer

    loop Each Epoch
        D->>M: batch = next(dataloader)
        M->>L: predictions = model(batch)
        L->>L: loss = criterion(predictions, targets)
        L->>M: loss.backward()
        O->>M: optimizer.step()
        O->>O: optimizer.zero_grad()
    end
```

Pattern chuẩn (canonical):

```python
for epoch in range(num_epochs):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
```

Năm dòng code bên trong batch loop. Năm dòng code đã train GPT-4, Stable Diffusion, và LLaMA. Architecture thay đổi. Data thay đổi. Năm dòng code này thì không.

### Dataset and DataLoader

`Dataset` của PyTorch là một abstract class với hai method: `__len__` và `__getitem__`. `DataLoader` bọc nó lại với khả năng batching, shuffling, và load dữ liệu đa tiến trình (multi-process).

```python
from torch.utils.data import Dataset, DataLoader

class MNISTDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)
```

`num_workers=4` sinh ra 4 process để load dữ liệu song song trong lúc GPU đang train trên batch hiện tại. Với các workload bị giới hạn bởi tốc độ đọc đĩa (disk-bound), như ảnh lớn hoặc audio, riêng việc này thôi cũng có thể tăng gấp đôi tốc độ training.

### GPU Training

Chuyển model sang GPU:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
```

Việc này chuyển đệ quy mọi parameter và buffer sang GPU. Sau đó chuyển từng batch trong lúc training:

```python
inputs, targets = inputs.to(device), targets.to(device)
```

**Mixed precision** giảm một nửa lượng bộ nhớ sử dụng và tăng gấp đôi throughput trên các GPU hiện đại (A100, H100, RTX 4090) bằng cách chạy forward/backward ở float16 trong khi vẫn giữ master weight ở float32:

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler()
for inputs, targets in loader:
    with autocast(device_type="cuda"):
        outputs = model(inputs)
        loss = criterion(outputs, targets)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
```

### Comparison: Mini Framework vs PyTorch vs JAX

| Feature | Mini Framework (L10) | PyTorch | JAX |
|---------|---------------------|---------|-----|
| Autodiff | Tự viết backward() thủ công | Autograd dạng tape (tape-based) | Functional transform |
| Execution | Eager (vòng lặp Python) | Eager (kernel C++) | Traced + JIT compile |
| GPU support | Không | Có (CUDA, ROCm, MPS) | Có (CUDA, TPU) |
| Speed (MNIST MLP) | ~300s/epoch | ~0.5s/epoch | ~0.3s/epoch |
| Module system | Custom Module class tự viết | nn.Module | Hàm stateless (Flax/Equinox) |
| Debugging | print() | print(), pdb, breakpoint() | Khó hơn (JIT tracing làm hỏng print) |
| Ecosystem | Không có | Hugging Face, Lightning, timm | Flax, Optax, Orbax |
| Learning curve | Bạn đã tự xây nó | Trung bình | Dốc (functional paradigm) |
| Production use | Bài toán demo (toy) | Meta, OpenAI, Anthropic, HF | Google DeepMind, Midjourney |

```figure
dropout-mask
```

## Build It

Một MLP 3 layer được train trên MNIST chỉ dùng các PyTorch primitive thuần túy. Không dùng high-level wrapper nào. Không dùng `torchvision.datasets`. Chúng ta sẽ tự download và parse raw data.

### Step 1: Load MNIST From Raw Files

MNIST được cung cấp dưới dạng 4 file đã gzip: training images (60,000 x 28 x 28), training labels, test images (10,000 x 28 x 28), test labels. Chúng ta sẽ download chúng và parse định dạng binary.

```python
import torch
import torch.nn as nn
import struct
import gzip
import urllib.request
import os

def download_mnist(path="./mnist_data"):
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    os.makedirs(path, exist_ok=True)
    for f in files:
        filepath = os.path.join(path, f)
        if not os.path.exists(filepath):
            urllib.request.urlretrieve(base_url + f, filepath)

def load_images(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = f.read()
        images = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        images = images.reshape(num, rows * cols).float() / 255.0
    return images

def load_labels(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        data = f.read()
        labels = torch.frombuffer(bytearray(data), dtype=torch.uint8).long()
    return labels
```

### Step 2: Define the Model

Một MLP 3 layer: 784 -> 256 -> 128 -> 10. Activation ReLU. Dropout để regularize. Không dùng batch norm để giữ mọi thứ đơn giản.

```python
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)
```

Output layer tạo ra 10 logit thô (một logit cho mỗi chữ số). Không có softmax, `CrossEntropyLoss` đã xử lý việc đó ở bên trong rồi.

Số lượng parameter: 784*256 + 256 + 256*128 + 128 + 128*10 + 10 = 235,146. Rất nhỏ theo tiêu chuẩn hiện đại. GPT-2 small có 124M. Model này train xong chỉ trong vài giây.

### Step 3: Training Loop

Pattern chuẩn forward-loss-backward-step.

```python
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total
```

Chú ý `torch.no_grad()` trong lúc evaluation. Nó tắt autograd, giảm bộ nhớ sử dụng và tăng tốc inference. Nếu không có nó, PyTorch sẽ xây một computational graph mà bạn chẳng bao giờ dùng đến.

### Step 4: Wire Everything Together

```python
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    download_mnist()
    train_images = load_images("./mnist_data/train-images-idx3-ubyte.gz")
    train_labels = load_labels("./mnist_data/train-labels-idx1-ubyte.gz")
    test_images = load_images("./mnist_data/t10k-images-idx3-ubyte.gz")
    test_labels = load_labels("./mnist_data/t10k-labels-idx1-ubyte.gz")

    train_dataset = torch.utils.data.TensorDataset(train_images, train_labels)
    test_dataset = torch.utils.data.TensorDataset(test_images, test_labels)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=64, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=256, shuffle=False
    )

    model = MNISTModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}")
    print(f"Parameters: {num_params:,}")
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Test samples: {len(test_dataset):,}")
    print()

    for epoch in range(10):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )
        print(
            f"Epoch {epoch+1:2d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
        )

    torch.save(model.state_dict(), "mnist_mlp.pt")
    print(f"\nModel saved to mnist_mlp.pt")
    print(f"Final test accuracy: {test_acc:.4f}")
```

Output mong đợi sau 10 epoch: ~97.8% test accuracy. Thời gian training trên CPU: ~30 giây. Trên GPU: ~5 giây. Trên mini framework của bạn với cùng architecture: ~45 phút.

## Use It

### Quick Comparison: Mini Framework vs PyTorch

| Mini Framework (Lesson 10) | PyTorch |
|---------------------------|---------|
| `model = Sequential(Linear(784, 256), ReLU(), ...)` | `model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), ...)` |
| `pred = model.forward(x)` | `pred = model(x)` |
| `optimizer.zero_grad()` | `optimizer.zero_grad()` |
| `grad = criterion.backward()` sau đó `model.backward(grad)` | `loss.backward()` |
| `optimizer.step()` | `optimizer.step()` |
| Không có GPU | `model.to("cuda")` |
| Tự viết backward thủ công cho từng module | Autograd xử lý mọi thứ |

Interface gần như giống hệt nhau. Khác biệt nằm ở toàn bộ những gì bên dưới (under the hood).

### Saving and Loading Models

```python
torch.save(model.state_dict(), "model.pt")

model = MNISTModel()
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()
```

Luôn luôn save `state_dict()` (dictionary chứa các parameter), không save model object. Việc save model object dùng pickle, và nó sẽ hỏng khi bạn refactor code. State dict thì portable (di động, dùng lại được ở nơi khác).

### Learning Rate Scheduling

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=10
)
for epoch in range(10):
    train_one_epoch(model, train_loader, criterion, optimizer, device)
    scheduler.step()
```

PyTorch cung cấp sẵn hơn 15 scheduler: StepLR, ExponentialLR, CosineAnnealingLR, OneCycleLR, ReduceLROnPlateau. Tất cả đều cắm vào cùng một optimizer interface.

## Ship It

Bài học này tạo ra hai artifact:

- `outputs/prompt-pytorch-debugger.md`, một prompt để chẩn đoán các lỗi training PyTorch thường gặp
- `outputs/skill-pytorch-patterns.md`, một tài liệu tham khảo (skill reference) về các pattern training trong PyTorch

## Exercises

1. **Thêm batch normalization.** Chèn `nn.BatchNorm1d` sau mỗi linear layer (trước activation). So sánh test accuracy và tốc độ training so với phiên bản chỉ dùng dropout. Batch norm nên đạt 98%+ trong ít epoch hơn.

2. **Implement một learning rate finder.** Train trong một epoch với learning rate tăng theo cấp số nhân (từ 1e-7 đến 1.0). Vẽ đồ thị loss theo LR. LR tối ưu là ngay trước điểm loss bắt đầu tăng trở lại. Dùng kết quả này để chọn LR tốt hơn cho model MNIST.

3. **Port sang GPU với mixed precision.** Thêm `torch.amp.autocast` và `GradScaler` vào training loop. Đo throughput (samples/second) khi có và không có mixed precision trên GPU. Trên A100, hãy kỳ vọng tốc độ tăng khoảng ~2 lần.

4. **Xây dựng một custom Dataset.** Download Fashion-MNIST (cùng định dạng với MNIST nhưng là các món đồ quần áo). Implement một class `FashionMNISTDataset(Dataset)` với `__getitem__` và `__len__`. Train cùng một MLP và so sánh accuracy. Fashion-MNIST khó hơn, hãy kỳ vọng khoảng ~88% so với ~98%.

5. **Thay Adam bằng SGD + momentum.** Train với `SGD(params, lr=0.01, momentum=0.9)`. So sánh đường cong hội tụ (convergence curve). Sau đó thêm một `CosineAnnealingLR` scheduler và xem SGD có bắt kịp Adam ở epoch 10 hay không.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Tensor | "Một mảng đa chiều" | Một mảng có kiểu dữ liệu (typed), nhận biết device (device-aware), với khả năng tự động đạo hàm được tích hợp sẵn vào mọi phép toán |
| Autograd | "Backprop tự động" | Một hệ thống dạng tape, ghi lại các phép toán trong lúc forward pass, rồi phát lại theo chiều ngược để tính gradient chính xác |
| nn.Module | "Một layer" | Base class cho bất kỳ khối tính toán khả vi (differentiable) nào, tự đăng ký parameter, hỗ trợ lồng nhau (nesting), xử lý chế độ train/eval |
| state_dict | "Weight của model" | Một OrderedDict ánh xạ tên parameter sang tensor, là biểu diễn có thể serialize và portable của một model đã train |
| .backward() | "Tính gradient" | Duyệt ngược computational graph, tính toán và tích lũy gradient cho mọi leaf tensor có requires_grad=True |
| .to(device) | "Chuyển sang GPU" | Chuyển đệ quy toàn bộ parameter và buffer sang device được chỉ định (CPU, CUDA, MPS) |
| DataLoader | "Data pipeline" | Một iterator thực hiện batching, shuffling, và tùy chọn song song hóa việc load data từ một Dataset |
| Mixed precision | "Dùng float16" | Train với forward/backward ở float16 để tăng tốc, trong khi vẫn giữ master weight ở float32 để đảm bảo ổn định số học (numerical stability) |
| Eager execution | "Chạy ngay lập tức" | Các phép toán thực thi ngay khi được gọi, không bị trì hoãn đến bước compile sau này, đây là lựa chọn thiết kế cốt lõi tạo nên khác biệt giữa PyTorch và TF 1.x |
| zero_grad | "Reset gradient" | Đặt toàn bộ gradient của parameter về 0 trước backward pass tiếp theo, vì PyTorch tích lũy gradient theo mặc định |

## Further Reading

- Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library" (2019), paper gốc giải thích các đánh đổi (tradeoff) trong thiết kế của PyTorch
- PyTorch Tutorials: "Learning PyTorch with Examples" (https://pytorch.org/tutorials/beginner/pytorch_with_examples.html), lộ trình chính thức đi từ tensor đến nn.Module
- PyTorch Performance Tuning Guide (https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html), về mixed precision, DataLoader workers, pinned memory, và các tối ưu hóa khác dùng trong production
- Horace He, "Making Deep Learning Go Brrrr" (https://horace.io/brrr_intro.html), giải thích tại sao training trên GPU lại nhanh, cùng các chiến lược tối ưu hóa đặc thù cho PyTorch
