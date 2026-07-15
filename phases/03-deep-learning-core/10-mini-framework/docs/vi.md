# Tự xây dựng Mini Framework của riêng bạn

> Bạn đã xây dựng neuron, layer, network, backprop, activation, loss function, optimizer, regularization, khởi tạo trọng số, và LR schedule. Tất cả đều là những mảnh ghép riêng lẻ. Giờ hãy ghép chúng lại thành một framework. Không phải PyTorch. Không phải TensorFlow. Của bạn.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Toàn bộ Phase 03 (Lesson 01-09)
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Xây dựng một framework deep learning hoàn chỉnh (~500 dòng) với Module, Linear, ReLU, Sigmoid, Dropout, BatchNorm, Sequential, các loss function, optimizer, và DataLoader
- Giải thích abstraction Module (forward, backward, parameters) và vì sao việc chuyển đổi chế độ train/eval là cần thiết
- Ghép toàn bộ các thành phần thành một training loop hoạt động được, huấn luyện một mạng 4 layer để phân loại vòng tròn (circle classification)
- Ánh xạ từng thành phần trong framework của bạn với thành phần tương ứng trong PyTorch (nn.Module, nn.Sequential, optim.Adam, DataLoader)

## Vấn đề

Bạn có mười bài học chứa các khối xây dựng nằm rải rác trong nhiều file riêng lẻ. Một class `Value` ở đây, một training loop ở kia, khởi tạo trọng số ở một file khác, learning rate schedule lại nằm ở một file khác nữa. Để huấn luyện một mạng, bạn phải copy-paste từ năm bài học khác nhau rồi tự tay ghép chúng lại với nhau.

Đó chính là vấn đề mà framework giải quyết. PyTorch cho bạn `nn.Module`, `nn.Sequential`, `optim.Adam`, `DataLoader`, và một pattern training loop kết nối tất cả lại. TensorFlow cho bạn `keras.Layer`, `keras.Sequential`, `keras.optimizers.Adam`. Đây không phải phép màu. Chúng là các pattern tổ chức giúp bạn định nghĩa, huấn luyện, và đánh giá mạng mà không phải tái tạo lại toàn bộ phần "ống dẫn" (plumbing) mỗi lần.

Bạn sẽ xây dựng đúng thứ đó trong ~500 dòng Python. Không dùng numpy. Không phụ thuộc thư viện ngoài. Một framework có thể định nghĩa bất kỳ mạng feedforward nào, huấn luyện nó bằng SGD hoặc Adam, chia batch dữ liệu, áp dụng dropout và batch normalization, dùng bất kỳ activation nào, và lên lịch learning rate.

Khi hoàn thành, bạn sẽ hiểu chính xác điều gì xảy ra khi viết `model = nn.Sequential(...)` trong PyTorch. Bạn sẽ hiểu vì sao `model.train()` và `model.eval()` tồn tại. Bạn sẽ hiểu vì sao `optimizer.zero_grad()` là một lệnh gọi riêng biệt. Bạn sẽ hiểu tất cả những điều đó, vì bạn đã tự xây dựng tất cả.

## Khái niệm

### Abstraction Module

Mọi layer trong PyTorch đều kế thừa từ `nn.Module`. Một Module có ba trách nhiệm:

1. **forward()** -- tính output từ input
2. **parameters()** -- trả về toàn bộ trọng số có thể huấn luyện
3. **backward()** -- tính gradient (trong PyTorch được autograd xử lý ngầm, còn ở framework của chúng ta thì phải viết tường minh)

Một Linear layer là một Module. Một ReLU activation là một Module. Một dropout layer là một Module. Một batch normalization layer là một Module. Tất cả đều dùng chung một interface.

### Container Sequential

`nn.Sequential` nối các Module lại với nhau. Forward pass: đưa dữ liệu qua Module 1, rồi Module 2, rồi Module 3. Backward pass: đi ngược lại chuỗi đó. Bản thân container cũng là một Module, nó có forward(), parameters(), và backward(). Đây là composite pattern: một chuỗi các Module thì tự nó cũng là một Module.

### Chế độ Training và Evaluation

Dropout ngẫu nhiên đặt về 0 một số neuron trong lúc huấn luyện nhưng cho mọi thứ đi qua nguyên vẹn trong lúc đánh giá. Batch normalization dùng thống kê của batch trong lúc huấn luyện nhưng dùng running average trong lúc đánh giá. Các phương thức `train()` và `eval()` chuyển đổi hành vi này. Mọi Module đều có một cờ (flag) `training`.

### Optimizer

Optimizer cập nhật tham số dựa trên gradient của chúng. SGD: `param -= lr * grad`. Adam: duy trì các ước lượng momentum và variance, rồi mới cập nhật. Optimizer không hề biết gì về kiến trúc mạng, nó chỉ nhìn thấy một danh sách phẳng (flat list) gồm các tham số và gradient tương ứng của chúng.

### DataLoader

Việc chia batch quan trọng vì hai lý do. Thứ nhất, bạn không thể chứa toàn bộ dataset trong bộ nhớ với các bài toán lớn. Thứ hai, mini-batch gradient descent tạo ra nhiễu (noise) giúp thoát khỏi các local minima. DataLoader chia dữ liệu thành các batch và có thể xáo trộn (shuffle) giữa các epoch.

### Kiến trúc Framework

```mermaid
graph TD
    subgraph "Modules"
        Linear["Linear<br/>W*x + b"]
        ReLU["ReLU<br/>max(0, x)"]
        Sigmoid["Sigmoid<br/>1/(1+e^-x)"]
        Dropout["Dropout<br/>random zero mask"]
        BatchNorm["BatchNorm<br/>normalize activations"]
    end

    subgraph "Containers"
        Sequential["Sequential<br/>chains modules"]
    end

    subgraph "Loss Functions"
        MSE["MSELoss<br/>(pred - target)^2"]
        BCE["BCELoss<br/>binary cross-entropy"]
    end

    subgraph "Optimizers"
        SGD["SGD<br/>param -= lr * grad"]
        Adam["Adam<br/>adaptive moments"]
    end

    subgraph "Data"
        DataLoader["DataLoader<br/>batching + shuffle"]
    end

    Sequential --> |"contains"| Linear
    Sequential --> |"contains"| ReLU
    Sequential --> |"forward/backward"| MSE
    SGD --> |"updates"| Sequential
    DataLoader --> |"feeds"| Sequential
```

### Training Loop

```mermaid
sequenceDiagram
    participant DL as DataLoader
    participant M as Model
    participant L as Loss
    participant O as Optimizer

    loop Each Epoch
        DL->>M: batch of inputs
        M->>M: forward pass (layer by layer)
        M->>L: predictions
        L->>L: compute loss
        L->>M: backward pass (gradients)
        M->>O: parameters + gradients
        O->>M: updated parameters
        O->>O: zero gradients
    end
```

### Cây phân cấp Module

```mermaid
classDiagram
    class Module {
        +forward(x)
        +backward(grad)
        +parameters()
        +train()
        +eval()
    }

    class Linear {
        -weights
        -biases
        +forward(x)
        +backward(grad)
    }

    class ReLU {
        +forward(x)
        +backward(grad)
    }

    class Sequential {
        -modules[]
        +forward(x)
        +backward(grad)
        +parameters()
    }

    Module <|-- Linear
    Module <|-- ReLU
    Module <|-- Sequential
    Sequential *-- Module
```

```figure
gradient-clipping
```

## Thực hành xây dựng

### Bước 1: Class cơ sở Module

Interface trừu tượng mà mọi layer đều triển khai.

```python
class Module:
    def __init__(self):
        self.training = True

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

    def parameters(self):
        return []

    def train(self):
        self.training = True

    def eval(self):
        self.training = False
```

### Bước 2: Linear Layer

Khối xây dựng nền tảng. Lưu trữ trọng số và bias, tính Wx + b ở forward, và gradient của trọng số/input ở backward.

```python
import math
import random


class Linear(Module):
    def __init__(self, fan_in, fan_out):
        super().__init__()
        std = math.sqrt(2.0 / fan_in)
        self.weights = [[random.gauss(0, std) for _ in range(fan_in)] for _ in range(fan_out)]
        self.biases = [0.0] * fan_out
        self.weight_grads = [[0.0] * fan_in for _ in range(fan_out)]
        self.bias_grads = [0.0] * fan_out
        self.fan_in = fan_in
        self.fan_out = fan_out
        self.input = None

    def forward(self, x):
        self.input = x
        output = []
        for i in range(self.fan_out):
            val = self.biases[i]
            for j in range(self.fan_in):
                val += self.weights[i][j] * x[j]
            output.append(val)
        return output

    def backward(self, grad):
        input_grad = [0.0] * self.fan_in
        for i in range(self.fan_out):
            self.bias_grads[i] += grad[i]
            for j in range(self.fan_in):
                self.weight_grads[i][j] += grad[i] * self.input[j]
                input_grad[j] += grad[i] * self.weights[i][j]
        return input_grad

    def parameters(self):
        params = []
        for i in range(self.fan_out):
            for j in range(self.fan_in):
                params.append((self.weights, i, j, self.weight_grads))
            params.append((self.biases, i, None, self.bias_grads))
        return params
```

### Bước 3: Các Module activation

ReLU, Sigmoid, và Tanh dưới dạng Module. Mỗi module cache lại những gì nó cần cho backward pass.

```python
class ReLU(Module):
    def __init__(self):
        super().__init__()
        self.mask = None

    def forward(self, x):
        self.mask = [1.0 if v > 0 else 0.0 for v in x]
        return [max(0.0, v) for v in x]

    def backward(self, grad):
        return [g * m for g, m in zip(grad, self.mask)]


class Sigmoid(Module):
    def __init__(self):
        super().__init__()
        self.output = None

    def forward(self, x):
        self.output = []
        for v in x:
            v = max(-500, min(500, v))
            self.output.append(1.0 / (1.0 + math.exp(-v)))
        return self.output

    def backward(self, grad):
        return [g * o * (1 - o) for g, o in zip(grad, self.output)]


class Tanh(Module):
    def __init__(self):
        super().__init__()
        self.output = None

    def forward(self, x):
        self.output = [math.tanh(v) for v in x]
        return self.output

    def backward(self, grad):
        return [g * (1 - o * o) for g, o in zip(grad, self.output)]
```

### Bước 4: Module Dropout

Ngẫu nhiên đặt về 0 các phần tử trong lúc huấn luyện. Scale các phần tử còn lại theo hệ số 1/(1-p) để giá trị kỳ vọng giữ nguyên. Không làm gì cả trong lúc đánh giá.

```python
class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p
        self.mask = None

    def forward(self, x):
        if not self.training:
            return x
        self.mask = [0.0 if random.random() < self.p else 1.0 / (1 - self.p) for _ in x]
        return [v * m for v, m in zip(x, self.mask)]

    def backward(self, grad):
        if self.mask is None:
            return grad
        return [g * m for g, m in zip(grad, self.mask)]
```

### Bước 5: Module BatchNorm

Chuẩn hóa activation về mean 0 và variance 1 cho từng feature trên toàn batch. Duy trì thống kê chạy (running statistics) cho chế độ eval.

```python
class BatchNorm(Module):
    def __init__(self, size, momentum=0.1, eps=1e-5):
        super().__init__()
        self.size = size
        self.gamma = [1.0] * size
        self.beta = [0.0] * size
        self.gamma_grads = [0.0] * size
        self.beta_grads = [0.0] * size
        self.running_mean = [0.0] * size
        self.running_var = [1.0] * size
        self.momentum = momentum
        self.eps = eps
        self.x_norm = None
        self.std_inv = None
        self.batch_input = None

    def forward_batch(self, batch):
        batch_size = len(batch)
        output_batch = []

        if self.training:
            mean = [0.0] * self.size
            for sample in batch:
                for j in range(self.size):
                    mean[j] += sample[j]
            mean = [m / batch_size for m in mean]

            var = [0.0] * self.size
            for sample in batch:
                for j in range(self.size):
                    var[j] += (sample[j] - mean[j]) ** 2
            var = [v / batch_size for v in var]

            self.std_inv = [1.0 / math.sqrt(v + self.eps) for v in var]

            self.x_norm = []
            self.batch_input = batch
            for sample in batch:
                normed = [(sample[j] - mean[j]) * self.std_inv[j] for j in range(self.size)]
                self.x_norm.append(normed)
                output = [self.gamma[j] * normed[j] + self.beta[j] for j in range(self.size)]
                output_batch.append(output)

            for j in range(self.size):
                self.running_mean[j] = (1 - self.momentum) * self.running_mean[j] + self.momentum * mean[j]
                self.running_var[j] = (1 - self.momentum) * self.running_var[j] + self.momentum * var[j]
        else:
            std_inv = [1.0 / math.sqrt(v + self.eps) for v in self.running_var]
            for sample in batch:
                normed = [(sample[j] - self.running_mean[j]) * std_inv[j] for j in range(self.size)]
                output = [self.gamma[j] * normed[j] + self.beta[j] for j in range(self.size)]
                output_batch.append(output)

        return output_batch

    def forward(self, x):
        result = self.forward_batch([x])
        return result[0]

    def backward(self, grad):
        if self.x_norm is None:
            return grad
        for j in range(self.size):
            self.gamma_grads[j] += self.x_norm[0][j] * grad[j]
            self.beta_grads[j] += grad[j]
        return [grad[j] * self.gamma[j] * self.std_inv[j] for j in range(self.size)]

    def parameters(self):
        params = []
        for j in range(self.size):
            params.append((self.gamma, j, None, self.gamma_grads))
            params.append((self.beta, j, None, self.beta_grads))
        return params
```

### Bước 6: Container Sequential

Nối các module lại với nhau. Forward đi từ trái sang phải, backward đi từ phải sang trái.

```python
class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()
        self.modules = list(modules)

    def forward(self, x):
        for module in self.modules:
            x = module.forward(x)
        return x

    def backward(self, grad):
        for module in reversed(self.modules):
            grad = module.backward(grad)
        return grad

    def parameters(self):
        params = []
        for module in self.modules:
            params.extend(module.parameters())
        return params

    def train(self):
        self.training = True
        for module in self.modules:
            module.train()

    def eval(self):
        self.training = False
        for module in self.modules:
            module.eval()
```

### Bước 7: Các Loss Function

MSE và Binary Cross-Entropy. Mỗi hàm trả về giá trị loss và cung cấp một backward() trả về gradient.

```python
class MSELoss:
    def __call__(self, predicted, target):
        self.predicted = predicted
        self.target = target
        n = len(predicted)
        self.loss = sum((p - t) ** 2 for p, t in zip(predicted, target)) / n
        return self.loss

    def backward(self):
        n = len(self.predicted)
        return [2 * (p - t) / n for p, t in zip(self.predicted, self.target)]


class BCELoss:
    def __call__(self, predicted, target):
        self.predicted = predicted
        self.target = target
        eps = 1e-7
        n = len(predicted)
        self.loss = 0
        for p, t in zip(predicted, target):
            p = max(eps, min(1 - eps, p))
            self.loss += -(t * math.log(p) + (1 - t) * math.log(1 - p))
        self.loss /= n
        return self.loss

    def backward(self):
        eps = 1e-7
        n = len(self.predicted)
        grads = []
        for p, t in zip(self.predicted, self.target):
            p = max(eps, min(1 - eps, p))
            grads.append((-t / p + (1 - t) / (1 - p)) / n)
        return grads
```

### Bước 8: Các optimizer SGD và Adam

Cả hai đều nhận vào một danh sách tham số và cập nhật trọng số dựa trên gradient.

```python
class SGD:
    def __init__(self, parameters, lr=0.01):
        self.params = parameters
        self.lr = lr

    def step(self):
        for container, i, j, grad_container in self.params:
            if j is not None:
                container[i][j] -= self.lr * grad_container[i][j]
            else:
                container[i] -= self.lr * grad_container[i]

    def zero_grad(self):
        for container, i, j, grad_container in self.params:
            if j is not None:
                grad_container[i][j] = 0.0
            else:
                grad_container[i] = 0.0


class Adam:
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = parameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [0.0] * len(parameters)
        self.v = [0.0] * len(parameters)

    def step(self):
        self.t += 1
        for idx, (container, i, j, grad_container) in enumerate(self.params):
            if j is not None:
                g = grad_container[i][j]
            else:
                g = grad_container[i]

            self.m[idx] = self.beta1 * self.m[idx] + (1 - self.beta1) * g
            self.v[idx] = self.beta2 * self.v[idx] + (1 - self.beta2) * g * g

            m_hat = self.m[idx] / (1 - self.beta1 ** self.t)
            v_hat = self.v[idx] / (1 - self.beta2 ** self.t)

            update = self.lr * m_hat / (math.sqrt(v_hat) + self.eps)

            if j is not None:
                container[i][j] -= update
            else:
                container[i] -= update

    def zero_grad(self):
        for container, i, j, grad_container in self.params:
            if j is not None:
                grad_container[i][j] = 0.0
            else:
                grad_container[i] = 0.0
```

### Bước 9: DataLoader

Chia dữ liệu thành các batch, có thể xáo trộn mỗi epoch.

```python
class DataLoader:
    def __init__(self, data, batch_size=32, shuffle=True):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        indices = list(range(len(self.data)))
        if self.shuffle:
            random.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]
            batch = [self.data[i] for i in batch_indices]
            inputs = [item[0] for item in batch]
            targets = [item[1] for item in batch]
            yield inputs, targets

    def __len__(self):
        return (len(self.data) + self.batch_size - 1) // self.batch_size
```

### Bước 10: Huấn luyện một mạng 4 layer để phân loại vòng tròn

Ghép mọi thứ lại với nhau. Định nghĩa một model, chọn một loss, chọn một optimizer, chạy training loop.

```python
def make_circle_data(n=500, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], [label]))
    return data


def train():
    random.seed(42)

    model = Sequential(
        Linear(2, 16),
        ReLU(),
        Linear(16, 16),
        ReLU(),
        Linear(16, 8),
        ReLU(),
        Linear(8, 1),
        Sigmoid(),
    )

    criterion = BCELoss()
    optimizer = Adam(model.parameters(), lr=0.01)

    data = make_circle_data(500)
    split = int(len(data) * 0.8)
    train_data = data[:split]
    test_data = data[split:]

    loader = DataLoader(train_data, batch_size=16, shuffle=True)

    model.train()

    for epoch in range(100):
        total_loss = 0
        total_correct = 0
        total_samples = 0

        for batch_inputs, batch_targets in loader:
            batch_loss = 0
            for x, t in zip(batch_inputs, batch_targets):
                pred = model.forward(x)
                loss = criterion(pred, t)
                batch_loss += loss

                optimizer.zero_grad()
                grad = criterion.backward()
                model.backward(grad)
                optimizer.step()

                predicted_class = 1.0 if pred[0] >= 0.5 else 0.0
                if predicted_class == t[0]:
                    total_correct += 1
                total_samples += 1

            total_loss += batch_loss

        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples * 100

        if epoch % 10 == 0 or epoch == 99:
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.6f} | Train Accuracy: {accuracy:.1f}%")

    model.eval()
    correct = 0
    for x, t in test_data:
        pred = model.forward(x)
        predicted_class = 1.0 if pred[0] >= 0.5 else 0.0
        if predicted_class == t[0]:
            correct += 1
    test_accuracy = correct / len(test_data) * 100
    print(f"\nTest Accuracy: {test_accuracy:.1f}% ({correct}/{len(test_data)})")

    return model, test_accuracy
```

## Áp dụng thực tế

Đây là phiên bản PyTorch tương đương với những gì bạn vừa xây dựng:

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.ReLU(),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
    nn.Sigmoid(),
)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(100):
    model.train()
    for inputs, targets in dataloader:
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_predictions = model(test_inputs)
```

Cấu trúc giống hệt nhau. `Sequential`, `Linear`, `ReLU`, `Sigmoid`, `BCELoss`, `Adam`, `zero_grad`, `backward`, `step`, `train`, `eval`. Mọi khái niệm đều ánh xạ một đối một. Điểm khác biệt là PyTorch xử lý autograd tự động (không cần tự viết backward() trong từng module), chạy trên GPU, và đã được tối ưu qua nhiều năm. Nhưng bộ khung thì vẫn y hệt.

Giờ đây, khi nhìn vào code PyTorch, bạn biết chính xác điều gì đang xảy ra ở từng dòng. Sự thấu hiểu đó chính là mục đích của tất cả những điều này.

## Sản phẩm bàn giao

Bài học này tạo ra:
- `outputs/prompt-framework-architect.md` -- một prompt để thiết kế kiến trúc mạng neural bằng các abstraction của framework

## Bài tập

1. Thêm một class `SoftmaxCrossEntropyLoss` cho bài toán phân loại nhiều lớp. Softmax các prediction, tính cross-entropy loss, và xử lý backward pass kết hợp. Thử nghiệm trên một dataset xoắn ốc (spiral) 3 lớp.

2. Triển khai lịch trình learning rate ngay trong optimizer: thêm một phương thức `set_lr()` và tích hợp lịch cosine từ Lesson 09. Huấn luyện bộ phân loại vòng tròn với warmup + cosine rồi so sánh với LR cố định.

3. Thêm phương thức `save()` và `load()` vào Sequential để serialize toàn bộ trọng số ra file JSON và load lại. Kiểm chứng rằng model được load lại cho ra prediction giống hệt model gốc.

4. Triển khai weight decay (L2 regularization) trong optimizer Adam. Thêm một tham số `weight_decay` để co dần trọng số về 0 sau mỗi bước. So sánh huấn luyện với decay=0 và decay=0.01.

5. Thay thế training loop từng mẫu (per-sample) bằng cách tích lũy gradient theo đúng nghĩa mini-batch: tích lũy gradient trên toàn bộ mẫu trong một batch, rồi chia cho batch size và thực hiện một bước optimizer duy nhất. Đo xem điều này có thay đổi tốc độ hội tụ hay không.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Module | "Một layer" | Abstraction nền tảng trong một framework, bất kỳ thứ gì có forward(), backward(), và parameters() |
| Sequential | "Xếp chồng các layer theo thứ tự" | Một container nối các module lại, áp dụng chúng tuần tự cho forward và ngược lại cho backward |
| Forward pass | "Chạy mạng" | Tính output bằng cách đưa input qua từng module theo thứ tự |
| Backward pass | "Tính gradient" | Lan truyền gradient của loss qua từng module theo chiều ngược lại để tính gradient của tham số |
| Parameters | "Các trọng số có thể huấn luyện" | Toàn bộ giá trị trong mạng mà optimizer có thể cập nhật, gồm weight và bias |
| Optimizer | "Thứ cập nhật trọng số" | Một thuật toán dùng gradient để cập nhật tham số, triển khai SGD, Adam, hoặc các quy tắc khác |
| DataLoader | "Thứ đưa dữ liệu vào" | Một iterator chia dataset thành các batch, có thể xáo trộn giữa các epoch |
| Training mode | "model.train()" | Một cờ (flag) bật hành vi ngẫu nhiên (stochastic) như dropout và batch normalization dùng thống kê của batch |
| Evaluation mode | "model.eval()" | Một cờ tắt dropout và dùng thống kê chạy (running statistics) cho batch normalization |
| Zero grad | "Xóa gradient" | Đặt lại toàn bộ gradient của tham số về 0 trước khi tính gradient cho batch tiếp theo |

## Đọc thêm

- Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library" (2019) -- bài báo mô tả các quyết định thiết kế của PyTorch
- Chollet, "Deep Learning with Python, Second Edition" (2021) -- Chương 3 trình bày phần bên trong của Keras với cùng abstraction module/layer
- Johnson, "Tiny-DNN" (https://github.com/tiny-dnn/tiny-dnn) -- một framework deep learning C++ dạng header-only, giúp hiểu rõ phần bên trong của framework
