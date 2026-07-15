# Regularization

> Model của bạn đạt 99% trên training data và 60% trên test data. Nó đã ghi nhớ (memorize) thay vì học. Regularization là "khoản thuế" bạn đánh vào độ phức tạp để ép model phải generalize (khái quát hóa).

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Lesson 03.06 (Optimizers)
**Thời gian:** ~75 phút

## Learning Objectives

- Implement dropout với inverted scaling, L2 weight decay, batch normalization, layer normalization, và RMSNorm từ đầu (from scratch)
- Đo train-test accuracy gap và chẩn đoán overfitting bằng các thí nghiệm regularization
- Giải thích tại sao transformers dùng LayerNorm thay vì BatchNorm và tại sao các LLM hiện đại ưa chuộng RMSNorm
- Áp dụng đúng tổ hợp các kỹ thuật regularization dựa trên mức độ nghiêm trọng của overfitting

## The Problem

Một neural network với đủ số lượng parameters có thể ghi nhớ (memorize) bất kỳ dataset nào. Đây không phải giả thuyết suông, Zhang et al. (2017) đã chứng minh điều này bằng cách train các network tiêu chuẩn trên ImageNet với random labels. Các network đạt training loss gần bằng 0 trên các gán nhãn hoàn toàn ngẫu nhiên. Chúng đã ghi nhớ một triệu cặp input-output ngẫu nhiên mà không hề có pattern nào để học. Training loss hoàn hảo. Test accuracy bằng 0.

Đây chính là vấn đề overfitting, và nó càng trở nên tệ hơn khi model càng lớn. GPT-3 có 175 tỷ parameters. Training set có khoảng 500 tỷ tokens. Với số lượng parameters lớn như vậy, model có đủ capacity để ghi nhớ nguyên văn một phần đáng kể của training data. Nếu không có regularization, nó sẽ chỉ "nhả lại" (regurgitate) các ví dụ training thay vì học các pattern có thể khái quát hóa.

Khoảng cách giữa hiệu năng training và hiệu năng test chính là overfitting gap. Mỗi kỹ thuật trong bài học này tấn công khoảng cách đó từ một góc độ khác nhau. Dropout ép network không phụ thuộc vào bất kỳ một neuron đơn lẻ nào. Weight decay ngăn không cho bất kỳ weight nào phát triển quá lớn. Batch normalization làm mượt loss landscape để optimizer tìm được các minima phẳng hơn, dễ generalize hơn. Layer normalization làm điều tương tự nhưng hoạt động được ở những nơi batch normalization thất bại (batch nhỏ, sequence có độ dài thay đổi). RMSNorm làm việc đó nhanh hơn 10% bằng cách bỏ đi phép tính mean. Mỗi kỹ thuật đều đơn giản. Nhưng kết hợp lại, chúng chính là sự khác biệt giữa một model chỉ biết ghi nhớ và một model biết generalize.

## The Concept

### The Overfitting Spectrum

Mọi model đều nằm ở đâu đó trên một phổ (spectrum) từ underfitting (quá đơn giản để nắm bắt pattern) đến overfitting (quá phức tạp đến mức nắm bắt cả noise). Điểm cân bằng (sweet spot) nằm ở giữa, và regularization đẩy model về phía đó từ phía overfit.

```mermaid
graph LR
    Under["Underfitting<br/>Train: 60%<br/>Test: 58%<br/>Model too simple"] --> Good["Good Fit<br/>Train: 95%<br/>Test: 92%<br/>Generalizes well"]
    Good --> Over["Overfitting<br/>Train: 99.9%<br/>Test: 65%<br/>Memorized noise"]

    Dropout["Dropout"] -->|"Pushes left"| Over
    WD["Weight Decay"] -->|"Pushes left"| Over
    BN["BatchNorm"] -->|"Pushes left"| Over
    Aug["Data Augmentation"] -->|"Pushes left"| Over
```

### Dropout

Kỹ thuật regularization đơn giản nhất nhưng lại có cách diễn giải thanh lịch nhất. Trong lúc training, ngẫu nhiên đặt output của mỗi neuron về 0 với xác suất p.

```
output = activation(z) * mask    where mask[i] ~ Bernoulli(1 - p)
```

Với p = 0.5, một nửa số neuron bị zero hóa ở mỗi forward pass. Network buộc phải học các representation dư thừa (redundant) vì nó không thể đoán trước neuron nào sẽ khả dụng. Điều này ngăn chặn co-adaptation, tức là các neuron học cách phụ thuộc vào sự hiện diện của một số neuron cụ thể khác.

Cách diễn giải theo hướng ensemble: một network với N neuron cùng với dropout tạo ra 2^N subnetwork khả dĩ (mọi tổ hợp neuron nào bật hay tắt). Training với dropout xấp xỉ việc training đồng thời toàn bộ 2^N subnetwork đó, mỗi subnetwork trên các mini-batch khác nhau. Ở thời điểm test, bạn dùng toàn bộ neuron (không dropout) và scale output theo (1 - p) để khớp với giá trị kỳ vọng trong lúc training. Điều này tương đương với việc lấy trung bình dự đoán của 2^N subnetwork, một ensemble khổng lồ chỉ từ một model duy nhất.

Trong thực tế, việc scale được áp dụng trong lúc training thay vì testing (inverted dropout):

```
During training:  output = activation(z) * mask / (1 - p)
During testing:   output = activation(z)   (no change needed)
```

Cách này gọn hơn vì code lúc test hoàn toàn không cần biết đến sự tồn tại của dropout.

Tỷ lệ mặc định: p = 0.1 cho transformers, p = 0.5 cho MLPs, p = 0.2-0.3 cho CNNs. Dropout càng cao thì regularization càng mạnh, và rủi ro underfitting càng lớn.

### Weight Decay (L2 Regularization)

Cộng thêm magnitude bình phương của toàn bộ weight vào loss:

```
total_loss = task_loss + (lambda / 2) * sum(w_i^2)
```

Gradient của thành phần regularization này là lambda * w. Nghĩa là ở mỗi step, mỗi weight bị co lại (shrink) về phía 0 theo một tỷ lệ tương ứng với magnitude của nó. Weight càng lớn càng bị phạt nặng. Model bị đẩy về phía các nghiệm mà không có weight nào chiếm ưu thế tuyệt đối.

Tại sao điều này giúp ích cho generalization: các model bị overfit thường có weight lớn, khuếch đại noise trong training data. Weight decay giữ cho weight nhỏ, điều này giới hạn capacity thực tế của model và buộc nó phải dựa vào các feature bền vững, dễ generalize thay vì các đặc điểm ngẫu nhiên đã ghi nhớ.

Hyperparameter lambda kiểm soát cường độ. Các giá trị điển hình:

- 0.01 cho AdamW trên transformers
- 1e-4 cho SGD trên CNNs
- 0.1 cho các model bị overfit nặng

Như đã bàn ở lesson 06: weight decay và L2 regularization tương đương nhau trong SGD nhưng không tương đương trong Adam. Luôn dùng AdamW (decoupled weight decay) khi training với Adam.

### Batch Normalization

Chuẩn hóa (normalize) output của mỗi layer trên toàn bộ mini-batch trước khi truyền sang layer tiếp theo.

Với một mini-batch các activation tại một layer nào đó:

```
mu = (1/B) * sum(x_i)           (batch mean)
sigma^2 = (1/B) * sum((x_i - mu)^2)   (batch variance)
x_hat = (x_i - mu) / sqrt(sigma^2 + eps)   (normalize)
y = gamma * x_hat + beta        (scale and shift)
```

Gamma và beta là các learnable parameters cho phép network "hủy" (undo) việc chuẩn hóa nếu đó là lựa chọn tối ưu. Nếu không có chúng, bạn sẽ ép output của mọi layer phải có zero-mean unit-variance, điều mà network chưa chắc đã muốn.

**Sự khác biệt giữa training và inference:** Trong lúc training, mu và sigma được tính từ mini-batch hiện tại. Trong lúc inference, bạn dùng running average được tích lũy trong quá trình training (exponential moving average với momentum = 0.1, nghĩa là 90% giá trị cũ + 10% giá trị mới).

Lý do BatchNorm hiệu quả vẫn còn đang được tranh luận. Paper gốc cho rằng nó giảm "internal covariate shift" (sự thay đổi phân phối của input các layer khi các layer trước đó được cập nhật). Santurkar et al. (2018) đã chỉ ra rằng cách giải thích này sai. Lý do thực sự: BatchNorm làm cho loss landscape mượt hơn. Gradient dễ dự đoán hơn, các hằng số Lipschitz nhỏ hơn, và optimizer có thể lấy các bước (step) lớn hơn một cách an toàn. Đây là lý do BatchNorm cho phép bạn dùng learning rate cao hơn và hội tụ nhanh hơn.

BatchNorm có một hạn chế cơ bản: nó phụ thuộc vào batch statistics. Với batch size 1, mean và variance vô nghĩa. Với batch nhỏ (< 32), các thống kê bị noisy và làm giảm hiệu năng. Điều này quan trọng với các tác vụ như object detection (nơi memory giới hạn batch size) và language modeling (nơi độ dài sequence thay đổi).

### Layer Normalization

Chuẩn hóa trên các feature thay vì trên batch. Với một sample đơn lẻ:

```
mu = (1/D) * sum(x_j)           (feature mean)
sigma^2 = (1/D) * sum((x_j - mu)^2)   (feature variance)
x_hat = (x_j - mu) / sqrt(sigma^2 + eps)
y = gamma * x_hat + beta
```

D là feature dimension. Mỗi sample được chuẩn hóa độc lập, không phụ thuộc vào batch size. Đây là lý do transformers dùng LayerNorm thay vì BatchNorm. Sequences có độ dài thay đổi, batch size thường nhỏ (hoặc bằng 1 trong lúc generation), và phép tính giống hệt nhau giữa training và inference.

LayerNorm trong transformers được áp dụng sau mỗi self-attention block và mỗi feed-forward block (Post-LN), hoặc trước chúng (Pre-LN, ổn định hơn khi training).

### RMSNorm

LayerNorm nhưng bỏ đi phép trừ mean. Được đề xuất bởi Zhang & Sennrich (2019).

```
rms = sqrt((1/D) * sum(x_j^2))
y = gamma * x / rms
```

Chỉ vậy thôi. Không tính mean, không có tham số beta. Quan sát cho thấy: việc re-centering (trừ mean) trong LayerNorm đóng góp rất ít vào hiệu năng của model, nhưng lại tốn chi phí tính toán. Loại bỏ nó cho ra cùng độ chính xác nhưng giảm khoảng 10% overhead.

LLaMA, LLaMA 2, LLaMA 3, Mistral, và hầu hết các LLM hiện đại đều dùng RMSNorm thay vì LayerNorm. Ở quy mô hàng tỷ parameters và hàng nghìn tỷ tokens, khoản tiết kiệm 10% đó là rất đáng kể.

### Normalization Comparison

```mermaid
graph TD
    subgraph "Batch Normalization"
        BN_D["Normalize across BATCH<br/>for each feature"]
        BN_S["Batch: [x1, x2, x3, x4]<br/>Feature 1: normalize [x1f1, x2f1, x3f1, x4f1]"]
        BN_P["Needs batch > 32<br/>Different train vs eval<br/>Used in CNNs"]
    end
    subgraph "Layer Normalization"
        LN_D["Normalize across FEATURES<br/>for each sample"]
        LN_S["Sample x1: normalize [f1, f2, f3, f4]"]
        LN_P["Batch-independent<br/>Same train vs eval<br/>Used in Transformers"]
    end
    subgraph "RMS Normalization"
        RN_D["Like LayerNorm<br/>but skip mean subtraction"]
        RN_S["Just divide by RMS<br/>No centering"]
        RN_P["10% faster than LayerNorm<br/>Same accuracy<br/>Used in LLaMA, Mistral"]
    end
```

### Data Augmentation as Regularization

Không phải là chỉnh sửa model mà là chỉnh sửa data. Biến đổi (transform) input của training trong khi vẫn giữ nguyên label:

- Images: random crop, flip, rotation, color jitter, cutout
- Text: synonym replacement, back-translation, random deletion
- Audio: time stretch, pitch shift, noise addition

Hiệu ứng giống hệt như regularization: nó làm tăng kích thước hiệu dụng (effective size) của training set, khiến model khó ghi nhớ các ví dụ cụ thể hơn. Một model chỉ nhìn thấy mỗi hình ảnh một lần ở dạng gốc có thể ghi nhớ nó. Một model nhìn thấy 50 phiên bản augmented của mỗi hình ảnh buộc phải học cấu trúc bất biến (invariant structure).

### Early Stopping

Regularizer đơn giản nhất: dừng training khi validation loss bắt đầu tăng lên. Tại thời điểm đó model chưa bị overfit. Trong thực tế, bạn theo dõi validation loss mỗi epoch, lưu lại model tốt nhất, và tiếp tục training trong một khoảng "patience" (thường 5-20 epoch). Nếu validation loss không cải thiện trong khoảng patience đó, bạn dừng lại và load lại model đã lưu tốt nhất.

### When to Apply What

```mermaid
flowchart TD
    Gap{"Train-test<br/>accuracy gap?"} -->|"> 10%"| Heavy["Heavy regularization"]
    Gap -->|"5-10%"| Medium["Moderate regularization"]
    Gap -->|"< 5%"| Light["Light regularization"]

    Heavy --> D5["Dropout p=0.3-0.5"]
    Heavy --> WD2["Weight decay 0.01-0.1"]
    Heavy --> Aug["Aggressive data augmentation"]
    Heavy --> ES["Early stopping"]

    Medium --> D3["Dropout p=0.1-0.2"]
    Medium --> WD1["Weight decay 0.001-0.01"]
    Medium --> Norm["BatchNorm or LayerNorm"]

    Light --> D1["Dropout p=0.05-0.1"]
    Light --> WD0["Weight decay 1e-4"]
```

```figure
l2-regularization
```

## Build It

### Step 1: Dropout (Train and Eval Mode)

```python
import random
import math


class Dropout:
    def __init__(self, p=0.5):
        self.p = p
        self.training = True
        self.mask = None

    def forward(self, x):
        if not self.training:
            return list(x)
        self.mask = []
        output = []
        for val in x:
            if random.random() < self.p:
                self.mask.append(0)
                output.append(0.0)
            else:
                self.mask.append(1)
                output.append(val / (1 - self.p))
        return output

    def backward(self, grad_output):
        grads = []
        for g, m in zip(grad_output, self.mask):
            if m == 0:
                grads.append(0.0)
            else:
                grads.append(g / (1 - self.p))
        return grads
```

### Step 2: L2 Weight Decay

```python
def l2_regularization(weights, lambda_reg):
    penalty = 0.0
    for w in weights:
        penalty += w * w
    return lambda_reg * 0.5 * penalty

def l2_gradient(weights, lambda_reg):
    return [lambda_reg * w for w in weights]
```

### Step 3: Batch Normalization

```python
class BatchNorm:
    def __init__(self, num_features, momentum=0.1, eps=1e-5):
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.eps = eps
        self.momentum = momentum
        self.running_mean = [0.0] * num_features
        self.running_var = [1.0] * num_features
        self.training = True
        self.num_features = num_features

    def forward(self, batch):
        batch_size = len(batch)
        if self.training:
            mean = [0.0] * self.num_features
            for sample in batch:
                for j in range(self.num_features):
                    mean[j] += sample[j]
            mean = [m / batch_size for m in mean]

            var = [0.0] * self.num_features
            for sample in batch:
                for j in range(self.num_features):
                    var[j] += (sample[j] - mean[j]) ** 2
            var = [v / batch_size for v in var]

            for j in range(self.num_features):
                self.running_mean[j] = (1 - self.momentum) * self.running_mean[j] + self.momentum * mean[j]
                self.running_var[j] = (1 - self.momentum) * self.running_var[j] + self.momentum * var[j]
        else:
            mean = list(self.running_mean)
            var = list(self.running_var)

        self.x_hat = []
        output = []
        for sample in batch:
            normalized = []
            out_sample = []
            for j in range(self.num_features):
                x_h = (sample[j] - mean[j]) / math.sqrt(var[j] + self.eps)
                normalized.append(x_h)
                out_sample.append(self.gamma[j] * x_h + self.beta[j])
            self.x_hat.append(normalized)
            output.append(out_sample)
        return output
```

### Step 4: Layer Normalization

```python
class LayerNorm:
    def __init__(self, num_features, eps=1e-5):
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.eps = eps
        self.num_features = num_features

    def forward(self, x):
        mean = sum(x) / len(x)
        var = sum((xi - mean) ** 2 for xi in x) / len(x)

        self.x_hat = []
        output = []
        for j in range(self.num_features):
            x_h = (x[j] - mean) / math.sqrt(var + self.eps)
            self.x_hat.append(x_h)
            output.append(self.gamma[j] * x_h + self.beta[j])
        return output
```

### Step 5: RMSNorm

```python
class RMSNorm:
    def __init__(self, num_features, eps=1e-6):
        self.gamma = [1.0] * num_features
        self.eps = eps
        self.num_features = num_features

    def forward(self, x):
        rms = math.sqrt(sum(xi * xi for xi in x) / len(x) + self.eps)
        output = []
        for j in range(self.num_features):
            output.append(self.gamma[j] * x[j] / rms)
        return output
```

### Step 6: Training With and Without Regularization

```python
def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))


def make_circle_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], label))
    return data


class RegularizedNetwork:
    def __init__(self, hidden_size=16, lr=0.05, dropout_p=0.0, weight_decay=0.0):
        random.seed(0)
        self.hidden_size = hidden_size
        self.lr = lr
        self.dropout_p = dropout_p
        self.weight_decay = weight_decay
        self.dropout = Dropout(p=dropout_p) if dropout_p > 0 else None

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def forward(self, x, training=True):
        self.x = x
        self.z1 = []
        self.h = []
        for i in range(self.hidden_size):
            z = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.z1.append(z)
            self.h.append(max(0.0, z))

        if self.dropout and training:
            self.dropout.training = True
            self.h = self.dropout.forward(self.h)
        elif self.dropout:
            self.dropout.training = False
            self.h = self.dropout.forward(self.h)

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def backward(self, target):
        eps = 1e-15
        p = max(eps, min(1 - eps, self.out))
        d_loss = -(target / p) + (1 - target) / (1 - p)
        d_sigmoid = self.out * (1 - self.out)
        d_out = d_loss * d_sigmoid

        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            d_h = d_out * self.w2[i] * d_relu
            self.w2[i] -= self.lr * (d_out * self.h[i] + self.weight_decay * self.w2[i])
            for j in range(2):
                self.w1[i][j] -= self.lr * (d_h * self.x[j] + self.weight_decay * self.w1[i][j])
            self.b1[i] -= self.lr * d_h
        self.b2 -= self.lr * d_out

    def evaluate(self, data):
        correct = 0
        total_loss = 0.0
        for x, y in data:
            pred = self.forward(x, training=False)
            eps = 1e-15
            p = max(eps, min(1 - eps, pred))
            total_loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
            if (pred >= 0.5) == (y >= 0.5):
                correct += 1
        return total_loss / len(data), correct / len(data) * 100

    def train_model(self, train_data, test_data, epochs=300):
        history = []
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            for x, y in train_data:
                pred = self.forward(x, training=True)
                self.backward(y)
                eps = 1e-15
                p = max(eps, min(1 - eps, pred))
                total_loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            train_loss = total_loss / len(train_data)
            train_acc = correct / len(train_data) * 100
            test_loss, test_acc = self.evaluate(test_data)
            history.append((train_loss, train_acc, test_loss, test_acc))
            if epoch % 75 == 0 or epoch == epochs - 1:
                gap = train_acc - test_acc
                print(f"    Epoch {epoch:3d}: train_acc={train_acc:.1f}%, test_acc={test_acc:.1f}%, gap={gap:.1f}%")
        return history
```

## Use It

PyTorch cung cấp toàn bộ normalization và regularization dưới dạng module:

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
)

model.train()
out_train = model(torch.randn(32, 784))

model.eval()
out_test = model(torch.randn(1, 784))
```

Việc chuyển đổi `model.train()` / `model.eval()` là cực kỳ quan trọng. Nó bật/tắt dropout và báo cho BatchNorm biết là nên dùng batch statistics hay running statistics. Quên gọi `model.eval()` trước khi inference là một trong những lỗi phổ biến nhất trong deep learning. Test accuracy của bạn sẽ dao động ngẫu nhiên vì dropout vẫn đang hoạt động và BatchNorm vẫn đang dùng mini-batch statistics.

Với transformers, pattern lại khác:

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, nhead=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attended, _ = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attended))
        x = self.norm2(x + self.ff(x))
        return x
```

LayerNorm, chứ không phải BatchNorm. Dropout p=0.1, chứ không phải p=0.5. Đây là các giá trị mặc định của transformer.

## Ship It

Bài học này tạo ra:
- `outputs/prompt-regularization-advisor.md`, một prompt chẩn đoán overfitting và đề xuất chiến lược regularization phù hợp

## Exercises

1. Implement spatial dropout cho dữ liệu 2D: thay vì drop từng neuron riêng lẻ, drop toàn bộ feature channel. Mô phỏng điều này bằng cách coi các nhóm feature liên tiếp như các channel và drop nguyên cả nhóm. So sánh train-test gap với dropout tiêu chuẩn trên circle dataset với hidden_size=32.

2. Implement label smoothing từ lesson 05 kết hợp với dropout từ bài học này. Train với bốn cấu hình: không dùng gì cả, chỉ dropout, chỉ label smoothing, cả hai. Đo train-test accuracy gap cuối cùng cho từng cấu hình. Tổ hợp nào cho gap nhỏ nhất?

3. Thêm một BatchNorm layer giữa hidden layer và activation trong network circle-dataset của bạn. Train với và không có BatchNorm ở các learning rate 0.01, 0.05, và 0.1. BatchNorm sẽ cho phép training ổn định ở learning rate cao hơn, nơi mà network thuần (vanilla) bị phân kỳ (diverge).

4. Implement early stopping: theo dõi test loss mỗi epoch, lưu lại weight tốt nhất, và dừng nếu test loss không cải thiện sau 20 epoch. Chạy regularized network trong 1000 epoch. Báo cáo epoch nào có test accuracy tốt nhất và bạn tiết kiệm được bao nhiêu epoch tính toán.

5. So sánh LayerNorm với RMSNorm trên một network 4 layer (không chỉ 2 layer). Khởi tạo cả hai với cùng bộ weight. Train trong 200 epoch và so sánh accuracy cuối cùng, tốc độ training (thời gian mỗi epoch), và độ lớn gradient tại layer đầu tiên. Kiểm chứng rằng RMSNorm nhanh hơn mà vẫn giữ cùng độ chính xác.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Overfitting | "Model đã ghi nhớ data" | Khi hiệu năng training của model vượt trội đáng kể so với hiệu năng test, cho thấy nó đã học noise thay vì signal |
| Regularization | "Ngăn overfitting" | Bất kỳ kỹ thuật nào ràng buộc độ phức tạp của model để cải thiện generalization: dropout, weight decay, normalization, augmentation |
| Dropout | "Xóa neuron ngẫu nhiên" | Zero hóa các neuron ngẫu nhiên trong lúc training với xác suất p, buộc phải học các representation dư thừa; tương đương với training một ensemble |
| Weight decay | "L2 penalty" | Co toàn bộ weight về phía 0 bằng cách trừ đi lambda * w ở mỗi step; phạt độ phức tạp thông qua magnitude của weight |
| Batch normalization | "Chuẩn hóa theo batch" | Chuẩn hóa output của layer theo chiều batch bằng batch statistics trong lúc training và running average trong lúc inference |
| Layer normalization | "Chuẩn hóa theo sample" | Chuẩn hóa trên các feature trong mỗi sample; không phụ thuộc batch, dùng trong transformers nơi batch size thay đổi |
| RMSNorm | "LayerNorm không có mean" | Root mean square normalization; bỏ phép trừ mean của LayerNorm để tăng tốc 10% với độ chính xác tương đương |
| Early stopping | "Dừng trước khi overfit" | Dừng training khi validation loss ngừng cải thiện; regularizer đơn giản nhất, thường dùng kèm với các kỹ thuật khác |
| Data augmentation | "Nhiều data hơn từ ít data" | Biến đổi input training (flip, crop, noise) để tăng kích thước hiệu dụng của dataset và ép học tính bất biến (invariance) |
| Generalization gap | "Train-test split" | Khoảng cách giữa hiệu năng training và test; regularization nhằm mục đích tối thiểu hóa khoảng cách này |

## Further Reading

- Srivastava et al., "Dropout: A Simple Way to Prevent Neural Networks from Overfitting" (2014), paper gốc về dropout với cách diễn giải ensemble và nhiều thí nghiệm mở rộng
- Ioffe & Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift" (2015), giới thiệu BatchNorm và quy trình training của nó, một trong những paper deep learning được trích dẫn nhiều nhất
- Zhang & Sennrich, "Root Mean Square Layer Normalization" (2019), cho thấy RMSNorm đạt độ chính xác ngang LayerNorm với chi phí tính toán thấp hơn; được LLaMA và Mistral áp dụng
- Zhang et al., "Understanding Deep Learning Requires Rethinking Generalization" (2017), paper mang tính bước ngoặt cho thấy neural network có thể ghi nhớ random labels, thách thức các quan điểm truyền thống về generalization
