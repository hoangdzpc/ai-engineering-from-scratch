# Optimizers

> Gradient descent cho bạn biết nên di chuyển theo hướng nào. Nó không nói gì về việc nên đi xa bao nhiêu hay nhanh bao nhiêu. SGD giống như một chiếc la bàn. Adam giống như GPS có dữ liệu giao thông theo thời gian thực.

**Type:** Build
**Languages:** Python
**Prerequisites:** Lesson 03.05 (Loss Functions)
**Time:** ~75 minutes

## Learning Objectives

- Cài đặt các optimizer SGD, SGD with momentum, Adam, và AdamW từ đầu bằng Python
- Giải thích cách bias correction của Adam bù trừ cho các moment estimate được khởi tạo bằng 0 ở những bước huấn luyện đầu tiên
- Chứng minh vì sao AdamW cho khả năng generalization tốt hơn Adam kết hợp L2 regularization trên cùng một task
- Chọn đúng optimizer và các hyperparameter mặc định phù hợp cho transformer, CNN, GAN, và fine-tuning

## The Problem

Bạn đã tính xong gradient. Bạn biết weight số 4.721 cần giảm 0.003 để giảm loss. Nhưng 0.003 theo đơn vị nào? Được scale theo cái gì? Và liệu bạn có nên di chuyển cùng một lượng ở step 1 như ở step 1.000 không?

Vanilla gradient descent áp dụng cùng một learning rate cho mọi parameter ở mọi bước: w = w - lr * gradient. Điều này tạo ra ba vấn đề khiến việc huấn luyện neural network trở nên khó khăn trong thực tế.

Thứ nhất là dao động (oscillation). Loss landscape hiếm khi có hình dạng như một cái bát trơn tru. Nó thường giống một thung lũng dài và hẹp hơn. Gradient chỉ theo hướng cắt ngang thung lũng (hướng dốc), chứ không theo dọc thung lũng (hướng thoải). Gradient descent bật qua bật lại theo chiều hẹp trong khi chỉ tiến được rất ít theo chiều có ích. Bạn đã từng thấy điều này: loss giảm nhanh rồi chững lại, không phải vì model đã hội tụ mà vì nó đang dao động qua lại.

Thứ hai, việc dùng một learning rate duy nhất cho tất cả các parameter là sai. Một số weight cần các bước cập nhật lớn (chúng đang ở giai đoạn đầu, underfitting). Một số khác chỉ cần cập nhật rất nhỏ (chúng đã gần giá trị tối ưu). Một learning rate phù hợp với nhóm đầu sẽ phá hỏng nhóm sau, và ngược lại.

Thứ ba là saddle point. Ở không gian nhiều chiều, loss landscape có những vùng phẳng rộng lớn nơi gradient gần bằng 0. Vanilla SGD bò qua những vùng này với tốc độ bằng gradient, tức là gần như bằng 0. Model trông như bị kẹt. Nhưng thực ra nó không hề bị kẹt, nó chỉ đang ở một vùng phẳng, phía bên kia vẫn có hướng đi xuống hữu ích. Vấn đề là SGD không có cơ chế nào để đẩy nó vượt qua vùng đó.

Adam giải quyết được cả ba vấn đề trên. Nó duy trì hai running average cho mỗi parameter, gồm mean gradient (momentum, xử lý dao động) và mean squared gradient (adaptive rate, xử lý sự khác biệt về scale giữa các parameter). Kết hợp với bias correction cho vài bước đầu, nó cho bạn một optimizer duy nhất hoạt động tốt trên 80% các bài toán chỉ với hyperparameter mặc định. Bài học này sẽ xây dựng Adam từ đầu để bạn hiểu chính xác khi nào và vì sao nó thất bại ở 20% còn lại.

## The Concept

### Stochastic Gradient Descent (SGD)

Đây là optimizer đơn giản nhất. Tính gradient trên một mini-batch rồi bước theo hướng ngược lại.

```
w = w - lr * gradient
```

"Stochastic" nghĩa là bạn dùng một tập con dữ liệu ngẫu nhiên (mini-batch) để ước lượng gradient, thay vì dùng toàn bộ dataset. Sự nhiễu (noise) này thực ra lại có ích, nó giúp thoát khỏi các local minima quá nhọn. Nhưng noise cũng chính là nguyên nhân gây ra dao động.

Learning rate là tham số duy nhất bạn cần chỉnh. Quá cao: loss sẽ phân kỳ (diverge). Quá thấp: việc huấn luyện sẽ mất rất nhiều thời gian. Giá trị tối ưu phụ thuộc vào kiến trúc, dữ liệu, batch size, và giai đoạn hiện tại của quá trình huấn luyện. Với vanilla SGD trên các mạng hiện đại, giá trị điển hình nằm trong khoảng từ 0.01 đến 0.1. Nhưng ngay cả trong một lần huấn luyện duy nhất, learning rate lý tưởng cũng thay đổi theo thời gian.

### Momentum

Phép ẩn dụ "quả bóng lăn xuống dốc" tuy đã bị dùng nhiều nhưng vẫn khá chính xác. Thay vì chỉ bước theo gradient hiện tại, bạn duy trì một vận tốc (velocity) tích lũy các gradient trong quá khứ.

```
m_t = beta * m_{t-1} + gradient
w = w - lr * m_t
```

Beta (thường là 0.9) kiểm soát lượng lịch sử được giữ lại. Với beta = 0.9, momentum xấp xỉ trung bình của 10 gradient gần nhất (1 / (1 - 0.9) = 10).

Vì sao điều này khắc phục được hiện tượng dao động: các gradient cùng hướng sẽ cộng dồn lại với nhau. Các gradient đổi chiều liên tục sẽ triệt tiêu lẫn nhau. Trong thung lũng hẹp đó, thành phần "cắt ngang" đổi dấu ở mỗi bước và bị làm giảm biên độ (dampened). Thành phần "dọc theo" thung lũng thì luôn ổn định theo một hướng và được khuếch đại. Kết quả là sự tăng tốc mượt mà theo hướng có ích.

Số liệu thực tế: chỉ dùng SGD trên một loss landscape có điều kiện xấu (badly conditioned) có thể cần tới 10.000 bước. SGD kèm momentum (beta=0.9) thường chỉ cần 3.000-5.000 bước cho cùng bài toán đó. Đây không phải là một cải thiện nhỏ.

### RMSProp

Đây là phương pháp adaptive learning rate theo từng parameter đầu tiên thực sự hiệu quả. Được Hinton đề xuất trong một bài giảng trên Coursera (chưa từng được công bố chính thức).

```
s_t = beta * s_{t-1} + (1 - beta) * gradient^2
w = w - lr * gradient / (sqrt(s_t) + epsilon)
```

s_t theo dõi running average của bình phương gradient. Những parameter có gradient lớn liên tục sẽ bị chia cho một số lớn (learning rate hiệu dụng nhỏ hơn). Những parameter có gradient nhỏ sẽ bị chia cho một số nhỏ (learning rate hiệu dụng lớn hơn).

Điều này giải quyết được vấn đề "một learning rate cho tất cả các parameter". Một weight đã liên tục nhận được các cập nhật lớn thì có lẽ đã gần đạt giá trị mục tiêu, cần làm chậm lại. Một weight chỉ nhận được các cập nhật nhỏ có thể vẫn chưa được huấn luyện đủ, cần được đẩy nhanh hơn.

Epsilon (thường là 1e-8) ngăn phép chia cho 0 khi một parameter chưa từng được cập nhật.

### Adam: Momentum + RMSProp

Adam kết hợp cả hai ý tưởng trên. Nó duy trì hai exponential moving average cho mỗi parameter:

```
m_t = beta1 * m_{t-1} + (1 - beta1) * gradient        (first moment: mean)
v_t = beta2 * v_{t-1} + (1 - beta2) * gradient^2       (second moment: variance)
```

**Bias correction** là chi tiết then chốt mà hầu hết các bài giải thích đều bỏ qua. Ở step 1, m_1 = (1 - beta1) * gradient. Với beta1 = 0.9, giá trị này là 0.1 * gradient, tức là nhỏ hơn thực tế tới mười lần. Moving average khi đó vẫn chưa "khởi động" (warmed up) xong. Bias correction bù trừ cho điều này:

```
m_hat = m_t / (1 - beta1^t)
v_hat = v_t / (1 - beta2^t)
```

Ở step 1 với beta1 = 0.9: m_hat = m_1 / (1 - 0.9) = m_1 / 0.1 = đúng bằng gradient thực tế. Ở step 100: (1 - 0.9^100) xấp xỉ 1.0, nên phần hiệu chỉnh gần như biến mất. Bias correction chỉ có ý nghĩa trong khoảng 10 bước đầu và trở nên không đáng kể sau khoảng 50 bước.

Công thức cập nhật:

```
w = w - lr * m_hat / (sqrt(v_hat) + epsilon)
```

Các giá trị mặc định của Adam: lr = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8. Những giá trị mặc định này hoạt động tốt cho 80% các bài toán. Khi chúng không hiệu quả, hãy đổi lr trước tiên. Sau đó mới đến beta2. Gần như không bao giờ cần thay đổi beta1 hay epsilon.

### AdamW: Weight Decay Done Right

L2 regularization cộng thêm lambda * w^2 vào loss. Trong vanilla SGD, điều này tương đương với weight decay (trừ đi lambda * w khỏi weight ở mỗi bước). Nhưng trong Adam, sự tương đương này không còn đúng nữa.

Nhận định then chốt của Loshchilov & Hutter: khi bạn cộng L2 vào loss rồi để Adam xử lý gradient, adaptive learning rate cũng sẽ scale luôn cả phần regularization. Các parameter có variance gradient lớn sẽ nhận ít regularization hơn. Các parameter có variance nhỏ sẽ nhận nhiều regularization hơn. Đây không phải điều bạn mong muốn, bạn muốn regularization đồng đều bất kể thống kê gradient ra sao.

AdamW khắc phục điều này bằng cách áp dụng weight decay trực tiếp lên các weight, sau bước cập nhật của Adam:

```
w = w - lr * m_hat / (sqrt(v_hat) + epsilon) - lr * lambda * w
```

Thành phần weight decay (lr * lambda * w) không bị scale bởi hệ số adaptive của Adam. Mọi parameter đều bị co lại (shrink) theo cùng một tỷ lệ.

Điều này nghe có vẻ là một chi tiết nhỏ nhặt. Nhưng không hề. AdamW hội tụ tới các giải pháp tốt hơn so với Adam kết hợp L2 regularization trên hầu như mọi task. Đây là optimizer mặc định trong PyTorch khi huấn luyện transformer, diffusion model, và phần lớn các kiến trúc hiện đại. BERT, GPT, LLaMA, Stable Diffusion, tất cả đều được huấn luyện bằng AdamW.

### Learning Rate: The Most Important Hyperparameter

```mermaid
graph TD
    LR["Learning Rate"] --> TooHigh["Too high (lr > 0.01)"]
    LR --> JustRight["Just right"]
    LR --> TooLow["Too low (lr < 0.00001)"]

    TooHigh --> Diverge["Loss explodes<br/>NaN weights<br/>Training crashes"]
    JustRight --> Converge["Loss decreases steadily<br/>Reaches good minimum<br/>Generalizes well"]
    TooLow --> Stall["Loss decreases slowly<br/>Gets stuck in suboptimal minimum<br/>Wastes compute"]

    JustRight --> Schedule["Usually needs scheduling"]
    Schedule --> Warmup["Warmup: ramp from 0 to max<br/>First 1-10% of training"]
    Schedule --> Decay["Decay: reduce over time<br/>Cosine or linear"]
```

Nếu chỉ được chỉnh một hyperparameter duy nhất, hãy chỉnh learning rate. Một thay đổi 10 lần ở learning rate có tác động lớn hơn bất kỳ quyết định kiến trúc nào bạn sẽ đưa ra. Các giá trị mặc định phổ biến:

- SGD: lr = 0.01 đến 0.1
- Adam/AdamW: lr = 1e-4 đến 3e-4
- Fine-tuning các model đã pretrain: lr = 1e-5 đến 5e-5
- Learning rate warmup: tăng tuyến tính trong 1-10% số bước đầu tiên

### Optimizer Comparison

```mermaid
flowchart LR
    subgraph "Optimization Path"
        SGD_P["SGD<br/>Oscillates across valley<br/>Slow but finds flat minima"]
        Mom_P["SGD + Momentum<br/>Smoother path<br/>3x faster than SGD"]
        Adam_P["Adam<br/>Adapts per-parameter<br/>Fast convergence"]
        AdamW_P["AdamW<br/>Adam + proper decay<br/>Best generalization"]
    end
    SGD_P --> Mom_P --> Adam_P --> AdamW_P
```

### When Each Optimizer Wins

```mermaid
flowchart TD
    Task["What are you training?"] --> Type{"Model type?"}

    Type -->|"Transformer / LLM"| AdamW["AdamW<br/>lr=1e-4, wd=0.01-0.1"]
    Type -->|"CNN / ResNet"| SGD_M["SGD + Momentum<br/>lr=0.1, momentum=0.9"]
    Type -->|"GAN"| Adam2["Adam<br/>lr=2e-4, beta1=0.5"]
    Type -->|"Fine-tuning"| AdamW2["AdamW<br/>lr=2e-5, wd=0.01"]
    Type -->|"Don't know yet"| Default["Start with AdamW<br/>lr=3e-4, wd=0.01"]
```

```figure
optimizer-trajectory
```

## Build It

### Step 1: Vanilla SGD

```python
class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        for i in range(len(params)):
            params[i] -= self.lr * grads[i]
```

### Step 2: SGD with Momentum

```python
class SGDMomentum:
    def __init__(self, lr=0.01, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.velocities = None

    def step(self, params, grads):
        if self.velocities is None:
            self.velocities = [0.0] * len(params)
        for i in range(len(params)):
            self.velocities[i] = self.beta * self.velocities[i] + grads[i]
            params[i] -= self.lr * self.velocities[i]
```

### Step 3: Adam

```python
import math

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)

        self.t += 1

        for i in range(len(params)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grads[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grads[i] ** 2

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.epsilon)
```

### Step 4: AdamW

```python
class AdamW:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)

        self.t += 1

        for i in range(len(params)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grads[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grads[i] ** 2

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.epsilon)
            params[i] -= self.lr * self.weight_decay * params[i]
```

### Step 5: Training Comparison

Huấn luyện cùng một mạng hai lớp trên circle dataset từ lesson 05 với cả bốn optimizer. So sánh tốc độ hội tụ.

```python
import random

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


class OptimizerTestNetwork:
    def __init__(self, optimizer, hidden_size=8):
        random.seed(0)
        self.hidden_size = hidden_size
        self.optimizer = optimizer

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def get_params(self):
        params = []
        for row in self.w1:
            params.extend(row)
        params.extend(self.b1)
        params.extend(self.w2)
        params.append(self.b2)
        return params

    def set_params(self, params):
        idx = 0
        for i in range(self.hidden_size):
            for j in range(2):
                self.w1[i][j] = params[idx]
                idx += 1
        for i in range(self.hidden_size):
            self.b1[i] = params[idx]
            idx += 1
        for i in range(self.hidden_size):
            self.w2[i] = params[idx]
            idx += 1
        self.b2 = params[idx]

    def forward(self, x):
        self.x = x
        self.z1 = []
        self.h = []
        for i in range(self.hidden_size):
            z = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.z1.append(z)
            self.h.append(max(0.0, z))

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def compute_grads(self, target):
        eps = 1e-15
        p = max(eps, min(1 - eps, self.out))
        d_loss = -(target / p) + (1 - target) / (1 - p)
        d_sigmoid = self.out * (1 - self.out)
        d_out = d_loss * d_sigmoid

        grads = [0.0] * (self.hidden_size * 2 + self.hidden_size + self.hidden_size + 1)
        idx = 0
        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            d_h = d_out * self.w2[i] * d_relu
            grads[idx] = d_h * self.x[0]
            grads[idx + 1] = d_h * self.x[1]
            idx += 2

        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            grads[idx] = d_out * self.w2[i] * d_relu
            idx += 1

        for i in range(self.hidden_size):
            grads[idx] = d_out * self.h[i]
            idx += 1

        grads[idx] = d_out
        return grads

    def train(self, data, epochs=300):
        losses = []
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            for x, y in data:
                pred = self.forward(x)
                grads = self.compute_grads(y)
                params = self.get_params()
                self.optimizer.step(params, grads)
                self.set_params(params)

                eps = 1e-15
                p = max(eps, min(1 - eps, pred))
                total_loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            avg_loss = total_loss / len(data)
            accuracy = correct / len(data) * 100
            losses.append((avg_loss, accuracy))
            if epoch % 75 == 0 or epoch == epochs - 1:
                print(f"    Epoch {epoch:3d}: loss={avg_loss:.4f}, accuracy={accuracy:.1f}%")
        return losses
```

## Use It

Các optimizer của PyTorch xử lý sẵn parameter group, gradient clipping, và learning rate scheduling:

```python
import torch
import torch.optim as optim

model = torch.nn.Sequential(
    torch.nn.Linear(784, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 10),
)

optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

for epoch in range(100):
    optimizer.zero_grad()
    output = model(torch.randn(32, 784))
    loss = torch.nn.functional.cross_entropy(output, torch.randint(0, 10, (32,)))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
```

Thứ tự luôn là: zero_grad, forward, loss, backward, (clip), step, (schedule). Hãy ghi nhớ đúng thứ tự này. Làm sai (ví dụ gọi scheduler.step() trước optimizer.step()) là nguồn gốc phổ biến của các bug rất khó phát hiện.

Với CNN, nhiều người thực hành vẫn ưa chuộng SGD + momentum (lr=0.1, momentum=0.9, weight_decay=1e-4) kèm một step hoặc cosine schedule. SGD tìm được các minima phẳng hơn, thường generalize tốt hơn. Với transformer và LLM, AdamW kèm warmup + cosine decay là lựa chọn mặc định phổ biến nhất. Đừng đi ngược lại xu hướng chung nếu không có lý do đã được đo đạc rõ ràng.

## Ship It

Bài học này tạo ra:
- `outputs/prompt-optimizer-selector.md` - một prompt hỗ trợ ra quyết định để chọn đúng optimizer và learning rate cho bất kỳ kiến trúc nào

## Exercises

1. Cài đặt Nesterov momentum, trong đó bạn tính gradient tại vị trí "lookahead" (w - lr * beta * v) thay vì tại vị trí hiện tại. So sánh tốc độ hội tụ với momentum thông thường trên circle dataset.

2. Cài đặt một learning rate warmup schedule: tăng tuyến tính từ 0 đến max_lr trong 10% số bước huấn luyện đầu tiên, sau đó giảm dần theo cosine về 0. Huấn luyện với Adam kèm warmup và Adam không kèm warmup. Đo xem cần bao nhiêu epoch để đạt 90% accuracy trên circle dataset.

3. Theo dõi effective learning rate của từng parameter trong quá trình huấn luyện Adam. Effective rate được tính bằng lr * m_hat / (sqrt(v_hat) + eps). Vẽ phân phối của effective rate sau 10, 50, và 200 bước. Liệu tất cả các parameter có đang được cập nhật với cùng tốc độ không?

4. Cài đặt gradient clipping (clip theo global norm). Đặt max gradient norm bằng 1.0. Huấn luyện có và không có clipping với learning rate cao (lr=0.01 cho Adam). Đếm xem có bao nhiêu lần chạy bị phân kỳ (loss thành NaN) khi có và không có clipping, trên 10 random seed.

5. So sánh Adam và AdamW trên một mạng có weight lớn. Khởi tạo tất cả weight bằng các giá trị ngẫu nhiên trong khoảng [-5, 5] (lớn hơn nhiều so với bình thường). Huấn luyện trong 200 epoch với weight_decay=0.1. Vẽ đồ thị L2 norm của các weight theo thời gian huấn luyện cho cả hai optimizer. AdamW sẽ cho thấy tốc độ co weight nhanh hơn.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Learning rate | "Step size" | Hệ số nhân vô hướng áp lên bước cập nhật gradient; hyperparameter có tác động lớn nhất tới quá trình huấn luyện |
| SGD | "Basic gradient descent" | Stochastic gradient descent: cập nhật weight bằng cách trừ đi lr * gradient, được tính trên một mini-batch |
| Momentum | "Rolling ball analogy" | Exponential moving average của các gradient trong quá khứ; làm giảm dao động và tăng tốc theo các hướng nhất quán |
| RMSProp | "Adaptive learning rate" | Chia gradient của mỗi parameter cho running RMS của các gradient gần đây của nó; cân bằng learning rate giữa các parameter |
| Adam | "The default optimizer" | Kết hợp momentum (first moment) và RMSProp (second moment) cùng bias correction cho các bước đầu tiên |
| AdamW | "Adam done right" | Adam với decoupled weight decay; áp dụng regularization trực tiếp lên weight thay vì thông qua gradient |
| Bias correction | "Warmup for running averages" | Chia cho (1 - beta^t) để bù trừ cho việc các moment estimate của Adam được khởi tạo bằng 0 |
| Weight decay | "Shrink the weights" | Trừ đi một phần giá trị của weight ở mỗi bước; một dạng regularizer phạt các weight có giá trị lớn |
| Learning rate schedule | "Changing lr over time" | Một hàm điều chỉnh learning rate trong quá trình huấn luyện; warmup kết hợp cosine decay là lựa chọn mặc định hiện đại |
| Gradient clipping | "Capping the gradient norm" | Thu nhỏ vector gradient khi norm của nó vượt quá một ngưỡng cho trước; ngăn hiện tượng exploding gradient khi cập nhật |

## Further Reading

- Kingma & Ba, "Adam: A Method for Stochastic Optimization" (2014) - bài báo gốc về Adam, kèm phân tích hội tụ và cách suy ra bias correction
- Loshchilov & Hutter, "Decoupled Weight Decay Regularization" (2017) - chứng minh rằng L2 regularization và weight decay không tương đương trong Adam, đồng thời đề xuất AdamW
- Smith, "Cyclical Learning Rates for Training Neural Networks" (2017) - giới thiệu LR range test và các cyclical schedule giúp loại bỏ nhu cầu phải tinh chỉnh một learning rate cố định
- Ruder, "An Overview of Gradient Descent Optimization Algorithms" (2016) - bài khảo sát tổng quan tốt nhất về tất cả các biến thể optimizer, kèm so sánh và giải thích trực quan rõ ràng
