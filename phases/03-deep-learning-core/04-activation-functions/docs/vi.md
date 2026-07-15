# Hàm Kích Hoạt (Activation Functions)

> Không có tính phi tuyến, network 100 layer của bạn chỉ là một phép nhân ma trận cầu kỳ. Activation là những cánh cổng cho phép neural network "suy nghĩ" bằng đường cong.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Lesson 03.03 (Backpropagation)
**Thời gian:** ~75 phút

## Learning Objectives

- Cài đặt sigmoid, tanh, ReLU, Leaky ReLU, GELU, Swish, và softmax cùng đạo hàm của chúng từ đầu
- Chẩn đoán vanishing gradient problem bằng cách đo magnitude của activation qua hơn 10 layer với các activation khác nhau
- Phát hiện dead neuron trong một ReLU network và giải thích vì sao GELU tránh được failure mode này
- Chọn đúng activation function cho một kiến trúc cụ thể (transformer, CNN, RNN, output layer)

## The Problem

Xếp chồng hai phép biến đổi tuyến tính: y = W2(W1x + b1) + b2. Khai triển ra: y = W2W1x + W2b1 + b2. Đó chỉ đơn giản là y = Ax + c, một phép biến đổi tuyến tính duy nhất. Dù bạn xếp chồng bao nhiêu linear layer đi nữa, kết quả cũng chỉ thu gọn về một phép nhân ma trận. Network 100 layer của bạn có sức biểu diễn (representational power) y hệt một layer duy nhất.

Đây không phải là một điều tò mò lý thuyết suông. Nó có nghĩa là một deep linear network theo đúng nghĩa đen không thể học được XOR, không thể phân loại một spiral dataset, không thể nhận diện một khuôn mặt. Không có activation function, độ sâu (depth) chỉ là một ảo ảnh.

Activation function phá vỡ tính tuyến tính đó. Chúng làm biến dạng output của mỗi layer thông qua một hàm phi tuyến, cho network khả năng uốn cong decision boundary, xấp xỉ các hàm bất kỳ, và thực sự học được điều gì đó. Nhưng nếu chọn sai activation, gradient của bạn có thể biến mất về 0 (sigmoid trong deep network), bùng nổ tới vô cực (activation không bị chặn (unbounded) mà không khởi tạo cẩn thận), hoặc neuron của bạn chết vĩnh viễn (ReLU với bias âm lớn). Việc chọn activation function quyết định trực tiếp việc network của bạn có học được gì hay không.

## The Concept

### Vì Sao Tính Phi Tuyến Là Cần Thiết

Phép nhân ma trận có tính "kết hợp" (composable). Nhân một vector với ma trận A rồi tiếp tục nhân với ma trận B thì y hệt như nhân với AB. Điều này có nghĩa là xếp chồng mười linear layer về mặt toán học tương đương với một linear layer duy nhất chứa một ma trận lớn. Toàn bộ tham số đó, toàn bộ độ sâu đó, đều lãng phí. Bạn cần thứ gì đó để phá vỡ chuỗi này. Đó chính là việc mà activation function làm.

Đây là chứng minh. Một linear layer tính f(x) = Wx + b. Xếp chồng hai layer:

```
Layer 1: h = W1 * x + b1
Layer 2: y = W2 * h + b2
```

Thay thế:

```
y = W2 * (W1 * x + b1) + b2
y = (W2 * W1) * x + (W2 * b1 + b2)
y = A * x + c
```

Chỉ còn một layer. Chèn một activation phi tuyến g() giữa các layer:

```
h = g(W1 * x + b1)
y = W2 * h + b2
```

Giờ phép thay thế đó không còn thực hiện được nữa. W2 * g(W1 * x + b1) + b2 không thể rút gọn về một phép biến đổi tuyến tính duy nhất. Network giờ có thể biểu diễn các hàm phi tuyến. Mỗi layer được thêm vào cùng với một activation sẽ bổ sung thêm năng lực biểu diễn (representational capacity).

### Sigmoid

Activation function nguyên bản đầu tiên của neural network.

```
sigmoid(x) = 1 / (1 + e^(-x))
```

Khoảng giá trị output: (0, 1). Trơn (smooth), khả vi, ánh xạ mọi số thực về một giá trị giống xác suất.

Đạo hàm:

```
sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
```

Giá trị lớn nhất của đạo hàm này là 0.25, xảy ra tại x = 0. Trong backpropagation, gradient nhân dồn qua các layer. Mười layer sigmoid nghĩa là gradient bị nhân với tối đa 0.25 mười lần:

```
0.25^10 = 0.000000953674
```

Chưa tới một phần triệu tín hiệu ban đầu. Đây chính là vanishing gradient problem. Gradient ở các layer đầu trở nên nhỏ đến mức weight gần như không cập nhật. Network trông có vẻ như đang học, loss ở các layer sau vẫn giảm, nhưng các layer đầu tiên bị "đóng băng". Deep sigmoid network đơn giản là không huấn luyện được.

Một vấn đề khác: output của sigmoid luôn dương (0 đến 1), nghĩa là gradient trên weight luôn cùng dấu. Điều này gây ra hiện tượng zig-zag trong quá trình gradient descent.

### Tanh

Phiên bản "được căn giữa" (centered) của sigmoid.

```
tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
```

Khoảng giá trị output: (-1, 1). Zero-centered, giúp loại bỏ vấn đề zig-zag.

Đạo hàm:

```
tanh'(x) = 1 - tanh(x)^2
```

Đạo hàm lớn nhất là 1.0 tại x = 0, tốt hơn sigmoid gấp bốn lần. Nhưng vanishing gradient problem vẫn tồn tại. Với các input dương hoặc âm lớn, đạo hàm tiến về 0. Mười layer vẫn "nghiền nát" gradient, chỉ là ít gay gắt hơn.

### ReLU: Bước Đột Phá

Rectified Linear Unit. Được Nair và Hinton phổ biến cho deep learning vào năm 2010 (bản thân hàm này đã xuất hiện từ công trình của Fukushima năm 1969), nó đã thay đổi mọi thứ.

```
relu(x) = max(0, x)
```

Khoảng giá trị output: [0, vô cực). Đạo hàm đơn giản đến mức tầm thường:

```
relu'(x) = 1  if x > 0
            0  if x <= 0
```

Không có vanishing gradient với các input dương. Gradient bằng đúng 1, truyền thẳng qua. Đây chính là lý do vì sao deep network trở nên huấn luyện được, ReLU bảo toàn magnitude của gradient qua các layer.

Nhưng có một failure mode: dead neuron problem. Nếu weighted input của một neuron luôn âm (do bias âm lớn hoặc khởi tạo weight không may mắn), output của nó luôn bằng 0, gradient của nó luôn bằng 0, và nó không bao giờ cập nhật nữa. Nó chết vĩnh viễn. Trong thực tế, 10-40% neuron trong một ReLU network có thể chết trong quá trình training.

### Leaky ReLU

Cách sửa đơn giản nhất cho dead neuron.

```
leaky_relu(x) = x        if x > 0
                alpha * x if x <= 0
```

Trong đó alpha là một hằng số nhỏ, thường là 0.01. Phía âm có một độ dốc (slope) nhỏ thay vì bằng 0, nên dead neuron vẫn nhận được tín hiệu gradient và có thể "hồi sinh".

### GELU: Lựa Chọn Mặc Định Hiện Đại

Gaussian Error Linear Unit. Được Hendrycks và Gimpel giới thiệu năm 2016. Là activation mặc định trong BERT, GPT, và hầu hết các transformer hiện đại.

```
gelu(x) = x * Phi(x)
```

Trong đó Phi(x) là cumulative distribution function của phân phối chuẩn (standard normal distribution). Xấp xỉ được dùng trong thực tế:

```
gelu(x) ~= 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
```

GELU trơn (smooth) ở mọi nơi, cho phép các giá trị âm nhỏ (khác với ReLU cắt cứng về 0), và có một cách diễn giải theo xác suất: nó gán trọng số cho mỗi input theo xác suất input đó dương dưới một phân phối Gaussian. Cơ chế "gating" mượt mà này vượt trội hơn ReLU trong các kiến trúc transformer vì nó cho luồng gradient (gradient flow) tốt hơn và tránh hoàn toàn dead neuron problem.

### Swish / SiLU

Activation "tự gate" (self-gated) được Ramachandran et al. khám phá năm 2017 thông qua tìm kiếm tự động (automated search).

```
swish(x) = x * sigmoid(x)
```

Swish về mặt hình thức là x * sigmoid(x). Google phát hiện ra nó thông qua tìm kiếm tự động trên không gian các activation function, một neural network thiết kế nên một phần của neural network khác.

Giống như GELU, nó trơn, không đơn điệu (non-monotonic), và cho phép các giá trị âm nhỏ. Điểm khác biệt khá tinh tế: Swish dùng sigmoid để gate trong khi GELU dùng Gaussian CDF. Trong thực tế, hiệu năng gần như giống hệt nhau. Swish được dùng trong EfficientNet và một số vision model. GELU chiếm ưu thế trong các language model.

### Softmax: Activation Của Output

Không dùng trong hidden layer. Softmax chuyển một vector các điểm số thô (logits) thành một phân phối xác suất.

```
softmax(x_i) = e^(x_i) / sum(e^(x_j) for all j)
```

Mỗi output nằm giữa 0 và 1. Tất cả output cộng lại bằng 1. Điều này khiến nó trở thành activation cuối cùng chuẩn cho bài toán multi-class classification. Logit lớn nhất sẽ nhận được xác suất cao nhất, nhưng khác với argmax, softmax khả vi và bảo toàn thông tin về mức độ tự tin tương đối.

### So Sánh Hình Dạng

```mermaid
graph LR
    subgraph "Activation Functions"
        S["Sigmoid<br/>Range: (0,1)<br/>Saturates both ends"]
        T["Tanh<br/>Range: (-1,1)<br/>Zero-centered"]
        R["ReLU<br/>Range: [0,inf)<br/>Dead neurons"]
        G["GELU<br/>Range: ~(-0.17,inf)<br/>Smooth gating"]
    end
    S -->|"Vanishing gradient"| Problem["Deep networks<br/>don't train"]
    T -->|"Less severe but<br/>still vanishes"| Problem
    R -->|"Gradient = 1<br/>for x > 0"| Solution["Deep networks<br/>train fast"]
    G -->|"Smooth gradient<br/>everywhere"| Solution
```

### So Sánh Luồng Gradient

```mermaid
graph TD
    Input["Input Signal"] --> L1["Layer 1"]
    L1 --> L5["Layer 5"]
    L5 --> L10["Layer 10"]
    L10 --> Output["Output"]

    subgraph "Gradient at Layer 1"
        SigGrad["Sigmoid: ~0.000001"]
        TanhGrad["Tanh: ~0.001"]
        ReluGrad["ReLU: ~1.0"]
        GeluGrad["GELU: ~0.8"]
    end
```

### Nên Dùng Activation Nào

```mermaid
flowchart TD
    Start["What are you building?"] --> Hidden{"Hidden layers<br/>or output?"}

    Hidden -->|"Hidden layers"| Arch{"Architecture?"}
    Hidden -->|"Output layer"| Task{"Task type?"}

    Arch -->|"Transformer / NLP"| GELU["Use GELU"]
    Arch -->|"CNN / Vision"| ReLU["Use ReLU or Swish"]
    Arch -->|"RNN / LSTM"| Tanh["Use Tanh"]
    Arch -->|"Simple MLP"| ReLU2["Use ReLU"]

    Task -->|"Binary classification"| Sigmoid["Use Sigmoid"]
    Task -->|"Multi-class classification"| Softmax["Use Softmax"]
    Task -->|"Regression"| Linear["Use Linear (no activation)"]
```

```figure
softmax-temperature
```

## Build It

### Step 1: Cài Đặt Tất Cả Activation Function Cùng Đạo Hàm

Mỗi hàm nhận một số thực (float) duy nhất và trả về một số thực. Mỗi hàm đạo hàm nhận cùng input đó và trả về gradient.

```python
import math

def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def tanh_act(x):
    return math.tanh(x)

def tanh_derivative(x):
    t = math.tanh(x)
    return 1 - t * t

def relu(x):
    return max(0.0, x)

def relu_derivative(x):
    return 1.0 if x > 0 else 0.0

def leaky_relu(x, alpha=0.01):
    return x if x > 0 else alpha * x

def leaky_relu_derivative(x, alpha=0.01):
    return 1.0 if x > 0 else alpha

def gelu(x):
    return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

def gelu_derivative(x):
    phi = 0.5 * (1 + math.erf(x / math.sqrt(2)))
    pdf = math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    return phi + x * pdf

def swish(x):
    return x * sigmoid(x)

def swish_derivative(x):
    s = sigmoid(x)
    return s + x * s * (1 - s)

def softmax(xs):
    max_x = max(xs)
    exps = [math.exp(x - max_x) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]
```

### Step 2: Trực Quan Hóa Nơi Gradient "Chết"

Tính gradient tại 100 điểm cách đều nhau từ -5 đến 5. In ra một histogram dạng text cho thấy nơi gradient của mỗi activation gần bằng 0.

```python
def gradient_scan(name, derivative_fn, start=-5, end=5, n=100):
    step = (end - start) / n
    near_zero = 0
    healthy = 0
    for i in range(n):
        x = start + i * step
        g = derivative_fn(x)
        if abs(g) < 0.01:
            near_zero += 1
        else:
            healthy += 1
    pct_dead = near_zero / n * 100
    print(f"{name:15s}: {healthy:3d} healthy, {near_zero:3d} near-zero ({pct_dead:.0f}% dead zone)")

gradient_scan("Sigmoid", sigmoid_derivative)
gradient_scan("Tanh", tanh_derivative)
gradient_scan("ReLU", relu_derivative)
gradient_scan("Leaky ReLU", leaky_relu_derivative)
gradient_scan("GELU", gelu_derivative)
gradient_scan("Swish", swish_derivative)
```

### Step 3: Thí Nghiệm Vanishing Gradient

Forward-pass một tín hiệu qua N layer bằng sigmoid so với ReLU. Đo xem magnitude của activation thay đổi như thế nào.

```python
import random

def vanishing_gradient_experiment(activation_fn, name, n_layers=10, n_inputs=5):
    random.seed(42)
    values = [random.gauss(0, 1) for _ in range(n_inputs)]

    print(f"\n{name} through {n_layers} layers:")
    for layer in range(n_layers):
        weights = [random.gauss(0, 1) for _ in range(n_inputs)]
        z = sum(w * v for w, v in zip(weights, values))
        activated = activation_fn(z)
        magnitude = abs(activated)
        bar = "#" * int(magnitude * 20)
        print(f"  Layer {layer+1:2d}: magnitude = {magnitude:.6f} {bar}")
        values = [activated] * n_inputs

vanishing_gradient_experiment(sigmoid, "Sigmoid")
vanishing_gradient_experiment(relu, "ReLU")
vanishing_gradient_experiment(gelu, "GELU")
```

### Step 4: Bộ Phát Hiện Dead Neuron

Tạo một ReLU network, đưa các input ngẫu nhiên qua nó, đếm xem có bao nhiêu neuron không bao giờ "kích hoạt" (fire).

```python
def dead_neuron_detector(n_inputs=5, hidden_size=20, n_samples=1000):
    random.seed(0)
    weights = [[random.gauss(0, 1) for _ in range(n_inputs)] for _ in range(hidden_size)]
    biases = [random.gauss(0, 1) for _ in range(hidden_size)]

    fire_counts = [0] * hidden_size

    for _ in range(n_samples):
        inputs = [random.gauss(0, 1) for _ in range(n_inputs)]
        for neuron_idx in range(hidden_size):
            z = sum(w * x for w, x in zip(weights[neuron_idx], inputs)) + biases[neuron_idx]
            if relu(z) > 0:
                fire_counts[neuron_idx] += 1

    dead = sum(1 for c in fire_counts if c == 0)
    rarely_fire = sum(1 for c in fire_counts if 0 < c < n_samples * 0.05)
    healthy = hidden_size - dead - rarely_fire

    print(f"\nDead Neuron Report ({hidden_size} neurons, {n_samples} samples):")
    print(f"  Dead (never fired):     {dead}")
    print(f"  Barely alive (<5%):     {rarely_fire}")
    print(f"  Healthy:                {healthy}")
    print(f"  Dead neuron rate:       {dead/hidden_size*100:.1f}%")

    for i, c in enumerate(fire_counts):
        status = "DEAD" if c == 0 else "WEAK" if c < n_samples * 0.05 else "OK"
        bar = "#" * (c * 40 // n_samples)
        print(f"  Neuron {i:2d}: {c:4d}/{n_samples} fires [{status:4s}] {bar}")

dead_neuron_detector()
```

### Step 5: So Sánh Training, Sigmoid vs ReLU vs GELU

Huấn luyện cùng một mạng hai layer trên circle dataset (các điểm nằm trong một vòng tròn thuộc class 1, ngoài vòng tròn thuộc class 0) với ba activation khác nhau. So sánh tốc độ hội tụ (convergence speed).

```python
def make_circle_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], label))
    return data


class ActivationNetwork:
    def __init__(self, activation_fn, activation_deriv, hidden_size=8, lr=0.1):
        random.seed(0)
        self.act = activation_fn
        self.act_d = activation_deriv
        self.lr = lr
        self.hidden_size = hidden_size

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def forward(self, x):
        self.x = x
        self.z1 = []
        self.h = []
        for i in range(self.hidden_size):
            z = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.z1.append(z)
            self.h.append(self.act(z))

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def backward(self, target):
        error = self.out - target
        d_out = error * self.out * (1 - self.out)

        for i in range(self.hidden_size):
            d_h = d_out * self.w2[i] * self.act_d(self.z1[i])
            self.w2[i] -= self.lr * d_out * self.h[i]
            for j in range(2):
                self.w1[i][j] -= self.lr * d_h * self.x[j]
            self.b1[i] -= self.lr * d_h
        self.b2 -= self.lr * d_out

    def train(self, data, epochs=200):
        losses = []
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            for x, y in data:
                pred = self.forward(x)
                self.backward(y)
                total_loss += (pred - y) ** 2
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            avg_loss = total_loss / len(data)
            accuracy = correct / len(data) * 100
            losses.append(avg_loss)
            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"    Epoch {epoch:3d}: loss={avg_loss:.4f}, accuracy={accuracy:.1f}%")
        return losses


data = make_circle_data()

configs = [
    ("Sigmoid", sigmoid, sigmoid_derivative),
    ("ReLU", relu, relu_derivative),
    ("GELU", gelu, gelu_derivative),
]

results = {}
for name, act_fn, act_d_fn in configs:
    print(f"\n=== Training with {name} ===")
    net = ActivationNetwork(act_fn, act_d_fn, hidden_size=8, lr=0.1)
    losses = net.train(data, epochs=200)
    results[name] = losses

print("\n=== Final Loss Comparison ===")
for name, losses in results.items():
    print(f"  {name:10s}: start={losses[0]:.4f} -> end={losses[-1]:.4f} (improvement: {(1 - losses[-1]/losses[0])*100:.1f}%)")
```

## Use It

PyTorch cung cấp tất cả các hàm này ở cả dạng functional lẫn dạng module:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.randn(4, 10)

relu_out = F.relu(x)
gelu_out = F.gelu(x)
sigmoid_out = torch.sigmoid(x)
swish_out = F.silu(x)

logits = torch.randn(4, 5)
probs = F.softmax(logits, dim=1)

model = nn.Sequential(
    nn.Linear(10, 64),
    nn.GELU(),
    nn.Linear(64, 32),
    nn.GELU(),
    nn.Linear(32, 5),
)
```

Hidden layer trong một transformer: dùng GELU. Hidden layer trong một CNN: dùng ReLU. Output layer cho classification: dùng softmax. Output layer cho regression: không dùng gì cả (linear). Output layer cho xác suất: dùng sigmoid. Vậy thôi. Hãy bắt đầu với các lựa chọn mặc định này. Chỉ thay đổi khi bạn có bằng chứng cụ thể.

RNN và LSTM dùng tanh cho hidden state và sigmoid cho các gate, nhưng nếu bạn đang xây dựng mọi thứ từ đầu ở thời điểm hiện tại, có lẽ bạn sẽ không dùng RNN nữa. Nếu neuron trong ReLU network của bạn đang chết, hãy chuyển sang GELU. Đừng vội chọn Leaky ReLU trừ khi bạn có lý do cụ thể, GELU giải quyết được dead neuron problem và cho luồng gradient tốt hơn.

## Ship It

Lesson này tạo ra:
- `outputs/prompt-activation-selector.md`, một prompt có thể tái sử dụng giúp bạn chọn đúng activation function cho bất kỳ kiến trúc nào

## Exercises

1. Cài đặt Parametric ReLU (PReLU) trong đó độ dốc âm alpha là một tham số học được (learnable parameter). Huấn luyện nó trên circle dataset và so sánh với Leaky ReLU cố định.

2. Chạy thí nghiệm vanishing gradient với 50 layer thay vì 10. Vẽ đồ thị magnitude tại mỗi layer cho sigmoid, tanh, ReLU, và GELU. Tại layer nào thì tín hiệu của mỗi activation thực sự chạm về 0?

3. Cài đặt ELU (Exponential Linear Unit): elu(x) = x if x > 0, alpha * (e^x - 1) if x <= 0. So sánh tỷ lệ dead neuron của nó với ReLU trên cùng một network.

4. Xây dựng một "gradient health monitor" chạy trong quá trình training: tại mỗi epoch, tính magnitude trung bình của gradient tại mỗi layer. In cảnh báo khi gradient của bất kỳ layer nào tụt xuống dưới 0.001 hoặc vượt quá 100.

5. Sửa lại phần so sánh training để dùng XOR dataset từ Lesson 01 thay vì circle. Activation nào hội tụ nhanh nhất trên XOR? Vì sao kết quả này khác với kết quả trên circle?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Activation function | "Phần phi tuyến" | Một hàm được áp dụng lên output của mỗi neuron, phá vỡ tính tuyến tính, cho phép network học các ánh xạ phi tuyến |
| Vanishing gradient | "Gradient biến mất trong deep network" | Gradient co lại theo cấp số nhân qua các layer khi đạo hàm của activation nhỏ hơn 1, khiến các layer đầu không thể huấn luyện được |
| Exploding gradient | "Gradient bùng nổ" | Gradient tăng theo cấp số nhân qua các layer khi hệ số nhân hiệu dụng vượt quá 1, gây mất ổn định trong training |
| Dead neuron | "Một neuron ngừng học" | Một ReLU neuron có input luôn âm vĩnh viễn, cho ra output bằng 0 và gradient bằng 0 |
| Sigmoid | "Ép giá trị về khoảng 0-1" | Hàm logistic 1/(1+e^-x), quan trọng về mặt lịch sử nhưng gây vanishing gradient trong deep network |
| ReLU | "Cắt các giá trị âm về 0" | max(0, x), activation đã khiến deep learning trở nên khả thi nhờ bảo toàn magnitude của gradient |
| GELU | "Activation của transformer" | Gaussian Error Linear Unit, một activation trơn (smooth) gán trọng số cho input theo xác suất input đó dương |
| Swish/SiLU | "ReLU tự gate" | x * sigmoid(x), được khám phá thông qua tìm kiếm tự động, dùng trong EfficientNet |
| Softmax | "Biến điểm số thành xác suất" | Chuẩn hóa một vector logit thành một phân phối xác suất trong đó mọi giá trị nằm trong (0,1) và cộng lại bằng 1 |
| Leaky ReLU | "ReLU không bị chết" | max(alpha*x, x) trong đó alpha nhỏ (0.01), ngăn dead neuron bằng cách cho phép gradient âm nhỏ |
| Saturation | "Phần phẳng của sigmoid" | Vùng mà đạo hàm của activation tiến về 0, chặn luồng gradient |
| Logit | "Điểm số thô trước softmax" | Output chưa chuẩn hóa của layer cuối cùng trước khi áp dụng softmax hoặc sigmoid |

## Further Reading

- Nair & Hinton, "Rectified Linear Units Improve Restricted Boltzmann Machines" (2010), bài báo đã giới thiệu ReLU và giúp việc huấn luyện deep network trở nên khả thi
- Hendrycks & Gimpel, "Gaussian Error Linear Units (GELUs)" (2016), giới thiệu activation function đã trở thành mặc định cho transformer
- Ramachandran et al., "Searching for Activation Functions" (2017), dùng tìm kiếm tự động để khám phá ra Swish, cho thấy việc thiết kế activation có thể được tự động hóa
- Glorot & Bengio, "Understanding the difficulty of training deep feedforward neural networks" (2010), bài báo đã chẩn đoán vanishing/exploding gradient và đề xuất Xavier initialization
- Goodfellow, Bengio, Courville, "Deep Learning" Chapter 6.3 (https://www.deeplearningbook.org/), phần trình bày chặt chẽ về hidden unit và activation function
