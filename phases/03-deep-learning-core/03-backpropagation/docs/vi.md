# Backpropagation from Scratch

> Backpropagation là thuật toán khiến việc học trở nên khả thi. Không có nó, neural network chỉ là những cỗ máy sinh số ngẫu nhiên đắt đỏ.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Lesson 03.02 (Multi-Layer Networks)
**Thời lượng:** ~120 phút

## Learning Objectives

- Cài đặt một autograd engine dựa trên Value, xây dựng computational graph và tính gradient thông qua topological sort
- Suy diễn backward pass cho phép cộng, phép nhân và sigmoid bằng chain rule
- Huấn luyện một multi-layer network trên bài toán XOR và circle classification, chỉ dùng backpropagation engine tự viết từ đầu
- Nhận diện vấn đề vanishing gradient trong các mạng sigmoid sâu và giải thích vì sao gradient co lại theo cấp số nhân

## The Problem

Mạng của bạn có một hidden layer duy nhất với 768 input và 3072 output. Đó là 2.359.296 weight. Nó vừa đưa ra một dự đoán sai. Weight nào đã gây ra lỗi đó? Kiểm tra từng weight một nghĩa là 2,3 triệu forward pass. Backpropagation tính toàn bộ 2,3 triệu gradient chỉ trong một backward pass duy nhất. Đó không phải là một sự tối ưu. Đó là ranh giới giữa việc huấn luyện được và việc bất khả thi.

Cách làm ngây thơ: lấy một weight, nhích nó lên một chút xíu, chạy lại forward pass, đo xem loss tăng hay giảm. Vậy là bạn có gradient cho weight đó. Giờ làm y hệt cho mọi weight trong mạng. Nhân với hàng nghìn bước huấn luyện và hàng triệu điểm dữ liệu. Bạn sẽ cần thời gian tính theo địa chất để huấn luyện được bất cứ thứ gì có ích.

Backpropagation giải quyết vấn đề này. Một forward pass, một backward pass, toàn bộ gradient được tính xong. Mấu chốt là chain rule trong giải tích, được áp dụng một cách có hệ thống lên một computational graph. Đây là thuật toán đã biến deep learning thành thứ khả thi trong thực tế. Không có nó, chúng ta vẫn còn quanh quẩn với những bài toán đồ chơi.

## The Concept

### The Chain Rule, Applied to Networks

Bạn đã gặp chain rule ở Phase 01, Lesson 05. Nhắc lại nhanh: nếu y = f(g(x)), thì dy/dx = f'(g(x)) * g'(x). Bạn nhân các đạo hàm dọc theo chuỗi (chain) lại với nhau.

Trong một neural network, "chuỗi" đó chính là dãy các phép toán từ input cho đến loss. Mỗi layer áp dụng weight, cộng bias, rồi đi qua một activation. Hàm loss so sánh output cuối cùng với target. Backpropagation truy ngược lại chuỗi này, tính xem mỗi phép toán đã đóng góp bao nhiêu vào error.

### Computational Graphs

Mỗi forward pass xây dựng nên một graph. Mỗi node là một phép toán (nhân, cộng, sigmoid). Mỗi edge mang một giá trị đi tới (forward) và một gradient đi lui (backward).

```mermaid
graph LR
    x["x"] --> mul["*"]
    w["w"] --> mul
    mul -- "z1 = w*x" --> add["+"]
    b["b"] --> add
    add -- "z2 = z1 + b" --> sig["sigmoid"]
    sig -- "a = sigmoid(z2)" --> loss["Loss"]
    y["target"] --> loss
```

Forward pass: các giá trị chảy từ trái sang phải. x và w tạo ra z1 = w*x. Cộng thêm b để có z2. Sigmoid cho ra activation a. So sánh a với target y bằng hàm loss.

Backward pass: gradient chảy từ phải sang trái. Bắt đầu với dL/da (loss thay đổi thế nào theo activation). Nhân với da/dz2 (đạo hàm của sigmoid). Ta có dL/dz2. Tách thành dL/db (bằng chính dL/dz2, vì z2 = z1 + b) và dL/dz1. Sau đó dL/dw = dL/dz1 * x và dL/dx = dL/dz1 * w.

Mỗi node trong graph chỉ có một nhiệm vụ duy nhất trong backward pass: nhận gradient đến từ phía trên, nhân với đạo hàm cục bộ (local derivative) của nó, rồi truyền tiếp xuống dưới.

### Forward vs Backward

```mermaid
graph TB
    subgraph Forward["Forward Pass"]
        direction LR
        f1["Input x"] --> f2["z = Wx + b"]
        f2 --> f3["a = sigmoid(z)"]
        f3 --> f4["Loss = (a - y)^2"]
    end
    subgraph Backward["Backward Pass"]
        direction RL
        b4["dL/dL = 1"] --> b3["dL/da = 2(a-y)"]
        b3 --> b2["dL/dz = dL/da * a(1-a)"]
        b2 --> b1["dL/dW = dL/dz * x\ndL/db = dL/dz"]
    end
    Forward --> Backward
```

Forward pass lưu lại mọi giá trị trung gian: z, a, input của từng layer. Backward pass cần các giá trị đã lưu này để tính gradient. Đây chính là sự đánh đổi giữa bộ nhớ và tính toán (memory-computation tradeoff) nằm ở trung tâm của backprop. Bạn đánh đổi bộ nhớ (lưu activation) để lấy tốc độ (một pass duy nhất thay vì hàng triệu pass).

### Gradient Flow Through a Network

Với một mạng 3 layer, gradient được truyền theo chuỗi qua từng layer:

```mermaid
graph RL
    L["Loss"] -- "dL/da3" --> L3["Layer 3\na3 = sigmoid(z3)"]
    L3 -- "dL/dz3 = dL/da3 * sigmoid'(z3)" --> L2["Layer 2\na2 = sigmoid(z2)"]
    L2 -- "dL/dz2 = dL/da2 * sigmoid'(z2)" --> L1["Layer 1\na1 = sigmoid(z1)"]
    L1 -- "dL/dz1 = dL/da1 * sigmoid'(z1)" --> I["Input"]
```

Ở mỗi layer, gradient bị nhân với đạo hàm của sigmoid. Đạo hàm của sigmoid là a * (1 - a), đạt giá trị lớn nhất là 0.25 (khi a = 0.5). Sâu ba layer, gradient đã bị nhân với nhiều nhất là 0.25^3 = 0.0156. Sâu mười layer: 0.25^10 = 0.000001.

### Vanishing Gradients

Đây chính là vấn đề vanishing gradient. Sigmoid nén output của nó vào khoảng giữa 0 và 1. Đạo hàm của nó luôn nhỏ hơn 0.25. Xếp chồng đủ nhiều sigmoid layer, gradient sẽ co lại gần như bằng không. Các layer đầu gần như không học được gì vì chúng nhận gradient gần bằng không.

```
sigmoid(z):     Output range [0, 1]
sigmoid'(z):    Max value 0.25 (at z = 0)

After 5 layers:   gradient * 0.25^5 = 0.001x original
After 10 layers:  gradient * 0.25^10 = 0.000001x original
```

Đây là lý do vì sao các mạng sigmoid sâu gần như không thể huấn luyện được. Cách khắc phục, ReLU và các biến thể của nó, là chủ đề của Lesson 04. Còn bây giờ, hãy hiểu rằng backprop hoạt động hoàn hảo. Vấn đề nằm ở thứ mà nó đang xử lý.

### Deriving Gradients for a 2-Layer Network

Toán học cụ thể cho một mạng với input x, hidden layer dùng sigmoid, output layer dùng sigmoid, và MSE loss.

Forward pass:
```
z1 = W1 * x + b1
a1 = sigmoid(z1)
z2 = W2 * a1 + b2
a2 = sigmoid(z2)
L = (a2 - y)^2
```

Backward pass (áp dụng chain rule từng bước một):
```
dL/da2 = 2(a2 - y)
da2/dz2 = a2 * (1 - a2)
dL/dz2 = dL/da2 * da2/dz2 = 2(a2 - y) * a2 * (1 - a2)

dL/dW2 = dL/dz2 * a1
dL/db2 = dL/dz2

dL/da1 = dL/dz2 * W2
da1/dz1 = a1 * (1 - a1)
dL/dz1 = dL/da1 * da1/dz1

dL/dW1 = dL/dz1 * x
dL/db1 = dL/dz1
```

Mỗi gradient là một tích của các đạo hàm cục bộ được truy ngược từ loss. Backpropagation chỉ là như vậy thôi.

```figure
backprop-vanishing
```

## Build It

### Step 1: The Value Node

Mỗi con số trong tính toán của chúng ta trở thành một Value. Nó lưu trữ dữ liệu (data), gradient của nó, và cách nó được tạo ra (để biết cách tính gradient ngược lại).

```python
class Value:
    def __init__(self, data, children=(), op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._children = set(children)
        self._op = op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
```

Chưa có gradient (0.0). Chưa có hàm backward (no-op). `_children` theo dõi Value nào đã tạo ra Value này, để sau này chúng ta có thể sắp xếp topological cho graph.

### Step 2: Operations with Backward Functions

Mỗi phép toán tạo ra một Value mới và định nghĩa cách gradient chảy ngược qua nó.

```python
def __add__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other), '+')

    def _backward():
        self.grad += out.grad
        other.grad += out.grad

    out._backward = _backward
    return out

def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), '*')

    def _backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad

    out._backward = _backward
    return out
```

Với phép cộng: d(a+b)/da = 1, d(a+b)/db = 1. Vậy cả hai input đều nhận trực tiếp gradient của output.

Với phép nhân: d(a*b)/da = b, d(a*b)/db = a. Mỗi input nhận giá trị của input kia nhân với gradient của output.

Dấu `+=` ở đây rất quan trọng. Một Value có thể được dùng trong nhiều phép toán. Gradient của nó là tổng gradient từ tất cả các đường (path).

### Step 3: Sigmoid and Loss

```python
import math

def sigmoid(self):
    x = self.data
    x = max(-500, min(500, x))
    s = 1.0 / (1.0 + math.exp(-x))
    out = Value(s, (self,), 'sigmoid')

    def _backward():
        self.grad += (s * (1 - s)) * out.grad

    out._backward = _backward
    return out
```

Đạo hàm của sigmoid: sigmoid(x) * (1 - sigmoid(x)). Chúng ta đã tính sigmoid(x) = s trong forward pass. Tái sử dụng nó luôn. Không cần tính thêm gì.

```python
def mse_loss(predicted, target):
    diff = predicted + Value(-target)
    return diff * diff
```

MSE cho một output duy nhất: (predicted - target)^2. Chúng ta biểu diễn phép trừ dưới dạng phép cộng với một Value đã đảo dấu.

### Step 4: Backward Pass

Topological sort đảm bảo chúng ta xử lý các node theo đúng thứ tự, nghĩa là gradient của một node phải được tích lũy đầy đủ trước khi chúng ta lan truyền qua nó.

```python
def backward(self):
    topo = []
    visited = set()

    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._children:
                build_topo(child)
            topo.append(v)

    build_topo(self)
    self.grad = 1.0
    for v in reversed(topo):
        v._backward()
```

Bắt đầu tại loss (gradient = 1.0, vì dL/dL = 1). Đi ngược qua graph đã được sắp xếp. Hàm `_backward` của mỗi node đẩy gradient xuống các children của nó.

### Step 5: Layer and Network

```python
import random

class Neuron:
    def __init__(self, n_inputs):
        scale = (2.0 / n_inputs) ** 0.5
        self.weights = [Value(random.uniform(-scale, scale)) for _ in range(n_inputs)]
        self.bias = Value(0.0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.weights, x)), self.bias)
        return act.sigmoid()

    def parameters(self):
        return self.weights + [self.bias]


class Layer:
    def __init__(self, n_inputs, n_outputs):
        self.neurons = [Neuron(n_inputs) for _ in range(n_outputs)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        params = []
        for n in self.neurons:
            params.extend(n.parameters())
        return params


class Network:
    def __init__(self, sizes):
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Layer(sizes[i], sizes[i + 1]))

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
            if not isinstance(x, list):
                x = [x]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0
```

Một Neuron nhận input, tính tổng có trọng số (weighted sum) cộng bias, rồi áp dụng sigmoid. Việc khởi tạo weight được scale theo sqrt(2/n_inputs) để tránh sigmoid bị bão hòa (saturation) khi mạng sâu hơn. Một Layer là một danh sách các Neuron. Một Network là một danh sách các Layer. Phương thức `parameters()` thu thập toàn bộ Value có thể học được để chúng ta cập nhật.

### Step 6: Train on XOR

```python
random.seed(42)
net = Network([2, 4, 1])

xor_data = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
]

learning_rate = 1.0

for epoch in range(1000):
    total_loss = Value(0.0)
    for inputs, target in xor_data:
        x = [Value(i) for i in inputs]
        pred = net(x)
        loss = mse_loss(pred, target)
        total_loss = total_loss + loss

    net.zero_grad()
    total_loss.backward()

    for p in net.parameters():
        p.data -= learning_rate * p.grad

    if epoch % 100 == 0:
        print(f"Epoch {epoch:4d} | Loss: {total_loss.data:.6f}")

print("\nXOR Results:")
for inputs, target in xor_data:
    x = [Value(i) for i in inputs]
    pred = net(x)
    print(f"  {inputs} -> {pred.data:.4f} (expected {target})")
```

Quan sát loss giảm dần. Từ những dự đoán ngẫu nhiên cho đến output XOR đúng, tất cả đều được thúc đẩy hoàn toàn bởi backpropagation, tính gradient và nhích weight theo đúng hướng.

### Step 7: Circle Classification

Ở Lesson 02, bạn đã tự tay điều chỉnh weight cho bài toán circle classification. Giờ hãy để mạng tự học chúng.

```python
random.seed(7)

def generate_circle_data(n=100):
    data = []
    for _ in range(n):
        x1 = random.uniform(-1.5, 1.5)
        x2 = random.uniform(-1.5, 1.5)
        label = 1.0 if x1 * x1 + x2 * x2 < 1.0 else 0.0
        data.append(([x1, x2], label))
    return data

circle_data = generate_circle_data(80)

circle_net = Network([2, 8, 1])
learning_rate = 0.5

for epoch in range(2000):
    random.shuffle(circle_data)
    total_loss_val = 0.0
    for inputs, target in circle_data:
        x = [Value(i) for i in inputs]
        pred = circle_net(x)
        loss = mse_loss(pred, target)
        circle_net.zero_grad()
        loss.backward()
        for p in circle_net.parameters():
            p.data -= learning_rate * p.grad
        total_loss_val += loss.data

    if epoch % 200 == 0:
        correct = 0
        for inputs, target in circle_data:
            x = [Value(i) for i in inputs]
            pred = circle_net(x)
            predicted_class = 1.0 if pred.data > 0.5 else 0.0
            if predicted_class == target:
                correct += 1
        accuracy = correct / len(circle_data) * 100
        print(f"Epoch {epoch:4d} | Loss: {total_loss_val:.4f} | Accuracy: {accuracy:.1f}%")
```

Ở đây chúng ta dùng online SGD, tức là cập nhật weight sau mỗi mẫu thay vì gộp lại cả batch. Cách này phá vỡ tính đối xứng (symmetry) nhanh hơn và tránh sigmoid bị bão hòa trên toàn bộ loss landscape. Việc xáo trộn (shuffle) dữ liệu mỗi epoch giúp mạng không ghi nhớ thứ tự dữ liệu.

Không cần tự tay điều chỉnh gì cả. Mạng tự khám phá ra decision boundary hình tròn. Đó chính là sức mạnh của backpropagation: bạn định nghĩa kiến trúc, hàm loss, và dữ liệu. Thuật toán sẽ tự tìm ra weight.

## Use It

PyTorch làm được tất cả những gì ở trên chỉ trong vài dòng. Ý tưởng cốt lõi vẫn giống hệt, autograd xây dựng một computational graph trong forward pass và truy ngược nó để tính gradient.

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(2, 4),
    nn.Sigmoid(),
    nn.Linear(4, 1),
    nn.Sigmoid(),
)
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
criterion = nn.MSELoss()

X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
y = torch.tensor([[0],[1],[1],[0]], dtype=torch.float32)

for epoch in range(1000):
    pred = model(X)
    loss = criterion(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("PyTorch XOR Results:")
with torch.no_grad():
    for i in range(4):
        pred = model(X[i])
        print(f"  {X[i].tolist()} -> {pred.item():.4f} (expected {y[i].item()})")
```

`loss.backward()` chính là `total_loss.backward()` của bạn. `optimizer.step()` chính là việc cập nhật thủ công `p.data -= lr * p.grad` của bạn. `optimizer.zero_grad()` chính là `net.zero_grad()` của bạn. Cùng một thuật toán, nhưng là một bản cài đặt cấp độ công nghiệp. PyTorch xử lý luôn cả GPU acceleration, mixed precision, gradient checkpointing, và hàng trăm loại layer. Nhưng backward pass thì vẫn là chain rule tương tự áp dụng lên cùng một computational graph.

Huấn luyện (training) chạy forward pass, rồi backward pass, rồi cập nhật weight. Inference chỉ chạy forward pass. Không có gradient, không có cập nhật. Sự phân biệt này quan trọng vì inference chính là thứ xảy ra trong production. Khi bạn gọi một API như Claude hay GPT, bạn đang chạy inference, prompt của bạn chảy xuôi qua mạng, và token xuất hiện ở đầu bên kia. Không có weight nào thay đổi cả. Hiểu backprop vẫn quan trọng vì nó đã định hình nên từng weight trong mạng đó.

## Ship It

Lesson này tạo ra:
- `outputs/prompt-gradient-debugger.md` - một prompt có thể tái sử dụng để chẩn đoán các vấn đề về gradient (vanishing, exploding, NaN) trong bất kỳ neural network nào

## Exercises

1. Thêm một phương thức `__sub__` vào class Value (a - b = a + (-1 * b)). Sau đó cài đặt một phương thức `__neg__`. Kiểm chứng gradient đúng bằng cách so sánh với tính toán thủ công cho một biểu thức đơn giản như (a - b)^2.

2. Thêm một phương thức `relu` vào Value (output là max(0, x), đạo hàm là 1 nếu x > 0, ngược lại là 0). Thay sigmoid bằng relu trong các hidden layer và huấn luyện lại trên XOR. So sánh tốc độ hội tụ (convergence). Bạn sẽ thấy huấn luyện nhanh hơn, đây là bước đệm cho Lesson 04.

3. Cài đặt một phương thức `__pow__` trên Value cho các lũy thừa nguyên. Dùng nó để thay `mse_loss` bằng một biểu thức `(predicted - target) ** 2` đúng nghĩa. Kiểm chứng gradient khớp với bản cài đặt gốc.

4. Thêm gradient clipping vào training loop: sau khi gọi `backward()`, clip toàn bộ gradient về khoảng [-1, 1]. Huấn luyện một mạng sâu hơn (4+ layer với sigmoid) và so sánh loss curve khi có và không có clipping. Đây là tuyến phòng thủ đầu tiên của bạn chống lại exploding gradient.

5. Xây dựng một hình ảnh trực quan (visualization): sau khi huấn luyện trên XOR, in ra gradient của mọi parameter trong mạng. Xác định layer nào có gradient nhỏ nhất. Điều này minh họa vấn đề vanishing gradient mà bạn đã đọc ở phần Concept.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Backpropagation | "Mạng tự học" | Một thuật toán tính dL/dw cho mọi weight bằng cách áp dụng chain rule ngược qua computational graph |
| Computational graph | "Cấu trúc của mạng" | Một đồ thị có hướng không chu trình (directed acyclic graph), trong đó node là các phép toán và edge mang giá trị (forward) và gradient (backward) |
| Chain rule | "Nhân các đạo hàm lại" | Nếu y = f(g(x)), thì dy/dx = f'(g(x)) * g'(x), nền tảng toán học của backpropagation |
| Gradient | "Hướng tăng dốc nhất" | Đạo hàm riêng của loss theo một parameter, cho biết cần thay đổi parameter đó thế nào để giảm loss |
| Vanishing gradient | "Mạng sâu không học được" | Gradient co lại theo cấp số nhân khi lan truyền qua các layer có activation bị bão hòa (saturating) như sigmoid |
| Forward pass | "Chạy mạng" | Tính output từ input bằng cách áp dụng tuần tự các phép toán của từng layer và lưu lại các giá trị trung gian |
| Backward pass | "Tính gradient" | Duyệt ngược computational graph, tích lũy gradient tại mỗi node bằng chain rule |
| Learning rate | "Nó học nhanh cỡ nào" | Một số vô hướng (scalar) điều khiển kích thước bước khi cập nhật weight: w_new = w_old - lr * gradient |
| Topological sort | "Đúng thứ tự" | Một cách sắp xếp các node của graph sao cho mỗi node xuất hiện sau tất cả các node mà nó phụ thuộc vào, đảm bảo gradient được tích lũy đầy đủ trước khi lan truyền |
| Autograd | "Vi phân tự động" | Một hệ thống xây dựng computational graph trong quá trình tính toán forward và tự động tính gradient, chính là thứ engine của PyTorch làm |

## Further Reading

- Rumelhart, Hinton & Williams, "Learning representations by back-propagating errors" (1986), bài báo đã đưa backpropagation trở nên phổ biến và mở khóa việc huấn luyện multi-layer network
- 3Blue1Brown, chuỗi video "Neural Networks" (https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi), phần giải thích trực quan tốt nhất về backpropagation và gradient flow qua các mạng
