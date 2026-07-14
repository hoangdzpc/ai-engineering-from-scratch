# Chain Rule & Automatic Differentiation

> Chain rule chính là động cơ đằng sau mọi neural network có khả năng học.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lesson 04 (Derivatives & Gradients)
**Time:** ~90 phút

## Learning Objectives

- Xây dựng một autograd engine tối giản (Value class) ghi lại các operation và tính gradient bằng reverse-mode autodiff
- Cài đặt forward pass và backward pass qua một computation graph bằng topological sort
- Xây dựng và huấn luyện một multi-layer perceptron trên bài toán XOR, chỉ dùng autograd engine tự viết từ đầu
- Kiểm chứng tính đúng đắn của autodiff bằng gradient checking, so sánh với numerical finite differences

## The Problem

Bạn có thể tính derivative của các hàm đơn giản. Nhưng một neural network không phải là một hàm đơn giản. Nó là hàng trăm hàm số ghép nối với nhau: matrix multiply, cộng bias, áp activation, matrix multiply lần nữa, softmax, cross-entropy loss. Output là một hàm của một hàm của một hàm khác.

Để huấn luyện network, bạn cần gradient của loss theo từng weight một. Làm việc này bằng tay là bất khả thi khi có hàng triệu parameter. Làm bằng phương pháp numerical (finite differences) thì lại quá chậm.

Chain rule cho bạn phần toán học. Automatic differentiation cho bạn thuật toán. Kết hợp lại, chúng cho phép bạn tính gradient chính xác qua bất kỳ tổ hợp hàm số nào, với thời gian tỷ lệ thuận với một lần forward pass duy nhất.

Đây chính là cách PyTorch, TensorFlow, và JAX hoạt động. Bạn sẽ tự xây dựng một phiên bản thu nhỏ từ đầu.

## The Concept

### Chain Rule

Nếu `y = f(g(x))`, thì derivative của `y` theo `x` là:

```
dy/dx = dy/dg * dg/dx = f'(g(x)) * g'(x)
```

Nhân các derivative dọc theo chuỗi lại với nhau. Mỗi mắt xích đóng góp local derivative của riêng nó.

Ví dụ: `y = sin(x^2)`

```
g(x) = x^2       g'(x) = 2x
f(g) = sin(g)     f'(g) = cos(g)

dy/dx = cos(x^2) * 2x
```

Với các tổ hợp hàm sâu hơn, chuỗi này mở rộng thêm:

```
y = f(g(h(x)))

dy/dx = f'(g(h(x))) * g'(h(x)) * h'(x)
```

Mỗi layer trong một neural network là một mắt xích trong chuỗi này.

### Computational Graphs

Một computational graph giúp trực quan hóa chain rule. Mỗi operation trở thành một node. Data chảy xuôi (forward) qua graph. Gradient chảy ngược (backward).

**Forward pass (tính values):**

```mermaid
graph TD
    x1["x1 = 2"] --> mul["* (multiply)"]
    x2["x2 = 3"] --> mul
    mul -->|"a = 6"| add["+ (add)"]
    b["b = 1"] --> add
    add -->|"c = 7"| relu["relu"]
    relu -->|"y = 7"| y["output y"]
```

**Backward pass (tính gradient):**

```mermaid
graph TD
    dy["dy/dy = 1"] -->|"relu'(c)=1 since c>0"| dc["dy/dc = 1"]
    dc -->|"dc/da = 1"| da["dy/da = 1"]
    dc -->|"dc/db = 1"| db["dy/db = 1"]
    da -->|"da/dx1 = x2 = 3"| dx1["dy/dx1 = 3"]
    da -->|"da/dx2 = x1 = 2"| dx2["dy/dx2 = 2"]
```

Backward pass áp dụng chain rule tại từng node, lan truyền gradient từ output ngược về input.

### Forward Mode vs Reverse Mode

Có hai cách để áp dụng chain rule qua một graph.

**Forward mode** bắt đầu từ input và đẩy derivative đi xuôi. Nó tính `dx/dx = 1` rồi lan truyền qua từng operation. Phù hợp khi bạn có ít input và nhiều output.

```
Forward mode: seed dx/dx = 1, propagate forward

  x = 2       (dx/dx = 1)
  a = x^2     (da/dx = 2x = 4)
  y = sin(a)  (dy/dx = cos(a) * da/dx = cos(4) * 4 = -2.615)
```

**Reverse mode** bắt đầu từ output và kéo gradient ngược lại. Nó tính `dy/dy = 1` rồi lan truyền qua từng operation theo chiều ngược. Phù hợp khi bạn có nhiều input và ít output.

```
Reverse mode: seed dy/dy = 1, propagate backward

  y = sin(a)  (dy/dy = 1)
  a = x^2     (dy/da = cos(a) = cos(4) = -0.654)
  x = 2       (dy/dx = dy/da * da/dx = -0.654 * 4 = -2.615)
```

Neural network có hàng triệu input (weights) và chỉ một output (loss). Reverse mode tính được toàn bộ gradient chỉ trong một backward pass duy nhất. Đó là lý do backpropagation dùng reverse mode.

| Mode | Seed | Direction | Phù hợp khi |
|------|------|-----------|-----------|
| Forward | `dx_i/dx_i = 1` | Input to output | Ít input, nhiều output |
| Reverse | `dy/dy = 1` | Output to input | Nhiều input, ít output (neural network) |

### Dual Numbers cho Forward Mode

Forward mode có thể được cài đặt một cách gọn gàng bằng dual numbers. Một dual number có dạng `a + b*epsilon`, trong đó `epsilon^2 = 0`.

```
Dual number: (value, derivative)

(2, 1) means: value is 2, derivative w.r.t. x is 1

Arithmetic rules:
  (a, a') + (b, b') = (a+b, a'+b')
  (a, a') * (b, b') = (a*b, a'*b + a*b')
  sin(a, a')         = (sin(a), cos(a)*a')
```

Seed biến input với derivative bằng 1. Derivative sẽ tự động lan truyền qua từng operation.

### Xây dựng Autograd Engine

Một autograd engine cần ba thành phần:

1. **Value wrapping.** Bọc mỗi con số trong một object lưu trữ value và gradient của nó.
2. **Graph recording.** Mỗi operation ghi lại input của nó và local gradient function.
3. **Backward pass.** Thực hiện topological sort trên graph, sau đó duyệt ngược lại, áp dụng chain rule tại từng node.

Đây chính xác là những gì `autograd` của PyTorch làm. Class `torch.Tensor` bọc các value, ghi lại operation khi `requires_grad=True`, và tính gradient khi bạn gọi `.backward()`.

### Cơ chế PyTorch Autograd hoạt động bên trong

Khi bạn viết code PyTorch:

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2 + 3 * x + 1
y.backward()
print(x.grad)  # 7.0 = 2*x + 3 = 2*2 + 3
```

Bên trong, PyTorch:

1. Tạo một node `Tensor` cho `x` với `requires_grad=True`
2. Mỗi operation (`**`, `*`, `+`) tạo ra một node mới và ghi lại backward function
3. `y.backward()` kích hoạt reverse-mode autodiff chạy qua graph đã ghi lại
4. `grad_fn` của mỗi node tính local gradient rồi truyền chúng đến các node cha
5. Gradient được cộng dồn (accumulate) vào attribute `.grad` bằng phép cộng (không phải ghi đè)

Graph này là dynamic (define-by-run). Một graph mới được xây dựng ở mỗi forward pass. Đó là lý do PyTorch hỗ trợ control flow (if/else, loop) ngay bên trong model.

```figure
chain-rule
```

## Build It

### Step 1: The Value class

```python
class Value:
    def __init__(self, data, children=(), op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(children)
        self._op = op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
```

Mỗi `Value` lưu trữ numeric data của nó, gradient (ban đầu bằng 0), một backward function, và con trỏ đến các child node đã tạo ra nó.

### Step 2: Arithmetic operations kèm gradient tracking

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

    def relu(self):
        out = Value(max(0, self.data), (self,), 'relu')
        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out
```

Mỗi operation tạo ra một closure biết cách tính local gradient rồi nhân với upstream gradient (`out.grad`). Toán tử `+=` xử lý trường hợp một value được dùng trong nhiều operation.

### Step 3: Backward pass

```python
    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
```

Topological sort đảm bảo gradient của mỗi node được tính đầy đủ trước khi lan truyền tới các child của nó. Gradient khởi tạo (seed) là 1.0 (dy/dy = 1).

### Step 4: Thêm operation để hoàn thiện engine

Value class cơ bản mới chỉ xử lý addition, multiplication, và relu. Một autograd engine thực thụ cần nhiều hơn thế. Dưới đây là các operation bạn cần để xây dựng neural network:

```python
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, n):
        out = Value(self.data ** n, (self,), f'**{n}')
        def _backward():
            self.grad += n * (self.data ** (n - 1)) * out.grad
        out._backward = _backward
        return out

    def __truediv__(self, other):
        return self * (other ** -1) if isinstance(other, Value) else self * (Value(other) ** -1)

    def exp(self):
        import math
        e = math.exp(self.data)
        out = Value(e, (self,), 'exp')
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        import math
        out = Value(math.log(self.data), (self,), 'log')
        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        import math
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out
```

**Vì sao mỗi operation lại quan trọng:**

| Operation | Backward rule | Dùng trong |
|-----------|--------------|---------|
| `__sub__` | Tái sử dụng add + neg | Tính loss (pred - target) |
| `__pow__` | n * x^(n-1) | Polynomial activation, MSE (error^2) |
| `__truediv__` | Tái sử dụng mul + pow(-1) | Normalization, scaling learning rate |
| `exp` | exp(x) * upstream | Softmax, log-likelihood |
| `log` | (1/x) * upstream | Cross-entropy loss, log probability |
| `tanh` | (1 - tanh^2) * upstream | Activation function kinh điển |

Điểm hay ở đây: `__sub__` và `__truediv__` được định nghĩa dựa trên các operation đã có sẵn. Chúng nhận được gradient đúng hoàn toàn miễn phí, vì chain rule tự động ghép nối qua các operation add/mul/pow bên dưới.

### Step 5: Mini MLP từ đầu

Với một Value class hoàn chỉnh, bạn có thể xây dựng một neural network. Không cần PyTorch. Không cần NumPy. Chỉ cần Values và chain rule.

```python
import random

class Neuron:
    def __init__(self, n_inputs):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0.0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, n_inputs, n_outputs):
        self.neurons = [Neuron(n_inputs) for _ in range(n_outputs)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

class MLP:
    def __init__(self, sizes):
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(sizes)-1)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
```

Một `Neuron` tính `tanh(w1*x1 + w2*x2 + ... + b)`. Một `Layer` là một danh sách các neuron. Một `MLP` xếp chồng các layer lại. Mỗi weight là một `Value`, nên khi gọi `loss.backward()`, gradient sẽ được lan truyền đến từng parameter.

**Huấn luyện trên bài toán XOR:**

```python
random.seed(42)
model = MLP([2, 4, 1])  # 2 inputs, 4 hidden neurons, 1 output

xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [-1, 1, 1, -1]  # XOR pattern (using -1/1 for tanh)

for step in range(100):
    preds = [model(x) for x in xs]
    loss = sum((p - y) ** 2 for p, y in zip(preds, ys))

    for p in model.parameters():
        p.grad = 0.0
    loss.backward()

    lr = 0.05
    for p in model.parameters():
        p.data -= lr * p.grad

    if step % 20 == 0:
        print(f"step {step:3d}  loss = {loss.data:.4f}")

print("\nPredictions after training:")
for x, y in zip(xs, ys):
    print(f"  input={x}  target={y:2d}  pred={model(x).data:6.3f}")
```

Đây chính là micrograd. Một training loop hoàn chỉnh cho neural network, viết bằng pure Python với automatic differentiation. Mọi deep learning framework thương mại đều làm điều tương tự, chỉ là ở quy mô khổng lồ hơn.

### Step 6: Gradient checking

Làm sao để biết autodiff của bạn tính đúng? Hãy so sánh nó với numerical derivative. Đây chính là gradient checking.

```python
def gradient_check(build_expr, x_val, h=1e-7):
    x = Value(x_val)
    y = build_expr(x)
    y.backward()
    autodiff_grad = x.grad

    y_plus = build_expr(Value(x_val + h)).data
    y_minus = build_expr(Value(x_val - h)).data
    numerical_grad = (y_plus - y_minus) / (2 * h)

    diff = abs(autodiff_grad - numerical_grad)
    return autodiff_grad, numerical_grad, diff
```

Hãy thử nó trên một expression phức tạp hơn:

```python
def expr(x):
    return (x ** 3 + x * 2 + 1).tanh()

ad, num, diff = gradient_check(expr, 0.5)
print(f"Autodiff:  {ad:.8f}")
print(f"Numerical: {num:.8f}")
print(f"Difference: {diff:.2e}")
# Difference should be < 1e-5
```

Gradient checking là bước thiết yếu khi cài đặt operation mới. Nếu backward pass của bạn có bug, numerical check sẽ phát hiện ra. Mọi implementation deep learning nghiêm túc đều chạy gradient check trong quá trình phát triển.

**Khi nào nên dùng gradient checking:**

| Tình huống | Có cần gradient check? |
|-----------|-------------------|
| Thêm một operation mới vào autograd | Có, luôn luôn |
| Debug một training loop không converge | Có, kiểm tra gradient trước tiên |
| Huấn luyện production | Không, quá chậm (gấp đôi forward pass cho mỗi parameter) |
| Unit test cho code autograd | Có, tự động hóa nó |

### Step 7: Kiểm chứng bằng tính toán thủ công

```python
x1 = Value(2.0)
x2 = Value(3.0)
a = x1 * x2          # a = 6.0
b = a + Value(1.0)    # b = 7.0
y = b.relu()          # y = 7.0

y.backward()

print(f"y = {y.data}")          # 7.0
print(f"dy/dx1 = {x1.grad}")   # 3.0 (= x2)
print(f"dy/dx2 = {x2.grad}")   # 2.0 (= x1)
```

Kiểm tra thủ công: `y = relu(x1*x2 + 1)`. Vì `x1*x2 + 1 = 7 > 0`, nên relu là identity.
`dy/dx1 = x2 = 3`. `dy/dx2 = x1 = 2`. Engine cho kết quả khớp.

## Use It

### Kiểm chứng với PyTorch

```python
import torch

x1 = torch.tensor(2.0, requires_grad=True)
x2 = torch.tensor(3.0, requires_grad=True)
a = x1 * x2
b = a + 1.0
y = torch.relu(b)
y.backward()

print(f"PyTorch dy/dx1 = {x1.grad.item()}")  # 3.0
print(f"PyTorch dy/dx2 = {x2.grad.item()}")  # 2.0
```

Cùng một kết quả gradient. Engine của bạn tính ra kết quả giống hệt PyTorch vì bản chất toán học là như nhau: reverse-mode autodiff thông qua chain rule.

### Một expression phức tạp hơn

```python
a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
f = (a * b + c).relu()  # relu(2*(-3) + 10) = relu(4) = 4

f.backward()
print(f"df/da = {a.grad}")  # -3.0 (= b)
print(f"df/db = {b.grad}")  #  2.0 (= a)
print(f"df/dc = {c.grad}")  #  1.0
```

## Ship It

Lesson này tạo ra:
- `outputs/skill-autodiff.md`, một skill để xây dựng và debug autograd system
- `code/autodiff.py`, một autograd engine tối giản mà bạn có thể mở rộng thêm

Value class được xây dựng ở đây chính là nền tảng cho training loop của neural network trong Phase 3.

## Exercises

1. Thêm `__pow__` vào Value class để bạn có thể tính `x ** n`. Kiểm chứng rằng `d/dx(x^3)` tại `x=2` bằng `12.0`.

2. Thêm `tanh` như một activation function. Kiểm chứng rằng `tanh'(0) = 1` và `tanh'(2) ≈ 0.0707`.

3. Xây dựng một computation graph cho một neuron đơn: `y = relu(w1*x1 + w2*x2 + b)`. Tính cả năm gradient rồi kiểm chứng với PyTorch.

4. Cài đặt forward-mode autodiff bằng dual numbers. Tạo một class `Dual` và kiểm chứng rằng nó cho ra derivative giống hệt reverse-mode engine của bạn.

## Key Terms

| Term | Cách người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Chain rule | "Nhân các derivative lại với nhau" | Derivative của các hàm hợp bằng tích các local derivative của từng hàm, tính tại đúng điểm tương ứng |
| Computational graph | "Sơ đồ mạng" | Một directed acyclic graph (DAG) trong đó node là operation và edge mang value (chiều forward) hoặc gradient (chiều backward) |
| Forward mode | "Đẩy derivative đi xuôi" | Autodiff lan truyền derivative từ input đến output. Một pass cho mỗi biến input. |
| Reverse mode | "Backpropagation" | Autodiff lan truyền gradient từ output về input. Một pass cho mỗi biến output. |
| Autograd | "Gradient tự động" | Một hệ thống ghi lại operation trên các value, xây dựng graph, và tính gradient chính xác thông qua chain rule |
| Dual numbers | "Value cộng derivative" | Các con số có dạng a + b*epsilon (epsilon^2 = 0), mang theo thông tin derivative xuyên suốt các phép toán arithmetic |
| Topological sort | "Thứ tự phụ thuộc" | Sắp xếp các node của graph sao cho mỗi node đứng sau tất cả các dependency của nó. Cần thiết để lan truyền gradient đúng. |
| Gradient accumulation | "Cộng dồn, không ghi đè" | Khi một value được dùng làm input cho nhiều operation, gradient của nó là tổng của tất cả gradient đến từ các operation đó |
| Dynamic graph | "Define by run" | Một computation graph được xây dựng lại ở mỗi forward pass, cho phép dùng control flow của Python ngay bên trong model (kiểu PyTorch) |
| Gradient checking | "Kiểm chứng bằng numerical" | So sánh gradient từ autodiff với gradient tính bằng numerical finite-difference để kiểm chứng tính đúng đắn. Rất cần thiết khi debug. |
| MLP | "Multi-layer perceptron" | Một neural network có một hoặc nhiều hidden layer chứa các neuron. Mỗi neuron tính weighted sum cộng bias, sau đó áp dụng một activation function. |
| Neuron | "Weighted sum + activation" | Đơn vị cơ bản: output = activation(w1*x1 + w2*x2 + ... + b). Weight và bias là các learnable parameter. |

## Further Reading

- [3Blue1Brown: Backpropagation calculus](https://www.youtube.com/watch?v=tIeHLnjs5U8), giải thích trực quan về chain rule trong neural network
- [PyTorch Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html), cách hệ thống thật hoạt động
- [Baydin et al., Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767), tài liệu tham khảo toàn diện
