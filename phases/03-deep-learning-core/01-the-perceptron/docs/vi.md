# Perceptron

> Perceptron là nguyên tử cấu thành nên neural network. Bổ nó ra, bạn sẽ thấy weights, một bias, và một quyết định.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Phase 1 (Linear Algebra Intuition)
**Thời lượng:** ~60 phút

## Learning Objectives

- Cài đặt một perceptron từ đầu bằng Python, bao gồm quy tắc cập nhật weight và hàm kích hoạt step
- Giải thích vì sao một perceptron đơn lẻ chỉ có thể giải quyết các bài toán linearly separable, và minh họa trường hợp XOR thất bại
- Xây dựng một multi-layer perceptron bằng cách ghép các cổng OR, NAND và AND để giải XOR
- Huấn luyện một mạng hai lớp với hàm kích hoạt sigmoid và backpropagation để tự động học XOR

## The Problem

Bạn đã biết vector và tích vô hướng (dot product). Bạn biết rằng một ma trận biến đổi input thành output. Nhưng làm sao một cỗ máy có thể *học* được nên dùng phép biến đổi nào?

Perceptron trả lời câu hỏi đó. Đây là cỗ máy học đơn giản nhất có thể có: lấy một số input, nhân với weight, cộng thêm bias, rồi đưa ra một quyết định nhị phân. Sau đó điều chỉnh. Chỉ vậy thôi. Mọi neural network từng được xây dựng đều là nhiều lớp của ý tưởng này xếp chồng lên nhau.

Hiểu perceptron nghĩa là hiểu "học" thực sự có nghĩa là gì trong code: điều chỉnh các con số cho đến khi output khớp với thực tế.

## The Concept

### One Neuron, One Decision

Một perceptron nhận n input, nhân mỗi input với một weight, cộng tổng lại, cộng thêm bias, rồi đưa kết quả qua một hàm kích hoạt (activation function).

```mermaid
graph LR
    x1["x1"] -- "w1" --> sum["Σ(wi*xi) + b"]
    x2["x2"] -- "w2" --> sum
    x3["x3"] -- "w3" --> sum
    bias["bias"] --> sum
    sum --> step["step(z)"]
    step --> out["output (0 or 1)"]
```

Hàm step rất "tàn nhẫn": nếu tổng có trọng số (weighted sum) cộng bias >= 0, output là 1. Ngược lại, output là 0.

```
step(z) = 1  if z >= 0
           0  if z < 0
```

Đây là một bộ phân loại tuyến tính (linear classifier). Weight và bias định nghĩa một đường thẳng (hoặc siêu phẳng - hyperplane trong không gian nhiều chiều hơn) chia không gian input thành hai vùng.

### The Decision Boundary

Với hai input, perceptron vẽ một đường thẳng xuyên qua không gian 2D:

```
  x2
  ┤
  │  Class 1        /
  │    (0)          /
  │                /
  │               / w1·x1 + w2·x2 + b = 0
  │              /
  │             /     Class 2
  │            /        (1)
  ┼───────────/──────────── x1
```

Mọi thứ ở một bên đường thẳng cho ra output 0. Mọi thứ ở bên kia cho ra output 1. Việc huấn luyện (training) sẽ dịch chuyển đường thẳng này cho đến khi nó phân tách đúng các class.

### The Learning Rule

Quy tắc học của perceptron rất đơn giản:

```
For each training example (x, y_true):
    y_pred = predict(x)
    error = y_true - y_pred

    For each weight:
        w_i = w_i + learning_rate * error * x_i
    bias = bias + learning_rate * error
```

Nếu dự đoán đúng, error = 0, không có gì thay đổi. Nếu dự đoán ra 0 nhưng đáng lẽ phải là 1, weight sẽ tăng lên. Nếu dự đoán ra 1 nhưng đáng lẽ phải là 0, weight sẽ giảm xuống. Learning rate quyết định mỗi lần điều chỉnh lớn đến mức nào.

### The XOR Problem

Đây là chỗ mọi thứ đổ vỡ. Nhìn vào các cổng logic sau:

```
AND gate:           OR gate:            XOR gate:
x1  x2  out         x1  x2  out         x1  x2  out
0   0   0           0   0   0           0   0   0
0   1   0           0   1   1           0   1   1
1   0   0           1   0   1           1   0   1
1   1   1           1   1   1           1   1   0
```

AND và OR là linearly separable: bạn có thể vẽ một đường thẳng duy nhất để tách các giá trị 0 khỏi các giá trị 1. XOR thì không. Không có đường thẳng nào có thể tách [0,1] và [1,0] khỏi [0,0] và [1,1].

```
AND (separable):        XOR (not separable):

  x2                      x2
  1 ┤  0     1            1 ┤  1     0
    │     /                 │
  0 ┤  0 / 0              0 ┤  0     1
    ┼──/──────── x1         ┼──────────── x1
       line works!          no single line works!
```

Đây là một giới hạn nền tảng. Một perceptron đơn lẻ chỉ có thể giải quyết các bài toán linearly separable. Minsky và Papert đã chứng minh điều này vào năm 1969, và nó gần như đã giết chết cả nghiên cứu về neural network trong suốt một thập kỷ.

Giải pháp: xếp chồng các perceptron thành nhiều lớp (layer). Một multi-layer perceptron có thể giải được XOR bằng cách kết hợp hai quyết định tuyến tính thành một quyết định phi tuyến (nonlinear).

```figure
perceptron-boundary
```

## Build It

### Step 1: The Perceptron class

```python
class Perceptron:
    def __init__(self, n_inputs, learning_rate=0.1):
        self.weights = [0.0] * n_inputs
        self.bias = 0.0
        self.lr = learning_rate

    def predict(self, inputs):
        total = sum(w * x for w, x in zip(self.weights, inputs))
        total += self.bias
        return 1 if total >= 0 else 0

    def train(self, training_data, epochs=100):
        for epoch in range(epochs):
            errors = 0
            for inputs, target in training_data:
                prediction = self.predict(inputs)
                error = target - prediction
                if error != 0:
                    errors += 1
                    for i in range(len(self.weights)):
                        self.weights[i] += self.lr * error * inputs[i]
                    self.bias += self.lr * error
            if errors == 0:
                print(f"Converged at epoch {epoch + 1}")
                return
        print(f"Did not converge after {epochs} epochs")
```

### Step 2: Train on logic gates

```python
and_data = [
    ([0, 0], 0),
    ([0, 1], 0),
    ([1, 0], 0),
    ([1, 1], 1),
]

or_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 1),
]

not_data = [
    ([0], 1),
    ([1], 0),
]

print("=== AND Gate ===")
p_and = Perceptron(2)
p_and.train(and_data)
for inputs, _ in and_data:
    print(f"  {inputs} -> {p_and.predict(inputs)}")

print("\n=== OR Gate ===")
p_or = Perceptron(2)
p_or.train(or_data)
for inputs, _ in or_data:
    print(f"  {inputs} -> {p_or.predict(inputs)}")

print("\n=== NOT Gate ===")
p_not = Perceptron(1)
p_not.train(not_data)
for inputs, _ in not_data:
    print(f"  {inputs} -> {p_not.predict(inputs)}")
```

### Step 3: Watch XOR fail

```python
xor_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
]

print("\n=== XOR Gate (single perceptron) ===")
p_xor = Perceptron(2)
p_xor.train(xor_data, epochs=1000)
for inputs, expected in xor_data:
    result = p_xor.predict(inputs)
    status = "OK" if result == expected else "WRONG"
    print(f"  {inputs} -> {result} (expected {expected}) {status}")
```

Nó sẽ không bao giờ hội tụ (converge). Đây là bằng chứng cụ thể cho thấy một perceptron đơn lẻ không thể học được XOR.

### Step 4: Solve XOR with two layers

Mẹo ở đây: XOR = (x1 OR x2) AND NOT (x1 AND x2). Kết hợp ba perceptron:

```mermaid
graph LR
    x1["x1"] --> OR["OR neuron"]
    x1 --> NAND["NAND neuron"]
    x2["x2"] --> OR
    x2 --> NAND
    OR --> AND["AND neuron"]
    NAND --> AND
    AND --> out["output"]
```

```python
def xor_network(x1, x2):
    or_neuron = Perceptron(2)
    or_neuron.weights = [1.0, 1.0]
    or_neuron.bias = -0.5

    nand_neuron = Perceptron(2)
    nand_neuron.weights = [-1.0, -1.0]
    nand_neuron.bias = 1.5

    and_neuron = Perceptron(2)
    and_neuron.weights = [1.0, 1.0]
    and_neuron.bias = -1.5

    hidden1 = or_neuron.predict([x1, x2])
    hidden2 = nand_neuron.predict([x1, x2])
    output = and_neuron.predict([hidden1, hidden2])
    return output


print("\n=== XOR Gate (multi-layer network) ===")
for inputs, expected in xor_data:
    result = xor_network(inputs[0], inputs[1])
    print(f"  {inputs} -> {result} (expected {expected})")
```

Cả bốn trường hợp đều đúng. Việc xếp chồng các perceptron thành nhiều layer tạo ra những decision boundary mà không một perceptron đơn lẻ nào có thể tạo ra được.

### Step 5: Train a Two-Layer Network

Step 4 đã tự tay gán sẵn (hand-wired) các weight. Cách đó có hiệu quả với XOR, nhưng không dùng được cho các bài toán thực tế khi bạn không biết trước weight nào là đúng. Giải pháp: thay hàm step bằng sigmoid và để mạng tự học weight thông qua backpropagation.

```python
class TwoLayerNetwork:
    def __init__(self, learning_rate=0.5):
        import random
        random.seed(0)
        self.w_hidden = [[random.uniform(-1, 1), random.uniform(-1, 1)] for _ in range(2)]
        self.b_hidden = [random.uniform(-1, 1), random.uniform(-1, 1)]
        self.w_output = [random.uniform(-1, 1), random.uniform(-1, 1)]
        self.b_output = random.uniform(-1, 1)
        self.lr = learning_rate

    def sigmoid(self, x):
        import math
        x = max(-500, min(500, x))
        return 1.0 / (1.0 + math.exp(-x))

    def forward(self, inputs):
        self.inputs = inputs
        self.hidden_outputs = []
        for i in range(2):
            z = sum(w * x for w, x in zip(self.w_hidden[i], inputs)) + self.b_hidden[i]
            self.hidden_outputs.append(self.sigmoid(z))
        z_out = sum(w * h for w, h in zip(self.w_output, self.hidden_outputs)) + self.b_output
        self.output = self.sigmoid(z_out)
        return self.output

    def train(self, training_data, epochs=10000):
        for epoch in range(epochs):
            total_error = 0
            for inputs, target in training_data:
                output = self.forward(inputs)
                error = target - output
                total_error += error ** 2

                d_output = error * output * (1 - output)

                saved_w_output = self.w_output[:]
                hidden_deltas = []
                for i in range(2):
                    h = self.hidden_outputs[i]
                    hd = d_output * saved_w_output[i] * h * (1 - h)
                    hidden_deltas.append(hd)

                for i in range(2):
                    self.w_output[i] += self.lr * d_output * self.hidden_outputs[i]
                self.b_output += self.lr * d_output

                for i in range(2):
                    for j in range(len(inputs)):
                        self.w_hidden[i][j] += self.lr * hidden_deltas[i] * inputs[j]
                    self.b_hidden[i] += self.lr * hidden_deltas[i]
```

```python
net = TwoLayerNetwork(learning_rate=2.0)
net.train(xor_data, epochs=10000)
for inputs, expected in xor_data:
    result = net.forward(inputs)
    predicted = 1 if result >= 0.5 else 0
    print(f"  {inputs} -> {result:.4f} (rounded: {predicted}, expected {expected})")
```

Có hai điểm khác biệt quan trọng so với Step 4. Thứ nhất, sigmoid thay thế hàm step, nó mượt (smooth) nên gradient tồn tại. Thứ hai, phương thức `train` lan truyền error ngược lại từ output về hidden layer, điều chỉnh mọi weight tỷ lệ theo mức độ đóng góp của nó vào error. Đó chính là backpropagation, gói gọn trong 20 dòng code.

Đây là cầu nối sang Lesson 03. Phần toán học đằng sau `d_output` và `hidden_deltas` chính là chain rule áp dụng lên đồ thị của mạng (network graph). Chúng ta sẽ suy diễn nó một cách bài bản ở đó.

## Use It

Mọi thứ bạn vừa xây từ đầu đều tồn tại sẵn chỉ trong một dòng import:

```python
from sklearn.linear_model import Perceptron as SkPerceptron
import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0, 0, 0, 1])

clf = SkPerceptron(max_iter=100, tol=1e-3)
clf.fit(X, y)
print([clf.predict([x])[0] for x in X])
```

Năm dòng code. Class `Perceptron` 30 dòng của bạn cũng làm y hệt việc đó. Phiên bản sklearn bổ sung thêm kiểm tra hội tụ (convergence check), nhiều hàm loss khác nhau, và hỗ trợ sparse input, nhưng vòng lặp cốt lõi thì giống hệt: tổng có trọng số (weighted sum), hàm step, cập nhật weight dựa trên error.

Khoảng cách thực sự lộ ra khi ở quy mô lớn. Những gì thay đổi trong các mạng production:

- Hàm step trở thành sigmoid, ReLU, hoặc các hàm kích hoạt mượt khác
- Weight được học tự động thông qua backpropagation (Lesson 03)
- Layer trở nên sâu hơn: 3, 10, thậm chí 100+ layer
- Nguyên lý vẫn giữ nguyên: mỗi layer tạo ra các feature mới từ output của layer trước

Một perceptron đơn lẻ chỉ có thể vẽ được đường thẳng. Xếp chồng chúng lại, bạn có thể vẽ được bất kỳ hình dạng nào.

## Ship It

Lesson này tạo ra:
- `outputs/skill-perceptron.md` - một skill trình bày khi nào nên dùng kiến trúc single-layer và khi nào nên dùng multi-layer

## Exercises

1. Huấn luyện một perceptron trên cổng NAND (cổng vạn năng - universal gate, vì mọi mạch logic đều có thể xây từ NAND). Kiểm chứng weight và bias của nó tạo thành một decision boundary hợp lệ.
2. Sửa class Perceptron để theo dõi decision boundary (w1*x1 + w2*x2 + b = 0) ở mỗi epoch. In ra cách đường thẳng dịch chuyển trong quá trình huấn luyện trên cổng AND.
3. Xây dựng một perceptron 3 input cho ra output là 1 chỉ khi có ít nhất 2 trong 3 input là 1 (một hàm biểu quyết đa số - majority vote function). Bài toán này có linearly separable không? Vì sao?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Perceptron | "Một neuron giả" | Một bộ phân loại tuyến tính (linear classifier): tích vô hướng giữa input và weight, cộng thêm bias, qua một hàm step |
| Weight | "Input này quan trọng đến mức nào" | Một hệ số nhân dùng để điều chỉnh mức độ đóng góp của mỗi input vào quyết định |
| Bias | "Ngưỡng quyết định" | Một hằng số dịch chuyển decision boundary, cho phép perceptron kích hoạt (fire) ngay cả khi input bằng 0 |
| Activation function | "Cái làm bẹp giá trị lại" | Một hàm được áp dụng sau tổng có trọng số, là hàm step đối với perceptron, sigmoid/ReLU đối với các mạng hiện đại |
| Linearly separable | "Bạn có thể vẽ một đường thẳng để tách chúng ra" | Một tập dữ liệu mà một siêu phẳng (hyperplane) duy nhất có thể phân tách hoàn hảo các class |
| XOR problem | "Thứ mà perceptron không làm được" | Bằng chứng cho thấy các mạng single-layer không thể học được các hàm không linearly separable |
| Decision boundary | "Nơi bộ phân loại chuyển trạng thái" | Siêu phẳng w*x + b = 0 chia không gian input thành hai class |
| Multi-layer perceptron | "Một neural network thực thụ" | Các perceptron được xếp chồng thành nhiều layer, trong đó output của mỗi layer trở thành input cho layer tiếp theo |

## Further Reading

- Frank Rosenblatt, "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain" (1958), bài báo gốc đã khởi đầu tất cả
- Minsky & Papert, "Perceptrons" (1969), cuốn sách đã chứng minh XOR không thể giải được bởi các mạng single-layer, và làm chết đứng nghiên cứu về perceptron trong suốt một thập kỷ
- Michael Nielsen, "Neural Networks and Deep Learning", Chapter 1 (http://neuralnetworksanddeeplearning.com/), miễn phí trực tuyến, phần giải thích trực quan tốt nhất về cách các perceptron kết hợp thành mạng
