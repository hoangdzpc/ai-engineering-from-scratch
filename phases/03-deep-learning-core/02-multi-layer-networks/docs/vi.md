# Multi-Layer Networks and Forward Pass

> Một neuron vẽ được một đường thẳng. Xếp chồng chúng lại, bạn có thể vẽ bất cứ thứ gì.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 01 (Math Foundations), Lesson 03.01 (The Perceptron)
**Time:** ~90 minutes

## Learning Objectives

- Xây dựng một multi-layer network từ đầu với các class Layer và Network thực hiện một forward pass hoàn chỉnh
- Theo dõi (trace) các chiều của matrix qua từng layer của network và phát hiện các trường hợp shape không khớp
- Giải thích cách xếp chồng các nonlinear activation giúp network học được các decision boundary có dạng cong
- Giải bài toán XOR bằng kiến trúc 2-2-1 với trọng số sigmoid được tinh chỉnh thủ công

## The Problem

Một neuron đơn lẻ chỉ vẽ được đường thẳng. Chỉ vậy thôi. Một đường thẳng duy nhất xuyên qua dữ liệu của bạn. Mọi bài toán thực tế trong AI, từ nhận diện hình ảnh, hiểu ngôn ngữ, cho đến chơi cờ vây, đều đòi hỏi các đường cong. Xếp chồng các neuron thành layer chính là cách để có được các đường cong đó.

Năm 1969, Minsky và Papert đã chứng minh giới hạn này là chí mạng: một single-layer network không thể học được XOR. Không phải "khó học" mà là về mặt toán học, không thể làm được. Bảng chân trị (truth table) của XOR đặt [0,1] và [1,0] về một phía, [0,0] và [1,1] về phía còn lại. Không có đường thẳng nào tách được hai nhóm này.

Điều này đã khiến nguồn tài trợ cho neural network bị cắt giảm hơn một thập kỷ. Cách khắc phục, nhìn lại thì khá hiển nhiên: đừng chỉ dùng một layer nữa. Hãy xếp chồng các neuron thành nhiều layer. Để layer đầu tiên phân chia không gian input thành các feature mới, và để layer thứ hai kết hợp các feature đó thành những quyết định mà không một đường thẳng đơn lẻ nào có thể tạo ra.

Chồng layer đó chính là multi-layer network. Đây là nền tảng của mọi mô hình deep learning đang chạy trong production ngày nay. Forward pass, tức luồng dữ liệu đi từ input qua các hidden layer đến output, là thứ đầu tiên bạn cần xây dựng trước khi mọi thứ khác có thể hoạt động.

## The Concept

### Layers: Input, Hidden, Output

Một multi-layer network có ba loại layer:

**Input layer**, thực ra không hẳn là một layer. Nó chỉ chứa dữ liệu thô của bạn. Hai feature nghĩa là hai input node. Không có phép tính nào xảy ra ở đây.

**Hidden layers**, nơi công việc thực sự diễn ra. Mỗi neuron nhận toàn bộ output từ layer trước, áp dụng weight và bias, rồi cho kết quả đi qua một activation function. Gọi là "hidden" vì bạn không bao giờ nhìn thấy trực tiếp các giá trị này trong dữ liệu training.

**Output layer**, câu trả lời cuối cùng. Với binary classification, đó là một neuron dùng sigmoid. Với multi-class, mỗi class có một neuron riêng.

```mermaid
graph LR
    subgraph Input["Input Layer"]
        x1["x1"]
        x2["x2"]
    end
    subgraph Hidden["Hidden Layer (3 neurons)"]
        h1["h1"]
        h2["h2"]
        h3["h3"]
    end
    subgraph Output["Output Layer"]
        y["y"]
    end
    x1 --> h1
    x1 --> h2
    x1 --> h3
    x2 --> h1
    x2 --> h2
    x2 --> h3
    h1 --> y
    h2 --> y
    h3 --> y
```

Đây là một network 2-3-1: hai input, ba hidden neuron, một output. Mỗi kết nối đều mang một weight. Mỗi neuron (trừ input) đều mang một bias.

Mỗi layer tạo ra một vector số gọi là hidden state. Với văn bản (text), hidden state làm tăng số chiều (dimensionality), ví dụ mã hóa một từ thành 768 con số để nắm bắt ý nghĩa ngữ nghĩa. Với hình ảnh, chúng lại giảm số chiều, nén hàng triệu pixel thành một biểu diễn gọn hơn, dễ xử lý. Hidden state chính là nơi việc học thực sự diễn ra.

### Neurons and Activations

Mỗi neuron thực hiện ba việc:

1. Nhân từng input với weight tương ứng của nó
2. Cộng tổng các tích lại và thêm bias
3. Cho tổng này đi qua một activation function

Ở đây, activation được dùng là sigmoid:

```
sigmoid(z) = 1 / (1 + e^(-z))
```

Sigmoid nén bất kỳ con số nào vào khoảng (0, 1). Các input dương lớn sẽ đẩy giá trị về gần 1. Các input âm lớn đẩy về gần 0. Số 0 sẽ ánh xạ thành 0.5. Đường cong mượt này chính là điều làm cho việc học trở nên khả thi, khác với hàm step "cứng" của perceptron, sigmoid có gradient ở mọi điểm.

### Forward Pass: How Data Flows

Forward pass đẩy dữ liệu input đi qua network, từng layer một, cho đến khi đạt đến output. Không có việc học nào diễn ra trong forward pass. Đây thuần túy là phép tính: nhân, cộng, activate, rồi lặp lại.

```mermaid
graph TD
    X["Input: [x1, x2]"] --> WH["Multiply by Weight Matrix W1 (2x3)"]
    WH --> BH["Add Bias Vector b1 (3,)"]
    BH --> AH["Apply sigmoid to each element"]
    AH --> H["Hidden Output: [h1, h2, h3]"]
    H --> WO["Multiply by Weight Matrix W2 (3x1)"]
    WO --> BO["Add Bias Vector b2 (1,)"]
    BO --> AO["Apply sigmoid"]
    AO --> Y["Output: y"]
```

Ở mỗi layer, ba phép toán diễn ra theo trình tự:

```
z = W * input + b       (linear transformation)
a = sigmoid(z)           (activation)
```

Output của một layer trở thành input của layer tiếp theo. Đó chính là toàn bộ forward pass.

### Matrix Dimensions

Theo dõi các chiều (dimensions) là kỹ năng debug quan trọng nhất trong deep learning. Đây là network 2-3-1:

| Step | Operation | Dimensions | Result Shape |
|------|-----------|------------|-------------|
| Input | x | -- | (2,) |
| Hidden linear | W1 * x + b1 | W1: (3, 2), b1: (3,) | (3,) |
| Hidden activation | sigmoid(z1) | -- | (3,) |
| Output linear | W2 * h + b2 | W2: (1, 3), b2: (1,) | (1,) |
| Output activation | sigmoid(z2) | -- | (1,) |

Quy tắc: weight matrix W tại layer k có shape (neurons_in_layer_k, neurons_in_layer_k_minus_1). Số hàng khớp với layer hiện tại. Số cột khớp với layer trước đó. Nếu các shape không khớp nhau, chắc chắn có bug.

### Universal Approximation Theorem

Năm 1989, George Cybenko đã chứng minh một điều đáng kinh ngạc: một neural network chỉ có một hidden layer, nhưng đủ số neuron, có thể xấp xỉ (approximate) bất kỳ continuous function nào với độ chính xác mong muốn.

Điều này không có nghĩa là một hidden layer luôn là lựa chọn tốt nhất. Nó chỉ có nghĩa là kiến trúc này về mặt lý thuyết có khả năng làm được điều đó. Trong thực tế, các network sâu hơn (nhiều layer hơn, ít neuron hơn mỗi layer) học được cùng những function đó với tổng số parameter ít hơn nhiều so với các network nông và rộng (shallow-wide). Đó là lý do vì sao deep learning hiệu quả.

Trực giác ở đây: mỗi neuron trong hidden layer học một "bump" hoặc một feature. Đủ số lượng bump được đặt đúng vị trí có thể xấp xỉ bất kỳ đường cong mượt nào. Càng nhiều neuron, càng nhiều bump, xấp xỉ càng chính xác.

```mermaid
graph LR
    subgraph FewNeurons["4 Hidden Neurons"]
        A["Rough approximation"]
    end
    subgraph MoreNeurons["16 Hidden Neurons"]
        B["Close approximation"]
    end
    subgraph ManyNeurons["64 Hidden Neurons"]
        C["Near-perfect fit"]
    end
    FewNeurons --> MoreNeurons --> ManyNeurons
```

### Composability

Neural network có tính composable (khả năng kết hợp). Bạn có thể xếp chồng chúng, nối chuỗi chúng, hay chạy song song. Một mô hình Whisper dùng một encoder network để xử lý audio và một decoder network riêng để sinh ra text. Các LLM hiện đại là decoder-only. BERT là encoder-only. T5 là encoder-decoder. Lựa chọn kiến trúc quyết định model có thể làm được gì.

```figure
mlp-forward
```

## Build It

Pure Python. Không dùng numpy. Mọi phép toán matrix đều được viết từ đầu.

### Step 1: Sigmoid Activation

```python
import math

def sigmoid(x):
    x = max(-500.0, min(500.0, x))
    return 1.0 / (1.0 + math.exp(-x))
```

Việc clamp về [-500, 500] giúp tránh overflow. `math.exp(500)` là một số lớn nhưng hữu hạn. `math.exp(1000)` là vô cực (infinity).

### Step 2: Layer Class

Phép toán quan trọng nhất trong toàn bộ deep learning là matrix multiplication. Mọi layer, mọi attention head, mọi forward pass, tất cả đều là các phép matmul chồng lên nhau. Một linear layer nhận một input vector, nhân nó với một weight matrix, và cộng thêm một bias vector: y = Wx + b. Chỉ riêng phương trình đó đã chiếm đến 90% khối lượng tính toán trong một neural network.

Một layer giữ một weight matrix và một bias vector. Phương thức forward của nó nhận một input vector và trả về output đã được activate.

```python
class Layer:
    def __init__(self, n_inputs, n_neurons, weights=None, biases=None):
        if weights is not None:
            self.weights = weights
        else:
            import random
            self.weights = [
                [random.uniform(-1, 1) for _ in range(n_inputs)]
                for _ in range(n_neurons)
            ]
        if biases is not None:
            self.biases = biases
        else:
            self.biases = [0.0] * n_neurons

    def forward(self, inputs):
        self.last_input = inputs
        self.last_output = []
        for neuron_idx in range(len(self.weights)):
            z = sum(
                w * x for w, x in zip(self.weights[neuron_idx], inputs)
            )
            z += self.biases[neuron_idx]
            self.last_output.append(sigmoid(z))
        return self.last_output
```

Weight matrix có shape (n_neurons, n_inputs). Mỗi hàng là weight của một neuron áp dụng cho toàn bộ input. Phương thức forward lặp qua từng neuron, tính weighted sum cộng bias, áp dụng sigmoid, rồi thu thập lại kết quả.

### Step 3: Network Class

Một network là một danh sách các layer. Forward pass nối chuỗi chúng lại: output của layer k trở thành input của layer k+1.

```python
class Network:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, inputs):
        current = inputs
        for layer in self.layers:
            current = layer.forward(current)
        return current
```

Đó chính là toàn bộ forward pass. Chỉ bốn dòng logic. Dữ liệu đi vào, chảy qua từng layer, rồi ra ở đầu bên kia.

### Step 4: XOR with Hand-Tuned Weights

Ở Lesson 01, chúng ta đã giải XOR bằng cách kết hợp các perceptron OR, NAND, và AND. Bây giờ hãy làm điều tương tự với các class Layer và Network của chúng ta. Kiến trúc 2-2-1: hai input, hai hidden neuron, một output.

```python
hidden = Layer(
    n_inputs=2,
    n_neurons=2,
    weights=[[20.0, 20.0], [-20.0, -20.0]],
    biases=[-10.0, 30.0],
)

output = Layer(
    n_inputs=2,
    n_neurons=1,
    weights=[[20.0, 20.0]],
    biases=[-30.0],
)

xor_net = Network([hidden, output])

xor_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
]

for inputs, expected in xor_data:
    result = xor_net.forward(inputs)
    predicted = 1 if result[0] >= 0.5 else 0
    print(f"  {inputs} -> {result[0]:.6f} (rounded: {predicted}, expected: {expected})")
```

Các weight có giá trị lớn (20, -20) khiến sigmoid hoạt động gần giống như một step function. Hidden neuron đầu tiên xấp xỉ OR. Hidden neuron thứ hai xấp xỉ NAND. Output neuron kết hợp chúng lại thành AND, và kết quả chính là XOR.

### Step 5: Circle Classification

Một bài toán khó hơn: phân loại các điểm 2D là nằm bên trong hay bên ngoài một vòng tròn bán kính 0.5 có tâm tại gốc tọa độ. Bài toán này đòi hỏi một decision boundary dạng cong, điều bất khả thi đối với một perceptron đơn lẻ.

```python
import random
import math

random.seed(42)

data = []
for _ in range(200):
    x = random.uniform(-1, 1)
    y = random.uniform(-1, 1)
    label = 1 if (x * x + y * y) < 0.25 else 0
    data.append(([x, y], label))

circle_net = Network([
    Layer(n_inputs=2, n_neurons=8),
    Layer(n_inputs=8, n_neurons=1),
])
```

Với weight ngẫu nhiên, network sẽ không phân loại tốt được. Nhưng forward pass vẫn chạy bình thường. Đây chính là điểm mấu chốt: forward pass đơn thuần chỉ là phép tính. Việc học được weight đúng thuộc về backpropagation, sẽ được trình bày trong Lesson 03.

```python
correct = 0
for inputs, expected in data:
    result = circle_net.forward(inputs)
    predicted = 1 if result[0] >= 0.5 else 0
    if predicted == expected:
        correct += 1

print(f"Accuracy with random weights: {correct}/{len(data)} ({100*correct/len(data):.1f}%)")
```

Weight ngẫu nhiên cho ra độ chính xác kém, thường tệ hơn cả việc chỉ đoán theo class chiếm đa số. Sau khi training (Lesson 03), cùng kiến trúc này với 8 hidden neuron sẽ vẽ được một đường biên cong tách biệt "bên trong" và "bên ngoài".

## Use It

PyTorch làm được toàn bộ những gì ở trên chỉ trong bốn dòng:

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.Sigmoid(),
    nn.Linear(8, 1),
    nn.Sigmoid(),
)

x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
output = model(x)
print(output)
```

`nn.Linear(2, 8)` chính là class Layer của bạn: weight matrix shape (8, 2), bias vector shape (8,). `nn.Sigmoid()` chính là hàm sigmoid của bạn, áp dụng theo từng phần tử. `nn.Sequential` chính là class Network của bạn: nối các layer theo thứ tự.

Khác biệt nằm ở tốc độ và quy mô. PyTorch chạy trên GPU, xử lý các batch với hàng triệu sample, và tự động tính gradient cho backpropagation. Nhưng logic của forward pass thì hoàn toàn giống với những gì bạn vừa xây dựng từ đầu.

## Ship It

Bài học này tạo ra một reusable prompt để thiết kế kiến trúc network:

- `outputs/prompt-network-architect.md`

Dùng prompt này khi bạn cần quyết định số lượng layer, số neuron mỗi layer, và activation function nào phù hợp cho một bài toán cụ thể.

## Exercises

1. Xây dựng một network 2-4-2-1 (hai hidden layer) và chạy forward pass trên dữ liệu XOR với weight ngẫu nhiên. In ra output trung gian của các hidden layer để xem biểu diễn (representation) biến đổi như thế nào qua từng layer.

2. Đổi kích thước hidden layer trong circle classifier từ 8 xuống 2, rồi lên 32. Chạy forward pass với weight ngẫu nhiên mỗi lần. Số lượng hidden neuron có làm thay đổi phạm vi hoặc phân phối của output không? Tại sao?

3. Cài đặt một phương thức `count_parameters` cho class Network, trả về tổng số weight và bias có thể train được. Test nó trên một network 784-256-128-10 (kiến trúc kinh điển cho MNIST). Network này có bao nhiêu parameter?

4. Xây dựng forward pass cho một network 3-4-4-2. Cho nó nhận các giá trị màu RGB (đã chuẩn hóa về khoảng 0-1) và quan sát hai output. Đây chính là kiến trúc của một bộ phân loại màu đơn giản với hai class.

5. Thay sigmoid bằng một hàm "leaky step": trả về 0.01 * z nếu z < 0, còn không thì trả về 1.0. Chạy forward pass trên XOR với cùng bộ weight tinh chỉnh thủ công từ Step 4. Nó còn hoạt động không? Tại sao sigmoid mượt lại được ưa chuộng hơn so với các ngưỡng cắt cứng (hard cutoffs)?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Forward pass | "Chạy model" | Đẩy input qua từng layer, nhân với weight, cộng bias, activate, để tạo ra một output |
| Hidden layer | "Phần ở giữa" | Bất kỳ layer nào nằm giữa input và output mà giá trị của nó không được quan sát trực tiếp trong dữ liệu |
| Multi-layer network | "Một deep neural network" | Các layer neuron được xếp chồng tuần tự, trong đó output của layer này là input của layer kế tiếp |
| Activation function | "Cái phi tuyến (nonlinearity)" | Một hàm áp dụng sau linear transformation, tạo ra các đường cong trong decision boundary |
| Sigmoid | "Đường cong hình chữ S" | sigma(z) = 1/(1+e^(-z)), nén bất kỳ số thực nào về khoảng (0,1), mượt và khả vi (differentiable) ở mọi nơi |
| Weight matrix | "Các parameter" | Một matrix W có shape (current_layer_neurons, previous_layer_neurons) chứa các cường độ kết nối có thể học được |
| Bias vector | "Độ lệch (offset)" | Một vector được cộng vào sau phép nhân matrix, giúp neuron vẫn có thể activate ngay cả khi mọi input đều bằng 0 |
| Universal approximation | "Neural net có thể học mọi thứ" | Một hidden layer duy nhất, nhưng đủ số neuron, có thể xấp xỉ bất kỳ continuous function nào, tuy "đủ" có thể có nghĩa là hàng tỷ neuron |
| Linear transformation | "Bước nhân matrix" | z = W * x + b, phép tính diễn ra trước activation, ánh xạ input sang một không gian mới |
| Decision boundary | "Nơi bộ phân loại chuyển hướng" | Bề mặt trong không gian input, nơi output của network vượt qua ngưỡng phân loại |

## Further Reading

- Michael Nielsen, "Neural Networks and Deep Learning", Chapter 1-2 (http://neuralnetworksanddeeplearning.com/), lời giải thích miễn phí rõ ràng nhất về forward pass và cấu trúc network, kèm hình minh họa tương tác
- Cybenko, "Approximation by Superpositions of a Sigmoidal Function" (1989), bài báo gốc về universal approximation theorem, dễ đọc một cách bất ngờ
- 3Blue1Brown, "But what is a neural network?" (https://www.youtube.com/watch?v=aircAruvnKk), video 20 phút trực quan giải thích về layer, weight, và forward pass, giúp xây dựng đúng mô hình tư duy
- Goodfellow, Bengio, Courville, "Deep Learning", Chapter 6 (https://www.deeplearningbook.org/), tài liệu tham khảo chuẩn cho multi-layer network, miễn phí trực tuyến
