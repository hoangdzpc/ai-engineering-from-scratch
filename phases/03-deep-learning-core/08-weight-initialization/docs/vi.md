# Khởi tạo trọng số và tính ổn định khi huấn luyện

> Khởi tạo sai thì việc huấn luyện không bao giờ bắt đầu được. Khởi tạo đúng thì 50 layer cũng train mượt như 3 layer.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Lesson 03.04 (Activation Functions), Lesson 03.07 (Regularization)
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Triển khai các chiến lược khởi tạo zero, random, Xavier/Glorot, và Kaiming/He, đồng thời đo tác động của chúng lên biên độ activation qua 50 layer
- Suy ra vì sao Xavier init dùng Var(w) = 2/(fan_in + fan_out) còn Kaiming dùng Var(w) = 2/fan_in
- Chứng minh vấn đề symmetry (đối xứng) khi khởi tạo bằng zero, và giải thích vì sao chỉ riêng random scale là chưa đủ
- Chọn đúng chiến lược khởi tạo cho từng activation function: Xavier cho sigmoid/tanh, Kaiming cho ReLU/GELU

## Vấn đề

Khởi tạo tất cả trọng số bằng 0. Không có gì học được cả. Mọi neuron tính ra cùng một hàm, nhận cùng một gradient, và cập nhật giống hệt nhau. Sau 10.000 epoch, hidden layer 512 neuron của bạn vẫn chỉ là 512 bản sao của cùng một neuron. Bạn trả tiền cho 512 tham số nhưng chỉ nhận được 1.

Khởi tạo chúng quá lớn. Activation bùng nổ xuyên suốt mạng. Đến layer 10, giá trị đã chạm 1e15. Đến layer 20, chúng tràn số (overflow) thành vô cực. Gradient cũng đi theo quỹ đạo tương tự nhưng theo chiều ngược lại.

Khởi tạo chúng ngẫu nhiên từ phân phối chuẩn (standard normal). Hoạt động tốt với 3 layer. Nhưng ở 50 layer, tín hiệu sẽ sụp về 0 hoặc bùng nổ tới vô cực, tùy vào việc random scale hơi nhỏ hay hơi lớn một chút. Ranh giới giữa "chạy được" và "hỏng" mỏng như lưỡi dao.

Khởi tạo trọng số là quyết định bị đánh giá thấp nhất trong deep learning. Architecture thì có hẳn paper. Optimizer thì có hẳn bài blog. Còn khởi tạo thì chỉ được nhắc đến trong một cước chú. Nhưng làm sai bước này thì mọi thứ khác đều vô nghĩa, mạng của bạn đã "chết" trước cả khi huấn luyện bắt đầu.

## Khái niệm

### Vấn đề symmetry (đối xứng)

Mọi neuron trong một layer đều có cùng cấu trúc: nhân input với weight, cộng bias, rồi áp activation. Nếu tất cả weight bắt đầu ở cùng một giá trị (zero là trường hợp cực đoan nhất), mọi neuron sẽ tính ra cùng một output. Trong quá trình backpropagation, mọi neuron nhận cùng một gradient. Ở bước update, mọi neuron thay đổi cùng một lượng.

Bạn bị kẹt. Mạng có hàng trăm tham số, nhưng tất cả di chuyển đồng bộ (lockstep) với nhau. Đây gọi là symmetry, và khởi tạo ngẫu nhiên là cách "brute-force" để phá vỡ nó. Mỗi neuron bắt đầu ở một điểm khác nhau trong không gian weight, nhờ đó mỗi neuron học được một feature khác nhau.

Nhưng "ngẫu nhiên" thôi là chưa đủ. Chính *scale* (độ lớn) của tính ngẫu nhiên mới quyết định mạng có train được hay không.

### Sự lan truyền variance qua các layer

Xét một layer đơn với fan_in input:

```
z = w1*x1 + w2*x2 + ... + w_n*x_n
```

Nếu mỗi weight wi được lấy từ một phân phối có variance Var(w), và mỗi input xi có variance Var(x), thì variance của output là:

```
Var(z) = fan_in * Var(w) * Var(x)
```

Nếu Var(w) = 1 và fan_in = 512, variance của output lớn gấp 512 lần variance của input. Sau 10 layer: 512^10 = 1.2e27. Tín hiệu của bạn đã bùng nổ.

Nếu Var(w) = 0.001, variance output co lại còn 0.001 * 512 = 0.512 mỗi layer. Sau 10 layer: 0.512^10 = 0.00013. Tín hiệu của bạn đã biến mất.

Mục tiêu: chọn Var(w) sao cho Var(z) = Var(x). Biên độ tín hiệu giữ nguyên xuyên suốt các layer.

### Khởi tạo Xavier/Glorot

Glorot và Bengio (2010) đã suy ra lời giải cho các activation sigmoid và tanh. Để giữ variance ổn định trong cả forward pass và backward pass:

```
Var(w) = 2 / (fan_in + fan_out)
```

Trong thực tế, weight được lấy mẫu từ:

```
w ~ Uniform(-limit, limit)  where limit = sqrt(6 / (fan_in + fan_out))
```

hoặc:

```
w ~ Normal(0, sqrt(2 / (fan_in + fan_out)))
```

Cách này hiệu quả vì sigmoid và tanh gần như tuyến tính (linear) quanh điểm 0, nơi các activation được khởi tạo đúng cách sẽ nằm ở đó. Variance duy trì ổn định xuyên suốt hàng chục layer.

### Khởi tạo Kaiming/He

ReLU triệt tiêu một nửa output (mọi giá trị âm đều thành 0). fan_in hiệu dụng bị giảm một nửa vì trung bình một nửa input bị đưa về 0. Xavier init không tính đến điều này, nó đánh giá thấp variance cần thiết.

He et al. (2015) đã điều chỉnh công thức:

```
Var(w) = 2 / fan_in
```

Weight được lấy mẫu từ:

```
w ~ Normal(0, sqrt(2 / fan_in))
```

Hệ số 2 bù đắp cho việc ReLU đưa một nửa activation về 0. Nếu không có nó, tín hiệu co lại khoảng 0.5 lần mỗi layer. Với 50 layer: 0.5^50 = 8.8e-16. Kaiming init ngăn chặn điều này.

### Khởi tạo cho Transformer

GPT-2 đưa ra một pattern khác. Residual connection cộng output của mỗi sub-layer vào input của nó:

```
x = x + sublayer(x)
```

Mỗi phép cộng làm tăng variance. Với N residual layer, variance tăng tỷ lệ thuận với N. GPT-2 scale weight của các residual layer theo hệ số 1/sqrt(2N), với N là số layer. Điều này giữ biên độ tín hiệu tích lũy ổn định.

Llama 3 (405B tham số, 126 layer) sử dụng một scheme tương tự. Nếu không có việc scale này, residual stream sẽ tăng vô hạn qua 126 layer của các block attention và feedforward.

```mermaid
flowchart TD
    subgraph "Zero Init"
        Z1["Layer 1<br/>All weights = 0"] --> Z2["Layer 2<br/>All neurons identical"]
        Z2 --> Z3["Layer 3<br/>Still identical"]
        Z3 --> ZR["Result: 1 effective neuron<br/>regardless of width"]
    end

    subgraph "Xavier Init"
        X1["Layer 1<br/>Var = 2/(fan_in+fan_out)"] --> X2["Layer 2<br/>Signal stable"]
        X2 --> X3["Layer 50<br/>Signal stable"]
        X3 --> XR["Result: Trains with<br/>sigmoid/tanh"]
    end

    subgraph "Kaiming Init"
        K1["Layer 1<br/>Var = 2/fan_in"] --> K2["Layer 2<br/>Signal stable"]
        K2 --> K3["Layer 50<br/>Signal stable"]
        K3 --> KR["Result: Trains with<br/>ReLU/GELU"]
    end
```

### Biên độ activation qua 50 layer

```mermaid
graph LR
    subgraph "Mean Activation Magnitude"
        direction LR
        L1["Layer 1"] --> L10["Layer 10"] --> L25["Layer 25"] --> L50["Layer 50"]
    end

    subgraph "Results"
        R1["Random N(0,1): EXPLODES by layer 5"]
        R2["Random N(0,0.01): Vanishes by layer 10"]
        R3["Xavier + Sigmoid: ~1.0 at layer 50"]
        R4["Kaiming + ReLU: ~1.0 at layer 50"]
    end
```

### Chọn đúng cách khởi tạo

```mermaid
flowchart TD
    Start["What activation?"] --> Act{"Activation type?"}

    Act -->|"Sigmoid / Tanh"| Xavier["Xavier/Glorot<br/>Var = 2/(fan_in + fan_out)"]
    Act -->|"ReLU / Leaky ReLU"| Kaiming["Kaiming/He<br/>Var = 2/fan_in"]
    Act -->|"GELU / Swish"| Kaiming2["Kaiming/He<br/>(same as ReLU)"]
    Act -->|"Transformer residual"| GPT["Scale by 1/sqrt(2N)<br/>N = num layers"]

    Xavier --> Check["Verify: activation magnitudes<br/>stay between 0.5 and 2.0<br/>through all layers"]
    Kaiming --> Check
    Kaiming2 --> Check
    GPT --> Check
```

```figure
weight-init-variance
```

## Thực hành xây dựng

### Bước 1: Các chiến lược khởi tạo

Bốn cách khởi tạo một ma trận weight. Mỗi hàm trả về một list of lists (ma trận 2 chiều) với fan_in cột và fan_out hàng.

```python
import math
import random


def zero_init(fan_in, fan_out):
    return [[0.0 for _ in range(fan_in)] for _ in range(fan_out)]


def random_init(fan_in, fan_out, scale=1.0):
    return [[random.gauss(0, scale) for _ in range(fan_in)] for _ in range(fan_out)]


def xavier_init(fan_in, fan_out):
    std = math.sqrt(2.0 / (fan_in + fan_out))
    return [[random.gauss(0, std) for _ in range(fan_in)] for _ in range(fan_out)]


def kaiming_init(fan_in, fan_out):
    std = math.sqrt(2.0 / fan_in)
    return [[random.gauss(0, std) for _ in range(fan_in)] for _ in range(fan_out)]
```

### Bước 2: Các activation function

Chúng ta cần sigmoid, tanh, và ReLU để kiểm tra từng chiến lược khởi tạo với activation function tương ứng của nó.

```python
def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))


def tanh_act(x):
    return math.tanh(x)


def relu(x):
    return max(0.0, x)
```

### Bước 3: Forward pass qua 50 layer

Đưa dữ liệu ngẫu nhiên qua một mạng sâu và đo biên độ activation trung bình ở mỗi layer.

```python
def forward_deep(init_fn, activation_fn, n_layers=50, width=64, n_samples=100):
    random.seed(42)
    layer_magnitudes = []

    inputs = [[random.gauss(0, 1) for _ in range(width)] for _ in range(n_samples)]

    for layer_idx in range(n_layers):
        weights = init_fn(width, width)
        biases = [0.0] * width

        new_inputs = []
        for sample in inputs:
            output = []
            for neuron_idx in range(width):
                z = sum(weights[neuron_idx][j] * sample[j] for j in range(width)) + biases[neuron_idx]
                output.append(activation_fn(z))
            new_inputs.append(output)
        inputs = new_inputs

        magnitudes = []
        for sample in inputs:
            magnitudes.append(sum(abs(v) for v in sample) / width)
        mean_mag = sum(magnitudes) / len(magnitudes)
        layer_magnitudes.append(mean_mag)

    return layer_magnitudes
```

### Bước 4: Thí nghiệm

Chạy tất cả các tổ hợp: zero init, random N(0,1), random N(0,0.01), Xavier với sigmoid, Xavier với tanh, Kaiming với ReLU. In ra biên độ tại các layer quan trọng.

```python
def run_experiment():
    configs = [
        ("Zero init + Sigmoid", lambda fi, fo: zero_init(fi, fo), sigmoid),
        ("Random N(0,1) + ReLU", lambda fi, fo: random_init(fi, fo, 1.0), relu),
        ("Random N(0,0.01) + ReLU", lambda fi, fo: random_init(fi, fo, 0.01), relu),
        ("Xavier + Sigmoid", xavier_init, sigmoid),
        ("Xavier + Tanh", xavier_init, tanh_act),
        ("Kaiming + ReLU", kaiming_init, relu),
    ]

    print(f"{'Strategy':<30} {'L1':>10} {'L5':>10} {'L10':>10} {'L25':>10} {'L50':>10}")
    print("-" * 80)

    for name, init_fn, act_fn in configs:
        mags = forward_deep(init_fn, act_fn)
        row = f"{name:<30}"
        for idx in [0, 4, 9, 24, 49]:
            val = mags[idx]
            if val > 1e6:
                row += f" {'EXPLODED':>10}"
            elif val < 1e-6:
                row += f" {'VANISHED':>10}"
            else:
                row += f" {val:>10.4f}"
        print(row)
```

### Bước 5: Minh họa vấn đề symmetry

Chứng minh rằng zero init tạo ra các neuron giống hệt nhau.

```python
def symmetry_demo():
    random.seed(42)
    weights = zero_init(2, 4)
    biases = [0.0] * 4

    inputs = [0.5, -0.3]
    outputs = []
    for neuron_idx in range(4):
        z = sum(weights[neuron_idx][j] * inputs[j] for j in range(2)) + biases[neuron_idx]
        outputs.append(sigmoid(z))

    print("\nSymmetry Demo (4 neurons, zero init):")
    for i, out in enumerate(outputs):
        print(f"  Neuron {i}: output = {out:.6f}")
    all_same = all(abs(outputs[i] - outputs[0]) < 1e-10 for i in range(len(outputs)))
    print(f"  All identical: {all_same}")
    print(f"  Effective parameters: 1 (not {len(weights) * len(weights[0])})")
```

### Bước 6: Báo cáo biên độ theo từng layer

In một biểu đồ thanh (bar chart) trực quan cho biên độ activation qua 50 layer.

```python
def magnitude_report(name, magnitudes):
    print(f"\n{name}:")
    for i, mag in enumerate(magnitudes):
        if i % 5 == 0 or i == len(magnitudes) - 1:
            if mag > 1e6:
                bar = "X" * 50 + " EXPLODED"
            elif mag < 1e-6:
                bar = "." + " VANISHED"
            else:
                bar_len = min(50, max(1, int(mag * 10)))
                bar = "#" * bar_len
            print(f"  Layer {i+1:3d}: {bar} ({mag:.6f})")
```

## Áp dụng thực tế

PyTorch cung cấp sẵn các hàm này như các built-in function:

```python
import torch
import torch.nn as nn

layer = nn.Linear(512, 256)

nn.init.xavier_uniform_(layer.weight)
nn.init.xavier_normal_(layer.weight)

nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')

nn.init.zeros_(layer.bias)
```

Khi bạn gọi `nn.Linear(512, 256)`, PyTorch mặc định dùng Kaiming uniform initialization. Đó là lý do vì sao hầu hết các mạng đơn giản "cứ thế mà chạy", PyTorch đã chọn đúng sẵn cho bạn rồi. Nhưng khi bạn xây dựng các architecture tùy chỉnh hoặc đi sâu hơn 20 layer, bạn cần hiểu rõ chuyện gì đang xảy ra và có thể cần ghi đè (override) giá trị mặc định.

Đối với transformer, các model của HuggingFace thường xử lý việc khởi tạo trong phương thức `_init_weights`. Cách triển khai của GPT-2 scale các residual projection theo 1/sqrt(N). Nếu bạn tự xây dựng một transformer từ đầu, bạn cần tự thêm phần này vào.

## Sản phẩm bàn giao

Bài học này tạo ra:
- `outputs/prompt-init-strategy.md` -- một prompt chẩn đoán các vấn đề khởi tạo trọng số và đề xuất chiến lược phù hợp

## Bài tập

1. Thêm khởi tạo LeCun (Var = 1/fan_in, được thiết kế cho activation SELU). Chạy thí nghiệm 50 layer với LeCun init + tanh và so sánh với Xavier + tanh.

2. Triển khai residual scaling của GPT-2: nhân output của mỗi layer với 1/sqrt(2*N) trước khi cộng vào residual stream. Chạy 50 layer có và không có scaling, đo tốc độ tăng của biên độ residual.

3. Tạo một hàm "init health check" nhận vào các chiều (dimension) layer của một mạng và loại activation, sau đó đề xuất cách khởi tạo đúng và cảnh báo nếu cách khởi tạo hiện tại sẽ gây ra vấn đề.

4. Chạy thí nghiệm với fan_in = 16 so với fan_in = 1024. Xavier và Kaiming thích nghi theo fan_in, nhưng random init thì không. Cho thấy khoảng cách giữa "chạy được" và "hỏng" ngày càng rộng ra khi layer lớn hơn.

5. Triển khai khởi tạo orthogonal (tạo một ma trận ngẫu nhiên, tính SVD của nó, dùng ma trận trực giao U). So sánh với Kaiming cho mạng ReLU ở 50 layer.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Weight initialization | "Đặt các trọng số khởi đầu một cách ngẫu nhiên" | Chiến lược chọn giá trị trọng số ban đầu, quyết định mạng có thể train được hay không |
| Symmetry breaking | "Làm cho các neuron khác nhau" | Dùng khởi tạo ngẫu nhiên để đảm bảo các neuron học các feature khác biệt thay vì tính ra cùng một hàm |
| Fan-in | "Số lượng input vào một neuron" | Số kết nối đầu vào, quyết định variance của input tích lũy như thế nào trong tổng có trọng số |
| Fan-out | "Số lượng output từ một neuron" | Số kết nối đầu ra, liên quan đến việc duy trì variance của gradient trong quá trình backpropagation |
| Xavier/Glorot init | "Cách khởi tạo cho sigmoid" | Var(w) = 2/(fan_in + fan_out), được thiết kế để bảo toàn variance qua các activation sigmoid và tanh |
| Kaiming/He init | "Cách khởi tạo cho ReLU" | Var(w) = 2/fan_in, tính đến việc ReLU đưa một nửa activation về 0 |
| Variance propagation | "Cách tín hiệu tăng hay giảm qua các layer" | Phân tích toán học về cách variance của activation thay đổi qua từng layer dựa trên scale của weight |
| Residual scaling | "Mẹo khởi tạo của GPT-2" | Scale weight của residual connection theo 1/sqrt(2N) để ngăn variance tăng qua N layer transformer |
| Dead network | "Không có gì học được" | Một mạng mà việc khởi tạo kém khiến toàn bộ gradient bằng 0 hoặc toàn bộ activation bị bão hòa (saturate) |
| Exploding activations | "Giá trị tiến đến vô cực" | Khi variance của weight quá cao, khiến biên độ activation tăng theo cấp số nhân qua các layer |

## Đọc thêm

- Glorot & Bengio, "Understanding the difficulty of training deep feedforward neural networks" (2010) -- bài báo gốc về khởi tạo Xavier kèm phân tích variance
- He et al., "Delving Deep into Rectifiers" (2015) -- giới thiệu khởi tạo Kaiming cho mạng ReLU
- Radford et al., "Language Models are Unsupervised Multitask Learners" (2019) -- bài báo GPT-2 với khởi tạo residual scaling
- Mishkin & Matas, "All You Need is a Good Init" (2016) -- khởi tạo layer-sequential unit-variance, một phương án thực nghiệm thay thế cho các công thức giải tích
