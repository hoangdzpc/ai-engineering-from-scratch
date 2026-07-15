# Loss Functions

> Network của bạn đưa ra một dự đoán. Ground truth lại nói khác. Vậy nó sai đến mức nào? Con số đó chính là loss. Chọn sai loss function, model của bạn sẽ tối ưu hóa cho một mục tiêu hoàn toàn khác với những gì bạn thực sự muốn.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Lesson 03.04 (Activation Functions)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Tự tay implement MSE, binary cross-entropy, categorical cross-entropy, và contrastive loss (InfoNCE) cùng gradient của chúng
- Giải thích tại sao MSE thất bại với bài toán classification, bằng cách minh họa failure mode "dự đoán 0.5 cho mọi thứ"
- Áp dụng label smoothing vào cross-entropy và mô tả cách nó ngăn model dự đoán quá tự tin (overconfident)
- Chọn đúng loss function cho các bài toán regression, binary classification, multi-class classification, và embedding learning

## Vấn đề

Một model tối thiểu hóa MSE trên bài toán classification sẽ tự tin dự đoán 0.5 cho mọi thứ. Nó đang giảm loss thật, nhưng nó cũng vô dụng.

Loss function là thứ duy nhất mà model của bạn thực sự tối ưu hóa. Không phải accuracy. Không phải F1 score. Không phải bất kỳ metric nào bạn báo cáo cho sếp. Optimizer lấy gradient của loss function và điều chỉnh weights để làm con số đó nhỏ đi. Nếu loss function không phản ánh đúng điều bạn quan tâm, model sẽ tìm ra cách rẻ nhất về mặt toán học để thỏa mãn nó, và cách đó gần như không bao giờ là điều bạn muốn.

Dưới đây là một ví dụ cụ thể. Bạn có một bài toán binary classification. Hai class, chia đều 50/50. Bạn dùng MSE làm loss. Model dự đoán 0.5 cho mọi input. MSE trung bình là 0.25, đây là mức tối thiểu có thể đạt được mà không cần học được gì cả. Model có khả năng phân biệt bằng 0, nhưng về mặt kỹ thuật nó đã tối thiểu hóa loss function của bạn. Chuyển sang cross-entropy, cùng một model đó buộc phải đẩy các dự đoán về phía 0 hoặc 1, vì -log(0.5) = 0.693 là một loss rất tệ, trong khi -log(0.99) = 0.01 thưởng cho các dự đoán tự tin và đúng. Việc chọn loss function chính là ranh giới giữa một model biết học và một model chỉ biết "lách" metric.

Mọi thứ còn tệ hơn nữa. Trong self-supervised learning, bạn thậm chí không có label. Contrastive loss định nghĩa toàn bộ tín hiệu học: cái gì được coi là giống nhau, cái gì được coi là khác nhau, và model nên đẩy chúng ra xa nhau mạnh đến mức nào. Nếu contrastive loss bị chọn sai, embedding của bạn sẽ collapse về một điểm duy nhất, mọi input đều map về cùng một vector. Về mặt kỹ thuật loss bằng 0. Nhưng hoàn toàn vô giá trị.

## Khái niệm

### Mean Squared Error (MSE)

Lựa chọn mặc định cho regression. Tính bình phương hiệu số giữa prediction và target, rồi lấy trung bình trên toàn bộ samples.

```
MSE = (1/n) * sum((y_pred - y_true)^2)
```

Tại sao việc bình phương lại quan trọng: nó phạt các lỗi lớn theo cấp số bậc hai. Một lỗi bằng 2 tốn gấp 4 lần so với lỗi bằng 1. Một lỗi bằng 10 tốn gấp 100 lần. Điều này khiến MSE rất nhạy cảm với outlier, chỉ một dự đoán sai lệch cực đoan cũng đủ chi phối toàn bộ loss.

Ví dụ bằng số cụ thể: nếu model của bạn dự đoán giá nhà và sai khoảng $10,000 với hầu hết các căn nhà nhưng lại sai tới $200,000 với một căn biệt thự, MSE sẽ cố gắng "sửa" quyết liệt cho căn biệt thự đó, và điều này có thể làm giảm hiệu năng trên 99 căn nhà còn lại.

Gradient của MSE theo prediction là:

```
dMSE/dy_pred = (2/n) * (y_pred - y_true)
```

Tuyến tính theo lỗi. Lỗi càng lớn thì gradient càng lớn. Đây là một điểm mạnh đối với regression (lỗi lớn cần được sửa mạnh), nhưng lại là một điểm yếu đối với classification (bạn muốn phạt các câu trả lời sai một cách tự tin theo hàm mũ, chứ không phải tuyến tính).

### Cross-Entropy Loss

Loss function dành cho classification. Bắt nguồn từ information theory, nó đo mức độ khác biệt (divergence) giữa phân phối xác suất được dự đoán và phân phối thực.

**Binary Cross-Entropy (BCE):**

```
BCE = -(y * log(p) + (1 - y) * log(1 - p))
```

Trong đó y là nhãn thật (0 hoặc 1) và p là xác suất được dự đoán.

Tại sao -log(p) hiệu quả: khi nhãn thật là 1 và bạn dự đoán p = 0.99, loss là -log(0.99) = 0.01. Khi bạn dự đoán p = 0.01, loss là -log(0.01) = 4.6. Sự chênh lệch 460 lần đó chính là lý do cross-entropy hiệu quả. Nó trừng phạt cực kỳ nặng những dự đoán sai một cách tự tin, trong khi hầu như không phạt các dự đoán đúng và tự tin.

Gradient cũng kể cùng một câu chuyện đó:

```
dBCE/dp = -(y/p) + (1-y)/(1-p)
```

Khi y = 1 và p gần 0, gradient là -1/p, tiến tới âm vô cực. Model nhận được một tín hiệu cực lớn để sửa lỗi. Khi p gần 1, gradient rất nhỏ. Đã đúng rồi thì không cần sửa gì thêm.

**Categorical Cross-Entropy:**

Dùng cho multi-class classification với target được one-hot encode.

```
CCE = -sum(y_i * log(p_i))
```

Chỉ class đúng mới đóng góp vào loss (vì tất cả các y_i khác đều bằng 0). Nếu có 10 class và class đúng nhận xác suất 0.1 (đoán ngẫu nhiên), loss là -log(0.1) = 2.3. Nếu class đúng nhận xác suất 0.9, loss là -log(0.9) = 0.105. Model học cách dồn khối xác suất về đúng câu trả lời.

### Tại sao MSE thất bại với Classification

```mermaid
graph TD
    subgraph "MSE on Classification"
        P1["Predict 0.5 for class 1<br/>MSE = 0.25"]
        P2["Predict 0.9 for class 1<br/>MSE = 0.01"]
        P3["Predict 0.1 for class 1<br/>MSE = 0.81"]
    end
    subgraph "Cross-Entropy on Classification"
        C1["Predict 0.5 for class 1<br/>CE = 0.693"]
        C2["Predict 0.9 for class 1<br/>CE = 0.105"]
        C3["Predict 0.1 for class 1<br/>CE = 2.303"]
    end
    P3 -->|"MSE gradient<br/>flattens near<br/>saturation"| Slow["Slow correction"]
    C3 -->|"CE gradient<br/>explodes near<br/>wrong answer"| Fast["Fast correction"]
```

Gradient của MSE bị dẹt (flatten) khi prediction gần 0 hoặc 1 (do sigmoid bị saturation). Gradient của cross-entropy bù lại điều này, hàm -log triệt tiêu các vùng phẳng của sigmoid, tạo ra gradient mạnh đúng ở những nơi cần nhất.

### Label Smoothing

Nhãn one-hot chuẩn nói rằng "cái này 100% là class 3 và 0% là mọi thứ khác." Đây là một tuyên bố rất mạnh. Label smoothing làm cho nó mềm hơn:

```
smooth_label = (1 - alpha) * one_hot + alpha / num_classes
```

Với alpha = 0.1 và 10 class: thay vì [0, 0, 1, 0, ...], target trở thành [0.01, 0.01, 0.91, 0.01, ...]. Model nhắm tới mục tiêu 0.91 thay vì 1.0.

Tại sao cách này hiệu quả: một model cố gắng cho ra chính xác 1.0 qua softmax cần đẩy logits tới vô cực. Điều này gây ra overconfidence, làm giảm khả năng tổng quát hóa (generalization), và khiến model dễ vỡ khi gặp distribution shift. Label smoothing giới hạn target ở mức 0.9 (với alpha=0.1), giữ cho logits ở một khoảng hợp lý. GPT và hầu hết các model hiện đại đều dùng label smoothing hoặc kỹ thuật tương đương.

### Contrastive Loss

Không có label. Không có class. Chỉ có các cặp input và một câu hỏi duy nhất: chúng giống nhau hay khác nhau?

**Contrastive loss kiểu SimCLR (NT-Xent / InfoNCE):**

Lấy một ảnh. Tạo hai phiên bản augmented của nó (crop, xoay, color jitter). Đây là "cặp dương" (positive pair), chúng nên có embedding giống nhau. Mọi ảnh khác trong batch tạo thành "cặp âm" (negative pair), chúng nên có embedding khác nhau.

```
L = -log(exp(sim(z_i, z_j) / tau) / sum(exp(sim(z_i, z_k) / tau)))
```

Trong đó sim() là cosine similarity, z_i và z_j là cặp dương, tổng được lấy trên tất cả các cặp âm, và tau (temperature) kiểm soát độ "sắc" của phân phối. Temperature càng thấp thì negatives càng "khó" và sự phân tách càng quyết liệt.

Ví dụ bằng số cụ thể: batch size 256 nghĩa là 255 negatives cho mỗi cặp dương. Temperature tau = 0.07 (giá trị mặc định của SimCLR). Loss trông giống như một softmax trên các similarity, nó muốn similarity của cặp dương phải cao nhất trong số 256 lựa chọn.

**Triplet Loss:**

Nhận ba input: anchor, positive (cùng class), negative (khác class).

```
L = max(0, d(anchor, positive) - d(anchor, negative) + margin)
```

Margin (thường trong khoảng 0.2-1.0) buộc phải có một khoảng cách tối thiểu giữa distance của cặp positive và cặp negative. Nếu negative đã đủ xa rồi, loss bằng 0, không có gradient, không có update. Điều này giúp training hiệu quả nhưng đòi hỏi phải mining triplet cẩn thận (chọn ra các negative "khó", tức là gần anchor).

### Focal Loss

Dành cho các dataset mất cân bằng (imbalanced). Cross-entropy chuẩn đối xử với mọi ví dụ được phân loại đúng một cách như nhau. Focal loss giảm trọng số của các ví dụ "dễ":

```
FL = -alpha * (1 - p_t)^gamma * log(p_t)
```

Trong đó p_t là xác suất được dự đoán cho class đúng, và gamma kiểm soát mức độ "tập trung" (focusing). Với gamma = 0, đây chính là cross-entropy chuẩn. Với gamma = 2 (giá trị mặc định):

- Ví dụ dễ (p_t = 0.9): trọng số = (0.1)^2 = 0.01. Gần như bị bỏ qua.
- Ví dụ khó (p_t = 0.1): trọng số = (0.9)^2 = 0.81. Nhận đầy đủ tín hiệu gradient.

Focal loss được Lin và cộng sự giới thiệu cho object detection, nơi 99% các vùng ứng viên là background (negative dễ). Không có focal loss, model sẽ bị "nhấn chìm" bởi các ví dụ background dễ dàng và không bao giờ học được cách phát hiện đối tượng. Có focal loss, model tập trung năng lực của mình vào những trường hợp khó, mập mờ, những trường hợp thực sự quan trọng.

### Cây quyết định chọn Loss Function

```mermaid
flowchart TD
    Start["What is your task?"] --> Reg{"Regression?"}
    Start --> Cls{"Classification?"}
    Start --> Emb{"Learning embeddings?"}

    Reg -->|"Yes"| Outliers{"Outlier sensitive?"}
    Outliers -->|"Yes, penalize outliers"| MSE["Use MSE"]
    Outliers -->|"No, robust to outliers"| MAE["Use MAE / Huber"]

    Cls -->|"Binary"| BCE["Use Binary CE"]
    Cls -->|"Multi-class"| CCE["Use Categorical CE"]
    Cls -->|"Imbalanced"| FL["Use Focal Loss"]
    CCE -->|"Overconfident?"| LS["Add Label Smoothing"]

    Emb -->|"Paired data"| CL["Use Contrastive Loss"]
    Emb -->|"Triplets available"| TL["Use Triplet Loss"]
    Emb -->|"Large batch self-supervised"| NCE["Use InfoNCE"]
```

### Hình dạng Loss Landscape

```mermaid
graph LR
    subgraph "Loss Surface Shape"
        MSE_S["MSE<br/>Smooth parabola<br/>Single minimum<br/>Easy to optimize"]
        CE_S["Cross-Entropy<br/>Steep near wrong answers<br/>Flat near correct answers<br/>Strong gradients where needed"]
        CL_S["Contrastive<br/>Many local minima<br/>Depends on batch composition<br/>Temperature controls sharpness"]
    end
    MSE_S -->|"Best for"| Reg2["Regression"]
    CE_S -->|"Best for"| Cls2["Classification"]
    CL_S -->|"Best for"| Emb2["Representation learning"]
```

```figure
cross-entropy-loss
```

## Bắt tay vào làm

### Bước 1: MSE và Gradient của nó

```python
def mse(predictions, targets):
    n = len(predictions)
    total = 0.0
    for p, t in zip(predictions, targets):
        total += (p - t) ** 2
    return total / n

def mse_gradient(predictions, targets):
    n = len(predictions)
    grads = []
    for p, t in zip(predictions, targets):
        grads.append(2.0 * (p - t) / n)
    return grads
```

### Bước 2: Binary Cross-Entropy

Vấn đề log(0) là có thật. Nếu model dự đoán chính xác 0 cho một ví dụ dương, log(0) = âm vô cực. Clipping ngăn chặn điều này.

```python
import math

def binary_cross_entropy(predictions, targets, eps=1e-15):
    n = len(predictions)
    total = 0.0
    for p, t in zip(predictions, targets):
        p_clipped = max(eps, min(1 - eps, p))
        total += -(t * math.log(p_clipped) + (1 - t) * math.log(1 - p_clipped))
    return total / n

def bce_gradient(predictions, targets, eps=1e-15):
    grads = []
    for p, t in zip(predictions, targets):
        p_clipped = max(eps, min(1 - eps, p))
        grads.append(-(t / p_clipped) + (1 - t) / (1 - p_clipped))
    return grads
```

### Bước 3: Categorical Cross-Entropy kết hợp với Softmax

Softmax chuyển đổi các logits thô thành xác suất. Sau đó ta tính cross-entropy so với các target one-hot.

```python
def softmax(logits):
    max_val = max(logits)
    exps = [math.exp(x - max_val) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]

def categorical_cross_entropy(logits, target_index, eps=1e-15):
    probs = softmax(logits)
    p = max(eps, probs[target_index])
    return -math.log(p)

def cce_gradient(logits, target_index):
    probs = softmax(logits)
    grads = list(probs)
    grads[target_index] -= 1.0
    return grads
```

Gradient của softmax kết hợp cross-entropy đơn giản hóa một cách rất đẹp: nó chỉ đơn giản là (xác suất dự đoán - 1) đối với class đúng, và (xác suất dự đoán) đối với tất cả các class còn lại. Sự đơn giản hóa tinh tế này không phải ngẫu nhiên, đó chính là lý do softmax và cross-entropy luôn đi cùng nhau.

### Bước 4: Label Smoothing

```python
def label_smoothed_cce(logits, target_index, num_classes, alpha=0.1, eps=1e-15):
    probs = softmax(logits)
    loss = 0.0
    for i in range(num_classes):
        if i == target_index:
            smooth_target = 1.0 - alpha + alpha / num_classes
        else:
            smooth_target = alpha / num_classes
        p = max(eps, probs[i])
        loss += -smooth_target * math.log(p)
    return loss
```

### Bước 5: Contrastive Loss (InfoNCE phiên bản đơn giản hóa)

```python
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return dot / (norm_a * norm_b)

def contrastive_loss(anchor, positive, negatives, temperature=0.07):
    sim_pos = cosine_similarity(anchor, positive) / temperature
    sim_negs = [cosine_similarity(anchor, neg) / temperature for neg in negatives]

    max_sim = max(sim_pos, max(sim_negs)) if sim_negs else sim_pos
    exp_pos = math.exp(sim_pos - max_sim)
    exp_negs = [math.exp(s - max_sim) for s in sim_negs]
    total_exp = exp_pos + sum(exp_negs)

    return -math.log(max(1e-15, exp_pos / total_exp))
```

### Bước 6: MSE so với Cross-Entropy trên bài toán Classification

Train cùng một network như ở lesson 04 (circle dataset) với cả hai loss function. Quan sát cross-entropy hội tụ nhanh hơn.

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


class LossComparisonNetwork:
    def __init__(self, loss_type="bce", hidden_size=8, lr=0.1):
        random.seed(0)
        self.loss_type = loss_type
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
            self.h.append(max(0.0, z))

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def backward(self, target):
        if self.loss_type == "mse":
            d_loss = 2.0 * (self.out - target)
        else:
            eps = 1e-15
            p = max(eps, min(1 - eps, self.out))
            d_loss = -(target / p) + (1 - target) / (1 - p)

        d_sigmoid = self.out * (1 - self.out)
        d_out = d_loss * d_sigmoid

        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            d_h = d_out * self.w2[i] * d_relu
            self.w2[i] -= self.lr * d_out * self.h[i]
            for j in range(2):
                self.w1[i][j] -= self.lr * d_h * self.x[j]
            self.b1[i] -= self.lr * d_h
        self.b2 -= self.lr * d_out

    def compute_loss(self, pred, target):
        if self.loss_type == "mse":
            return (pred - target) ** 2
        else:
            eps = 1e-15
            p = max(eps, min(1 - eps, pred))
            return -(target * math.log(p) + (1 - target) * math.log(1 - p))

    def train(self, data, epochs=200):
        losses = []
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            for x, y in data:
                pred = self.forward(x)
                self.backward(y)
                total_loss += self.compute_loss(pred, y)
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            avg_loss = total_loss / len(data)
            accuracy = correct / len(data) * 100
            losses.append((avg_loss, accuracy))
            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"    Epoch {epoch:3d}: loss={avg_loss:.4f}, accuracy={accuracy:.1f}%")
        return losses
```

## Sử dụng nó

PyTorch cung cấp sẵn tất cả các loss function chuẩn, đã tích hợp sẵn tính ổn định số học (numerical stability):

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

predictions = torch.tensor([0.9, 0.1, 0.7], requires_grad=True)
targets = torch.tensor([1.0, 0.0, 1.0])

mse_loss = F.mse_loss(predictions, targets)
bce_loss = F.binary_cross_entropy(predictions, targets)

logits = torch.randn(4, 10)
labels = torch.tensor([3, 7, 1, 9])
ce_loss = F.cross_entropy(logits, labels)
ce_smooth = F.cross_entropy(logits, labels, label_smoothing=0.1)
```

Hãy dùng `F.cross_entropy` (thay vì `F.nll_loss` cộng với softmax thủ công). Nó kết hợp log-softmax và negative log-likelihood trong một phép toán duy nhất, ổn định về mặt số học. Áp dụng softmax riêng rồi mới lấy log sẽ kém ổn định hơn, bạn sẽ mất độ chính xác khi trừ các số mũ lớn.

Đối với contrastive learning, hầu hết các team dùng implementation tự viết hoặc các thư viện như `lightly` hay `pytorch-metric-learning`. Vòng lặp cốt lõi luôn giống nhau: tính similarity theo cặp, tạo softmax trên các cặp dương và âm, rồi backpropagate.

## Sản phẩm bàn giao

Lesson này tạo ra:
- `outputs/prompt-loss-function-selector.md`, một prompt có thể tái sử dụng để chọn đúng loss function
- `outputs/prompt-loss-debugger.md`, một prompt chẩn đoán dùng khi loss curve của bạn trông có vẻ bất thường

## Bài tập

1. Implement Huber loss (smooth L1 loss), là MSE với lỗi nhỏ và MAE với lỗi lớn. Train một regression network dự đoán y = sin(x) bằng MSE so với Huber, khi 5% target trong tập training bị thêm nhiễu ngẫu nhiên (outliers). So sánh test error cuối cùng.

2. Thêm focal loss vào vòng lặp training binary classification. Tạo một dataset mất cân bằng (90% class 0, 10% class 1). So sánh BCE chuẩn với focal loss (gamma=2) về recall trên class thiểu số sau 200 epochs.

3. Implement triplet loss với semi-hard negative mining. Sinh dữ liệu embedding 2D cho 5 class. Với mỗi anchor, tìm negative "khó" nhất mà vẫn còn xa hơn positive (semi-hard). So sánh tốc độ hội tụ với việc chọn triplet ngẫu nhiên.

4. Chạy lại phần so sánh MSE với cross-entropy, nhưng theo dõi độ lớn gradient ở từng layer trong quá trình training. Vẽ đồ thị gradient norm trung bình theo từng epoch. Kiểm chứng rằng cross-entropy tạo ra gradient lớn hơn ở các epoch đầu, khi model còn chưa chắc chắn nhất.

5. Implement KL divergence loss và kiểm chứng rằng tối thiểu hóa KL(true || predicted) cho ra cùng gradient như cross-entropy khi phân phối thật là one-hot. Sau đó thử với soft targets (như trong knowledge distillation), khi phân phối "thật" đến từ output softmax của một teacher model.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Loss function | "Model sai đến mức nào" | Một hàm khả vi ánh xạ prediction và target thành một số vô hướng mà optimizer tối thiểu hóa |
| MSE | "Sai số bình phương trung bình" | Trung bình của bình phương hiệu số giữa prediction và target; phạt lỗi lớn theo cấp số bậc hai |
| Cross-entropy | "Loss cho classification" | Đo mức độ khác biệt giữa phân phối xác suất dự đoán và phân phối thực bằng -log(p) |
| Binary cross-entropy | "BCE" | Cross-entropy cho hai class: -(y*log(p) + (1-y)*log(1-p)) |
| Label smoothing | "Làm mềm target" | Thay thế target cứng 0/1 bằng các giá trị mềm (ví dụ 0.1/0.9) để ngăn overconfidence và cải thiện khả năng tổng quát hóa |
| Contrastive loss | "Kéo lại gần, đẩy ra xa" | Một loss học representation bằng cách kéo các cặp giống nhau lại gần và đẩy các cặp khác nhau ra xa trong không gian embedding |
| InfoNCE | "Loss của CLIP/SimCLR" | Cross-entropy chuẩn hóa theo temperature trên các similarity score; xem contrastive learning như một bài toán classification |
| Focal loss | "Cách xử lý dữ liệu mất cân bằng" | Cross-entropy được nhân trọng số (1-p_t)^gamma để giảm trọng số các ví dụ dễ và tập trung vào các ví dụ khó |
| Triplet loss | "Anchor-positive-negative" | Đẩy anchor gần positive hơn negative ít nhất một khoảng margin trong không gian embedding |
| Temperature | "Núm chỉnh độ sắc" | Một số vô hướng chia cho logits/similarities, kiểm soát mức độ "nhọn" của phân phối kết quả; càng thấp thì càng sắc |

## Đọc thêm

- Lin và cộng sự, "Focal Loss for Dense Object Detection" (2017), giới thiệu focal loss để xử lý mất cân bằng class cực đoan trong object detection (RetinaNet)
- Chen và cộng sự, "A Simple Framework for Contrastive Learning of Visual Representations" (SimCLR, 2020), định nghĩa pipeline contrastive learning hiện đại với NT-Xent loss
- Szegedy và cộng sự, "Rethinking the Inception Architecture" (2016), giới thiệu label smoothing như một kỹ thuật regularization, giờ đây đã trở thành chuẩn mực trong hầu hết các model lớn
- Hinton và cộng sự, "Distilling the Knowledge in a Neural Network" (2015), knowledge distillation sử dụng soft target và KL divergence, nền tảng cho model compression
