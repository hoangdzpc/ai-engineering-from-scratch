# Optimization

> Training một neural network chẳng qua là đi tìm đáy của một thung lũng.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 04-05 (Derivatives, Gradients)
**Time:** ~75 phút

## Learning Objectives

- Tự tay implement vanilla gradient descent, SGD with momentum, và Adam
- So sánh tốc độ hội tụ của các optimizer trên hàm Rosenbrock và giải thích vì sao Adam điều chỉnh learning rate riêng cho từng weight
- Phân biệt convex và non-convex loss landscape, giải thích vai trò của saddle point trong không gian nhiều chiều
- Cấu hình learning rate schedule (step decay, cosine annealing, warmup) để training ổn định hơn

## The Problem

Bạn có một loss function. Nó cho biết model của bạn đang sai đến mức nào. Bạn có gradient. Chúng cho biết hướng nào sẽ làm loss tệ hơn. Giờ bạn cần một chiến lược để đi xuống dốc.

Cách tiếp cận đơn giản nhất là: đi ngược hướng gradient. Nhân bước đi với một con số gọi là learning rate. Lặp lại. Đây chính là gradient descent, và nó hoạt động. Nhưng "hoạt động" đi kèm nhiều lưu ý. Learning rate quá lớn thì bạn sẽ vọt qua thung lũng, nảy qua nảy lại giữa hai vách. Quá nhỏ thì bạn bò về phía đáp án qua hàng ngàn bước thừa thãi không cần thiết. Gặp saddle point thì bạn dừng lại dù chưa hề tìm ra minimum.

Mọi optimizer trong deep learning đều là một câu trả lời cho cùng một câu hỏi: làm sao xuống đáy thung lũng nhanh hơn và đáng tin cậy hơn?

## The Concept

### Optimization nghĩa là gì

Optimization là việc tìm các giá trị input làm cho một hàm số đạt minimum (hoặc maximum). Trong machine learning, hàm số đó là loss. Input là các weight của model. Training chính là optimization.

```
minimize L(w) where:
  L = loss function
  w = model weights (could be millions of parameters)
```

### Gradient descent (vanilla)

Optimizer đơn giản nhất. Tính gradient của loss theo từng weight. Di chuyển mỗi weight theo hướng ngược lại với gradient của nó. Nhân bước đi với learning rate.

```
w = w - lr * gradient
```

Đó là toàn bộ thuật toán. Chỉ một dòng.

```mermaid
graph TD
    A["* Starting point (high loss)"] --> B["Moving downhill along gradient"]
    B --> C["Approaching minimum"]
    C --> D["o Minimum (low loss)"]
```

### Learning rate: hyperparameter quan trọng nhất

Learning rate quyết định kích thước bước đi. Nó chi phối gần như mọi thứ liên quan đến sự hội tụ.

```mermaid
graph LR
    subgraph TooLarge["Too Large (lr = 1.0)"]
        A1["Step 1"] -->|overshoot| A2["Step 2"]
        A2 -->|overshoot| A3["Step 3"]
        A3 -->|diverging| A4["..."]
    end
    subgraph TooSmall["Too Small (lr = 0.0001)"]
        B1["Step 1"] -->|tiny step| B2["Step 2"]
        B2 -->|tiny step| B3["Step 3"]
        B3 -->|10,000 steps later| B4["Minimum"]
    end
    subgraph JustRight["Just Right (lr = 0.01)"]
        C1["Start"] --> C2["..."] --> C3["Converged in ~100 steps"]
    end
```

Không có công thức nào cho ra learning rate "đúng". Bạn phải tìm nó bằng thực nghiệm. Điểm khởi đầu phổ biến: 0.001 cho Adam, 0.01 cho SGD with momentum.

### SGD vs batch vs mini-batch

Vanilla gradient descent tính gradient trên toàn bộ dataset trước khi thực hiện một bước đi. Cách này gọi là batch gradient descent. Nó ổn định nhưng chậm.

Stochastic gradient descent (SGD) tính gradient trên một sample ngẫu nhiên duy nhất rồi bước đi ngay. Nó nhiễu (noisy) nhưng nhanh.

Mini-batch gradient descent là sự dung hòa giữa hai cách trên. Tính gradient trên một batch nhỏ (32, 64, 128, 256 sample), rồi bước đi. Đây là cách mà hầu như ai cũng đang dùng trong thực tế.

| Variant | Batch size | Gradient quality | Speed per step | Noise |
|---------|-----------|-----------------|---------------|-------|
| Batch GD | Toàn bộ dataset | Chính xác | Chậm | Không có |
| SGD | 1 sample | Rất nhiễu | Nhanh | Cao |
| Mini-batch | 32-256 | Ước lượng tốt | Cân bằng | Vừa phải |

Nhiễu trong SGD và mini-batch không phải là một lỗi (bug). Nó giúp thoát khỏi các local minima nông và saddle point.

### Momentum: quả bóng lăn xuống dốc

Vanilla gradient descent chỉ nhìn vào gradient hiện tại. Nếu gradient zigzag (thường gặp trong các thung lũng hẹp), tiến độ sẽ chậm. Momentum khắc phục điều này bằng cách tích lũy các gradient trong quá khứ thành một số hạng velocity.

```
v = beta * v + gradient
w = w - lr * v
```

Ẩn dụ ở đây là: một quả bóng lăn xuống dốc. Nó không dừng lại rồi khởi động lại ở mỗi chỗ gồ ghề. Nó tích lũy tốc độ theo các hướng nhất quán và làm giảm dao động (oscillation).

```mermaid
graph TD
    subgraph Without["Without Momentum (zigzag, slow)"]
        W1["Start"] -->|left| W2[" "]
        W2 -->|right| W3[" "]
        W3 -->|left| W4[" "]
        W4 -->|right| W5[" "]
        W5 -->|left| W6[" "]
        W6 --> W7["Minimum"]
    end
    subgraph With["With Momentum (smooth, fast)"]
        M1["Start"] --> M2[" "] --> M3[" "] --> M4["Minimum"]
    end
```

`beta` (thường là 0.9) quyết định giữ lại bao nhiêu lịch sử. Beta càng cao thì momentum càng mạnh, đường đi càng mượt, nhưng phản ứng với thay đổi hướng càng chậm.

### Adam: learning rate thích ứng (adaptive)

Các weight khác nhau cần learning rate khác nhau. Một weight hiếm khi nhận gradient lớn nên bước đi lớn hơn khi cuối cùng nó cũng gặp gradient lớn. Một weight liên tục nhận gradient khổng lồ nên bước đi nhỏ hơn.

Adam (Adaptive Moment Estimation) theo dõi hai đại lượng cho mỗi weight:

1. First moment (m): trung bình động (running average) của gradient (giống như momentum)
2. Second moment (v): trung bình động của gradient bình phương (độ lớn của gradient)

```
m = beta1 * m + (1 - beta1) * gradient
v = beta2 * v + (1 - beta2) * gradient^2

m_hat = m / (1 - beta1^t)    bias correction
v_hat = v / (1 - beta2^t)    bias correction

w = w - lr * m_hat / (sqrt(v_hat) + epsilon)
```

Phép chia cho `sqrt(v_hat)` chính là điểm mấu chốt. Các weight có gradient lớn sẽ bị chia cho một số lớn (bước đi hiệu dụng nhỏ). Các weight có gradient nhỏ sẽ bị chia cho một số nhỏ (bước đi hiệu dụng lớn). Mỗi weight có learning rate thích ứng riêng của nó.

Hyperparameter mặc định: `lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8`. Các giá trị mặc định này hoạt động tốt cho hầu hết các bài toán.

### Learning rate schedule

Một learning rate cố định là một sự thỏa hiệp. Đầu quá trình training, bạn muốn bước đi lớn để tiến nhanh. Cuối quá trình training, bạn muốn bước đi nhỏ để tinh chỉnh (fine-tune) gần minimum.

Các schedule phổ biến:

| Schedule | Formula | Use case |
|----------|---------|----------|
| Step decay | lr = lr * factor every N epochs | Đơn giản, kiểm soát thủ công |
| Exponential decay | lr = lr_0 * decay^t | Giảm mượt mà |
| Cosine annealing | lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * t / T)) | Transformer, training hiện đại |
| Warmup + decay | Linear ramp up, then decay | Model lớn, tránh mất ổn định lúc đầu |

### Convex vs non-convex

Một hàm convex chỉ có một minimum. Gradient descent luôn tìm ra nó. Một hàm bậc hai như `f(x) = x^2` là convex.

Loss function của neural network là non-convex. Chúng có nhiều local minima, saddle point, và các vùng phẳng (flat region).

```mermaid
graph LR
    subgraph Convex["Convex: One valley, one answer"]
        direction TB
        CV1["High loss"] --> CV2["Global minimum"]
    end
    subgraph NonConvex["Non-convex: Multiple valleys, saddle points"]
        direction TB
        NC1["Start"] --> NC2["Local minimum"]
        NC1 --> NC3["Saddle point"]
        NC1 --> NC4["Global minimum"]
    end
```

Trong thực tế, local minima trong các neural network nhiều chiều hiếm khi là vấn đề. Hầu hết các local minima có giá trị loss gần với global minimum. Saddle point (phẳng theo một số hướng, cong theo các hướng khác) mới là trở ngại thực sự. Momentum và nhiễu từ mini-batch giúp thoát khỏi chúng.

### Trực quan hóa loss landscape

Loss là một hàm của tất cả các weight. Với một model có 1 triệu weight, loss landscape tồn tại trong không gian 1.000.001 chiều. Chúng ta trực quan hóa nó bằng cách chọn hai hướng ngẫu nhiên trong không gian weight và vẽ loss dọc theo các hướng đó, tạo ra một mặt 2D.

```mermaid
graph TD
    HL["High loss region"] --> SP["Saddle point"]
    HL --> LM["Local minimum"]
    SP --> LM
    SP --> GM["Global minimum"]
    LM -.->|"shallow barrier"| GM
    style HL fill:#ff6666,color:#000
    style SP fill:#ffcc66,color:#000
    style LM fill:#66ccff,color:#000
    style GM fill:#66ff66,color:#000
```

Minimum sắc nhọn (sharp minima) generalize kém. Minimum phẳng (flat minima) generalize tốt. Đây là một lý do vì sao SGD with momentum thường vượt trội hơn Adam về độ chính xác test cuối cùng: nhiễu của nó ngăn model rơi vào các sharp minima.

```figure
gradient-descent
```

## Build It

### Step 1: Định nghĩa một test function

Hàm Rosenbrock là một benchmark optimization kinh điển. Minimum của nó nằm ở (1, 1) bên trong một thung lũng cong hẹp, dễ tìm thấy nhưng khó đi theo.

```
f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2
```

```python
def rosenbrock(params):
    x, y = params
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def rosenbrock_gradient(params):
    x, y = params
    df_dx = -2 * (1 - x) + 200 * (y - x ** 2) * (-2 * x)
    df_dy = 200 * (y - x ** 2)
    return [df_dx, df_dy]
```

### Step 2: Vanilla gradient descent

```python
class GradientDescent:
    def __init__(self, lr=0.001):
        self.lr = lr

    def step(self, params, grads):
        return [p - self.lr * g for p, g in zip(params, grads)]
```

### Step 3: SGD with momentum

```python
class SGDMomentum:
    def __init__(self, lr=0.001, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [0.0] * len(params)
        self.velocity = [
            self.momentum * v + g
            for v, g in zip(self.velocity, grads)
        ]
        return [p - self.lr * v for p, v in zip(params, self.velocity)]
```

### Step 4: Adam

```python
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

        self.m = [
            self.beta1 * m + (1 - self.beta1) * g
            for m, g in zip(self.m, grads)
        ]
        self.v = [
            self.beta2 * v + (1 - self.beta2) * g ** 2
            for v, g in zip(self.v, grads)
        ]

        m_hat = [m / (1 - self.beta1 ** self.t) for m in self.m]
        v_hat = [v / (1 - self.beta2 ** self.t) for v in self.v]

        return [
            p - self.lr * mh / (vh ** 0.5 + self.epsilon)
            for p, mh, vh in zip(params, m_hat, v_hat)
        ]
```

### Step 5: Chạy và so sánh

```python
def optimize(optimizer, func, grad_func, start, steps=5000):
    params = list(start)
    history = [params[:]]
    for _ in range(steps):
        grads = grad_func(params)
        params = optimizer.step(params, grads)
        history.append(params[:])
    return history

start = [-1.0, 1.0]

gd_history = optimize(GradientDescent(lr=0.0005), rosenbrock, rosenbrock_gradient, start)
sgd_history = optimize(SGDMomentum(lr=0.0001, momentum=0.9), rosenbrock, rosenbrock_gradient, start)
adam_history = optimize(Adam(lr=0.01), rosenbrock, rosenbrock_gradient, start)

for name, history in [("GD", gd_history), ("SGD+M", sgd_history), ("Adam", adam_history)]:
    final = history[-1]
    loss = rosenbrock(final)
    print(f"{name:6s} -> x={final[0]:.6f}, y={final[1]:.6f}, loss={loss:.8f}")
```

Kết quả mong đợi: Adam hội tụ nhanh nhất. SGD with momentum đi theo một đường mượt hơn. Vanilla GD tiến rất chậm dọc theo thung lũng hẹp.

## Use It

Trong thực tế, hãy dùng optimizer của PyTorch hoặc JAX. Chúng xử lý parameter groups, weight decay, gradient clipping, và tăng tốc bằng GPU.

```python
import torch

model = torch.nn.Linear(784, 10)

sgd = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
adam = torch.optim.Adam(model.parameters(), lr=0.001)
adamw = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=100)
```

Quy tắc kinh nghiệm:

- Bắt đầu với Adam (lr=0.001). Nó hoạt động tốt cho hầu hết các bài toán mà không cần tuning.
- Chuyển sang SGD with momentum (lr=0.01, momentum=0.9) khi bạn cần độ chính xác cuối cùng tốt nhất và có thể bỏ thêm công tuning.
- Dùng AdamW (Adam với decoupled weight decay) cho transformer.
- Luôn dùng learning rate schedule cho các lần training kéo dài hơn vài epoch.
- Nếu training không ổn định, giảm learning rate. Nếu training quá chậm, tăng nó lên.

## Ship It

Lesson này tạo ra một prompt để chọn optimizer phù hợp. Xem `outputs/prompt-optimizer-guide.md`.

Các optimizer class được xây dựng ở đây sẽ xuất hiện lại ở Phase 3 khi chúng ta train một neural network từ đầu.

## Exercises

1. **Learning rate sweep.** Chạy vanilla gradient descent trên hàm Rosenbrock với các learning rate [0.0001, 0.0005, 0.001, 0.005, 0.01]. Vẽ hoặc in ra loss cuối cùng sau 5000 bước cho mỗi giá trị. Tìm learning rate lớn nhất mà vẫn hội tụ.

2. **Momentum comparison.** Chạy SGD with momentum với các giá trị momentum [0.0, 0.5, 0.9, 0.99] trên hàm Rosenbrock. Theo dõi loss ở mỗi bước. Giá trị momentum nào hội tụ nhanh nhất? Giá trị nào bị overshoot?

3. **Saddle point escape.** Định nghĩa hàm `f(x, y) = x^2 - y^2` (có một saddle point tại gốc tọa độ). Bắt đầu tại (0.01, 0.01). So sánh cách vanilla GD, SGD with momentum, và Adam hành xử. Cái nào thoát được saddle point?

4. **Implement learning rate decay.** Thêm một exponential decay schedule vào class GradientDescent: `lr = lr_0 * 0.999^step`. So sánh sự hội tụ khi có và không có decay trên hàm Rosenbrock.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Gradient descent | "Đi xuống dốc" | Cập nhật weight bằng cách trừ đi gradient đã nhân với learning rate. Optimizer cơ bản nhất. |
| Learning rate | "Kích thước bước đi" | Một scalar quyết định mỗi lần cập nhật di chuyển weight bao xa. Quá lớn gây phân kỳ (divergence). Quá nhỏ lãng phí compute. |
| Momentum | "Cứ tiếp tục lăn" | Tích lũy các gradient trong quá khứ thành một vector velocity. Làm giảm dao động và tăng tốc di chuyển theo các hướng nhất quán. |
| SGD | "Lấy mẫu ngẫu nhiên" | Stochastic gradient descent. Tính gradient trên một tập con ngẫu nhiên thay vì toàn bộ dataset. Trong thực tế, hầu như luôn có nghĩa là mini-batch SGD. |
| Mini-batch | "Một cụm dữ liệu" | Một tập con nhỏ của training data (32-256 sample) dùng để ước lượng gradient. Cân bằng giữa tốc độ và độ chính xác của gradient. |
| Adam | "Optimizer mặc định" | Adaptive Moment Estimation. Theo dõi trung bình động của gradient và gradient bình phương cho từng weight, để mỗi weight có learning rate riêng. |
| Bias correction | "Sửa lỗi khởi động lạnh" | First và second moment của Adam được khởi tạo bằng 0. Bias correction chia cho (1 - beta^t) để bù trừ trong các bước đầu. |
| Learning rate schedule | "Thay đổi lr theo thời gian" | Một hàm điều chỉnh learning rate trong quá trình training. Bước lớn lúc đầu, bước nhỏ lúc cuối. |
| Convex function | "Một thung lũng duy nhất" | Một hàm mà bất kỳ local minimum nào cũng là global minimum. Gradient descent luôn tìm ra nó. Loss của neural network không phải là convex. |
| Saddle point | "Phẳng nhưng không phải minimum" | Một điểm mà gradient bằng 0 nhưng lại là minimum theo một số hướng và maximum theo các hướng khác. Thường gặp trong không gian nhiều chiều. |
| Loss landscape | "Địa hình" | Loss function được vẽ trên không gian weight. Trực quan hóa bằng cách cắt lát theo hai hướng ngẫu nhiên. |
| Convergence | "Đã đến nơi" | Optimizer đã đạt đến điểm mà các bước tiếp theo không còn làm giảm loss một cách đáng kể. |

## Further Reading

- [Sebastian Ruder: An overview of gradient descent optimization algorithms](https://ruder.io/optimizing-gradient-descent/) - khảo sát toàn diện tất cả các optimizer chính
- [Why Momentum Really Works (Distill)](https://distill.pub/2017/momentum/) - trực quan hóa tương tác về động lực học của momentum
- [Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014)](https://arxiv.org/abs/1412.6980) - bài báo gốc về Adam, dễ đọc và ngắn gọn
- [Visualizing the Loss Landscape of Neural Nets (Li et al., 2018)](https://arxiv.org/abs/1712.09913) - bài báo cho thấy sự khác biệt giữa sharp và flat minima
