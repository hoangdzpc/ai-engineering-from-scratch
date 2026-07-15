# Learning Rate Schedules và Warmup

> Learning rate là hyperparameter quan trọng nhất, chỉ một. Không phải architecture. Không phải kích thước dataset. Không phải activation function. Chính là learning rate. Nếu không tune gì khác, hãy tune cái này.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Lesson 03.06 (Optimizers), Lesson 03.08 (Weight Initialization)
**Thời gian:** ~90 phút

## Mục tiêu bài học

- Cài đặt từ đầu các schedule: constant, step decay, cosine annealing, warmup + cosine, và 1cycle
- Minh họa ba failure mode khi chọn learning rate: divergence (quá cao), stalling (quá thấp), và oscillation (không decay)
- Giải thích tại sao warmup cần thiết cho các optimizer dựa trên Adam và nó giúp ổn định giai đoạn đầu training như thế nào
- So sánh tốc độ hội tụ giữa cả năm schedule trên cùng một task và chọn schedule phù hợp với ngân sách training cho trước

## Vấn đề

Đặt learning rate là 0.1. Training phân kỳ (diverge), loss nhảy lên vô cực chỉ sau 3 bước. Đặt nó là 0.0001. Training bò rất chậm, sau 100 epoch, model gần như không nhích khỏi trạng thái khởi tạo ngẫu nhiên. Đặt nó là 0.01. Training chạy tốt trong 50 epoch, sau đó loss dao động quanh một điểm cực tiểu mà nó không bao giờ đạt tới vì các bước đi quá lớn.

Learning rate tối ưu không phải là một hằng số. Nó thay đổi trong suốt quá trình training. Ở giai đoạn đầu, bạn muốn các bước đi lớn để bao phủ nhanh không gian tham số. Ở giai đoạn cuối, bạn muốn các bước đi nhỏ để lắng vào một điểm cực tiểu sắc nét (sharp minimum). Sự khác biệt giữa một model đạt độ chính xác 90% và một model đạt 95% thường chỉ nằm ở schedule.

Mọi model lớn được công bố trong ba năm qua đều dùng learning rate schedule. Llama 3 dùng peak lr=3e-4 với 2000 bước warmup và cosine decay xuống 3e-5. GPT-3 dùng lr=6e-4 với warmup trải trên 375 triệu token. Đây không phải là những lựa chọn tùy tiện. Chúng là kết quả của các đợt sweep hyperparameter quy mô lớn, tốn hàng triệu đô la.

Bạn cần hiểu về schedule vì các giá trị mặc định sẽ không phù hợp với bài toán của bạn. Khi fine-tune một pretrained model, schedule đúng sẽ khác so với khi training from scratch. Khi tăng batch size, khoảng thời gian warmup cũng cần thay đổi theo. Khi training bị hỏng ở bước 10.000, bạn cần biết đó là vấn đề của schedule hay của thứ gì khác.

## Khái niệm

### Constant Learning Rate

Cách tiếp cận đơn giản nhất. Chọn một con số, dùng nó cho mọi bước.

```
lr(t) = lr_0
```

Hiếm khi là tối ưu. Nó hoặc quá cao cho giai đoạn cuối của training (dao động quanh điểm cực tiểu), hoặc quá thấp cho giai đoạn đầu (lãng phí compute vào các bước đi quá nhỏ). Hoạt động tốt cho model nhỏ và khi debug. Là một lựa chọn tệ cho bất cứ thứ gì training lâu hơn một giờ.

### Step Decay

Cách tiếp cận kiểu cũ từ thời ResNet. Cắt learning rate theo một hệ số (thường là 10 lần) ở các epoch cố định.

```
lr(t) = lr_0 * gamma^(floor(epoch / step_size))
```

Với gamma = 0.1 và step_size = 30 nghĩa là: lr giảm 10 lần mỗi 30 epoch. ResNet-50 dùng cách này, lr=0.1, giảm 10 lần ở epoch 30, 60, và 90.

Vấn đề: các điểm decay tối ưu phụ thuộc vào dataset và architecture. Chuyển sang một bài toán khác thì bạn cần tune lại thời điểm giảm lr. Các bước chuyển tiếp diễn ra đột ngột, loss có thể tăng vọt khi rate đột ngột thay đổi.

### Cosine Annealing

Decay mượt từ learning rate tối đa xuống một giá trị tối thiểu, theo một đường cosine:

```
lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * t / T))
```

Trong đó t là bước hiện tại và T là tổng số bước.

Tại t=0, số hạng cosine bằng 1, nên lr = lr_max. Tại t=T, số hạng cosine bằng -1, nên lr = lr_min. Quá trình decay nhẹ nhàng lúc đầu, tăng tốc ở giữa, rồi lại nhẹ nhàng gần cuối.

Đây là lựa chọn mặc định cho hầu hết các lần training hiện đại. Không có hyperparameter nào cần tune ngoài lr_max và lr_min. Hình dạng cosine phù hợp với quan sát thực nghiệm rằng phần lớn quá trình học diễn ra ở giữa training, bạn muốn kích thước bước hợp lý trong giai đoạn quan trọng đó.

### Warmup: Vì sao bắt đầu nhỏ

Adam và các optimizer thích ứng khác duy trì các ước lượng chạy (running estimates) của trung bình và phương sai gradient. Tại bước 0, các ước lượng này được khởi tạo bằng 0. Vài lượt cập nhật gradient đầu tiên dựa trên các thống kê "rác". Nếu learning rate lớn trong giai đoạn này, model sẽ thực hiện các bước đi rất lớn và định hướng kém.

Warmup khắc phục điều này. Bắt đầu với một learning rate rất nhỏ (thường là lr_max / warmup_steps hoặc thậm chí bằng 0) và tăng tuyến tính lên lr_max trong N bước đầu tiên. Đến lúc đạt learning rate đầy đủ, các thống kê của Adam đã ổn định.

```
lr(t) = lr_max * (t / warmup_steps)     for t < warmup_steps
```

Warmup điển hình chiếm 1-5% tổng số bước training. Llama 3 training với ~1.8 nghìn tỷ token và warmup trong 2000 bước. GPT-3 warmup trên 375 triệu token.

### Linear Warmup + Cosine Decay

Lựa chọn mặc định hiện đại. Tăng tuyến tính, sau đó decay theo cosine:

```
if t < warmup_steps:
    lr(t) = lr_max * (t / warmup_steps)
else:
    progress = (t - warmup_steps) / (total_steps - warmup_steps)
    lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * progress))
```

Đây là những gì Llama, GPT, PaLM, và hầu hết các transformer hiện đại sử dụng. Warmup ngăn chặn sự bất ổn ở giai đoạn đầu. Cosine decay giúp model lắng vào một điểm cực tiểu tốt.

### 1cycle Policy

Phát hiện của Leslie Smith (2018): tăng learning rate từ một giá trị thấp lên một giá trị cao trong nửa đầu của training, sau đó giảm nó trở lại trong nửa sau. Nghe có vẻ phản trực giác, tại sao lại *tăng* learning rate giữa chừng?

Lý thuyết: một learning rate cao đóng vai trò như regularization bằng cách thêm nhiễu (noise) vào quỹ đạo tối ưu hóa. Model khám phá nhiều hơn không gian loss landscape trong giai đoạn tăng, tìm ra các basin (vùng trũng) tốt hơn. Giai đoạn giảm sau đó tinh chỉnh bên trong basin tốt nhất đã tìm được.

```
Phase 1 (0 to T/2):    lr ramps from lr_max/25 to lr_max
Phase 2 (T/2 to T):    lr ramps from lr_max to lr_max/10000
```

1cycle thường training nhanh hơn cosine annealing với cùng một ngân sách compute cố định. Đánh đổi: bạn phải biết trước tổng số bước.

### Hình dạng các Schedule

```mermaid
graph LR
    subgraph "Constant"
        C1["lr"] --- C2["lr"] --- C3["lr"]
    end

    subgraph "Step Decay"
        S1["0.1"] --- S2["0.1"] --- S3["0.01"] --- S4["0.001"]
    end

    subgraph "Cosine Annealing"
        CS1["lr_max"] --> CS2["gradual"] --> CS3["steep"] --> CS4["lr_min"]
    end

    subgraph "Warmup + Cosine"
        WC1["0"] --> WC2["lr_max"] --> WC3["cosine"] --> WC4["lr_min"]
    end
```

### Sơ đồ quyết định

```mermaid
flowchart TD
    Start["Choosing a LR schedule"] --> Know{"Know total<br/>training steps?"}

    Know -->|"Yes"| Budget{"Compute budget?"}
    Know -->|"No"| Constant["Use constant LR<br/>with manual decay"]

    Budget -->|"Large (days/weeks)"| WarmCos["Warmup + Cosine Decay<br/>(Llama/GPT default)"]
    Budget -->|"Small (hours)"| OneCycle["1cycle Policy<br/>(fastest convergence)"]
    Budget -->|"Moderate"| Cosine["Cosine Annealing<br/>(safe default)"]

    WarmCos --> Warmup["Warmup = 1-5% of steps"]
    OneCycle --> FindLR["Find lr_max with LR range test"]
    Cosine --> MinLR["Set lr_min = lr_max / 10"]
```

### Con số thực tế từ các model đã công bố

```mermaid
graph TD
    subgraph "Published LR Configs"
        L3["Llama 3 (405B)<br/>Peak: 3e-4<br/>Warmup: 2000 steps<br/>Schedule: Cosine to 3e-5"]
        G3["GPT-3 (175B)<br/>Peak: 6e-4<br/>Warmup: 375M tokens<br/>Schedule: Cosine to 0"]
        R50["ResNet-50<br/>Peak: 0.1<br/>Warmup: none<br/>Schedule: Step decay x0.1 at 30,60,90"]
        B["BERT (340M)<br/>Peak: 1e-4<br/>Warmup: 10K steps<br/>Schedule: Linear decay"]
    end
```

```figure
lr-schedule
```

## Xây dựng nó

### Bước 1: Các hàm Schedule

Mỗi hàm nhận bước hiện tại và trả về learning rate tại bước đó.

```python
import math


def constant_schedule(step, lr=0.01, **kwargs):
    return lr


def step_decay_schedule(step, lr=0.1, step_size=100, gamma=0.1, **kwargs):
    return lr * (gamma ** (step // step_size))


def cosine_schedule(step, lr=0.01, total_steps=1000, lr_min=1e-5, **kwargs):
    if step >= total_steps:
        return lr_min
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * step / total_steps))


def warmup_cosine_schedule(step, lr=0.01, total_steps=1000, warmup_steps=100, lr_min=1e-5, **kwargs):
    if total_steps <= warmup_steps:
        return lr * (step / max(warmup_steps, 1))
    if step < warmup_steps:
        return lr * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * progress))


def one_cycle_schedule(step, lr=0.01, total_steps=1000, **kwargs):
    mid = max(total_steps // 2, 1)
    if step < mid:
        return (lr / 25) + (lr - lr / 25) * step / mid
    else:
        progress = (step - mid) / max(total_steps - mid, 1)
        return lr * (1 - progress) + (lr / 10000) * progress
```

### Bước 2: Trực quan hóa tất cả các Schedule

In một biểu đồ dạng text cho thấy mỗi schedule diễn biến như thế nào trong quá trình training.

```python
def visualize_schedule(name, schedule_fn, total_steps=500, **kwargs):
    steps = list(range(0, total_steps, total_steps // 20))
    if total_steps - 1 not in steps:
        steps.append(total_steps - 1)

    lrs = [schedule_fn(s, total_steps=total_steps, **kwargs) for s in steps]
    max_lr = max(lrs) if max(lrs) > 0 else 1.0

    print(f"\n{name}:")
    for s, lr_val in zip(steps, lrs):
        bar_len = int(lr_val / max_lr * 40)
        bar = "#" * bar_len
        print(f"  Step {s:4d}: lr={lr_val:.6f} {bar}")
```

### Bước 3: Mạng Training

Một mạng hai lớp đơn giản trên circle dataset, giống các bài trước, nhưng lần này ta thay đổi schedule.

```python
import random


def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))


def relu(x):
    return max(0.0, x)


def relu_deriv(x):
    return 1.0 if x > 0 else 0.0


def make_circle_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], label))
    return data


def train_with_schedule(schedule_fn, schedule_name, data, epochs=300, base_lr=0.05, **kwargs):
    random.seed(0)
    hidden_size = 8
    total_steps = epochs * len(data)

    std = math.sqrt(2.0 / 2)
    w1 = [[random.gauss(0, std) for _ in range(2)] for _ in range(hidden_size)]
    b1 = [0.0] * hidden_size
    w2 = [random.gauss(0, std) for _ in range(hidden_size)]
    b2 = 0.0

    step = 0
    epoch_losses = []

    for epoch in range(epochs):
        total_loss = 0
        correct = 0

        for x, target in data:
            lr = schedule_fn(step, lr=base_lr, total_steps=total_steps, **kwargs)

            z1 = []
            h = []
            for i in range(hidden_size):
                z = w1[i][0] * x[0] + w1[i][1] * x[1] + b1[i]
                z1.append(z)
                h.append(relu(z))

            z2 = sum(w2[i] * h[i] for i in range(hidden_size)) + b2
            out = sigmoid(z2)

            error = out - target
            d_out = error * out * (1 - out)

            for i in range(hidden_size):
                d_h = d_out * w2[i] * relu_deriv(z1[i])
                w2[i] -= lr * d_out * h[i]
                for j in range(2):
                    w1[i][j] -= lr * d_h * x[j]
                b1[i] -= lr * d_h
            b2 -= lr * d_out

            total_loss += (out - target) ** 2
            if (out >= 0.5) == (target >= 0.5):
                correct += 1
            step += 1

        avg_loss = total_loss / len(data)
        accuracy = correct / len(data) * 100
        epoch_losses.append(avg_loss)

    return epoch_losses
```

### Bước 4: So sánh tất cả các Schedule

Training cùng một mạng với từng schedule và so sánh loss cuối cùng cũng như hành vi hội tụ.

```python
def compare_schedules(data):
    configs = [
        ("Constant", constant_schedule, {}),
        ("Step Decay", step_decay_schedule, {"step_size": 15000, "gamma": 0.1}),
        ("Cosine", cosine_schedule, {"lr_min": 1e-5}),
        ("Warmup+Cosine", warmup_cosine_schedule, {"warmup_steps": 3000, "lr_min": 1e-5}),
        ("1cycle", one_cycle_schedule, {}),
    ]

    print(f"\n{'Schedule':<20} {'Start Loss':>12} {'Mid Loss':>12} {'End Loss':>12} {'Best Loss':>12}")
    print("-" * 70)

    for name, schedule_fn, extra_kwargs in configs:
        losses = train_with_schedule(schedule_fn, name, data, epochs=300, base_lr=0.05, **extra_kwargs)
        mid_idx = len(losses) // 2
        best = min(losses)
        print(f"{name:<20} {losses[0]:>12.6f} {losses[mid_idx]:>12.6f} {losses[-1]:>12.6f} {best:>12.6f}")
```

### Bước 5: LR Quá Cao và Quá Thấp

Minh họa ba failure mode: quá cao (divergence), quá thấp (bò rất chậm), và vừa đúng.

```python
def lr_sensitivity(data):
    learning_rates = [1.0, 0.1, 0.01, 0.001, 0.0001]

    print("\nLR Sensitivity (constant schedule, 100 epochs):")
    print(f"  {'LR':>10} {'Start Loss':>12} {'End Loss':>12} {'Status':>15}")
    print("  " + "-" * 52)

    for lr in learning_rates:
        losses = train_with_schedule(constant_schedule, f"lr={lr}", data, epochs=100, base_lr=lr)
        start = losses[0]
        end = losses[-1]

        if end > start or math.isnan(end) or end > 1.0:
            status = "DIVERGED"
        elif end > start * 0.9:
            status = "BARELY MOVED"
        elif end < 0.15:
            status = "CONVERGED"
        else:
            status = "LEARNING"

        end_str = f"{end:.6f}" if not math.isnan(end) else "NaN"
        print(f"  {lr:>10.4f} {start:>12.6f} {end_str:>12} {status:>15}")
```

## Sử dụng nó

PyTorch cung cấp sẵn các scheduler trong `torch.optim.lr_scheduler`:

```python
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, StepLR

model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 1))
optimizer = optim.Adam(model.parameters(), lr=3e-4)

scheduler = CosineAnnealingLR(optimizer, T_max=1000, eta_min=1e-5)

for step in range(1000):
    loss = train_step(model, optimizer)
    scheduler.step()
```

Đối với warmup + cosine, hãy dùng một lambda scheduler hoặc hàm `get_cosine_schedule_with_warmup` từ HuggingFace:

```python
from transformers import get_cosine_schedule_with_warmup

scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=2000,
    num_training_steps=100000,
)
```

Hàm của HuggingFace là thứ mà hầu hết các script fine-tuning Llama và GPT sử dụng. Khi phân vân, hãy dùng warmup + cosine với warmup = 3-5% tổng số bước. Nó phù hợp với hầu hết mọi trường hợp.

## Đóng gói sản phẩm

Bài học này tạo ra:
- `outputs/prompt-lr-schedule-advisor.md`, một prompt gợi ý learning rate schedule và các hyperparameter phù hợp cho thiết lập training của bạn

## Bài tập

1. Cài đặt exponential decay: lr(t) = lr_0 * gamma^t với gamma = 0.999. So sánh với cosine annealing trên circle dataset.

2. Cài đặt learning rate range test (Leslie Smith): training trong vài trăm bước trong khi tăng LR theo cấp số nhân từ 1e-7 đến 1. Vẽ đồ thị loss theo LR. LR tối đa tối ưu là ngay trước điểm loss bắt đầu tăng.

3. Training với warmup + cosine nhưng thay đổi độ dài warmup: 0%, 1%, 5%, 10%, 20% tổng số bước. Tìm điểm ngọt (sweet spot) mà training ổn định nhất.

4. Cài đặt cosine annealing with warm restarts (SGDR): reset learning rate về lr_max mỗi T bước rồi decay lại. So sánh với cosine chuẩn trên một lần training dài hơn.

5. Xây dựng một "schedule surgeon" theo dõi training loss và tự động chuyển từ warmup sang cosine khi loss ổn định, đồng thời giảm lr nếu loss plateau (không cải thiện) quá lâu.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Learning rate | "Model học nhanh cỡ nào" | Số vô hướng nhân với gradient để xác định kích thước cập nhật tham số |
| Schedule | "Thay đổi LR theo thời gian" | Một hàm ánh xạ bước training sang learning rate, được thiết kế để tối ưu hóa sự hội tụ |
| Warmup | "Bắt đầu với LR nhỏ" | Tăng tuyến tính LR từ gần bằng 0 lên giá trị mục tiêu trong N bước đầu tiên để ổn định các thống kê của optimizer |
| Cosine annealing | "Decay LR mượt mà" | Giảm LR theo một đường cosine từ lr_max xuống lr_min trong suốt quá trình training |
| Step decay | "Giảm LR tại các mốc" | Nhân LR với một hệ số (thường là 0.1) tại các khoảng epoch cố định |
| 1cycle policy | "Tăng rồi giảm" | Phương pháp của Leslie Smith, tăng LR rồi giảm trong một chu kỳ duy nhất để hội tụ nhanh hơn |
| LR range test | "Tìm learning rate tốt nhất" | Training ngắn trong khi tăng LR để tìm giá trị mà tại đó loss bắt đầu phân kỳ |
| Cosine with warm restarts | "Reset và lặp lại" | Định kỳ reset LR về lr_max rồi decay lại (SGDR) |
| Eta min | "Sàn của LR" | Learning rate tối thiểu mà schedule decay xuống tới |
| Peak learning rate | "LR tối đa" | LR cao nhất đạt được trong quá trình training, thường là sau warmup |

## Đọc thêm

- Loshchilov & Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts" (2017), giới thiệu cosine annealing và warm restarts
- Smith, "Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates" (2018), bài báo về 1cycle policy
- Touvron et al., "Llama 2: Open Foundation and Fine-Tuned Chat Models" (2023), mô tả schedule warmup + cosine được dùng ở quy mô lớn
- Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour" (2017), quy tắc scaling tuyến tính và warmup cho training với batch size lớn
