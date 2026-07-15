# Debug Neural Network

> Network của bạn đã compile xong. Nó chạy. Nó cho ra một con số. Con số đó sai nhưng chẳng có gì crash cả. Chào mừng đến với kiểu debug khó nhằn nhất -- kiểu mà không hề có error message nào.

**Loại:** Build
**Ngôn ngữ:** Python, PyTorch
**Kiến thức cần có:** Phase 03, Lesson 01-10 (đặc biệt là backpropagation, loss function, optimizer)
**Thời lượng:** ~90 phút

## Mục tiêu học tập

- Chẩn đoán các lỗi thường gặp của neural network (NaN loss, đường loss phẳng, overfitting, dao động) bằng các chiến lược debug có hệ thống
- Áp dụng kỹ thuật "overfit one batch" để xác minh rằng kiến trúc model và training loop của bạn đang hoạt động đúng
- Kiểm tra độ lớn gradient, phân phối activation, và weight norm để xác định các vấn đề vanishing/exploding gradient
- Xây dựng một checklist debug bao quát các vấn đề về data pipeline, kiến trúc model, loss function, optimizer, và learning rate

## Vấn đề

Phần mềm truyền thống sẽ crash khi nó bị lỗi. Một null pointer sẽ ném ra exception. Một type mismatch sẽ fail ngay tại compile time. Một lỗi off-by-one sẽ cho ra kết quả rõ ràng là sai.

Neural network thì không cho bạn cái đặc quyền đó.

Một neural network bị hỏng vẫn chạy hết training, in ra một giá trị loss, và xuất ra prediction. Loss có thể vẫn giảm. Prediction có thể trông có vẻ hợp lý. Nhưng model lại đang sai một cách âm thầm, học các shortcut, ghi nhớ noise, hoặc hội tụ về một local minimum vô dụng. Các nhà nghiên cứu tại Google ước tính rằng 60-70% thời gian debug ML được dành cho các lỗi "âm thầm" (silent bug), tức là những lỗi không hề báo error nhưng lại làm giảm chất lượng model.

Sự khác biệt giữa một model hoạt động đúng và một model bị hỏng thường chỉ nằm ở một dòng đặt sai chỗ: thiếu `zero_grad()`, một chiều dữ liệu bị transpose nhầm, một learning rate bị lệch 10 lần. Bài viết kinh điển "Recipe for Training Neural Networks" (2019) mở đầu bằng câu: "Lỗi phổ biến nhất của neural net là những bug không hề crash."

Bài học này sẽ dạy bạn cách tìm ra những bug đó.

## Khái niệm

### Tư duy debug

Hãy quên đi kiểu debug "print rồi cầu nguyện". Debug neural network đòi hỏi một cách tiếp cận có hệ thống vì feedback loop rất chậm (mất từ vài phút đến vài giờ cho mỗi lần train), còn triệu chứng thì mơ hồ (loss xấu có thể có tới 20 nguyên nhân khác nhau).

Quy tắc vàng: **bắt đầu đơn giản, thêm dần độ phức tạp từng phần một, và xác minh từng phần một cách độc lập.**

```mermaid
flowchart TD
    A["Loss not decreasing"] --> B{"Check learning rate"}
    B -->|"Too high"| C["Loss oscillates or explodes"]
    B -->|"Too low"| D["Loss barely moves"]
    B -->|"Reasonable"| E{"Check gradients"}
    E -->|"All zeros"| F["Dead ReLUs or vanishing gradients"]
    E -->|"NaN/Inf"| G["Exploding gradients"]
    E -->|"Normal"| H{"Check data pipeline"}
    H -->|"Labels shuffled"| I["Random-chance accuracy"]
    H -->|"Preprocessing bug"| J["Model learns noise"]
    H -->|"Data is fine"| K{"Check architecture"}
    K -->|"Too small"| L["Underfitting"]
    K -->|"Too deep"| M["Optimization difficulty"]
```

### Triệu chứng 1: Loss không giảm

Đây là than phiền thường gặp nhất. Training loop vẫn chạy, epoch cứ trôi qua, mà loss thì đứng yên hoặc dao động dữ dội.

**Learning rate sai.** Quá cao: loss dao động hoặc nhảy lên NaN. Quá thấp: loss giảm chậm đến mức trông như đứng yên. Với Adam, hãy bắt đầu ở 1e-3. Với SGD, bắt đầu ở 1e-1 hoặc 1e-2. Luôn thử 3 mức learning rate cách nhau 10 lần (ví dụ 1e-2, 1e-3, 1e-4) trước khi kết luận là có vấn đề gì khác.

**Dead ReLU.** Nếu một neuron ReLU nhận input âm lớn, nó sẽ xuất ra 0 và gradient của nó cũng bằng 0. Nó sẽ không bao giờ activate trở lại. Nếu đủ nhiều neuron chết, network sẽ không thể học được nữa. Cách kiểm tra: in ra tỷ lệ các activation bằng đúng 0 sau mỗi lớp ReLU. Nếu >50% bị chết, hãy chuyển sang LeakyReLU hoặc giảm learning rate.

**Vanishing gradient.** Trong các mạng sâu dùng activation sigmoid hoặc tanh, gradient sẽ co lại theo cấp số nhân khi lan truyền ngược. Đến khi tới được layer đầu tiên, chúng gần như bằng 0. Các layer đầu ngừng học. Cách sửa: dùng ReLU/GELU, thêm residual connection, hoặc dùng batch normalization.

**Exploding gradient.** Vấn đề ngược lại, gradient tăng theo cấp số nhân. Thường gặp ở RNN và các mạng rất sâu. Loss nhảy lên NaN. Cách sửa: gradient clipping (`torch.nn.utils.clip_grad_norm_`), giảm learning rate, hoặc thêm normalization.

### Triệu chứng 2: Loss giảm nhưng model vẫn tệ

Loss đi xuống. Training accuracy chạm 99%. Nhưng test accuracy chỉ có 55%. Hoặc model cho ra output vô nghĩa trên dữ liệu thực.

**Overfitting.** Model học thuộc lòng dữ liệu training thay vì học pattern. Khoảng cách giữa training loss và validation loss ngày càng lớn theo thời gian. Cách sửa: thêm dữ liệu, dropout, weight decay, early stopping, data augmentation.

**Data leakage.** Dữ liệu test bị rò rỉ vào training. Accuracy cao một cách đáng ngờ. Nguyên nhân thường gặp: shuffle trước khi chia tập, preprocessing dùng số liệu thống kê từ toàn bộ dataset, mẫu bị trùng lặp giữa các tập. Cách sửa: chia tập trước, preprocess sau, kiểm tra trùng lặp.

**Lỗi label.** 5-10% label trong hầu hết dataset thực tế là sai (Northcutt và cộng sự, 2021, "Pervasive Label Errors in Test Sets"). Model học luôn cả phần noise đó. Cách sửa: dùng confident learning để tìm và sửa các mẫu bị gán nhãn sai, hoặc dùng loss truncation để bỏ qua các mẫu có loss cao.

### Triệu chứng 3: NaN hoặc Inf trong loss

Giá trị loss trở thành `nan` hoặc `inf`. Training đã "chết".

**Learning rate quá cao.** Các bước cập nhật gradient vượt quá xa khiến weight nổ tung. Cách sửa: giảm đi 10 lần.

**log(0) hoặc log(số âm).** Cross-entropy loss tính `log(p)`. Nếu model của bạn xuất ra đúng 0 hoặc một xác suất âm, log sẽ nổ tung. Cách sửa: clamp prediction về khoảng `[eps, 1-eps]` với `eps=1e-7`.

**Chia cho 0.** Batch normalization chia cho độ lệch chuẩn. Một batch có giá trị không đổi sẽ có std=0. Cách sửa: cộng thêm epsilon vào mẫu số (PyTorch mặc định đã làm việc này, nhưng các implementation tự viết có thể chưa có).

**Numerical overflow.** Activation lớn đưa vào `exp()` sẽ cho ra Inf. Softmax đặc biệt dễ gặp vấn đề này. Cách sửa: trừ đi giá trị max trước khi tính exponent (kỹ thuật log-sum-exp).

### Kỹ thuật 1: Gradient Checking

So sánh gradient giải tích (analytical, từ backprop) với gradient số học (numerical, từ finite difference). Nếu chúng không khớp, backward pass của bạn đang có bug.

Gradient số học cho tham số `w`:

```
grad_numerical = (loss(w + eps) - loss(w - eps)) / (2 * eps)
```

Chỉ số đo mức độ khớp (chênh lệch tương đối):

```
rel_diff = |grad_analytical - grad_numerical| / max(|grad_analytical|, |grad_numerical|, 1e-8)
```

Nếu `rel_diff < 1e-5`: đúng. Nếu `rel_diff > 1e-3`: gần như chắc chắn có bug.

```mermaid
flowchart LR
    A["Parameter w"] --> B["w + eps"]
    A --> C["w - eps"]
    B --> D["Forward pass"]
    C --> E["Forward pass"]
    D --> F["loss+"]
    E --> G["loss-"]
    F --> H["(loss+ - loss-) / 2eps"]
    G --> H
    H --> I["Compare to backprop gradient"]
```

### Kỹ thuật 2: Thống kê Activation

Theo dõi mean và độ lệch chuẩn (std) của activation sau mỗi layer trong quá trình training. Một network khỏe mạnh sẽ duy trì activation với mean gần 0 và std gần 1 (sau khi normalize), hoặc ít nhất là bị chặn trong một khoảng hợp lý.

| Chỉ báo sức khỏe | Mean | Std | Chẩn đoán |
|-----------------|------|-----|-----------|
| Khỏe mạnh | ~0 | ~1 | Network đang học bình thường |
| Bão hòa (saturated) | >>0 hoặc <<0 | ~0 | Activation bị kẹt ở giá trị cực trị |
| Chết (dead) | 0 | 0 | Các neuron đã chết (toàn số 0) |
| Nổ tung (exploding) | >>10 | >>10 | Activation tăng không giới hạn |

### Kỹ thuật 3: Trực quan hóa dòng chảy Gradient

Vẽ độ lớn gradient trung bình cho mỗi layer. Trong một network khỏe mạnh, độ lớn gradient nên tương đối đồng đều giữa các layer. Nếu các layer đầu có gradient nhỏ hơn 1000 lần so với các layer sau, bạn đang gặp vanishing gradient.

```mermaid
graph LR
    subgraph "Healthy Gradient Flow"
        L1["Layer 1<br/>grad: 0.05"] --- L2["Layer 2<br/>grad: 0.04"] --- L3["Layer 3<br/>grad: 0.06"] --- L4["Layer 4<br/>grad: 0.05"]
    end
```

```mermaid
graph LR
    subgraph "Vanishing Gradient Flow"
        V1["Layer 1<br/>grad: 0.0001"] --- V2["Layer 2<br/>grad: 0.003"] --- V3["Layer 3<br/>grad: 0.02"] --- V4["Layer 4<br/>grad: 0.08"]
    end
```

### Kỹ thuật 4: Bài test Overfit-One-Batch

Đây là kỹ thuật debug quan trọng nhất trong deep learning.

Lấy một batch nhỏ (8-32 mẫu). Train trên nó trong 100+ vòng lặp. Loss lẽ ra phải giảm gần về 0 và training accuracy phải chạm 100%. Nếu không đạt được điều đó, model hoặc training loop của bạn đang có một bug căn bản, đừng vội tiếp tục train full.

Bài test này bắt được:
- Loss function bị hỏng
- Backward pass bị hỏng
- Kiến trúc quá nhỏ để biểu diễn dữ liệu
- Optimizer không được kết nối với các tham số của model
- Data và label bị lệch nhau

Bài test này chỉ mất 30 giây để chạy, nhưng tiết kiệm được hàng giờ debug các lần train full.

### Kỹ thuật 5: Learning Rate Finder

Leslie Smith (2017) đề xuất quét learning rate từ rất nhỏ (1e-7) đến rất lớn (10) trong một epoch, đồng thời ghi lại loss. Vẽ đồ thị loss theo learning rate. Learning rate tối ưu thường nhỏ hơn khoảng 10 lần so với mức mà tại đó loss bắt đầu giảm nhanh nhất.

```mermaid
graph TD
    subgraph "LR Finder Plot"
        direction LR
        A["1e-7: loss=2.3"] --> B["1e-5: loss=2.3"]
        B --> C["1e-3: loss=1.8"]
        C --> D["1e-2: loss=0.9 -- steepest"]
        D --> E["1e-1: loss=0.5"]
        E --> F["1.0: loss=NaN -- too high"]
    end
```

LR tốt nhất trong ví dụ này: ~1e-3 (nhỏ hơn một bậc so với điểm dốc nhất).

### Các bug PyTorch thường gặp

Đây là những bug làm lãng phí nhiều giờ nhất trong cộng đồng PyTorch:

| Bug | Triệu chứng | Cách sửa |
|-----|---------|-----|
| Quên `optimizer.zero_grad()` | Gradient tích lũy qua các batch, loss dao động | Thêm `optimizer.zero_grad()` trước `loss.backward()` |
| Quên `model.eval()` khi test | Dropout và batch norm hoạt động khác đi, test accuracy thay đổi giữa các lần chạy | Thêm `model.eval()` và `torch.no_grad()` |
| Sai shape của tensor | Broadcasting âm thầm cho ra kết quả sai, không báo lỗi | In shape sau mỗi phép toán khi debug |
| Lệch CPU/GPU | `RuntimeError: expected CUDA tensor` | Dùng `.to(device)` cho cả model VÀ data |
| Không detach tensor | Computation graph phình to mãi, gây OOM | Dùng `.detach()` hoặc `with torch.no_grad()` |
| Phép toán in-place phá vỡ autograd | `RuntimeError: modified by in-place operation` | Thay `x += 1` bằng `x = x + 1` |
| Data chưa được normalize | Loss kẹt ở mức random-chance | Normalize input về mean=0, std=1 |
| Label sai dtype | Cross-entropy cần `Long`, nhưng nhận `Float` | Ép kiểu label: `labels.long()` |

### Bảng debug tổng hợp

| Triệu chứng | Nguyên nhân khả dĩ | Việc đầu tiên nên thử |
|---------|-------------|-------------------|
| Loss kẹt ở -log(1/num_classes) | Model đang dự đoán phân phối đều | Kiểm tra data pipeline, xác minh label khớp với input |
| Loss NaN sau vài bước | Learning rate quá cao | Giảm LR đi 10 lần |
| Loss NaN ngay lập tức | log(0) hoặc chia cho 0 | Thêm epsilon vào các phép log/chia |
| Loss dao động dữ dội | LR quá cao hoặc batch size quá nhỏ | Giảm LR, tăng batch size |
| Loss giảm rồi bị plateau | LR quá cao cho giai đoạn fine-tuning | Thêm LR schedule (cosine hoặc step decay) |
| Training acc cao, test acc thấp | Overfitting | Thêm dropout, weight decay, nhiều dữ liệu hơn |
| Training acc = test acc = mức ngẫu nhiên | Model không học được gì | Chạy bài test overfit-one-batch |
| Training acc = test acc nhưng cả hai đều thấp | Underfitting | Model lớn hơn, nhiều layer hơn, nhiều feature hơn |
| Gradient toàn số 0 | Dead ReLU hoặc computation graph bị detach | Chuyển sang LeakyReLU, kiểm tra `.requires_grad` |
| Hết bộ nhớ khi training | Batch quá lớn hoặc graph không được giải phóng | Giảm batch size, dùng `torch.no_grad()` khi eval |

```figure
learning-curves
```

## Build It

Một bộ công cụ chẩn đoán theo dõi activation, gradient, và đường loss. Bạn sẽ cố tình làm hỏng một network rồi dùng bộ công cụ này để chẩn đoán từng vấn đề.

### Bước 1: Class NetworkDebugger

Gắn hook vào một model PyTorch để ghi lại thống kê activation và gradient theo từng layer.

```python
import torch
import torch.nn as nn
import math


class NetworkDebugger:
    def __init__(self, model):
        self.model = model
        self.activation_stats = {}
        self.gradient_stats = {}
        self.loss_history = []
        self.lr_losses = []
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.ReLU, nn.LeakyReLU)):
                hook = module.register_forward_hook(self._make_activation_hook(name))
                self.hooks.append(hook)
                hook = module.register_full_backward_hook(self._make_gradient_hook(name))
                self.hooks.append(hook)

    def _make_activation_hook(self, name):
        def hook(module, input, output):
            with torch.no_grad():
                out = output.detach().float()
                self.activation_stats[name] = {
                    "mean": out.mean().item(),
                    "std": out.std().item(),
                    "fraction_zero": (out == 0).float().mean().item(),
                    "min": out.min().item(),
                    "max": out.max().item(),
                }
        return hook

    def _make_gradient_hook(self, name):
        def hook(module, grad_input, grad_output):
            if grad_output[0] is not None:
                with torch.no_grad():
                    grad = grad_output[0].detach().float()
                    self.gradient_stats[name] = {
                        "mean": grad.mean().item(),
                        "std": grad.std().item(),
                        "abs_mean": grad.abs().mean().item(),
                        "max": grad.abs().max().item(),
                    }
        return hook

    def record_loss(self, loss_value):
        self.loss_history.append(loss_value)

    def check_loss_health(self):
        if len(self.loss_history) < 2:
            return "NOT_ENOUGH_DATA"
        recent = self.loss_history[-10:]
        if any(math.isnan(v) or math.isinf(v) for v in recent):
            return "NAN_OR_INF"
        if len(self.loss_history) >= 20:
            first_half = sum(self.loss_history[:10]) / 10
            second_half = sum(self.loss_history[-10:]) / 10
            if second_half >= first_half * 0.99:
                return "NOT_DECREASING"
        if len(recent) >= 5:
            diffs = [recent[i+1] - recent[i] for i in range(len(recent)-1)]
            if max(diffs) - min(diffs) > 2 * abs(sum(diffs) / len(diffs)):
                return "OSCILLATING"
        return "HEALTHY"

    def check_activations(self):
        issues = []
        for name, stats in self.activation_stats.items():
            if stats["fraction_zero"] > 0.5:
                issues.append(f"DEAD_NEURONS: {name} has {stats['fraction_zero']:.0%} zero activations")
            if abs(stats["mean"]) > 10:
                issues.append(f"EXPLODING_ACTIVATIONS: {name} mean={stats['mean']:.2f}")
            if stats["std"] < 1e-6:
                issues.append(f"COLLAPSED_ACTIVATIONS: {name} std={stats['std']:.2e}")
        return issues if issues else ["HEALTHY"]

    def check_gradients(self):
        issues = []
        grad_magnitudes = []
        for name, stats in self.gradient_stats.items():
            grad_magnitudes.append((name, stats["abs_mean"]))
            if stats["abs_mean"] < 1e-7:
                issues.append(f"VANISHING_GRADIENT: {name} abs_mean={stats['abs_mean']:.2e}")
            if stats["abs_mean"] > 100:
                issues.append(f"EXPLODING_GRADIENT: {name} abs_mean={stats['abs_mean']:.2e}")
        if len(grad_magnitudes) >= 2:
            first_mag = grad_magnitudes[0][1]
            last_mag = grad_magnitudes[-1][1]
            if last_mag > 0 and first_mag / last_mag > 100:
                issues.append(f"GRADIENT_RATIO: first/last = {first_mag/last_mag:.0f}x (vanishing)")
        return issues if issues else ["HEALTHY"]

    def print_report(self):
        print("\n=== NETWORK DEBUGGER REPORT ===")
        print(f"\nLoss health: {self.check_loss_health()}")
        if self.loss_history:
            print(f"  Last 5 losses: {[f'{v:.4f}' for v in self.loss_history[-5:]]}")
        print("\nActivation diagnostics:")
        for item in self.check_activations():
            print(f"  {item}")
        print("\nGradient diagnostics:")
        for item in self.check_gradients():
            print(f"  {item}")
        print("\nPer-layer activation stats:")
        for name, stats in self.activation_stats.items():
            print(f"  {name}: mean={stats['mean']:.4f} std={stats['std']:.4f} zero={stats['fraction_zero']:.1%}")
        print("\nPer-layer gradient stats:")
        for name, stats in self.gradient_stats.items():
            print(f"  {name}: abs_mean={stats['abs_mean']:.2e} max={stats['max']:.2e}")

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
```

### Bước 2: Bài test Overfit-One-Batch

```python
def overfit_one_batch(model, x_batch, y_batch, criterion, lr=0.01, steps=200):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    print("\n=== OVERFIT ONE BATCH TEST ===")
    print(f"Batch size: {x_batch.shape[0]}, Steps: {steps}")

    for step in range(steps):
        optimizer.zero_grad()
        output = model(x_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == steps - 1:
            with torch.no_grad():
                preds = (output > 0).float() if output.shape[-1] == 1 else output.argmax(dim=1)
                targets = y_batch if y_batch.dim() == 1 else y_batch.squeeze()
                acc = (preds.squeeze() == targets).float().mean().item()
            print(f"  Step {step:3d} | Loss: {loss.item():.6f} | Accuracy: {acc:.1%}")

    final_loss = loss.item()
    if final_loss > 0.1:
        print(f"\n  FAIL: Loss did not converge ({final_loss:.4f}). Model or training loop is broken.")
        return False
    print(f"\n  PASS: Loss converged to {final_loss:.6f}")
    return True
```

### Bước 3: Learning Rate Finder

```python
def find_learning_rate(model, x_data, y_data, criterion, start_lr=1e-7, end_lr=10, steps=100):
    import copy
    original_state = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.SGD(model.parameters(), lr=start_lr)
    lr_mult = (end_lr / start_lr) ** (1 / steps)

    model.train()
    results = []
    best_loss = float("inf")
    current_lr = start_lr

    print("\n=== LEARNING RATE FINDER ===")

    for step in range(steps):
        optimizer.zero_grad()
        output = model(x_data)
        loss = criterion(output, y_data)

        if math.isnan(loss.item()) or loss.item() > best_loss * 10:
            break

        best_loss = min(best_loss, loss.item())
        results.append((current_lr, loss.item()))

        loss.backward()
        optimizer.step()

        current_lr *= lr_mult
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

    model.load_state_dict(original_state)

    if len(results) < 10:
        print("  Could not complete LR sweep -- loss diverged too quickly")
        return results

    min_loss_idx = min(range(len(results)), key=lambda i: results[i][1])
    suggested_lr = results[max(0, min_loss_idx - 10)][0]

    print(f"  Swept {len(results)} steps from {start_lr:.0e} to {results[-1][0]:.0e}")
    print(f"  Minimum loss {results[min_loss_idx][1]:.4f} at lr={results[min_loss_idx][0]:.2e}")
    print(f"  Suggested learning rate: {suggested_lr:.2e}")

    return results
```

### Bước 4: Gradient Checker

```python
def _flat_to_multi_index(flat_idx, shape):
    multi_idx = []
    remaining = flat_idx
    for dim in reversed(shape):
        multi_idx.insert(0, remaining % dim)
        remaining //= dim
    return tuple(multi_idx)


def gradient_check(model, x, y, criterion, eps=1e-4):
    model.train()
    x_double = x.double()
    y_double = y.double()
    model_double = model.double()

    print("\n=== GRADIENT CHECK ===")
    overall_max_diff = 0
    checked = 0

    for name, param in model_double.named_parameters():
        if not param.requires_grad:
            continue

        layer_max_diff = 0

        model_double.zero_grad()
        output = model_double(x_double)
        loss = criterion(output, y_double)
        loss.backward()
        analytical_grad = param.grad.clone()

        num_checks = min(5, param.numel())
        for i in range(num_checks):
            idx = _flat_to_multi_index(i, param.shape)
            original = param.data[idx].item()

            param.data[idx] = original + eps
            with torch.no_grad():
                loss_plus = criterion(model_double(x_double), y_double).item()

            param.data[idx] = original - eps
            with torch.no_grad():
                loss_minus = criterion(model_double(x_double), y_double).item()

            param.data[idx] = original

            numerical = (loss_plus - loss_minus) / (2 * eps)
            analytical = analytical_grad[idx].item()

            denom = max(abs(numerical), abs(analytical), 1e-8)
            rel_diff = abs(numerical - analytical) / denom

            layer_max_diff = max(layer_max_diff, rel_diff)
            checked += 1

        overall_max_diff = max(overall_max_diff, layer_max_diff)
        status = "OK" if layer_max_diff < 1e-5 else "MISMATCH"
        print(f"  {name}: max_rel_diff={layer_max_diff:.2e} [{status}]")

    model.float()

    print(f"\n  Checked {checked} parameters")
    if overall_max_diff < 1e-5:
        print("  PASS: Gradients match (rel_diff < 1e-5)")
    elif overall_max_diff < 1e-3:
        print("  WARN: Small differences (1e-5 < rel_diff < 1e-3)")
    else:
        print("  FAIL: Gradient mismatch detected (rel_diff > 1e-3)")
    return overall_max_diff
```

### Bước 5: Các network cố tình bị làm hỏng

Bây giờ hãy áp dụng bộ công cụ này lên các network bị hỏng và chẩn đoán từng cái một.

```python
def demo_broken_networks():
    torch.manual_seed(42)
    x = torch.randn(64, 10)
    y = (x[:, 0] > 0).long()

    print("\n" + "=" * 60)
    print("BUG 1: Learning rate too high (lr=10)")
    print("=" * 60)
    model1 = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    debugger1 = NetworkDebugger(model1)
    optimizer1 = torch.optim.SGD(model1.parameters(), lr=10.0)
    criterion = nn.CrossEntropyLoss()
    for step in range(20):
        optimizer1.zero_grad()
        out = model1(x)
        loss = criterion(out, y)
        debugger1.record_loss(loss.item())
        loss.backward()
        optimizer1.step()
    debugger1.print_report()
    debugger1.remove_hooks()

    print("\n" + "=" * 60)
    print("BUG 2: Dead ReLUs from bad initialization")
    print("=" * 60)
    model2 = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
    with torch.no_grad():
        for m in model2.modules():
            if isinstance(m, nn.Linear):
                m.weight.fill_(-1.0)
                m.bias.fill_(-5.0)
    debugger2 = NetworkDebugger(model2)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    for step in range(50):
        optimizer2.zero_grad()
        out = model2(x)
        loss = criterion(out, y)
        debugger2.record_loss(loss.item())
        loss.backward()
        optimizer2.step()
    debugger2.print_report()
    debugger2.remove_hooks()

    print("\n" + "=" * 60)
    print("BUG 3: Missing zero_grad (gradients accumulate)")
    print("=" * 60)
    model3 = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    debugger3 = NetworkDebugger(model3)
    optimizer3 = torch.optim.SGD(model3.parameters(), lr=0.01)
    for step in range(50):
        out = model3(x)
        loss = criterion(out, y)
        debugger3.record_loss(loss.item())
        loss.backward()
        optimizer3.step()
    debugger3.print_report()
    debugger3.remove_hooks()

    print("\n" + "=" * 60)
    print("HEALTHY NETWORK: Correct setup for comparison")
    print("=" * 60)
    model_good = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    debugger_good = NetworkDebugger(model_good)
    optimizer_good = torch.optim.Adam(model_good.parameters(), lr=1e-3)
    for step in range(50):
        optimizer_good.zero_grad()
        out = model_good(x)
        loss = criterion(out, y)
        debugger_good.record_loss(loss.item())
        loss.backward()
        optimizer_good.step()
    debugger_good.print_report()
    debugger_good.remove_hooks()

    print("\n" + "=" * 60)
    print("OVERFIT-ONE-BATCH TEST (healthy model)")
    print("=" * 60)
    model_test = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    overfit_one_batch(model_test, x[:8], y[:8], criterion)

    print("\n" + "=" * 60)
    print("LEARNING RATE FINDER")
    print("=" * 60)
    model_lr = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    find_learning_rate(model_lr, x, y, criterion)

    print("\n" + "=" * 60)
    print("GRADIENT CHECK")
    print("=" * 60)
    model_grad = nn.Sequential(nn.Linear(10, 8), nn.ReLU(), nn.Linear(8, 2))
    gradient_check(model_grad, x[:4], y[:4], criterion)
```

## Use It

### Công cụ có sẵn của PyTorch

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(768, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
)

with torch.autograd.detect_anomaly():
    output = model(input_tensor)
    loss = criterion(output, target)
    loss.backward()

for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad_mean={param.grad.abs().mean():.2e}")
```

### Tích hợp Weights & Biases

```python
import wandb

wandb.init(project="debug-training")

for epoch in range(100):
    loss = train_one_epoch()
    wandb.log({
        "loss": loss,
        "lr": optimizer.param_groups[0]["lr"],
        "grad_norm": torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")),
    })

    for name, param in model.named_parameters():
        if param.grad is not None:
            wandb.log({f"grad/{name}": wandb.Histogram(param.grad.cpu().numpy())})
```

### TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/debug_experiment")

for epoch in range(100):
    loss = train_one_epoch()
    writer.add_scalar("Loss/train", loss, epoch)

    for name, param in model.named_parameters():
        writer.add_histogram(f"weights/{name}", param, epoch)
        if param.grad is not None:
            writer.add_histogram(f"gradients/{name}", param.grad, epoch)
```

### Checklist debug (trước khi train full)

1. Chạy bài test overfit-one-batch. Nếu fail, dừng lại ngay.
2. In model summary, xác minh số lượng tham số hợp lý.
3. Chạy một forward pass với dữ liệu ngẫu nhiên, kiểm tra shape của output.
4. Train 5 epoch, xác minh loss có giảm.
5. Kiểm tra thống kê activation, không có layer chết, không có hiện tượng nổ tung.
6. Kiểm tra dòng chảy gradient, không vanishing, không exploding.
7. Xác minh data pipeline, in ra 5 mẫu ngẫu nhiên kèm label.

## Ship It

Bài học này tạo ra:
- `outputs/prompt-nn-debugger.md`, một prompt để chẩn đoán các lỗi training của neural network
- `outputs/skill-debug-checklist.md`, một checklist dạng decision-tree để debug các vấn đề training

Các pattern deployment quan trọng cho việc debug:
- Thêm hook giám sát vào các script training production
- Log thống kê activation và gradient lên W&B hoặc TensorBoard mỗi N bước
- Triển khai cảnh báo tự động cho loss NaN, neuron chết (>80% bằng 0), hoặc gradient nổ tung
- Luôn chạy bài test overfit-one-batch mỗi khi thay đổi kiến trúc hoặc data pipeline

## Bài tập

1. **Thêm bộ phát hiện exploding gradient.** Sửa `NetworkDebugger` để phát hiện khi gradient vượt quá một ngưỡng, và tự động đề xuất một giá trị gradient clipping. Test nó trên một network 20 layer không có normalization.

2. **Xây dựng bộ "hồi sinh" neuron chết.** Viết một hàm xác định các neuron ReLU đã chết (luôn xuất ra 0) và khởi tạo lại các weight đầu vào của chúng bằng Kaiming initialization. Chứng minh rằng cách này khôi phục được một network có >70% neuron bị chết.

3. **Cài đặt learning rate finder có vẽ đồ thị.** Mở rộng `find_learning_rate` để lưu kết quả thành CSV, và viết một script riêng đọc file CSV đó rồi hiển thị đường cong LR so với loss bằng matplotlib. Xác định LR tối ưu cho ResNet-18 trên CIFAR-10.

4. **Tạo một bộ kiểm tra data pipeline.** Viết một hàm kiểm tra: mẫu bị trùng lặp giữa tập train/test, mất cân bằng phân phối label (tỷ lệ >10:1), việc normalize input (mean gần 0, std gần 1), và các giá trị NaN/Inf trong dữ liệu. Chạy nó trên một dataset bị cố tình làm hỏng.

5. **Debug một lỗi thực tế.** Lấy mini-framework từ Lesson 10, cố tình đưa vào một bug tinh vi (ví dụ transpose ma trận weight trong backward), rồi dùng gradient checking để xác định chính xác tham số nào có gradient sai. Ghi lại quá trình debug.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Silent bug | "Nó chạy nhưng cho kết quả tệ" | Một bug không hề báo lỗi nhưng làm giảm chất lượng model, đây là kiểu lỗi phổ biến nhất trong ML |
| Dead ReLU | "Các neuron đã chết" | Một neuron ReLU có input luôn âm, nên nó xuất ra 0 và nhận gradient 0 mãi mãi |
| Vanishing gradient | "Các layer đầu ngừng học" | Gradient co lại theo cấp số nhân qua các layer, khiến weight ở các layer đầu gần như bị đóng băng |
| Exploding gradient | "Loss nhảy lên NaN" | Gradient tăng theo cấp số nhân qua các layer, khiến các bước cập nhật weight quá lớn và bị overflow |
| Gradient checking | "Xác minh backprop có đúng không" | So sánh gradient giải tích từ backprop với gradient số học từ finite difference |
| Overfit-one-batch | "Bài test debug quan trọng nhất" | Train trên một batch nhỏ duy nhất để xác minh model CÓ THỂ học được, nếu không thể, thì có gì đó đang sai một cách căn bản |
| LR finder | "Quét để tìm learning rate phù hợp" | Tăng learning rate theo cấp số nhân trong một epoch và chọn mức ngay trước khi loss phân kỳ |
| Data leakage | "Dữ liệu test rò rỉ vào training" | Khi thông tin từ tập test làm nhiễm bẩn quá trình training, tạo ra accuracy cao một cách giả tạo |
| Activation statistics | "Giám sát sức khỏe của layer" | Theo dõi mean, std, và tỷ lệ bằng 0 của output mỗi layer để phát hiện neuron chết, bão hòa, hoặc nổ tung |
| Gradient clipping | "Giới hạn độ lớn gradient" | Thu nhỏ gradient khi norm của nó vượt quá một ngưỡng, ngăn chặn các bước cập nhật gradient nổ tung |

## Đọc thêm

- Smith, "Cyclical Learning Rates for Training Neural Networks" (2017), bài báo giới thiệu learning rate range test (LR finder)
- Northcutt và cộng sự, "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks" (2021), chứng minh rằng 3-6% label trong ImageNet, CIFAR-10, và các benchmark lớn khác là sai
- Zhang và cộng sự, "Understanding Deep Learning Requires Rethinking Generalization" (2017), bài báo cho thấy neural network có thể ghi nhớ được cả label ngẫu nhiên, đó là lý do vì sao bài test overfit-one-batch có hiệu quả
- Tài liệu PyTorch về `torch.autograd.detect_anomaly` và `torch.autograd.set_detect_anomaly` để phát hiện NaN/Inf có sẵn
