# Debugging and Profiling

> Những lỗi AI tệ nhất không hề crash. Chúng âm thầm train trên dữ liệu rác và vẫn báo cáo một đường loss curve đẹp đẽ.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Lesson 1 (Dev Environment), quen thuộc cơ bản với PyTorch
**Thời gian:** ~60 phút

## Learning Objectives

- Sử dụng `breakpoint()` có điều kiện và `debug_print` để kiểm tra shape, dtype, và giá trị NaN của tensor ngay giữa quá trình training
- Profile các training loop bằng `cProfile`, `line_profiler`, và `tracemalloc` để tìm ra bottleneck
- Phát hiện các lỗi AI phổ biến: shape mismatch, NaN loss, data leakage, và tensor sai device
- Thiết lập TensorBoard để trực quan hóa loss curve, weight histogram, và phân phối gradient

## The Problem

Code AI fail theo một cách khác hẳn code thông thường. Một web app crash thì sẽ có stack trace ngay. Nhưng một training loop cấu hình sai có thể chạy suốt 8 tiếng, đốt 200 đô la tiền GPU, rồi cho ra một model chỉ biết dự đoán giá trị trung bình của mọi input. Code không hề báo lỗi. Bug ở đây có thể là một tensor nằm sai device, một `.detach()` bị quên, hoặc labels bị leak vào features.

Bạn cần những công cụ debug có thể bắt được các lỗi âm thầm này trước khi chúng ngốn thời gian và compute của bạn.

## The Concept

Việc debug AI hoạt động ở ba cấp độ:

```mermaid
graph TD
    L3["3. Training Dynamics<br/>Loss curves, gradient norms, activations"] --> L2
    L2["2. Tensor Operations<br/>Shapes, dtypes, devices, NaN/Inf values"] --> L1
    L1["1. Standard Python<br/>Breakpoints, logging, profiling, memory"]
```

Đa số mọi người nhảy thẳng vào cấp độ 3 (dán mắt vào TensorBoard). Nhưng 80% lỗi AI nằm ở cấp độ 1 và 2.

## Build It

### Part 1: Print Debugging (Đúng vậy, Nó Vẫn Hiệu Quả)

Print debugging thường bị coi thường. Nhưng không nên. Với code xử lý tensor, một câu print đúng chỗ còn hiệu quả hơn việc bước từng dòng qua debugger, vì bạn cần thấy shape, dtype, và khoảng giá trị cùng một lúc.

```python
def debug_print(name, tensor):
    print(f"{name}: shape={tensor.shape}, dtype={tensor.dtype}, "
          f"device={tensor.device}, "
          f"min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, "
          f"mean={tensor.mean().item():.4f}, "
          f"has_nan={tensor.isnan().any().item()}")
```

Gọi hàm này sau mỗi phép toán đáng ngờ. Khi tìm ra bug rồi thì xóa các print đi. Đơn giản vậy thôi.

### Part 2: Python Debugger (pdb và breakpoint)

Debugger built-in của Python thường bị đánh giá thấp cho công việc AI, dù rất hữu ích. Đặt `breakpoint()` vào training loop và kiểm tra tensor một cách tương tác (interactive).

```python
def training_step(model, batch, criterion, optimizer):
    inputs, labels = batch
    outputs = model(inputs)
    loss = criterion(outputs, labels)

    if loss.item() > 100 or torch.isnan(loss):
        breakpoint()

    loss.backward()
    optimizer.step()
```

Khi debugger dừng lại cho bạn, một số lệnh hữu ích:

- `p outputs.shape` để kiểm tra shape
- `p loss.item()` để xem giá trị loss
- `p torch.isnan(outputs).sum()` để đếm số NaN
- `p model.fc1.weight.grad` để kiểm tra gradient
- `c` để tiếp tục, `q` để thoát

Đây là debugging có điều kiện. Bạn chỉ dừng lại khi có gì đó bất thường. Với một training run 10.000 step, điều này rất quan trọng.

### Part 3: Python Logging

Thay print statement bằng logging khi việc debug của bạn vượt ra ngoài một lần kiểm tra nhanh.

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info("Starting training: lr=%.4f, batch_size=%d", lr, batch_size)
logger.warning("Loss spike detected: %.4f at step %d", loss.item(), step)
logger.error("NaN loss at step %d, stopping", step)
```

Logging cho bạn timestamp, mức độ nghiêm trọng (severity level), và ghi ra file. Khi một training run fail lúc 3 giờ sáng, bạn sẽ muốn có một file log, chứ không phải output trên terminal đã cuộn mất khỏi màn hình.

### Part 4: Timing Code Sections

Biết thời gian đang trôi đi ở đâu là bước đầu tiên để tối ưu.

```python
import time

class Timer:
    def __init__(self, name=""):
        self.name = name

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        elapsed = time.perf_counter() - self.start
        print(f"[{self.name}] {elapsed:.4f}s")

with Timer("data loading"):
    batch = next(dataloader_iter)

with Timer("forward pass"):
    outputs = model(batch)

with Timer("backward pass"):
    loss.backward()
```

Phát hiện thường gặp: data loading chiếm 60% thời gian training. Cách sửa là tăng `num_workers > 0` trong DataLoader, chứ không phải mua GPU nhanh hơn.

### Part 5: cProfile và line_profiler

Khi bạn cần nhiều hơn các timer thủ công:

```bash
python -m cProfile -s cumtime train.py
```

Lệnh này hiển thị mọi lời gọi hàm, sắp xếp theo cumulative time. Để profile theo từng dòng:

```bash
pip install line_profiler
```

```python
@profile
def train_step(model, data, target):
    output = model(data)
    loss = F.cross_entropy(output, target)
    loss.backward()
    return loss

# Run with: kernprof -l -v train.py
```

### Part 6: Memory Profiling

#### CPU Memory với tracemalloc

```python
import tracemalloc

tracemalloc.start()

# your code here
model = build_model()
data = load_dataset()

snapshot = tracemalloc.take_snapshot()
top_stats = snapshot.statistics("lineno")
for stat in top_stats[:10]:
    print(stat)
```

#### CPU Memory với memory_profiler

```bash
pip install memory_profiler
```

```python
from memory_profiler import profile

@profile
def load_data():
    raw = read_csv("data.csv")       # watch memory jump here
    processed = preprocess(raw)       # and here
    return processed
```

Chạy bằng `python -m memory_profiler your_script.py` để xem mức sử dụng bộ nhớ theo từng dòng.

#### GPU Memory với PyTorch

```python
import torch

if torch.cuda.is_available():
    print(torch.cuda.memory_summary())

    print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

Khi bạn gặp OOM (Out of Memory, hết bộ nhớ):

1. Giảm batch size (điều đầu tiên nên thử, luôn luôn)
2. Dùng `torch.cuda.empty_cache()` để giải phóng bộ nhớ đã cache
3. Dùng `del tensor` rồi tiếp theo là `torch.cuda.empty_cache()` cho các tensor trung gian lớn
4. Dùng mixed precision (`torch.cuda.amp`) để giảm một nửa mức dùng bộ nhớ
5. Dùng gradient checkpointing cho các model rất sâu

### Part 7: Các Lỗi AI Thường Gặp và Cách Bắt Chúng

#### Shape Mismatch

Đây là bug phổ biến nhất. Một tensor có shape `[batch, features]` trong khi model lại mong đợi `[batch, channels, height, width]`.

```python
def check_shapes(model, sample_input):
    print(f"Input: {sample_input.shape}")
    hooks = []

    def make_hook(name):
        def hook(module, inp, out):
            in_shape = inp[0].shape if isinstance(inp, tuple) else inp.shape
            out_shape = out.shape if hasattr(out, "shape") else type(out)
            print(f"  {name}: {in_shape} -> {out_shape}")
        return hook

    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(sample_input)

    for h in hooks:
        h.remove()
```

Chạy đoạn này một lần với một sample batch. Nó sẽ vẽ ra mọi phép biến đổi shape bên trong model của bạn.

#### NaN Loss

NaN loss nghĩa là có gì đó đã "nổ". Các nguyên nhân thường gặp:

- Learning rate quá cao
- Chia cho 0 trong custom loss
- Log của số 0 hoặc số âm
- Exploding gradient trong RNN

```python
def detect_nan(model, loss, step):
    if torch.isnan(loss):
        print(f"NaN loss at step {step}")
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"  NaN gradient in {name}")
                if torch.isinf(param.grad).any():
                    print(f"  Inf gradient in {name}")
        return True
    return False
```

#### Data Leakage

Model của bạn đạt 99% accuracy trên test set. Nghe có vẻ tuyệt. Nhưng đó là một bug.

```python
def check_data_leakage(train_set, test_set, id_column="id"):
    train_ids = set(train_set[id_column].tolist())
    test_ids = set(test_set[id_column].tolist())
    overlap = train_ids & test_ids
    if overlap:
        print(f"DATA LEAKAGE: {len(overlap)} samples in both train and test")
        return True
    return False
```

Cũng nên kiểm tra temporal leakage: dùng dữ liệu tương lai để dự đoán quá khứ. Hãy sort theo timestamp trước khi chia tập dữ liệu.

#### Wrong Device

Tensor nằm trên các device khác nhau (CPU so với GPU) gây ra lỗi runtime. Nhưng đôi khi một tensor lại âm thầm nằm trên CPU trong khi mọi thứ khác đều ở trên GPU, và training chỉ đơn giản là chạy chậm đi.

```python
def check_devices(model, *tensors):
    model_device = next(model.parameters()).device
    print(f"Model device: {model_device}")
    for i, t in enumerate(tensors):
        if t.device != model_device:
            print(f"  WARNING: tensor {i} on {t.device}, model on {model_device}")
```

### Part 8: Kiến Thức Cơ Bản về TensorBoard

TensorBoard cho bạn thấy điều gì đang diễn ra bên trong quá trình training theo thời gian.

```bash
pip install tensorboard
```

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/experiment_1")

for step in range(num_steps):
    loss = train_step(model, batch)

    writer.add_scalar("loss/train", loss.item(), step)
    writer.add_scalar("lr", optimizer.param_groups[0]["lr"], step)

    if step % 100 == 0:
        for name, param in model.named_parameters():
            writer.add_histogram(f"weights/{name}", param, step)
            if param.grad is not None:
                writer.add_histogram(f"grads/{name}", param.grad, step)

writer.close()
```

Khởi chạy nó:

```bash
tensorboard --logdir=runs
```

Những dấu hiệu cần chú ý:

- **Loss không giảm**: Learning rate quá thấp, hoặc vấn đề ở kiến trúc model
- **Loss dao động dữ dội**: Learning rate quá cao
- **Loss đi về NaN**: Mất ổn định số học (numerical instability, xem phần NaN ở trên)
- **Train loss giảm, val loss tăng**: Overfitting
- **Weight histogram sụp về 0**: Vanishing gradient
- **Gradient histogram nổ tung**: Cần gradient clipping

### Part 9: VS Code Debugger

Để debug tương tác, cấu hình VS Code với một `launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Debug Training",
            "type": "debugpy",
            "request": "launch",
            "program": "${file}",
            "console": "integratedTerminal",
            "justMyCode": false
        }
    ]
}
```

Đặt breakpoint bằng cách click vào gutter (lề bên trái). Dùng panel Variables để kiểm tra thuộc tính của tensor. Debug Console cho phép bạn chạy các biểu thức Python bất kỳ ngay giữa lúc thực thi.

Hữu ích khi bạn muốn bước từng bước qua các pipeline tiền xử lý dữ liệu, nơi bạn cần thấy từng phép biến đổi một.

## Use It

Đây là quy trình debug bắt được phần lớn các lỗi AI:

1. **Trước khi training**: Chạy `check_shapes` với một sample batch. Xác nhận dimension của input và output khớp với kỳ vọng.
2. **10 step đầu tiên**: Dùng `debug_print` trên loss, output, và gradient. Xác nhận không có gì là NaN và các giá trị đều nằm trong khoảng hợp lý.
3. **Trong quá trình training**: Log loss, learning rate, và gradient norm. Dùng TensorBoard để trực quan hóa.
4. **Khi có gì đó gãy**: Đặt `breakpoint()` tại điểm gãy. Kiểm tra tensor một cách tương tác.
5. **Vì hiệu năng**: Đo thời gian data loading so với forward pass và backward pass. Profile bộ nhớ nếu bạn sắp OOM.

## Ship It

Chạy script debugging toolkit:

```bash
python phases/00-setup-and-tooling/12-debugging-and-profiling/code/debug_tools.py
```

Xem `outputs/prompt-debug-ai-code.md` để có một prompt giúp chẩn đoán các lỗi đặc thù của AI.

## Exercises

1. Chạy `debug_tools.py` và đọc qua output của từng phần. Chỉnh sửa dummy model để tạo ra một NaN (gợi ý: chia cho 0 trong forward pass) và xem detector bắt được nó thế nào.
2. Profile một training loop bằng `cProfile` và xác định hàm chạy chậm nhất.
3. Dùng `tracemalloc` để tìm dòng nào trong pipeline data loading của bạn cấp phát nhiều bộ nhớ nhất.
4. Thiết lập TensorBoard cho một training run đơn giản và xác định xem model có đang overfitting hay không.
5. Dùng `breakpoint()` bên trong một training loop. Luyện tập kiểm tra shape của tensor, device, và giá trị gradient ngay từ prompt của debugger.
