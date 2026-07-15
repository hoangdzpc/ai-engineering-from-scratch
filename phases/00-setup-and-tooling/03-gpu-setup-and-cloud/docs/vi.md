# GPU Setup & Cloud

> Training trên CPU thì ổn khi học. Training thật sự cần một GPU.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~45 phút

## Learning Objectives

- Kiểm tra GPU cục bộ có sẵn hay không bằng `nvidia-smi` và CUDA API của PyTorch
- Cấu hình Google Colab với GPU T4 để thực nghiệm miễn phí trên cloud
- Benchmark phép nhân ma trận trên CPU so với GPU và đo mức tăng tốc
- Ước lượng model lớn nhất có thể vừa với VRAM của bạn bằng quy tắc kinh nghiệm fp16

## The Problem

Hầu hết các lesson ở phase 1-3 chạy tốt trên CPU. Nhưng một khi bạn bắt đầu train CNN, transformer, hoặc LLM (phase 4 trở đi), bạn cần GPU acceleration. Một lần training mất 8 giờ trên CPU chỉ mất 10 phút trên GPU.

Bạn có ba lựa chọn: GPU cục bộ, GPU trên cloud, hoặc Google Colab (miễn phí).

## The Concept

```
Your options:

1. Local NVIDIA GPU
   Cost: $0 (you already have it)
   Setup: Install CUDA + cuDNN
   Best for: Regular use, large datasets

2. Google Colab (free tier)
   Cost: $0
   Setup: None
   Best for: Quick experiments, no GPU at home

3. Cloud GPU (Lambda, RunPod, Vast.ai)
   Cost: $0.20-2.00/hr
   Setup: SSH + install
   Best for: Serious training, large models
```

## Build It

### Option 1: Local NVIDIA GPU

Kiểm tra xem bạn có GPU hay không:

```bash
nvidia-smi
```

Cài PyTorch với CUDA:

```python
import torch

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

### Option 2: Google Colab

1. Vào [colab.research.google.com](https://colab.research.google.com)
2. Runtime > Change runtime type > T4 GPU
3. Chạy `!nvidia-smi` để kiểm tra

Upload notebook từ khóa học này trực tiếp lên Colab.

### Option 3: Cloud GPU

Với Lambda Labs, RunPod, hoặc Vast.ai:

```bash
ssh user@your-gpu-instance

pip install torch torchvision torchaudio
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### Không có GPU? Không sao cả.

Hầu hết các lesson đều chạy được trên CPU. Những lesson nào cần GPU sẽ ghi rõ điều đó và kèm theo link Colab.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")
```

## Build It: GPU vs CPU benchmark

```python
import torch
import time

size = 5000

a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)

start = time.time()
c_cpu = a_cpu @ b_cpu
cpu_time = time.time() - start
print(f"CPU: {cpu_time:.3f}s")

if torch.cuda.is_available():
    a_gpu = a_cpu.to("cuda")
    b_gpu = b_cpu.to("cuda")

    torch.cuda.synchronize()
    start = time.time()
    c_gpu = a_gpu @ b_gpu
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"GPU: {gpu_time:.3f}s")
    print(f"Speedup: {cpu_time / gpu_time:.0f}x")
```

## Exercises

1. Chạy benchmark ở trên và so sánh thời gian CPU với GPU
2. Nếu bạn không có GPU, hãy chạy nó trên Google Colab rồi so sánh
3. Kiểm tra xem bạn có bao nhiêu GPU memory và ước lượng model lớn nhất bạn có thể vừa (quy tắc kinh nghiệm: 2 byte cho mỗi parameter với fp16)

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| CUDA | "GPU programming" | Nền tảng tính toán song song của NVIDIA cho phép bạn chạy code trên GPU |
| VRAM | "GPU memory" | RAM trên GPU, tách biệt với RAM hệ thống. Giới hạn kích thước model bạn có thể chạy. |
| fp16 | "Half precision" | Số thực dấu phẩy động 16-bit, dùng bằng một nửa bộ nhớ so với fp32 mà mất mát độ chính xác không đáng kể |
| Tensor Core | "Fast matrix hardware" | Lõi GPU chuyên dụng cho phép nhân ma trận, nhanh hơn 4-8 lần so với lõi thông thường |
