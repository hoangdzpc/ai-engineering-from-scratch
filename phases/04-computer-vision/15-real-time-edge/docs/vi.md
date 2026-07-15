# Thị giác Thời gian thực, Triển khai Edge

> Edge inference (suy luận trên thiết bị biên) là kỷ luật đưa một model có accuracy 90% chạy được ở 30 fps trên một thiết bị chỉ có 2 GB RAM. Mỗi điểm phần trăm accuracy đều bị đánh đổi bằng vài mili giây latency.

**Loại:** Learn + Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 4 Lesson 04 (Image Classification), Phase 10 Lesson 11 (Quantization)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Đo latency inference, peak memory, và throughput cho bất kỳ model PyTorch nào, và đọc được đánh đổi giữa FLOPs / params / latency
- Quantise (lượng tử hóa) một vision model xuống INT8 bằng post-training quantisation của PyTorch và xác minh accuracy loss < 1%
- Export sang ONNX và compile bằng ONNX Runtime hoặc TensorRT; nêu tên ba lỗi export thường gặp nhất và cách sửa
- Giải thích khi nào nên chọn MobileNetV3, EfficientNet-Lite, ConvNeXt-Tiny, hay MobileViT cho một ràng buộc edge cụ thể

## Vấn đề

Một vision model ở thời điểm training là một con quái vật floating-point. 100M params, 10 GFLOPs mỗi forward pass, 2 GB VRAM. Không cái nào trong số đó vừa được trên một chiếc điện thoại, một hệ thống infotainment trên xe hơi, một camera công nghiệp, hay một drone. Ship một vision system nghĩa là phải nhét cùng một tập prediction đó vào một budget nhỏ hơn 100 lần.

Có ba "núm vặn" đảm nhận phần lớn công việc: chọn model (một kiến trúc nhỏ hơn nhưng cùng công thức), quantisation (INT8 thay vì FP32), và inference runtime (ONNX Runtime, TensorRT, Core ML, TFLite). Vặn đúng ba núm này là khác biệt giữa một demo chỉ chạy được trên workstation và một sản phẩm ship được trên một module camera giá 30 đô.

Bài học này thiết lập kỷ luật đo lường trước tiên (bạn không thể tối ưu cái mà bạn không đo được), sau đó đi qua ba núm vặn kia. Mục tiêu không phải học hết mọi edge runtime, mà là biết những đòn bẩy nào tồn tại và cách xác minh mỗi đòn bẩy có thực sự làm đúng như bạn nghĩ hay không.

## Khái niệm

### Ba loại budget

```mermaid
flowchart LR
    M["Model"] --> LAT["Latency<br/>ms per image"]
    M --> MEM["Memory<br/>peak MB"]
    M --> PWR["Power<br/>mJ per inference"]

    LAT --> SHIP["Ship / no-ship<br/>decision"]
    MEM --> SHIP
    PWR --> SHIP

    style LAT fill:#fecaca,stroke:#dc2626
    style MEM fill:#fef3c7,stroke:#d97706
    style PWR fill:#dbeafe,stroke:#2563eb
```

- **Latency**: p50, p95, p99. Chỉ tính trung bình p50 sẽ che mất hành vi ở đuôi phân phối (tail behaviour), điều rất quan trọng với các hệ thống thời gian thực.
- **Peak memory**: mức tối đa mà thiết bị từng thấy, không phải mức trung bình ổn định. Quan trọng vì OOM (hết bộ nhớ) là lỗi chết trên các thiết bị embedded.
- **Power / năng lượng**: mili joule mỗi lần inference trên thiết bị chạy pin. Thường được xấp xỉ bằng CPU/GPU utilisation nhân với thời gian.

Một bảng gồm (model, latency, memory, accuracy) chính là thứ mà quyết định edge được đưa ra dựa trên. Mọi ô trong bảng đó phải được đo trên thiết bị mục tiêu, không phải trên workstation.

### Kỷ luật đo lường

Ba quy tắc mà mọi profile edge đều nên tuân theo:

1. **Warm up (khởi động)** model bằng 5-10 lần forward pass giả trước khi đo. Cache lạnh và JIT compilation sẽ cho ra những con số đầu tiên không đại diện.
2. **Đồng bộ hóa (synchronise)** các workload GPU bằng `torch.cuda.synchronize()` trước và sau đoạn được đo thời gian. Nếu không, bạn đang đo thời gian dispatch kernel, chứ không phải thời gian thực thi kernel.
3. **Cố định kích thước input** theo đúng độ phân giải production. Latency ở 224x224 không phải là latency ở 512x512.

### FLOPs như một chỉ số xấp xỉ

FLOPs (floating-point operations per inference, tức số phép toán dấu phẩy động mỗi lần inference) là một chỉ số xấp xỉ rẻ tiền và không phụ thuộc thiết bị cho latency. Hữu ích khi so sánh kiến trúc, nhưng lại gây hiểu nhầm khi dùng làm con số wall-clock tuyệt đối. Một model có nhiều hơn 10% FLOPs vẫn có thể nhanh hơn 2 lần trong thực tế vì nó dùng các op thân thiện với phần cứng (depthwise conv compile tốt, conv 7x7 lớn thì không).

Quy tắc: dùng FLOPs khi tìm kiếm kiến trúc (architecture search), dùng latency đo trên thiết bị khi ra quyết định triển khai.

### Quantisation trong một đoạn

Thay thế weight và activation FP32 bằng INT8. Kích thước model giảm 4 lần, băng thông bộ nhớ giảm 4 lần, compute giảm 2-4 lần trên phần cứng có INT8 kernel (mọi SoC di động hiện đại, mọi GPU NVIDIA có Tensor Core). Accuracy loss trên các tác vụ vision thường chỉ 0.1-1 điểm phần trăm với post-training static quantisation.

Các loại:

- **Dynamic** — quantise weight xuống INT8, activation vẫn tính ở FP. Dễ làm, tăng tốc nhỏ.
- **Static (post-training)** — quantise weight + calibrate (hiệu chỉnh) khoảng giá trị activation trên một tập calibration nhỏ. Nhanh hơn nhiều so với dynamic.
- **Quantisation-aware training (QAT)** — mô phỏng quantisation ngay trong lúc training để model học cách thích nghi với nó. Accuracy tốt nhất, nhưng cần dữ liệu có nhãn.

Với vision, post-training static quantisation mang lại 95% lợi ích chỉ với 5% công sức. Chỉ dùng QAT khi accuracy loss từ PTQ không thể chấp nhận được.

### Pruning và distillation

- **Pruning** — loại bỏ các weight không quan trọng (theo magnitude) hoặc các channel (structured pruning). Hiệu quả tốt trên các model bị overparameterise (dư thừa tham số); ít hữu ích hơn trên các kiến trúc vốn đã compact.
- **Distillation** — train một student nhỏ để bắt chước logit của một teacher lớn. Thường phục hồi được phần lớn accuracy đã mất khi thu nhỏ model. Là kỹ thuật chuẩn cho các edge model dùng trong production.

### Các inference runtime

- **PyTorch eager** — chậm, không dùng để deploy. Chỉ dùng cho phát triển.
- **TorchScript** — đã lỗi thời (legacy). Bị thay thế bởi `torch.compile` và ONNX export.
- **ONNX Runtime** — runtime trung lập. CPU, CUDA, CoreML, TensorRT, OpenVINO đều có ONNX provider. Bắt đầu từ đây.
- **TensorRT** — trình biên dịch của NVIDIA. Latency tốt nhất trên GPU NVIDIA (workstation và Jetson). Tích hợp được với ONNX Runtime hoặc chạy standalone.
- **Core ML** — runtime của Apple cho iOS/macOS. Cần file `.mlmodel` hoặc `.mlpackage`.
- **TFLite** — runtime của Google cho Android/ARM. Cần file `.tflite`.
- **OpenVINO** — runtime của Intel cho CPU/VPU. Cần file `.xml` + `.bin`.

Trong thực tế: export PyTorch -> ONNX -> chọn runtime phù hợp với thiết bị mục tiêu. ONNX chính là ngôn ngữ chung.

### Bảng chọn kiến trúc cho edge

| Budget | Model | Vì sao |
|--------|-------|-----|
| < 3M params | MobileNetV3-Small | Compile được ở mọi nơi, baseline tốt |
| 3-10M | EfficientNet-Lite-B0 | Accuracy trên mỗi param tốt nhất trên TFLite |
| 10-20M | ConvNeXt-Tiny | Accuracy trên mỗi param tốt nhất, thân thiện với CPU |
| 20-30M | MobileViT-S hoặc EfficientViT | Transformer với accuracy ngang ImageNet |
| 30-80M | Swin-V2-Tiny | Nếu stack hỗ trợ window attention |

Quantise tất cả các model này xuống INT8, trừ khi bạn có lý do cụ thể để không làm vậy.

```figure
cnn-param-count
```

## Xây dựng nó (Build It)

### Bước 1: Đo latency đúng cách

```python
import time
import torch

def measure_latency(model, input_shape, device="cpu", warmup=10, iters=50):
    model = model.to(device).eval()
    x = torch.randn(input_shape, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "p50_ms": times[len(times) // 2],
        "p95_ms": times[int(len(times) * 0.95)],
        "p99_ms": times[int(len(times) * 0.99)],
        "mean_ms": sum(times) / len(times),
    }
```

Warm up, đồng bộ hóa, dùng `time.perf_counter()`. Báo cáo percentile, không chỉ mean.

### Bước 2: Đếm số parameter và FLOP

```python
def parameter_count(model):
    return sum(p.numel() for p in model.parameters())

def flops_estimate(model, input_shape):
    """
    Rough FLOP count for a conv/linear-only model. For production use `fvcore` or `ptflops`.
    """
    total = 0
    def conv_hook(m, inp, out):
        nonlocal total
        c_out, c_in, kh, kw = m.weight.shape
        h, w = out.shape[-2:]
        total += 2 * c_in * c_out * kh * kw * h * w
    def linear_hook(m, inp, out):
        nonlocal total
        total += 2 * m.in_features * m.out_features
    hooks = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    model.eval()
    with torch.no_grad():
        model(torch.randn(input_shape))
    for h in hooks:
        h.remove()
    return total
```

Với các dự án thật, hãy dùng `fvcore.nn.FlopCountAnalysis` hoặc `ptflops`; chúng xử lý đúng mọi loại module.

### Bước 3: Post-training static quantisation

```python
def quantise_ptq(model, calibration_loader, backend="x86"):
    import torch.ao.quantization as tq
    model = model.eval().cpu()
    model.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(model, inplace=True)
    with torch.no_grad():
        for x, _ in calibration_loader:
            model(x)
    tq.convert(model, inplace=True)
    return model
```

Ba bước: cấu hình, prepare (chèn observer), calibrate với dữ liệu thật, convert (fuse + quantise). Yêu cầu model phải được fuse trước (`Conv -> BN -> ReLU` -> `ConvBnReLU`), việc này do `torch.ao.quantization.fuse_modules` đảm nhận.

### Bước 4: Export sang ONNX

```python
def export_onnx(model, sample_input, path="model.onnx"):
    model = model.eval()
    torch.onnx.export(
        model,
        sample_input,
        path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    return path
```

`opset_version=17` là lựa chọn mặc định an toàn năm 2026. `dynamic_axes` cho phép chạy model ONNX với batch size tùy ý.

### Bước 5: Benchmark và so sánh các phương án

```python
import torch.nn as nn
from torchvision.models import mobilenet_v3_small

def compare_regimes():
    model = mobilenet_v3_small(weights=None, num_classes=10)
    params = parameter_count(model)
    flops = flops_estimate(model, (1, 3, 224, 224))
    lat_fp32 = measure_latency(model, (1, 3, 224, 224), device="cpu")
    print(f"FP32 MobileNetV3-Small: {params:,} params  {flops/1e9:.2f} GFLOPs  "
          f"p50={lat_fp32['p50_ms']:.2f}ms  p95={lat_fp32['p95_ms']:.2f}ms")
```

Chạy cùng hàm này cho `resnet50`, `efficientnet_v2_s`, và `convnext_tiny`, bạn sẽ có bảng so sánh cần thiết cho một quyết định triển khai.

## Dùng nó (Use It)

Các production stack thường hội tụ về một trong ba hướng:

- **Web / serverless**: PyTorch -> ONNX -> ONNX Runtime (provider CPU hoặc CUDA). Dễ nhất, đủ tốt cho phần lớn trường hợp.
- **NVIDIA edge (Jetson, GPU server)**: PyTorch -> ONNX -> TensorRT. Latency tốt nhất, nhưng công sức kỹ thuật lớn nhất.
- **Mobile**: PyTorch -> ONNX -> Core ML (iOS) hoặc TFLite (Android). Quantise trước khi export.

Về đo lường, `torch-tb-profiler`, `nvprof` / `nsys`, và Instruments trên macOS cho ra breakdown theo từng layer. `benchmark_app` (OpenVINO) và `trtexec` (TensorRT) cho ra con số CLI độc lập.

## Sản phẩm bàn giao (Ship It)

Bài học này tạo ra:

- `outputs/prompt-edge-deployment-planner.md` — một prompt chọn backbone, chiến lược quantisation, và runtime dựa trên thiết bị mục tiêu và SLA latency.
- `outputs/skill-latency-profiler.md` — một skill viết ra một script benchmark latency hoàn chỉnh, có warmup, đồng bộ hóa, percentile, và theo dõi memory.

## Bài tập

1. **(Dễ)** Đo p50 latency cho `resnet18`, `mobilenet_v3_small`, `efficientnet_v2_s`, và `convnext_tiny` ở 224x224 trên CPU. Báo cáo bảng kết quả và xác định kiến trúc nào có accuracy-per-ms tốt nhất.
2. **(Trung bình)** Áp dụng post-training static quantisation cho `mobilenet_v3_small`. Báo cáo latency và accuracy loss của FP32 so với INT8 trên một tập con held-out của CIFAR-10 hoặc tương tự.
3. **(Khó)** Export `convnext_tiny` sang ONNX, chạy qua `onnxruntime` với `CPUExecutionProvider`, và so sánh latency với baseline PyTorch eager. Xác định layer đầu tiên mà ONNX Runtime nhanh hơn và giải thích tại sao.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Latency | "Nhanh cỡ nào" | Thời gian từ input đến output; percentile p50/p95/p99, không phải mean |
| FLOPs | "Kích thước model" | Số phép toán dấu phẩy động mỗi forward pass; chỉ số xấp xỉ thô cho chi phí compute |
| INT8 quantisation | "8-bit" | Thay weight/activation FP32 bằng số nguyên 8-bit; nhỏ hơn ~4 lần, nhanh hơn 2-4 lần |
| PTQ | "Post-training quantisation" | Quantise một model đã train mà không cần train lại; dễ làm, thường là đủ |
| QAT | "Quantisation-aware training" | Mô phỏng quantisation ngay trong lúc training; accuracy tốt nhất, cần dữ liệu có nhãn |
| ONNX | "Định dạng trung lập" | Định dạng trao đổi model được mọi inference runtime chính hỗ trợ |
| TensorRT | "Trình biên dịch của NVIDIA" | Compile ONNX thành một engine tối ưu cho GPU NVIDIA |
| Distillation | "Teacher -> student" | Train một model nhỏ để bắt chước logit của một model lớn; phục hồi phần lớn accuracy đã mất |

## Đọc thêm

- [EfficientNet (Tan & Le, 2019)](https://arxiv.org/abs/1905.11946) — compound scaling cho các kiến trúc hiệu quả
- [MobileNetV3 (Howard et al., 2019)](https://arxiv.org/abs/1905.02244) — kiến trúc mobile-first với h-swish và squeeze-excite
- [A Practical Guide to TensorRT Optimization (NVIDIA)](https://developer.nvidia.com/blog/accelerating-model-inference-with-tensorrt-tips-and-best-practices-for-pytorch-users/) — cách thực sự đạt được các con số throughput như trong paper
- [ONNX Runtime docs](https://onnxruntime.ai/docs/) — quantisation, tối ưu graph, chọn provider
