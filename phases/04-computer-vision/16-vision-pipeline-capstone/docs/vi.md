# Xây dựng Vision Pipeline hoàn chỉnh, Capstone

> Một hệ thống vision trong production là một chuỗi các model và rule được nối với nhau bằng data contract. Các mảnh ghép đã có sẵn trong phase này rồi, capstone chỉ là nối chúng lại thành một pipeline end-to-end.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 4 Lesson 01-15
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Thiết kế một production vision pipeline có khả năng detect object, classify chúng, và emit JSON có cấu trúc, với mọi failure path đều được xử lý
- Ghép một detector (Mask R-CNN hoặc YOLO), một classifier (ConvNeXt-Tiny), và một data contract (Pydantic) vào chung một service
- Benchmark toàn bộ pipeline end-to-end và xác định bottleneck đầu tiên (thường là preprocessing, sau đó tới detector)
- Ship một FastAPI service tối giản, nhận một image upload, chạy pipeline, và trả về detection kèm classification

## Vấn đề

Các vision model riêng lẻ thì hữu ích, nhưng vision product lại là những chuỗi model nối tiếp nhau. Một retail shelf audit là một detector cộng với một product classifier cộng với một price-OCR pipeline. Autonomous driving là một 2D detector cộng một 3D detector cộng một segmenter cộng một tracker cộng một planner. Một medical pre-screen là một segmenter cộng một region classifier cộng một UI cho clinician.

Nối các chuỗi đó lại chính là phần phân biệt giữa một ML prototype và một sản phẩm thực. Mỗi interface giữa các model là một chỗ mới có thể phát sinh bug. Mỗi coordinate transform, mỗi normalisation, mỗi mask resize đều là một ứng viên tiềm năng cho silent failure. Một pipeline chỉ mạnh bằng cái interface yếu nhất của nó.

Capstone này dựng lên pipeline khả dụng tối thiểu: detection cộng classification cộng structured output cộng một serving layer. Mọi thứ khác trong Phase 4 đều có thể lắp vào khung sườn này: thay Mask R-CNN bằng YOLOv8, thêm một OCR head, thêm một segmentation branch, thêm một tracker. Kiến trúc thì ổn định, còn các mảnh ghép thì có thể cắm rút tùy ý.

## Khái niệm

### Pipeline

```mermaid
flowchart LR
    REQ["HTTP request<br/>+ image bytes"] --> LOAD["Decode<br/>+ preprocess"]
    LOAD --> DET["Detector<br/>(YOLO / Mask R-CNN)"]
    DET --> CROP["Crop + resize<br/>each detection"]
    CROP --> CLS["Classifier<br/>(ConvNeXt-Tiny)"]
    CLS --> AGG["Aggregate<br/>detections + classes"]
    AGG --> SCHEMA["Pydantic<br/>validation"]
    SCHEMA --> RESP["JSON response"]

    REQ -.->|error| RESP

    style DET fill:#fef3c7,stroke:#d97706
    style CLS fill:#dbeafe,stroke:#2563eb
    style SCHEMA fill:#dcfce7,stroke:#16a34a
```

Bảy stage. Hai stage model là tốn kém nhất, còn năm stage còn lại mới chính là nơi bug sinh sống.

### Data contract với Pydantic

Mỗi ranh giới giữa các model được biến thành một typed object. Điều này biến các silent failure thành các failure ồn ào, dễ phát hiện.

```
Detection(
    box: tuple[float, float, float, float],   # (x1, y1, x2, y2), absolute pixels
    score: float,                              # [0, 1]
    class_id: int,                             # from detector's label map
    mask: Optional[list[list[int]]],           # RLE-encoded if present
)

PipelineResult(
    image_id: str,
    detections: list[Detection],
    classifications: list[Classification],
    inference_ms: float,
)
```

Khi một detector trả về box theo dạng `(cx, cy, w, h)` thay vì `(x1, y1, x2, y2)`, việc validation của Pydantic sẽ fail ngay tại ranh giới, và bạn phát hiện ra ngay lập tức thay vì phải debug một crop ở downstream cứ lặng lẽ trả về vùng rỗng.

### Latency đi đâu

Có ba sự thật đúng trong gần như mọi vision pipeline:

1. **Preprocessing thường là khối tốn thời gian lớn nhất.** Decode JPEG, chuyển đổi colour space, resize, những việc này chạy trên CPU và rất dễ bị bỏ quên.
2. **Detector chiếm phần lớn thời gian GPU.** 70-90% thời gian GPU nằm ở forward pass của detection.
3. **Postprocessing (NMS, RLE encode/decode) rẻ trên GPU nhưng đắt trên CPU.** Luôn profile trên đúng target thực tế.

Biết được sự phân bố này là thứ biến việc optimisation thành một danh sách ưu tiên rõ ràng.

### Các kiểu failure

- **Detection rỗng**, trả về list rỗng, không được crash. Ghi log lại.
- **Box vượt biên (out-of-bounds)**, clamp về đúng kích thước ảnh trước khi crop.
- **Crop quá nhỏ**, bỏ qua classification cho các box nhỏ hơn input tối thiểu của classifier.
- **File upload bị hỏng**, trả về response 400 với error code cụ thể, không phải 500.
- **Model load thất bại**, fail ngay tại thời điểm service khởi động, không phải ở request đầu tiên.

Một pipeline production xử lý từng trường hợp này mà không dùng `try/except` chung chung để che giấu failure. Mỗi failure đều có một named code và một response tương ứng.

### Batching

Một production service phục vụ nhiều client cùng lúc. Batching detection và classification qua nhiều request giúp nhân throughput lên nhiều lần. Đánh đổi: thêm latency vì phải chờ batch đầy. Cách làm điển hình: gom request trong tối đa 20ms, batch chúng lại, xử lý, rồi phân phối kết quả về từng request. `torchserve` và `triton` làm việc này sẵn có, còn các service nhỏ với load dự đoán được thì tự viết một micro-batcher riêng.

## Thực hành

### Bước 1: Data contract

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Tuple

class Detection(BaseModel):
    box: Tuple[float, float, float, float]
    score: float = Field(ge=0, le=1)
    class_id: int = Field(ge=0)
    mask_rle: Optional[str] = None


class Classification(BaseModel):
    detection_index: int
    class_id: int
    class_name: str
    score: float = Field(ge=0, le=1)


class PipelineResult(BaseModel):
    image_id: str
    detections: List[Detection]
    classifications: List[Classification]
    inference_ms: float
```

Năm giây viết code này tiết kiệm được cả tiếng đồng hồ debug trên bất kỳ pipeline nghiêm túc nào.

### Bước 2: Một class Pipeline tối giản

```python
import time
import numpy as np
import torch
from PIL import Image

class VisionPipeline:
    def __init__(self, detector, classifier, class_names,
                 device="cpu", min_crop=32):
        self.detector = detector.to(device).eval()
        self.classifier = classifier.to(device).eval()
        self.class_names = class_names
        self.device = device
        self.min_crop = min_crop

    def preprocess(self, image):
        """
        image: PIL.Image or np.ndarray (H, W, 3) uint8
        returns: CHW float tensor on device
        """
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return tensor.to(self.device)

    @torch.no_grad()
    def detect(self, image_tensor):
        return self.detector([image_tensor])[0]

    @torch.no_grad()
    def classify(self, crops):
        if len(crops) == 0:
            return []
        batch = torch.stack(crops).to(self.device)
        logits = self.classifier(batch)
        probs = logits.softmax(-1)
        scores, cls = probs.max(-1)
        return list(zip(cls.tolist(), scores.tolist()))

    def run(self, image, image_id="anonymous"):
        t0 = time.perf_counter()
        tensor = self.preprocess(image)
        det = self.detect(tensor)

        crops = []
        detections = []
        valid_indices = []
        for i, (box, score, cls) in enumerate(zip(det["boxes"], det["scores"], det["labels"])):
            x1, y1, x2, y2 = [max(0, int(b)) for b in box.tolist()]
            x2 = min(x2, tensor.shape[-1])
            y2 = min(y2, tensor.shape[-2])
            detections.append(Detection(
                box=(x1, y1, x2, y2),
                score=float(score),
                class_id=int(cls),
            ))
            if (x2 - x1) < self.min_crop or (y2 - y1) < self.min_crop:
                continue
            crop = tensor[:, y1:y2, x1:x2]
            crop = torch.nn.functional.interpolate(
                crop.unsqueeze(0),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )[0]
            crops.append(crop)
            valid_indices.append(i)

        class_preds = self.classify(crops)

        classifications = []
        for valid_idx, (cls_id, cls_score) in zip(valid_indices, class_preds):
            classifications.append(Classification(
                detection_index=valid_idx,
                class_id=int(cls_id),
                class_name=self.class_names[cls_id],
                score=float(cls_score),
            ))

        return PipelineResult(
            image_id=image_id,
            detections=detections,
            classifications=classifications,
            inference_ms=(time.perf_counter() - t0) * 1000,
        )
```

Mọi interface đều được typed. Mọi failure path đều có một quyết định xử lý cụ thể.

### Bước 3: Ghép một detector và một classifier

```python
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models import convnext_tiny

# Use ImageNet-pretrained weights for a realistic pipeline without training
detector = maskrcnn_resnet50_fpn_v2(weights="DEFAULT")
classifier = convnext_tiny(weights="DEFAULT")
class_names = [f"imagenet_class_{i}" for i in range(1000)]

pipe = VisionPipeline(detector, classifier, class_names)

# Smoke test with a synthetic image
test_image = (np.random.rand(400, 600, 3) * 255).astype(np.uint8)
result = pipe.run(test_image, image_id="demo")
print(result.model_dump_json(indent=2)[:500])
```

### Bước 4: FastAPI service

```python
from fastapi import FastAPI, UploadFile, HTTPException
from io import BytesIO

app = FastAPI()
pipe = None  # initialised on startup

@app.on_event("startup")
def load():
    global pipe
    detector = maskrcnn_resnet50_fpn_v2(weights="DEFAULT").eval()
    classifier = convnext_tiny(weights="DEFAULT").eval()
    pipe = VisionPipeline(detector, classifier, class_names=[f"c{i}" for i in range(1000)])

@app.post("/detect")
async def detect_endpoint(file: UploadFile):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="unsupported image type")
    data = await file.read()
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="cannot decode image")
    result = pipe.run(img, image_id=file.filename or "upload")
    return result.model_dump()
```

Chạy bằng `uvicorn main:app --host 0.0.0.0 --port 8000`. Test bằng `curl -F 'file=@dog.jpg' http://localhost:8000/detect`.

### Bước 5: Benchmark pipeline

```python
import time

def benchmark(pipe, num_runs=20, image_size=(400, 600)):
    img = (np.random.rand(*image_size, 3) * 255).astype(np.uint8)
    pipe.run(img)  # warm up

    stages = {"preprocess": [], "detect": [], "classify": [], "total": []}
    for _ in range(num_runs):
        t0 = time.perf_counter()
        tensor = pipe.preprocess(img)
        t1 = time.perf_counter()
        det = pipe.detect(tensor)
        t2 = time.perf_counter()
        crops = []
        for box in det["boxes"]:
            x1, y1, x2, y2 = [max(0, int(b)) for b in box.tolist()]
            x2 = min(x2, tensor.shape[-1])
            y2 = min(y2, tensor.shape[-2])
            if (x2 - x1) >= pipe.min_crop and (y2 - y1) >= pipe.min_crop:
                crop = tensor[:, y1:y2, x1:x2]
                crop = torch.nn.functional.interpolate(
                    crop.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
                )[0]
                crops.append(crop)
        pipe.classify(crops)
        t3 = time.perf_counter()
        stages["preprocess"].append((t1 - t0) * 1000)
        stages["detect"].append((t2 - t1) * 1000)
        stages["classify"].append((t3 - t2) * 1000)
        stages["total"].append((t3 - t0) * 1000)

    for stage, times in stages.items():
        times.sort()
        print(f"{stage:12s}  p50={times[len(times)//2]:7.1f} ms  p95={times[int(len(times)*0.95)]:7.1f} ms")
```

Output điển hình trên CPU: preprocess ~3 ms, detect 300-500 ms, classify 20-40 ms, tổng 350-550 ms. Trên GPU, detect chỉ còn 20-40 ms và lúc này preprocess cộng classify bắt đầu chiếm tỷ trọng đáng kể hơn.

## Ứng dụng

Các production template thường hội tụ về cùng một cấu trúc, cộng thêm:

- **Model versioning**, luôn log tên model và hash của weights trong response.
- **Per-request trace ID**, log timing của từng stage cho từng request để có thể đối chiếu response chậm với stage nào gây ra.
- **Fallback path**, nếu classifier timeout, trả về detection mà không kèm classification thay vì fail toàn bộ request.
- **Safety filter**, filter NSFW / PII chạy sau classification, trước khi response rời khỏi service.
- **Batch endpoint**, một `/detect_batch` nhận vào danh sách image URL để xử lý hàng loạt.

Để serving trong production, `torchserve`, `Triton Inference Server`, và `BentoML` xử lý sẵn batching, versioning, metrics, và health check. Chạy `FastAPI` trực tiếp thì phù hợp cho prototype và sản phẩm quy mô nhỏ.

## Sản phẩm cần nộp

Bài học này tạo ra:

- `outputs/prompt-vision-service-shape-reviewer.md`, một prompt review code của một vision service để tìm vi phạm về contract/response shape và chỉ ra bug gây lỗi đầu tiên.
- `outputs/skill-pipeline-budget-planner.md`, một skill, cho trước target latency và throughput, gán một time budget cho từng stage của pipeline và cảnh báo stage nào sẽ vượt budget trước tiên.

## Bài tập

1. **(Dễ)** Chạy pipeline trên 10 ảnh từ bất kỳ open dataset nào. Báo cáo thời gian trung bình cho từng stage và phân bố số lượng detection trên mỗi ảnh.
2. **(Trung bình)** Thêm một trường mask output vào `Detection` và encode nó dưới dạng RLE. Kiểm tra JSON vẫn nằm dưới 1MB kể cả với ảnh có 10 object.
3. **(Khó)** Thêm một micro-batcher đặt trước classifier: gom crop trong tối đa 10 ms, classify tất cả trong một lần gọi GPU, rồi trả kết quả về từng request. Đo mức tăng throughput ở 5 request đồng thời mỗi giây và lượng latency bị cộng thêm.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Nó thực sự nghĩa là gì |
|------|----------------|----------------------|
| Pipeline | "The system" | Một chuỗi có thứ tự gồm các bước preprocessing, inference, và postprocessing, với một typed interface giữa mỗi cặp bước |
| Data contract | "The schema" | Định nghĩa Pydantic / dataclass mà input và output của mọi stage đều phải tuân theo; bắt lỗi tích hợp ngay tại ranh giới |
| Preprocessing | "Before the model" | Decode, chuyển đổi colour, resize, normalise; thường là điểm tốn CPU time lớn nhất |
| Postprocessing | "After the model" | NMS, resize mask, threshold, RLE encode; rẻ trên GPU, đắt trên CPU |
| Microbatcher | "Collect then forward" | Bộ tổng hợp chờ một khoảng thời gian cố định để gom nhiều request, rồi chạy một forward pass theo batch duy nhất |
| Trace ID | "Request id" | Định danh riêng cho từng request, được log ở mọi stage để có thể trace end-to-end các request chậm |
| Failure code | "Named error" | Error code riêng cho từng loại failure thay vì một mã 500 chung chung; cho phép client thực hiện retry logic |
| Health check | "Readiness probe" | Endpoint rẻ, báo cáo service có sẵn sàng trả lời hay không; load balancer dựa vào đây |

## Đọc thêm

- [Full Stack Deep Learning, Deploying Models](https://fullstackdeeplearning.com/course/2022/lecture-5-deployment/), tổng quan kinh điển về triển khai ML trong production
- [BentoML docs](https://docs.bentoml.com), serving framework có batching, versioning, và metrics
- [torchserve docs](https://pytorch.org/serve/), thư viện serving chính thức của PyTorch
- [NVIDIA Triton Inference Server](https://developer.nvidia.com/triton-inference-server), serving throughput cao với batching và hỗ trợ multi-model
