# SAM 3 & Open-Vocabulary Segmentation

> Đưa cho model một text prompt và một ảnh, model trả về mask cho mọi object khớp với prompt đó. SAM 3 đã gói gọn việc này thành một forward pass duy nhất.

**Loại:** Use + Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 4 Lesson 07 (U-Net), Phase 4 Lesson 08 (Mask R-CNN), Phase 4 Lesson 18 (CLIP)
**Thời gian:** ~60 phút

## Mục tiêu bài học

- Phân biệt SAM (chỉ nhận visual prompt), Grounded SAM / SAM 2 (detector + SAM), và SAM 3 (nhận text prompt trực tiếp thông qua Promptable Concept Segmentation)
- Giải thích kiến trúc SAM 3: shared backbone + image detector + memory-based video tracker + presence head + thiết kế detector-tracker tách rời (decoupled)
- Dùng tích hợp SAM 3 của Hugging Face `transformers` cho detection, segmentation theo text prompt, và video tracking
- Chọn giữa SAM 3, Grounded SAM 2, YOLO-World, và SAM-MI dựa trên độ trễ (latency), độ phức tạp của concept, và mục tiêu triển khai

## Vấn đề

SAM năm 2023 là một model chỉ nhận visual prompt: bạn click một điểm hoặc vẽ một box và nó trả về mask. Với yêu cầu "cho tôi tất cả những quả cam trong ảnh này", bạn cần một detector (Grounding DINO) để tạo box, rồi mới đưa cho SAM để segment từng cái. Grounded SAM biến việc này thành một pipeline, nhưng đó vẫn là một chuỗi (cascade) gồm hai model đóng băng (frozen), và lỗi tất yếu sẽ tích lũy dần qua từng bước.

SAM 3 (Meta, tháng 11/2025, ICLR 2026) đã gộp cả chuỗi đó lại. Nó nhận một cụm danh từ ngắn hoặc một image exemplar làm prompt, và trả về mọi mask khớp cùng instance ID trong một forward pass duy nhất. Đó chính là **Promptable Concept Segmentation (PCS)**. Kết hợp với bản cập nhật Object Multiplex tháng 3/2026 (SAM 3.1), model có thể track nhiều instance của cùng một concept xuyên suốt video một cách hiệu quả.

Bài học này nói về sự dịch chuyển mang tính cấu trúc mà điều này đại diện. Segmentation 2D, detection, và text-image grounding giờ đã hợp nhất thành một model. Câu hỏi khi làm production không còn là "tôi nên chain pipeline nào" mà là "model promptable nào xử lý được use case của tôi từ đầu đến cuối."

## Khái niệm

### Ba thế hệ

```mermaid
flowchart LR
    subgraph SAM1["SAM (2023)"]
        A1["Image + point/box prompt"] --> A2["ViT encoder"] --> A3["Mask decoder"]
        A3 --> A4["Mask for that prompt"]
    end
    subgraph GSAM2["Grounded SAM 2 (2024)"]
        B1["Text"] --> B2["Grounding DINO"] --> B3["Boxes"] --> B4["SAM 2"] --> B5["Masks + tracking"]
        B6["Image"] --> B2
        B6 --> B4
    end
    subgraph SAM3["SAM 3 (2025)"]
        C1["Text OR image exemplar"] --> C2["Shared backbone"]
        C3["Image"] --> C2
        C2 --> C4["Image detector + memory tracker<br/>+ presence head"]
        C4 --> C5["All matching masks<br/>+ instance IDs"]
    end

    style SAM1 fill:#e5e7eb,stroke:#6b7280
    style GSAM2 fill:#fef3c7,stroke:#d97706
    style SAM3 fill:#dcfce7,stroke:#16a34a
```

### Promptable Concept Segmentation

Một "concept prompt" là một cụm danh từ ngắn (`"yellow school bus"`, `"striped red umbrella"`, `"hand holding a mug"`) hoặc một image exemplar. Model trả về segmentation mask cho mọi instance trong ảnh khớp với concept đó, kèm theo một instance ID riêng cho mỗi kết quả khớp.

Điều này khác với SAM visual-prompt kiểu cũ ở ba điểm:

1. Không cần prompt cho từng instance riêng lẻ, chỉ một text prompt là trả về mọi kết quả khớp.
2. Open-vocabulary, tức concept có thể là bất cứ thứ gì mô tả được bằng ngôn ngữ tự nhiên.
3. Trả về nhiều instance cùng lúc thay vì một mask cho mỗi prompt.

### Các thành phần kiến trúc chính

- **Shared backbone** , một ViT duy nhất xử lý ảnh. Cả detector head lẫn memory-based tracker đều đọc dữ liệu từ backbone này.
- **Presence head** , dự đoán xem concept có xuất hiện trong ảnh hay không. Tách riêng câu hỏi "cái này có ở đây không?" khỏi câu hỏi "nó ở đâu?". Giúp giảm false positive với những concept không xuất hiện.
- **Decoupled detector-tracker** , detection ở cấp độ ảnh và tracking ở cấp độ video có head riêng biệt để không gây nhiễu lẫn nhau.
- **Memory bank** , lưu trữ feature theo từng instance qua các frame để phục vụ video tracking (cùng cơ chế mà SAM 2 đã dùng).

### Huấn luyện ở quy mô lớn

SAM 3 được huấn luyện trên **4 triệu concept duy nhất** được tạo ra bởi một data engine, hoạt động theo kiểu lặp đi lặp lại việc gán nhãn rồi sửa lỗi bằng kết hợp AI và con người review. Benchmark mới **SA-CO** chứa 270 nghìn concept duy nhất, lớn hơn 50 lần so với các benchmark trước đó. SAM 3 đạt 75-80% hiệu năng của con người trên SA-CO, và gấp đôi các hệ thống hiện có trên tác vụ image + video PCS.

### SAM 3.1 Object Multiplex

Bản cập nhật tháng 3/2026: **Object Multiplex** giới thiệu một cơ chế shared-memory để track đồng thời nhiều instance của cùng một concept. Trước đây, track N instance nghĩa là cần N memory bank riêng biệt. Multiplex gộp tất cả thành một shared memory duy nhất với query riêng cho từng instance. Kết quả: tốc độ tracking đa-object nhanh hơn đáng kể mà không đánh đổi độ chính xác.

### Grounded SAM vẫn còn giá trị ở đâu vào năm 2026

- Khi bạn cần đổi vào một detector open-vocabulary cụ thể (DINO-X, Florence-2).
- Khi license của SAM 3 (gated trên HF) là một rào cản.
- Khi bạn cần kiểm soát ngưỡng (threshold) của detector chi tiết hơn những gì SAM 3 cho phép.
- Cho công việc nghiên cứu / ablation trên thành phần detector.

Pipeline dạng module vẫn có chỗ đứng. Nhưng với phần lớn công việc production, SAM 3 là câu trả lời đơn giản hơn.

### YOLO-World so với SAM 3

- **YOLO-World** , chỉ là detector open-vocabulary (không có mask). Chạy real-time. Phù hợp nhất khi bạn cần box với fps cao.
- **SAM 3** , segmentation đầy đủ kèm tracking. Chậm hơn nhưng output phong phú hơn.

Cách chia trong production: YOLO-World cho các pipeline detection-only cần tốc độ (điều hướng robot, dashboard nhanh), SAM 3 cho bất cứ thứ gì cần mask hoặc tracking.

### Hiệu năng của SAM-MI

SAM-MI (2025-2026) giải quyết nút thắt cổ chai (bottleneck) ở decoder của SAM. Các ý tưởng chính:

- **Sparse point prompting** , dùng một vài điểm được chọn lọc kỹ thay vì prompt dày đặc; giảm 96% số lần gọi decoder.
- **Shallow mask aggregation** , gộp các dự đoán mask thô thành một mask sắc nét hơn.
- **Decoupled mask injection** , decoder nhận feature mask đã tính sẵn thay vì phải chạy lại.

Kết quả: nhanh hơn khoảng 1.6 lần so với Grounded-SAM trên các benchmark open-vocabulary.

### Định dạng output của ba model

Cả ba đều trả về cùng một cấu trúc chung (boxes + labels + scores + masks + IDs), điều này rất hữu ích, vì pipeline phía sau của bạn không cần rẽ nhánh logic tùy theo model nào đang chạy.

## Thực hành xây dựng

### Bước 1: Xây dựng prompt

Xây một helper chuyển câu nói của người dùng thành một danh sách các SAM 3 concept prompt. Đây là ranh giới giữa "những gì người dùng gõ" và "những gì model tiêu thụ".

```python
def split_concepts(sentence):
    """
    Heuristic splitter for multi-concept prompts.
    Returns list of short noun phrases.
    """
    for sep in [",", ";", "and", "or", "&"]:
        if sep in sentence:
            parts = [p.strip() for p in sentence.replace("and ", ",").split(",")]
            return [p for p in parts if p]
    return [sentence.strip()]

print(split_concepts("cats, dogs and balloons"))
```

SAM 3 chỉ nhận một concept mỗi forward pass; với query đa concept, bạn cần loop hoặc batch chúng lại.

### Bước 2: Các helper xử lý hậu kỳ (post-processing)

Chuyển output thô của SAM 3 thành một danh sách detection sạch, khớp với contract pipeline ở Phase 4 Lesson 16.

```python
from dataclasses import dataclass
from typing import List

@dataclass
class ConceptDetection:
    concept: str
    instance_id: int
    box: tuple          # (x1, y1, x2, y2)
    score: float
    mask_rle: str       # run-length encoded


def rle_encode(binary_mask):
    flat = binary_mask.flatten().astype("uint8")
    runs = []
    prev, count = flat[0], 0
    for v in flat:
        if v == prev:
            count += 1
        else:
            runs.append((int(prev), count))
            prev, count = v, 1
    runs.append((int(prev), count))
    return ";".join(f"{v}x{c}" for v, c in runs)
```

RLE giúp giữ payload response nhỏ gọn ngay cả khi có nhiều mask độ phân giải cao. Cùng định dạng này dùng được cho cả SAM 2, SAM 3, Grounded SAM 2.

### Bước 3: Một interface open-vocab segmentation thống nhất

Bọc bất kỳ backend nào bạn có (SAM 3, Grounded SAM 2, YOLO-World + SAM 2) đằng sau một method duy nhất. Code phía downstream của bạn không cần đổi khi backend đổi.

```python
from abc import ABC, abstractmethod
import numpy as np

class OpenVocabSeg(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray, concept: str) -> List[ConceptDetection]:
        ...


class StubOpenVocabSeg(OpenVocabSeg):
    """
    Deterministic stub used for pipeline testing when real models are not loaded.
    """
    def detect(self, image, concept):
        h, w = image.shape[:2]
        return [
            ConceptDetection(
                concept=concept,
                instance_id=0,
                box=(w * 0.2, h * 0.3, w * 0.5, h * 0.8),
                score=0.89,
                mask_rle="0x100;1x50;0x200",
            ),
            ConceptDetection(
                concept=concept,
                instance_id=1,
                box=(w * 0.55, h * 0.25, w * 0.85, h * 0.75),
                score=0.74,
                mask_rle="0x80;1x40;0x220",
            ),
        ]
```

Subclass thật `SAM3OpenVocabSeg` sẽ bọc `transformers.Sam3Model` và `Sam3Processor`.

### Bước 4: Cách dùng SAM 3 với Hugging Face (tham khảo)

Với model thật, tích hợp `transformers`:

```python
from transformers import Sam3Processor, Sam3Model
import torch

processor = Sam3Processor.from_pretrained("facebook/sam3")
model = Sam3Model.from_pretrained("facebook/sam3").eval()

inputs = processor(images=pil_image, return_tensors="pt")
inputs = processor.set_text_prompt(inputs, "yellow school bus")

with torch.no_grad():
    outputs = model(**inputs)

masks = processor.post_process_masks(
    outputs.masks, inputs.original_sizes, inputs.reshaped_input_sizes
)
boxes = outputs.boxes
scores = outputs.scores
```

Một prompt, mọi kết quả khớp được trả về trong một lần gọi duy nhất.

### Bước 5: Đo xem Grounded SAM 2 đã "cho không" bạn những gì

Một phép benchmark trung thực: điều gì xảy ra khi bạn thay Grounded SAM 2 bằng SAM 3 trong một pipeline thực tế?

- Latency: SAM 3 tiết kiệm được một forward pass (không cần detector riêng) nhưng bản thân model lại nặng hơn; nhìn chung là trung tính hoặc nhanh hơn một chút.
- Độ chính xác: SAM 3 tốt hơn đáng kể trên các concept hiếm hoặc phức hợp ("striped red umbrella"). Tương đương trên các concept đơn từ phổ biến.
- Tính linh hoạt: Grounded SAM 2 cho phép bạn đổi detector (DINO-X, Florence-2, Grounding DINO 1.5); SAM 3 thì nguyên khối (monolithic).

Kết luận: SAM 3 là lựa chọn mặc định cho open-vocab segmentation năm 2026. Grounded SAM 2 vẫn là câu trả lời đúng khi bạn cần linh hoạt về detector hoặc điều khoản license khác.

## Ứng dụng thực tế

Các pattern triển khai production:

- **Gán nhãn real-time (real-time annotation)** , SAM 3 kết hợp tính năng label-as-text-prompt của CVAT. Người gán nhãn chọn tên nhãn; SAM 3 gán nhãn trước cho mọi instance khớp. Sau đó review và sửa lại.
- **Phân tích video (video analytics)** , SAM 3.1 Object Multiplex cho tracking đa-object; đưa các frame vào memory-based tracker.
- **Robotics** , SAM 3 cho thao tác open-vocab ("nhặt cái cốc đỏ lên"); chạy như một primitive lập kế hoạch.
- **Ảnh y tế (medical imaging)** , SAM 3 fine-tune trên các concept y tế; cần xin quyền truy cập trên HF.

Ultralytics bọc SAM 3 trong package Python của họ:

```python
from ultralytics import SAM

model = SAM("sam3.pt")
results = model(image_path, prompts="yellow school bus")
```

Cùng interface như YOLO và SAM 2.

## Sản phẩm đầu ra

Bài học này tạo ra:

- `outputs/prompt-open-vocab-stack-picker.md` , một prompt giúp chọn giữa SAM 3 / Grounded SAM 2 / YOLO-World / SAM-MI dựa trên latency, độ phức tạp của concept, và license.
- `outputs/skill-concept-prompt-designer.md` , một skill chuyển câu nói của người dùng thành các SAM 3 concept prompt hoàn chỉnh (tách câu, xử lý mơ hồ, fallback).

## Bài tập

1. **(Dễ)** Chạy SAM 3 trên 10 ảnh với concept prompt bạn tự chọn. So sánh với SAM 2 + Grounding DINO 1.5 trên cùng bộ ảnh đó. Báo cáo model nào bỏ sót concept nào.
2. **(Trung bình)** Xây một UI kiểu "click để giữ / click để loại" trên nền SAM 3: một text prompt trả về các instance ứng viên; người dùng click chọn cái nào được tính là positive. Xuất bộ concept cuối cùng dưới dạng JSON.
3. **(Khó)** Fine-tune SAM 3 trên một bộ concept tùy chỉnh (ví dụ 5 loại linh kiện điện tử) với 20 ảnh đã gán nhãn cho mỗi loại. So sánh với SAM 3 zero-shot trên cùng test set; đo mức cải thiện mask IoU.

## Thuật ngữ chính

| Thuật ngữ | Mọi người hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Open-vocabulary segmentation | "Segment theo text" | Tạo mask cho các object được mô tả bằng ngôn ngữ tự nhiên, không phải theo một tập nhãn cố định |
| PCS | "Promptable Concept Segmentation" | Tác vụ cốt lõi của SAM 3, cho một cụm danh từ hoặc image exemplar, segment mọi instance khớp |
| Concept prompt | "Chính là text input" | Cụm danh từ ngắn hoặc image exemplar; không phải một câu đầy đủ |
| Presence head | "Nó có ở đây không?" | Module của SAM 3 quyết định concept có tồn tại trong ảnh hay không trước khi định vị |
| SA-CO | "Benchmark của SAM 3" | Benchmark open-vocabulary segmentation với 270 nghìn concept; lớn hơn 50 lần các benchmark open-vocab trước đó |
| Object Multiplex | "Bản cập nhật SAM 3.1" | Cơ chế tracking đa-object dùng shared-memory; tracking đồng thời nhiều instance với tốc độ nhanh |
| Grounded SAM 2 | "Pipeline dạng module" | Chuỗi detector + SAM 2; vẫn còn liên quan khi việc đổi detector là quan trọng |
| SAM-MI | "Biến thể SAM hiệu quả" | Mask Injection giúp tăng tốc 1.6 lần so với Grounded-SAM |

## Đọc thêm

- [SAM 3: Segment Anything with Concepts (arXiv 2511.16719)](https://arxiv.org/abs/2511.16719)
- [SAM 3.1 Object Multiplex (Meta AI, March 2026)](https://ai.meta.com/blog/segment-anything-model-3/)
- [SAM 3 model page on Hugging Face](https://huggingface.co/facebook/sam3)
- [Grounded SAM 2 tutorial (PyImageSearch)](https://pyimagesearch.com/2026/01/19/grounded-sam-2-from-open-set-detection-to-segmentation-and-tracking/)
- [Ultralytics SAM 3 docs](https://docs.ultralytics.com/models/sam-3/)
- [SAM3-I: Instruction-aware SAM (arXiv 2512.04585)](https://arxiv.org/abs/2512.04585)
