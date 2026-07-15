# Open-Vocabulary Vision - CLIP

> Huấn luyện một image encoder và một text encoder cùng nhau sao cho các cặp (image, caption) khớp nhau rơi vào cùng một điểm trong một không gian chung. Đó chính là toàn bộ bí quyết.

**Loại:** Build + Use
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 4 Lesson 14 (ViT), Phase 4 Lesson 17 (Self-Supervised)
**Thời gian:** ~45 phút

## Learning Objectives

- Giải thích kiến trúc two-tower của CLIP và contrastive training objective của nó
- Sử dụng một CLIP (hoặc SigLIP) đã pretrained để làm zero-shot classification mà không cần bất kỳ training riêng cho task nào
- Triển khai zero-shot classification từ đầu: encode các class prompt, tính cosine similarity, lấy argmax
- Phân biệt CLIP, SigLIP, OpenCLIP, và các model LLaVA/LLaMA-vision, mỗi loại dùng để làm gì vào năm 2026

## The Problem

Các classifier truyền thống là closed-vocabulary: một model ImageNet 1000 class chỉ có thể dự đoán 1000 nhãn. Mỗi category mới đều đòi hỏi dữ liệu đã gán nhãn và một head phải được huấn luyện lại.

CLIP (Radford và cộng sự, OpenAI 2021) cho thấy rằng việc huấn luyện trên 400 triệu cặp (image, caption) thu thập từ web tạo ra một model có thể phân loại vào bất kỳ tập category nào tại thời điểm inference, chỉ cần được mô tả thuần túy bằng ngôn ngữ tự nhiên. Bạn thêm một class mới đơn giản bằng cách viết một câu.

Khả năng đó, zero-shot transfer, chính là lý do mọi hệ thống vision hiện đại đều bắt đầu từ một checkpoint thuộc họ CLIP. Detection (Grounding DINO, OWL-ViT), segmentation (CLIPSeg, SAM), retrieval, content moderation, VLM, và text-to-image generation đều được xây dựng dựa trên joint embedding kiểu CLIP.

## The Concept

### Two towers

```mermaid
flowchart LR
    IMG["Image"] --> IENC["Image encoder<br/>(ViT-L/14)"] --> IEMB["Image embedding<br/>(1024,)"]
    TXT["Caption"] --> TENC["Text encoder<br/>(transformer)"] --> TEMB["Text embedding<br/>(1024,)"]
    IEMB --> SIM["Cosine similarity"]
    TEMB --> SIM

    style IENC fill:#dbeafe,stroke:#2563eb
    style TENC fill:#fef3c7,stroke:#d97706
    style SIM fill:#dcfce7,stroke:#16a34a
```

Cả hai encoder đều kết thúc bằng một linear projection về cùng một embedding dimension (512 với CLIP-B/32, 1024 với CLIP-L/14). L2-normalise rồi tính cosine similarity.

### The objective

Với một batch gồm N cặp (image, caption), ta xây dựng một similarity matrix kích thước NxN. Huấn luyện cả hai encoder sao cho đường chéo (các cặp khớp nhau) có similarity cao, còn các phần tử ngoài đường chéo (không khớp) có similarity thấp.

```
sim_matrix = image_embeddings @ text_embeddings.T / tau

loss_i2t = cross_entropy(sim_matrix,       targets=arange(N))
loss_t2i = cross_entropy(sim_matrix.T,     targets=arange(N))
loss = (loss_i2t + loss_t2i) / 2
```

Đối xứng vì cả image-to-text lẫn text-to-image retrieval đều cần hoạt động tốt. `tau` (temperature) thường được học như một scalar parameter, khởi tạo ở giá trị 0.07.

### SigLIP: một loss tốt hơn

SigLIP (Zhai và cộng sự, 2023) thay softmax bằng sigmoid tính theo từng cặp (per-pair):

```
loss = mean over pairs of log(1 + exp(-y_ij * sim_ij))
y_ij = +1 if matching, -1 otherwise
```

Loss tính theo từng cặp loại bỏ bước normalisation ở mức batch mà CLIP yêu cầu. SigLIP huấn luyện tốt hơn với batch size nhỏ và đạt ngang bằng hoặc vượt CLIP khi cùng một lượng dữ liệu.

### Zero-shot classification

Với một CLIP đã huấn luyện xong:

1. Với mỗi class, soạn một prompt: "a photo of a {class}".
2. Encode tất cả class prompt bằng text encoder -> `T` shape (C, d).
3. Encode ảnh test -> `I` shape (1, d).
4. Similarity = `I @ T.T` shape (1, C).
5. Argmax -> class dự đoán.

Prompt engineering có ý nghĩa quan trọng. OpenAI đã công bố 80 prompt template cho ImageNet ("a photo of a {}", "a blurry photo of a {}", "a sketch of a {}", ...). Lấy trung bình embedding của tất cả template cho mỗi class sẽ giúp tăng thêm 1-3% top-1 accuracy.

### CLIP-style model được dùng ở đâu vào năm 2026

- **Zero-shot classification**, dùng trực tiếp.
- **Image retrieval**, encode toàn bộ ảnh một lần, embed query lúc inference.
- **Text-conditioned detection**, Grounding DINO, OWL-ViT bọc một CLIP text tower quanh một detector.
- **Text-conditioned segmentation**, CLIPSeg; SAM dùng input dạng text-prompt thông qua CLIP.
- **VLM**, LLaVA, Qwen-VL, InternVL nối một vision encoder thuộc họ CLIP vào một LLM.
- **Text-to-image gen**, Stable Diffusion, DALL-E 3 condition trên CLIP text embedding.

Một khi đã có một shared embedding space, mọi task vision+language đều trở thành một phép tính khoảng cách.

## Build It

### Step 1: Một two-tower model tí hon

CLIP thật sự là ViT + transformer. Trong bài học này, hai tower chỉ là các MLP nhỏ áp lên các feature đã trích xuất sẵn, để training signal có thể quan sát được trên CPU.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTower(nn.Module):
    def __init__(self, img_in=128, txt_in=64, emb=64):
        super().__init__()
        self.image_proj = nn.Sequential(nn.Linear(img_in, 128), nn.ReLU(), nn.Linear(128, emb))
        self.text_proj = nn.Sequential(nn.Linear(txt_in, 128), nn.ReLU(), nn.Linear(128, emb))
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)  # ln(1/0.07)

    def forward(self, img_feats, txt_feats):
        i = F.normalize(self.image_proj(img_feats), dim=-1)
        t = F.normalize(self.text_proj(txt_feats), dim=-1)
        return i, t, self.logit_scale.exp()
```

Hai projection, output cùng chiều (shared-dim), temperature được học. Cùng shape với CLIP API thật.

### Step 2: Contrastive loss

```python
def clip_loss(image_emb, text_emb, logit_scale):
    N = image_emb.size(0)
    sim = logit_scale * image_emb @ text_emb.T
    targets = torch.arange(N, device=sim.device)
    l_i = F.cross_entropy(sim, targets)
    l_t = F.cross_entropy(sim.T, targets)
    return (l_i + l_t) / 2
```

Đối xứng. logit_scale càng cao thì softmax càng sắc (sharper), model càng tự tin hơn nhưng cũng có nguy cơ mất ổn định.

### Step 3: Zero-shot classifier

```python
@torch.no_grad()
def zero_shot_classify(model, image_feats, class_text_feats, class_names):
    """
    image_feats:      (N, img_in)
    class_text_feats: (C, txt_in)   one averaged embedding per class
    """
    i = F.normalize(model.image_proj(image_feats), dim=-1)
    t = F.normalize(model.text_proj(class_text_feats), dim=-1)
    sim = i @ t.T
    pred = sim.argmax(dim=-1)
    return [class_names[p] for p in pred.tolist()]
```

Mỗi bước một dòng. Đây chính xác là quy trình zero-shot được dùng với một checkpoint CLIP production.

### Step 4: Sanity check

```python
torch.manual_seed(0)
model = TwoTower()

img = torch.randn(8, 128)
txt = torch.randn(8, 64)
i, t, scale = model(img, txt)
loss = clip_loss(i, t, scale)
print(f"batch size: {i.size(0)}   loss: {loss.item():.3f}")
```

Loss nên gần với `log(N) = log(8) = 2.08` đối với một model khởi tạo ngẫu nhiên, đây là target của symmetric cross-entropy khi chưa học được cấu trúc nào cả.

## Use It

OpenCLIP là lựa chọn mặc định của cộng đồng vào năm 2026:

```python
import open_clip
import torch
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")

image = preprocess(Image.open("dog.jpg")).unsqueeze(0)
text = tokenizer(["a photo of a dog", "a photo of a cat", "a photo of a car"])

with torch.no_grad():
    image_features = model.encode_image(image)
    text_features = model.encode_text(text)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)

print(probs)
```

SigLIP mới hơn, huấn luyện tốt hơn ở quy mô nhỏ, và được ưu tiên cho các dự án mới: `google/siglip-base-patch16-224`. Hugging Face cung cấp cả hai.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-zero-shot-class-picker.md`, một prompt thiết kế các class template cho zero-shot CLIP dựa trên một danh sách class và một domain cho trước.
- `outputs/skill-image-text-retriever.md`, một skill xây dựng một image embedding index với bất kỳ checkpoint CLIP nào, hỗ trợ query-by-text và query-by-image.

## Exercises

1. **(Dễ)** Dùng một OpenCLIP ViT-B/32 đã pretrained để làm zero-shot classification trên CIFAR-10 với bộ 80 prompt template. Báo cáo top-1 accuracy; con số này nên rơi vào khoảng 85-90%.
2. **(Trung bình)** So sánh single-template ("a photo of a {}") với embedding trung bình của 80 template trên cùng task CIFAR-10. Định lượng khoảng chênh lệch và giải thích vì sao các template lại giúp ích.
3. **(Khó)** Xây dựng một zero-shot image retrieval index: embed 1.000 ảnh bằng CLIP, xây một FAISS index, rồi query bằng một mô tả ngôn ngữ tự nhiên. Báo cáo retrieval recall@5 cho 20 query held-out mà bạn tự viết tay.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Two-tower | "Dual encoder" | Hai encoder riêng biệt cho image và text, cùng kết thúc ở một projection head có chiều chung |
| Zero-shot | "No task-specific training" | Phân loại vào các class chỉ được mô tả bằng text tại thời điểm inference; không hề đụng đến nhãn nào |
| Temperature / logit_scale | "tau" | Một scalar được học, dùng để scale similarity matrix trước khi đưa vào softmax |
| Prompt template | "A photo of a {}" | Một khung câu ngôn ngữ tự nhiên bọc quanh tên class; lấy trung bình nhiều template giúp tăng zero-shot accuracy |
| CLIP | "Image+text model" | Model của OpenAI năm 2021; đã trở thành từ vựng chuẩn của lĩnh vực này vào năm 2026 |
| SigLIP | "Sigmoid CLIP" | Thay softmax bằng sigmoid tính theo từng cặp; huấn luyện tốt hơn với batch nhỏ |
| OpenCLIP | "Open reproduction" | Các biến thể CLIP do cộng đồng huấn luyện trên LAION; lựa chọn mặc định cho production trong các pipeline mã nguồn mở |
| VLM | "Vision-language model" | Một encoder thuộc họ CLIP cộng với một LLM, được huấn luyện để trả lời câu hỏi về ảnh |

## Further Reading

- [CLIP: Learning Transferable Visual Models from Natural Language Supervision (Radford et al., 2021)](https://arxiv.org/abs/2103.00020)
- [SigLIP: Sigmoid Loss for Language-Image Pre-Training (Zhai et al., 2023)](https://arxiv.org/abs/2303.15343)
- [OpenCLIP](https://github.com/mlfoundations/open_clip), codebase của cộng đồng
- [DINOv2 vs CLIP vs MAE: a features comparison](https://huggingface.co/blog/dinov2), hướng dẫn của HF so sánh trực tiếp các use case
