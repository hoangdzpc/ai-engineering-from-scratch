# Vision Transformers (ViT)

> Một tấm ảnh là một lưới các patch. Một câu văn là một lưới các token. Cùng một transformer xử lý được cả hai.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 7 · 05 (Full Transformer), Phase 4 · 03 (CNNs), Phase 4 · 14 (Vision Transformers intro)
**Time:** ~45 minutes

## The Problem

Trước năm 2020, computer vision đồng nghĩa với convolutions. Mọi SOTA trên ImageNet, COCO, và các benchmark detection đều dùng CNN backbone. Transformer khi đó chỉ dành cho ngôn ngữ.

Dosovitskiy et al. (2020), bài "An Image is Worth 16x16 Words", đã cho thấy ta có thể bỏ hẳn convolutions. Cắt ảnh thành các patch kích thước cố định, chiếu tuyến tính (linear project) mỗi patch thành một embedding, rồi đưa chuỗi này vào một transformer encoder thuần túy. Khi được scale đủ lớn (pretraining trên ImageNet-21k hoặc lớn hơn), ViT đạt hoặc vượt các model dựa trên ResNet.

ViT là khởi đầu cho một xu hướng lớn hơn vào năm 2026: một kiến trúc, nhiều modality. Whisper tokenize âm thanh. ViT tokenize hình ảnh. Action token cho robotics. Pixel token cho video. Transformer không quan tâm đầu vào là gì, cứ đưa nó một chuỗi (sequence) là nó học được.

Đến năm 2026, ViT và các hậu duệ của nó (DeiT, Swin, DINOv2, ViT-22B, SAM 3) chiếm phần lớn lĩnh vực vision. CNN vẫn thắng thế trên edge device và các tác vụ nhạy cảm về latency. Còn lại, hầu như ở đâu cũng có một ViT nằm trong stack.

## The Concept

![Image → patches → tokens → transformer](../assets/vit.svg)

### Bước 1, patchify

Chia một ảnh `H × W × C` thành một chuỗi `N × (P·P·C)` gồm các patch đã được làm phẳng (flatten). Cấu hình điển hình: ảnh `224 × 224`, patch `16 × 16` → 196 patch, mỗi patch 768 giá trị.

```
image (224, 224, 3) → 14 × 14 grid of 16x16x3 patches → 196 vectors of length 768
```

Patch size là đòn bẩy chính. Patch nhỏ hơn nghĩa là nhiều token hơn, độ phân giải tốt hơn, nhưng chi phí attention tăng theo bậc hai (quadratic). Patch lớn hơn thì thô hơn nhưng rẻ hơn.

### Bước 2, linear embedding

Một ma trận học được (learned matrix) duy nhất chiếu mỗi patch đã flatten thành `d_model`. Về bản chất tương đương một convolution với kernel size `P` và stride `P`. Trong PyTorch, đây chính xác là `nn.Conv2d(C, d_model, kernel_size=P, stride=P)`, một cài đặt chỉ vỏn vẹn 2 dòng.

### Bước 3, thêm token `[CLS]` ở đầu, cộng positional embeddings

- Thêm một token `[CLS]` học được vào đầu chuỗi. Hidden state cuối cùng của nó chính là representation của ảnh, dùng cho classification.
- Cộng thêm positional embeddings học được (ViT bản gốc) hoặc sinusoidal 2D (các biến thể sau này).
- Từ năm 2024 trở đi, RoPE được mở rộng sang 2D cho vị trí, đôi khi không cần positional embedding tường minh.

### Bước 4, transformer encoder chuẩn

Xếp chồng L block dạng `LayerNorm → Self-Attention → + → LayerNorm → MLP → +`. Giống hệt BERT. Không có layer nào riêng cho vision. Đây chính là điểm nhấn mang tính sư phạm của bài báo.

### Bước 5, head

Với classification: lấy hidden state của `[CLS]` → linear → softmax. Với DINOv2 hay SAM, bỏ `[CLS]`, dùng trực tiếp các patch embedding.

### Các biến thể quan trọng

| Model | Year | Change |
|-------|------|--------|
| ViT | 2020 | Bản gốc. Patch size cố định, full global attention. |
| DeiT | 2021 | Distillation; train được chỉ với ImageNet-1k. |
| Swin | 2021 | Phân cấp (hierarchical) với shifted windows. Chi phí sub-quadratic cố định. |
| DINOv2 | 2023 | Self-supervised (không cần label). Vision feature tổng quát tốt nhất. |
| ViT-22B | 2023 | 22B tham số; scaling laws vẫn áp dụng. |
| SigLIP | 2023 | ViT ghép với language, dùng sigmoid contrastive loss. |
| SAM 3 | 2025 | Segment anything; ViT-Large kèm promptable mask decoder. |

### Vì sao phải mất một thời gian dài

ViT cần *rất nhiều* dữ liệu mới sánh được với CNN, vì nó không có bất kỳ inductive bias nào của CNN (translation invariance, locality). Nếu không có hơn 100 triệu ảnh có nhãn hoặc pretraining self-supervised đủ mạnh, CNN vẫn thắng khi so cùng mức compute. DeiT đã khắc phục điều này vào năm 2021 bằng các thủ thuật distillation; DINOv2 giải quyết triệt để vào năm 2023 bằng self-supervision.

## Build It

Xem `code/main.py`. Patchify + linear embedding thuần stdlib, kèm các sanity check. Không có training, vì ViT ở bất kỳ quy mô thực tế nào cũng cần PyTorch và hàng giờ GPU.

### Bước 1: ảnh giả lập

Một ảnh RGB 24 × 24, biểu diễn dưới dạng danh sách các hàng gồm các tuple `(R, G, B)`. Ta dùng patch 6×6 → 16 patch, mỗi patch là vector embedding 108 chiều.

### Bước 2: patchify

```python
def patchify(image, P):
    H = len(image)
    W = len(image[0])
    patches = []
    for i in range(0, H, P):
        for j in range(0, W, P):
            patch = []
            for di in range(P):
                for dj in range(P):
                    patch.extend(image[i + di][j + dj])
            patches.append(patch)
    return patches
```

Thứ tự raster: duyệt theo hàng (row-major) trên toàn lưới. Mọi ViT đều dùng thứ tự này.

### Bước 3: linear embed

Nhân mỗi patch đã flatten với một ma trận ngẫu nhiên kích thước `(patch_flat_size, d_model)`. Kiểm chứng output shape là `(N_patches + 1, d_model)` sau khi đã thêm `[CLS]` vào đầu.

### Bước 4: đếm số tham số cho một ViT thực tế

In ra số tham số cho ViT-Base: 12 layer, 12 head, d=768, patch=16. So sánh với ResNet-50 (~25M). ViT-Base rơi vào khoảng ~86M. ViT-Large ~307M. ViT-Huge ~632M.

## Use It

```python
from transformers import ViTImageProcessor, ViTModel
import torch
from PIL import Image

processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")

img = Image.open("cat.jpg")
inputs = processor(img, return_tensors="pt")
out = model(**inputs).last_hidden_state   # (1, 197, 768): [CLS] + 196 patches
cls_emb = out[:, 0]                       # image representation
```

**DINOv2 embeddings là lựa chọn mặc định của năm 2026 cho image feature.** Freeze backbone, chỉ train một head nhỏ. Hoạt động tốt cho classification, retrieval, detection, captioning. Các checkpoint DINOv2 của Meta vượt trội hơn CLIP trên mọi tác vụ vision không liên quan đến text.

**Chọn patch size.** Các model nhỏ dùng 16×16 (ViT-B/16). Dense prediction (segmentation) dùng 8×8 hoặc 14×14 (SAM, DINOv2). Các model rất lớn dùng 14×14.

## Ship It

Xem `outputs/skill-vit-configurator.md`. Skill này chọn ra một biến thể ViT và patch size phù hợp cho một vision task mới, dựa trên kích thước dataset, độ phân giải, và ngân sách compute.

## Exercises

1. **Easy.** Chạy `code/main.py`. Kiểm chứng số lượng patch bằng `(H/P) * (W/P)` và chiều của patch đã flatten bằng `P*P*C`.
2. **Medium.** Cài đặt 2D sinusoidal positional embeddings, gồm hai mã sinusoidal độc lập cho `row` và `col` của mỗi patch, rồi ghép lại (concatenate). Đưa chúng vào một ViT PyTorch nhỏ và so sánh độ chính xác với positional embeddings học được trên CIFAR-10.
3. **Hard.** Xây một ViT 3 layer (PyTorch), train trên 1.000 ảnh MNIST với patch 4×4. Đo test accuracy. Sau đó thêm DINOv2 pretraining trên cùng 1.000 ảnh đó (bản đơn giản hóa: chỉ train encoder để dự đoán patch embedding từ các patch bị masked). Accuracy có cải thiện không?

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| Patch | "Token của vision transformer" | Vector phẳng chứa giá trị pixel của một vùng `P × P × C` trong ảnh. |
| Patchify | "Cắt rồi flatten" | Cắt ảnh thành các patch không chồng lấn, flatten mỗi patch thành một vector. |
| `[CLS]` token | "Bản tóm tắt của ảnh" | Token học được, được thêm vào đầu chuỗi; embedding cuối cùng của nó là representation của ảnh. |
| Inductive bias | "Những gì model mặc định giả định" | ViT có ít prior hơn CNN; cần nhiều dữ liệu hơn để bù lại khoảng cách đó. |
| DINOv2 | "ViT self-supervised" | Được train không cần label, dùng image augmentation kèm momentum teacher. Vision feature tổng quát tốt nhất năm 2026. |
| SigLIP | "Người kế nhiệm của CLIP" | ViT kết hợp text encoder, train bằng sigmoid contrastive loss; tốt hơn CLIP khi so cùng mức compute. |
| Swin | "ViT theo dạng cửa sổ (windowed)" | ViT phân cấp với local attention và shifted windows; chi phí sub-quadratic. |
| Register tokens | "Thủ thuật của năm 2023" | Vài token học được bổ sung, có tác dụng hấp thụ các attention sink; giúp cải thiện feature của DINOv2. |

## Further Reading

- [Dosovitskiy et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929), bài báo gốc về ViT.
- [Touvron et al. (2021). Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877), DeiT.
- [Liu et al. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030), Swin.
- [Oquab et al. (2023). DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193), DINOv2.
- [Darcet et al. (2023). Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588), giải pháp register-token cho DINOv2.
