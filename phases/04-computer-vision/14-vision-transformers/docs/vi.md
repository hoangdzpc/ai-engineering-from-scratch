# Vision Transformers (ViT)

> Cắt ảnh thành các patch, coi mỗi patch như một từ, chạy qua một transformer chuẩn. Không cần nhìn lại kiến trúc CNN nữa.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 7 Lesson 02 (Self-Attention), Phase 4 Lesson 04 (Image Classification)
**Thời gian:** ~45 phút

## Learning Objectives

- Triển khai patch embedding, learned positional embedding, class token, và transformer encoder block từ đầu để xây dựng một ViT tối giản
- Giải thích vì sao trước đây người ta nghĩ ViT cần lượng dữ liệu pretraining khổng lồ, cho đến khi DeiT và MAE chứng minh điều ngược lại
- So sánh ViT, Swin, và ConvNeXt dựa trên inductive prior kiến trúc của chúng (không có prior nào, local window attention, conv backbone)
- Fine-tune một ViT đã pretrained trên một tập dữ liệu nhỏ bằng `timm` theo công thức linear-probe / fine-tune tiêu chuẩn

## The Problem

Suốt một thập kỷ, convolution gần như đồng nghĩa với computer vision. CNN có các inductive bias mạnh, locality, translation equivariance, mà không ai nghĩ có thể thay thế được. Rồi Dosovitskiy et al. (2020) cho thấy một transformer thuần túy áp dụng lên các patch ảnh được làm phẳng, không có bất kỳ cơ chế convolution nào, vẫn có thể sánh ngang hoặc vượt qua các CNN tốt nhất khi được huấn luyện ở quy mô đủ lớn.

Vấn đề nằm ở cụm "ở quy mô đủ lớn" này. ViT huấn luyện trên ImageNet-1k thua ResNet. ViT pretrained trên ImageNet-21k hoặc JFT-300M rồi fine-tune trên ImageNet-1k thì lại thắng. Kết luận rút ra là transformer thiếu các prior hữu ích nhưng có thể học được chúng nếu có đủ dữ liệu. Các nghiên cứu sau đó (DeiT, MAE, DINO) cho thấy với công thức huấn luyện phù hợp, augmentation mạnh, self-supervised pretraining, distillation, ViT vẫn huấn luyện tốt ngay cả trên dữ liệu nhỏ.

Đến năm 2026, CNN thuần túy vẫn cạnh tranh tốt trên các thiết bị edge (ConvNeXt là mạnh nhất), nhưng transformer thống trị mọi thứ khác: segmentation (Mask2Former, SegFormer), detection (DETR, RT-DETR), multimodal (CLIP, SigLIP), video (VideoMAE, VJEPA). Cấu trúc block của ViT là thứ bạn cần nắm vững.

## The Concept

### The pipeline

```mermaid
flowchart LR
    IMG["Image<br/>(3, 224, 224)"] --> PATCH["Patch embedding<br/>conv 16x16 s=16<br/>-> (768, 14, 14)"]
    PATCH --> FLAT["Flatten to<br/>(196, 768) tokens"]
    FLAT --> CAT["Prepend<br/>[CLS] token"]
    CAT --> POS["Add learned<br/>positional embed"]
    POS --> ENC["N transformer<br/>encoder blocks"]
    ENC --> CLS["Take [CLS]<br/>token output"]
    CLS --> HEAD["MLP classifier"]

    style PATCH fill:#dbeafe,stroke:#2563eb
    style ENC fill:#fef3c7,stroke:#d97706
    style HEAD fill:#dcfce7,stroke:#16a34a
```

Bảy bước. Patches -> tokens -> attention -> classifier. Mọi biến thể (DeiT, Swin, ConvNeXt, MAE pretraining) chỉ thay đổi một hoặc hai trong số bảy bước này và giữ nguyên phần còn lại.

### Patch embedding

Lớp conv đầu tiên chính là bí quyết. Kernel size 16, stride 16, nên một ảnh 224x224 trở thành một lưới 14x14 gồm các patch 16x16, mỗi patch được chiếu (project) thành một embedding 768 chiều. Chỉ một phép conv duy nhất vừa patchify vừa chiếu tuyến tính (linearly project).

```
Input:  (3, 224, 224)
Conv (3 -> 768, k=16, s=16, no padding):
Output: (768, 14, 14)
Flatten spatial: (196, 768)
```

196 patch = 196 token. Chiều đặc trưng (feature dimension) của mỗi token là 768 (ViT-B), 1024 (ViT-L), hoặc 1280 (ViT-H).

### Class token

Một vector học được (learned) duy nhất được thêm vào đầu chuỗi:

```
tokens = [CLS; patch_1; patch_2; ...; patch_196]   shape (197, 768)
```

Sau N transformer block, đầu ra của `[CLS]` chính là biểu diễn toàn cục (global representation) của ảnh. Classification head chỉ đọc đúng một vector này.

### Positional embedding

Transformer vốn không có khái niệm nào về vị trí không gian. Ta cộng thêm một vector học được vào mỗi token:

```
tokens = tokens + learned_pos_embedding   (also shape (197, 768))
```

Embedding này là một tham số của mô hình; quá trình huấn luyện dựa trên gradient sẽ điều chỉnh nó để phù hợp với cấu trúc ảnh 2D. Có tồn tại các phương án sinusoidal 2D thay thế nhưng hiếm khi được dùng trong thực tế.

### Transformer encoder block

Chuẩn mực. Multi-head self-attention, MLP, residual connection, pre-LayerNorm.

```
x = x + MSA(LN(x))
x = x + MLP(LN(x))

MLP is two-layer with GELU: Linear(d -> 4d) -> GELU -> Linear(4d -> d)
```

ViT-B/16 xếp chồng 12 block như vậy, mỗi block có 12 attention head, tổng cộng 86 triệu tham số.

### Vì sao dùng pre-LN

Các transformer đời đầu dùng post-LN (`x = LN(x + sublayer(x))`) và gặp khó khăn khi huấn luyện sâu quá 6-8 lớp nếu không có warmup. Pre-LN (`x = x + sublayer(LN(x))`) giúp huấn luyện các mạng sâu hơn ổn định mà không cần warmup. Mọi ViT và mọi LLM hiện đại đều dùng pre-LN.

### Đánh đổi về patch size

- Patch 16x16 -> 196 token, tiêu chuẩn.
- Patch 32x32 -> 49 token, nhanh hơn nhưng độ phân giải thấp hơn.
- Patch 8x8 -> 784 token, chi tiết hơn nhưng chi phí attention tăng theo O(n^2) rất tệ.

Patch càng lớn thì token càng ít, tốc độ càng nhanh nhưng chi tiết không gian càng kém. SwinV2 dùng patch 4x4 trong các window phân cấp (hierarchical windows).

### Công thức của DeiT để huấn luyện ViT trên ImageNet-1k

ViT nguyên bản cần JFT-300M để vượt qua CNN. DeiT (Touvron et al., 2020) huấn luyện ViT-B đạt 81.8% top-1 chỉ với ImageNet-1k nhờ bốn thay đổi:

1. Augmentation mạnh: RandAugment, Mixup, CutMix, Random Erasing.
2. Stochastic depth (bỏ ngẫu nhiên toàn bộ một block trong lúc huấn luyện).
3. Repeated augmentation (cùng một ảnh được lấy mẫu 3 lần trong một batch).
4. Distillation từ một CNN teacher (tùy chọn, giúp tăng thêm độ chính xác).

Mọi công thức huấn luyện ViT hiện đại đều bắt nguồn từ DeiT.

### Swin so với ConvNeXt

- **Swin** (Liu et al., 2021), attention dựa trên window. Mỗi block chỉ attend trong một window cục bộ; các block xen kẽ dịch chuyển window để trộn thông tin giữa các window với nhau. Điều này mang inductive prior kiểu locality của CNN trở lại trong khi vẫn giữ toán tử attention.
- **ConvNeXt** (Liu et al., 2022), một CNN được thiết kế lại để khớp với các lựa chọn kiến trúc của Swin (depthwise conv, LayerNorm, GELU, inverted bottleneck). Nghiên cứu này cho thấy khoảng cách hiệu năng không nằm ở "attention so với convolution" mà nằm ở "công thức huấn luyện hiện đại cộng với kiến trúc phù hợp."

Đến năm 2026, cả ConvNeXt-V2 và Swin-V2 đều đã sẵn sàng cho production; lựa chọn nào phù hợp phụ thuộc vào inference stack của bạn (ConvNeXt biên dịch tốt hơn cho edge) và corpus dùng để pretraining.

### MAE pretraining

Masked Autoencoder (He et al., 2022): che ngẫu nhiên 75% số patch, huấn luyện encoder chỉ xử lý 25% patch còn hiển thị, huấn luyện một decoder nhỏ để tái tạo lại các patch bị che từ đầu ra của encoder. Sau khi pretraining xong, bỏ decoder và fine-tune encoder.

MAE giúp ViT có thể huấn luyện được chỉ với ImageNet-1k, đạt SOTA, và hiện là công thức self-supervised mặc định phổ biến nhất.

## Build It

### Step 1: Patch embedding

```python
import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, patch_size=16, dim=192, image_size=64):
        super().__init__()
        assert image_size % patch_size == 0
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.num_patches = num_patches

    def forward(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)
```

Một conv, một flatten, một transpose. Đó là toàn bộ bước biến ảnh thành token.

### Step 2: Transformer block

Pre-LN, multi-head self-attention, MLP với GELU, residual connection.

```python
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x
```

`nn.MultiheadAttention` tự lo việc chia thành các head, phép scaled dot-product, và phép chiếu đầu ra. `batch_first=True` nên shape sẽ là `(N, seq, dim)`.

### Step 3: The ViT

```python
class ViT(nn.Module):
    def __init__(self, image_size=64, patch_size=16, in_channels=3,
                 num_classes=10, dim=192, depth=6, num_heads=3, mlp_ratio=4):
        super().__init__()
        self.patch = PatchEmbedding(in_channels, patch_size, dim, image_size)
        num_patches = self.patch.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.blocks = nn.ModuleList([
            Block(dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.patch(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x[:, 0])
        return self.head(x)

vit = ViT(image_size=64, patch_size=16, num_classes=10, dim=192, depth=6, num_heads=3)
x = torch.randn(2, 3, 64, 64)
print(f"output: {vit(x).shape}")
print(f"params: {sum(p.numel() for p in vit.parameters()):,}")
```

Khoảng 2.8 triệu tham số, một ViT nhỏ có thể chạy được trên CPU. ViT-B thực tế có 86 triệu tham số; cùng định nghĩa class này với `dim=768, depth=12, num_heads=12`.

### Step 4: Kiểm tra nhanh, inference trên một ảnh đơn

```python
logits = vit(torch.randn(1, 3, 64, 64))
print(f"logits: {logits}")
print(f"probs:  {logits.softmax(-1)}")
```

Phải chạy không lỗi. Xác suất phải cộng lại bằng 1.

## Use It

`timm` cung cấp mọi biến thể ViT kèm trọng số đã pretrained trên ImageNet. Chỉ một dòng:

```python
import timm

model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=10)
```

`timm` là lựa chọn mặc định cho production khi làm việc với vision transformer vào năm 2026. Hỗ trợ ViT, DeiT, Swin, Swin-V2, ConvNeXt, ConvNeXt-V2, MaxViT, MViT, EfficientFormer, và hàng chục kiến trúc khác dưới cùng một API.

Với các bài toán multi-modal (ảnh kết hợp text), `transformers` cung cấp CLIP, SigLIP, BLIP-2, LLaVA. Bộ mã hóa ảnh (image encoder) trong tất cả các mô hình đó đều là một biến thể của ViT.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-vit-vs-cnn-picker.md`, một prompt giúp chọn giữa ViT, ConvNeXt, hoặc Swin dựa trên kích thước dataset, tài nguyên compute, và inference stack.
- `outputs/skill-vit-patch-and-pos-embed-inspector.md`, một skill kiểm tra xem shape của patch embedding và positional embedding của một ViT có khớp với độ dài chuỗi (sequence length) mà mô hình kỳ vọng hay không, giúp bắt được các lỗi porting phổ biến nhất.

## Exercises

1. **(Dễ)** In ra shape của mọi tensor trung gian trong một lượt forward pass qua ViT nhỏ ở trên. Xác nhận: input `(N, 3, 64, 64)` -> patches `(N, 16, 192)` -> kèm CLS `(N, 17, 192)` -> input của classifier `(N, 192)` -> output `(N, num_classes)`.
2. **(Trung bình)** Fine-tune một ViT-S/16 đã pretrained từ `timm` trên dataset synthetic-CIFAR ở Lesson 4. So sánh với việc fine-tune ResNet-18 trên cùng dữ liệu đó. Báo cáo thời gian huấn luyện và độ chính xác cuối cùng.
3. **(Khó)** Triển khai MAE pretraining cho ViT nhỏ: che 75% số patch, huấn luyện encoder cùng một decoder nhỏ để tái tạo lại các patch bị che. Đánh giá độ chính xác linear-probe trên dữ liệu synthetic trước và sau khi pretraining.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Patch embedding | "The first conv" | Một conv với kernel size = stride = patch size; biến ảnh thành một lưới các token embedding |
| Class token | "[CLS]" | Một vector học được được thêm vào đầu chuỗi token; đầu ra cuối cùng của nó chính là biểu diễn toàn cục của ảnh |
| Positional embedding | "Learned pos" | Một vector học được cộng vào mỗi token để transformer biết mỗi patch đến từ vị trí nào |
| Pre-LN | "LayerNorm before sublayer" | Biến thể transformer ổn định hơn: `x + sublayer(LN(x))` thay vì `LN(x + sublayer(x))` |
| Multi-head attention | "Parallel attention" | Attention transformer chuẩn được chia thành num_heads subspace độc lập, sau đó ghép lại (concatenate) |
| ViT-B/16 | "Base, patch 16" | Kích thước phổ biến nhất: dim=768, depth=12, heads=12, patch_size=16, image=224; ~86 triệu tham số |
| DeiT | "Data-efficient ViT" | ViT được huấn luyện chỉ với ImageNet-1k cùng augmentation mạnh; chứng minh rằng không nhất thiết phải cần dataset pretraining khổng lồ |
| MAE | "Masked autoencoder" | Pretraining self-supervised: che 75% số patch rồi tái tạo lại; công thức pretraining ViT thống trị hiện nay |

## Further Reading

- [An Image is Worth 16x16 Words (Dosovitskiy et al., 2020)](https://arxiv.org/abs/2010.11929), bài báo gốc về ViT
- [DeiT: Data-efficient Image Transformers (Touvron et al., 2020)](https://arxiv.org/abs/2012.12877), cách huấn luyện ViT chỉ với ImageNet-1k
- [Masked Autoencoders are Scalable Vision Learners (He et al., 2022)](https://arxiv.org/abs/2111.06377), về MAE pretraining
- [timm documentation](https://huggingface.co/docs/timm), tài liệu tham khảo cho mọi vision transformer bạn sẽ dùng trong production
