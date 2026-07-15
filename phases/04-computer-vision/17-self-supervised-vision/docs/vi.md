# Self-Supervised Vision - SimCLR, DINO, MAE

> Label chính là nút thắt cổ chai của computer vision có giám sát. Self-supervised pretraining loại bỏ nút thắt đó: học visual feature từ 100 triệu ảnh không nhãn, rồi fine-tune trên 10 nghìn ảnh có nhãn.

**Loại:** Học + Build
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 4 Lesson 04 (Image Classification), Phase 4 Lesson 14 (ViT)
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Nắm được ba nhóm phương pháp self-supervised chính, contrastive (SimCLR), teacher-student (DINO), masked reconstruction (MAE), và biết mỗi nhóm tối ưu hóa cái gì
- Cài đặt InfoNCE loss từ đầu và giải thích vì sao batch 512 hoạt động tốt còn batch 32 lại thất bại
- Giải thích vì sao mask ratio 75% của MAE không phải con số tùy tiện, và nó khác gì so với 15% của BERT cho text
- Dùng checkpoint DINOv2 hoặc MAE trên ImageNet để làm linear probing và zero-shot retrieval

## Vấn đề

ImageNet có giám sát chứa 1.3 triệu ảnh có nhãn, ước tính tốn khoảng 10 triệu đô để gán nhãn. Dataset trong y tế và công nghiệp thường nhỏ hơn và còn đắt đỏ hơn để gán nhãn. Mọi đội ngũ làm vision đều tự hỏi: liệu có thể pretrain trên dữ liệu không nhãn rẻ tiền, khung hình YouTube, dữ liệu crawl từ web, footage webcam, ảnh vệ tinh, rồi fine-tune trên một tập nhỏ có nhãn hay không?

Self-supervised learning là câu trả lời. Một ViT self-supervised hiện đại được train trên LAION hoặc JFT đạt tới hoặc vượt qua độ chính xác của supervised ImageNet khi được fine-tune. Nó cũng transfer tốt hơn sang các downstream task khác (detection, segmentation, depth) so với supervised pretraining. DINOv2 (Meta, 2023) và MAE (Meta, 2022) là lựa chọn mặc định trong production hiện nay cho visual feature có khả năng transfer tốt.

Sự thay đổi về mặt tư duy ở đây là: pretext task, tức việc mà model được train để làm, không nhất thiết phải là downstream task. Điều quan trọng là nó buộc model phải học được feature hữu ích. Đoán màu của ảnh grayscale, xoay ảnh rồi bắt model phân loại góc xoay, mask các patch rồi bắt tái tạo lại, tất cả những cách này đều từng có hiệu quả. Ba hướng tiếp cận có khả năng scale tốt là contrastive learning, teacher-student distillation, và masked reconstruction.

## Khái niệm

### Ba nhóm phương pháp

```mermaid
flowchart LR
    A["Contrastive<br/>SimCLR, MoCo, CLIP"] --> AT["positive pairs<br/>(same image, 2 augs)<br/>pulled together,<br/>negatives pushed apart"]
    B["Teacher-student<br/>DINO, BYOL, iBOT"] --> BT["student predicts<br/>teacher's output;<br/>teacher is EMA of student"]
    C["Masked reconstruction<br/>MAE, BEiT, SimMIM"] --> CT["mask 75% of patches;<br/>reconstruct pixel or<br/>token targets"]

    style A fill:#dbeafe,stroke:#2563eb
    style B fill:#fef3c7,stroke:#d97706
    style C fill:#dcfce7,stroke:#16a34a
```

### Contrastive learning (SimCLR)

Lấy một ảnh, áp hai phép augmentation ngẫu nhiên, được hai view. Cho cả hai đi qua cùng một encoder rồi tới một projection head. Tối thiểu hóa một loss nói rằng "hai embedding này phải gần nhau" và "embedding này phải xa mọi embedding khác trong batch."

```
Loss for positive pair (z_i, z_j) among 2N views per batch:

   L_ij = -log( exp(sim(z_i, z_j) / tau) / sum_k in batch \ {i} exp(sim(z_i, z_k) / tau) )

sim = cosine similarity
tau = temperature (0.1 standard)
```

Đây chính là InfoNCE loss. Nó cần rất nhiều negative cho mỗi positive, nên batch size rất quan trọng, SimCLR cần batch từ 512 đến 8192. MoCo giới thiệu một momentum queue chứa các batch trước đó để tách số lượng negative ra khỏi batch size.

### Teacher-student (DINO)

Hai mạng có cùng kiến trúc: student và teacher. Teacher là một exponential moving average (EMA) của trọng số student. Cả hai đều nhìn thấy các view đã augment của ảnh. Output của student được train để khớp với output của teacher, không cần negative tường minh.

```
loss = CE( student_output(view_1),  teacher_output(view_2) )
     + CE( student_output(view_2),  teacher_output(view_1) )

teacher_weights = m * teacher_weights + (1 - m) * student_weights   (m ≈ 0.996)
```

Vì sao nó không collapse về "cứ đoán một hằng số cố định": output của teacher được centering (trừ đi mean theo từng chiều) và sharpening (chia cho một temperature nhỏ). Centering ngăn một chiều nào đó chiếm ưu thế; sharpening ngăn output collapse về phân phối đều.

DINO chính là nền tảng mà DINOv2 mở rộng quy mô, trên 142 triệu ảnh đã được chọn lọc. Feature thu được hiện là SOTA cho zero-shot visual retrieval và dense prediction.

### Masked reconstruction (MAE)

Mask 75% các patch của input ViT. Chỉ cho 25% patch còn hiển thị đi qua encoder. Một decoder nhỏ nhận output của encoder cùng với mask token tại các vị trí bị mask, và được train để tái tạo lại pixel của các patch bị mask.

```
Encoder:  visible 25% of patches -> features
Decoder:  features + mask tokens at masked positions -> reconstructed pixels
Loss:     MSE between reconstructed and original pixels on masked patches only
```

Những lựa chọn thiết kế then chốt khiến MAE hoạt động tốt:

- **Mask ratio 75%**, con số cao. Buộc encoder phải học các feature mang tính ngữ nghĩa; nếu chỉ tái tạo 25% thì gần như tầm thường (các pixel lân cận tương quan chặt tới mức một CNN cũng đủ giải quyết).
- **Encoder/decoder bất đối xứng**, ViT encoder lớn chỉ nhìn thấy patch hiển thị; một decoder nhỏ (8 layer, 512 chiều) đảm nhận việc tái tạo. Pretraining nhanh hơn 3 lần so với BEiT nguyên bản.
- **Reconstruction target ở không gian pixel**, đơn giản hơn target đã tokenize của BEiT và hoạt động tốt hơn trên ViT.

Sau khi pretrain xong, bỏ decoder đi. Encoder chính là bộ trích xuất feature.

### Vì sao là 75% chứ không phải 15%

BERT mask 15% token. MAE mask 75%. Sự khác biệt nằm ở mật độ thông tin.

- Ngôn ngữ tự nhiên có entropy trên mỗi token rất cao. Đoán 15% token vẫn khó vì mỗi vị trí bị mask có rất nhiều cách hoàn thành hợp lý.
- Patch ảnh có entropy thấp, một vùng lân cận không bị mask thường xác định gần như chính xác pixel của patch bị mask. Để buộc việc dự đoán phải cần đến hiểu biết ngữ nghĩa, bạn phải mask thật mạnh tay.

75% đủ cao để phép ngoại suy không gian đơn giản không thể giải quyết được task; encoder buộc phải biểu diễn nội dung của ảnh.

### Đánh giá bằng linear probe

Sau khi pretrain self-supervised, cách đánh giá chuẩn là **linear probe**: đóng băng encoder, chỉ train một classifier tuyến tính duy nhất phía trên trên nhãn ImageNet. Báo cáo độ chính xác top-1.

- SimCLR ResNet-50: ~71% (2020)
- DINO ViT-S/16: ~77% (2021)
- MAE ViT-L/16: ~76% (2022)
- DINOv2 ViT-g/14: ~86% (2023)

Linear probe là thước đo thuần túy cho chất lượng feature; fine-tuning thường cộng thêm 2-5 điểm nhưng cũng trộn lẫn cả tác dụng của việc train lại head.

## Build It

### Bước 1: Pipeline augmentation hai view

```python
import torch
import torchvision.transforms as T

two_view_train = lambda: T.Compose([
    T.RandomResizedCrop(96, scale=(0.2, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.4, 0.1),
    T.RandomGrayscale(p=0.2),
    T.ToTensor(),
])


class TwoViewDataset(torch.utils.data.Dataset):
    def __init__(self, base):
        self.base = base
        self.aug = two_view_train()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, _ = self.base[i]
        v1 = self.aug(img)
        v2 = self.aug(img)
        return v1, v2
```

Mỗi lần gọi __getitem__ trả về hai view đã augment của cùng một ảnh; không cần dùng đến label.

### Bước 2: InfoNCE loss

```python
import torch.nn.functional as F

def info_nce(z1, z2, tau=0.1):
    """
    z1, z2: (N, D) L2-normalised embeddings of paired views
    """
    N, D = z1.shape
    z = torch.cat([z1, z2], dim=0)  # (2N, D)
    sim = z @ z.T / tau              # (2N, 2N)

    mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))

    targets = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z.device)
    return F.cross_entropy(sim, targets)
```

Hãy L2-normalise embedding trước khi gọi hàm. `tau=0.1` là mặc định của SimCLR; giá trị thấp hơn làm loss sắc hơn và đòi hỏi nhiều negative hơn.

### Bước 3: Kiểm tra tính đúng đắn của InfoNCE

```python
z1 = F.normalize(torch.randn(16, 32), dim=-1)
z2 = z1.clone()
loss_same = info_nce(z1, z2, tau=0.1).item()
z2_random = F.normalize(torch.randn(16, 32), dim=-1)
loss_random = info_nce(z1, z2_random, tau=0.1).item()
print(f"InfoNCE with identical pairs:  {loss_same:.3f}")
print(f"InfoNCE with random pairs:     {loss_random:.3f}")
```

Cặp giống hệt nhau phải cho loss thấp (gần 0 với batch lớn và temperature lạnh). Cặp ngẫu nhiên phải cho log(2N-1) = ~log(31) = ~3.4 với batch 16 cặp.

### Bước 4: Masking kiểu MAE

```python
def random_mask_indices(num_patches, mask_ratio=0.75, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_keep = int(num_patches * (1 - mask_ratio))
    perm = torch.randperm(num_patches, generator=g)
    visible = perm[:n_keep]
    masked = perm[n_keep:]
    return visible.sort().values, masked.sort().values


num_patches = 196
visible, masked = random_mask_indices(num_patches, mask_ratio=0.75)
print(f"visible: {len(visible)} / {num_patches}")
print(f"masked:  {len(masked)} / {num_patches}")
```

Đơn giản, nhanh, và deterministic với cùng một seed. Các implementation MAE thực tế sẽ batch hóa việc này và giữ mask riêng cho từng sample.

## Use It

DINOv2 là chuẩn production năm 2026:

```python
import torch
from transformers import AutoImageProcessor, AutoModel

processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = AutoModel.from_pretrained("facebook/dinov2-base")
model.eval()

# Per-image embeddings for zero-shot retrieval
with torch.no_grad():
    inputs = processor(images=[pil_image], return_tensors="pt")
    outputs = model(**inputs)
    embedding = outputs.last_hidden_state[:, 0]  # CLS token
```

Embedding 768 chiều thu được chính là xương sống của các pipeline image retrieval, dense correspondence, và zero-shot transfer hiện đại. Fine-tuning cho một downstream task hiếm khi cần nhiều hơn một linear head.

Đối với image-text embedding, SigLIP hoặc OpenCLIP là lựa chọn tương đương; còn để fine-tune kiểu MAE, repo `timm` cung cấp mọi checkpoint MAE.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-ssl-pretraining-picker.md`, một prompt chọn SimCLR / MAE / DINOv2 dựa trên kích thước dataset, compute, và downstream task.
- `outputs/skill-linear-probe-runner.md`, một skill viết sẵn phần đánh giá linear-probe cho bất kỳ frozen encoder + dataset có nhãn nào.

## Bài tập

1. **(Dễ)** Kiểm chứng rằng InfoNCE loss giảm khi bạn hạ temperature với các embedding đã align tốt, và tăng khi bạn hạ temperature với embedding ngẫu nhiên. Vẽ một đồ thị `tau in [0.05, 0.1, 0.2, 0.5]` so với loss.
2. **(Trung bình)** Cài đặt một center buffer kiểu DINO. Chứng minh rằng nếu không có centering, student sẽ collapse về một vector hằng số chỉ sau vài epoch.
3. **(Khó)** Train MAE trên CIFAR-100 dùng TinyUNet từ Lesson 10 làm backbone. Báo cáo độ chính xác linear-probe tại 10, 50, và 200 epoch. Chứng minh rằng một linear probe pretrain bằng MAE vượt qua một linear probe supervised train từ đầu trên cùng một tập con 1.000 ảnh.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Self-supervised | "Không cần label" | Một pretext task tạo ra representation hữu ích từ dữ liệu không nhãn |
| Pretext task | "Task giả" | Mục tiêu được dùng trong quá trình SSL (tái tạo patch, khớp view); bị bỏ đi sau khi pretrain |
| Linear probe | "Encoder đóng băng + head tuyến tính" | Cách đánh giá SSL chuẩn: chỉ train một classifier tuyến tính phía trên feature đã đóng băng |
| InfoNCE | "Contrastive loss" | softmax trên các cosine similarity; positive pair là class mục tiêu, tất cả còn lại là negative |
| EMA teacher | "Teacher trung bình động" | Teacher có trọng số là exponential moving average của student; được dùng bởi BYOL, MoCo, DINO |
| Mask ratio | "% patch bị ẩn" | Tỷ lệ patch bị mask trong MAE; 75% cho vision, 15% cho text |
| Representation collapse | "Output hằng số" | Lỗi thất bại của SSL khi encoder xuất ra một vector hằng số cho mọi input; được ngăn chặn bằng centering, sharpening, hoặc negative |
| DINOv2 | "Backbone SSL production" | ViT self-supervised năm 2023 của Meta; feature ảnh general-purpose mạnh nhất năm 2026 |

## Đọc thêm

- [SimCLR (Chen et al., 2020)](https://arxiv.org/abs/2002.05709), tài liệu tham khảo về contrastive learning
- [DINO (Caron et al., 2021)](https://arxiv.org/abs/2104.14294), teacher-student với momentum, centering, sharpening
- [MAE (He et al., 2022)](https://arxiv.org/abs/2111.06377), masked autoencoder pretraining cho ViT
- [DINOv2 (Oquab et al., 2023)](https://arxiv.org/abs/2304.07193), scale self-supervised ViT lên thành feature production
