# Instance Segmentation, Mask R-CNN

> Chỉ cần thêm một nhánh mask nhỏ vào detector Faster R-CNN là bạn đã có instance segmentation. Phần khó là RoIAlign, và nó khó hơn vẻ ngoài của nó nhiều.

**Loại:** Build + Learn
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 4 Lesson 06 (YOLO), Phase 4 Lesson 07 (U-Net)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Theo dõi kiến trúc Mask R-CNN từ đầu đến cuối: backbone, FPN, RPN, RoIAlign, box head, mask head
- Cài đặt RoIAlign từ đầu và giải thích vì sao RoIPool không còn được dùng nữa
- Sử dụng model pretrained `maskrcnn_resnet50_fpn_v2` của torchvision để tạo mask chất lượng production, và đọc đúng định dạng output của nó
- Fine-tune Mask R-CNN trên một custom dataset nhỏ bằng cách thay box head và mask head, giữ nguyên backbone ở trạng thái đóng băng (frozen)

## Vấn đề

Semantic segmentation cho bạn một mask cho mỗi class. Instance segmentation cho bạn một mask cho mỗi object, kể cả khi hai object cùng thuộc một class. Đếm số lượng cá thể, theo dõi qua các frame, và đo đạc các đối tượng (bounding box của từng viên gạch trong bức tường, từng tế bào trong ảnh kính hiển vi) đều đòi hỏi instance segmentation.

Mask R-CNN (He et al., 2017) giải quyết vấn đề này bằng cách tái định nghĩa instance segmentation thành detection cộng thêm một mask. Thiết kế này gọn gàng đến mức trong năm năm tiếp theo hầu như mọi paper về instance segmentation đều là một biến thể của Mask R-CNN, và implementation của torchvision vẫn là lựa chọn mặc định cho production với các dataset nhỏ đến trung bình.

Bài toán engineering khó ở đây là sampling: làm sao để crop ra một vùng feature có kích thước cố định từ một proposal box mà các góc của nó không thẳng hàng với ranh giới pixel? Làm sai chỗ này sẽ tốn vài phần mười điểm mAP ở mọi nơi. RoIAlign chính là câu trả lời.

## Khái niệm

### Kiến trúc

```mermaid
flowchart LR
    IMG["Input"] --> BB["ResNet<br/>backbone"]
    BB --> FPN["Feature<br/>Pyramid Network"]
    FPN --> RPN["Region<br/>Proposal<br/>Network"]
    FPN --> RA["RoIAlign"]
    RPN -->|"top-K proposals"| RA
    RA --> BH["Box head<br/>(class + refine)"]
    RA --> MH["Mask head<br/>(14x14 conv)"]
    BH --> NMS["NMS"]
    MH --> NMS
    NMS --> OUT["boxes +<br/>classes + masks"]

    style BB fill:#dbeafe,stroke:#2563eb
    style FPN fill:#fef3c7,stroke:#d97706
    style RPN fill:#fecaca,stroke:#dc2626
    style OUT fill:#dcfce7,stroke:#16a34a
```

Có năm phần cần hiểu:

1. **Backbone** - ResNet-50 hoặc ResNet-101 đã được train trên ImageNet. Tạo ra một hệ thống phân tầng các feature map ở các stride 4, 8, 16, 32.
2. **FPN (Feature Pyramid Network)** - các kết nối top-down cộng với lateral, cho mỗi level C channel chứa feature giàu ngữ nghĩa (semantic-rich). Việc detection sẽ truy vấn level FPN tương ứng với kích thước của object.
3. **RPN (Region Proposal Network)** - một conv head nhỏ, tại mỗi vị trí anchor, dự đoán "ở đây có object không?" và "cần điều chỉnh box thế nào?". Tạo ra khoảng ~1000 proposal cho mỗi ảnh.
4. **RoIAlign** - lấy mẫu (sample) một patch feature có kích thước cố định (ví dụ 7x7) từ bất kỳ box nào ở bất kỳ level FPN nào. Sampling theo kiểu bilinear, không có bước lượng tử hóa (quantisation).
5. **Heads** - box head hai lớp tinh chỉnh box và chọn class, cộng thêm một conv head nhỏ xuất ra mask nhị phân `28x28` cho mỗi proposal.

### Vì sao dùng RoIAlign chứ không phải RoIPool

Fast R-CNN nguyên bản dùng RoIPool, chia proposal box thành một lưới (grid), lấy giá trị feature lớn nhất trong mỗi ô, và làm tròn mọi tọa độ về số nguyên. Việc làm tròn đó khiến feature map bị lệch khỏi tọa độ pixel gốc tới cả một pixel feature map, một mức lệch nhỏ trên ảnh 224x224 nhưng thảm họa khi feature map có stride 32.

```
RoIPool:
  box (34.7, 51.3, 98.2, 142.9)
  round -> (34, 51, 98, 142)
  split grid -> round each cell boundary
  misalignment accumulates at every step

RoIAlign:
  box (34.7, 51.3, 98.2, 142.9)
  sample at exact float coordinates using bilinear interpolation
  no rounding anywhere
```

RoIAlign giúp tăng mask AP thêm 3-4 điểm trên COCO mà không tốn thêm chi phí gì. Mọi detector quan tâm đến độ chính xác định vị (localisation) hiện nay đều dùng nó, YOLOv7 seg, RT-DETR, Mask2Former đều vậy.

### RPN trong một đoạn văn

Tại mỗi vị trí trên feature map, đặt K anchor box với các kích thước và tỉ lệ khác nhau. Dự đoán một objectness score cho mỗi anchor và một offset hồi quy (regression) để biến anchor thành một box khớp hơn. Giữ lại top ~1.000 box theo score, áp dụng NMS ở ngưỡng IoU 0.7, rồi đưa các box sống sót cho các head. RPN được train với một mini-loss riêng, có cấu trúc giống hệt YOLO loss ở Lesson 6, chỉ khác là chỉ có hai class (object / không phải object).

### Mask head

Với mỗi proposal (sau RoIAlign), mask head là một FCN nhỏ: bốn conv 3x3, một deconv 2x, và một conv 1x1 cuối cùng xuất ra `num_classes` channel output ở độ phân giải `28x28`. Chỉ channel tương ứng với class được dự đoán mới được giữ lại, các channel khác bị bỏ qua. Cách này tách rời việc dự đoán mask khỏi việc phân loại (classification).

Upsample mask 28x28 về kích thước pixel gốc của proposal để tạo ra mask nhị phân cuối cùng.

### Loss

Mask R-CNN có bốn loss được cộng lại với nhau:

```
L = L_rpn_cls + L_rpn_box + L_box_cls + L_box_reg + L_mask
```

- `L_rpn_cls`, `L_rpn_box` - objectness cộng với hồi quy box cho các proposal của RPN.
- `L_box_cls` - cross-entropy trên (C+1) class (bao gồm cả background) của classifier trong head.
- `L_box_reg` - smooth L1 cho phần tinh chỉnh box của head.
- `L_mask` - binary cross-entropy theo từng pixel trên output mask 28x28.

Mỗi loss có trọng số mặc định riêng; implementation của torchvision phơi bày các trọng số này như các tham số của constructor.

### Định dạng output

`torchvision.models.detection.maskrcnn_resnet50_fpn_v2` trả về một list các dict, mỗi dict cho một ảnh:

```
{
    "boxes":  (N, 4) in (x1, y1, x2, y2) pixel coordinates,
    "labels": (N,) class IDs, 0 = background so indices are 1-based,
    "scores": (N,) confidence scores,
    "masks":  (N, 1, H, W) float masks in [0, 1] — threshold at 0.5 for binary,
}
```

Mask đã có sẵn ở độ phân giải đầy đủ của ảnh gốc. Output 28x28 từ head đã được upsample ở bên trong.

## Cùng xây dựng

### Bước 1: RoIAlign từ đầu

Đây là thành phần duy nhất của Mask R-CNN mà hiểu qua code lại dễ hơn hiểu qua văn xuôi.

```python
import torch
import torch.nn.functional as F

def roi_align_single(feature, box, output_size=7, spatial_scale=1 / 16.0):
    """
    feature: (C, H, W) single-image feature map
    box: (x1, y1, x2, y2) in original image pixel coordinates
    output_size: side of the output grid (7 for box head, 14 for mask head)
    spatial_scale: reciprocal of the feature map stride
    """
    C, H, W = feature.shape
    x1, y1, x2, y2 = [c * spatial_scale - 0.5 for c in box]
    bin_w = (x2 - x1) / output_size
    bin_h = (y2 - y1) / output_size

    grid_y = torch.linspace(y1 + bin_h / 2, y2 - bin_h / 2, output_size)
    grid_x = torch.linspace(x1 + bin_w / 2, x2 - bin_w / 2, output_size)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    gx = 2 * (xx + 0.5) / W - 1
    gy = 2 * (yy + 0.5) / H - 1
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(feature.unsqueeze(0), grid, mode="bilinear",
                            align_corners=False)
    return sampled.squeeze(0)
```

Mọi giá trị đều được lấy mẫu tại một vị trí bilinear. Không có làm tròn, không có lượng tử hóa, không có gradient bị mất.

### Bước 2: So sánh với RoIAlign của torchvision

```python
from torchvision.ops import roi_align

feature = torch.randn(1, 16, 50, 50)
boxes = torch.tensor([[0, 10, 20, 100, 90]], dtype=torch.float32)  # (batch_idx, x1, y1, x2, y2)

ours = roi_align_single(feature[0], boxes[0, 1:].tolist(), output_size=7, spatial_scale=1/4)
theirs = roi_align(feature, boxes, output_size=(7, 7), spatial_scale=1/4, sampling_ratio=1, aligned=True)[0]

print(f"shape ours:   {tuple(ours.shape)}")
print(f"shape theirs: {tuple(theirs.shape)}")
print(f"max|diff|:    {(ours - theirs).abs().max().item():.3e}")
```

Với `sampling_ratio=1` và `aligned=True`, hai kết quả khớp nhau trong khoảng `1e-5`.

### Bước 3: Nạp một Mask R-CNN pretrained

```python
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
model.eval()
print(f"params: {sum(p.numel() for p in model.parameters()):,}")
print(f"classes (including background): {len(model.roi_heads.box_predictor.cls_score.out_features * [0])}")
```

46 triệu tham số, 91 class (COCO). Class đầu tiên (id 0) là background; các đối tượng model thực sự phát hiện được bắt đầu từ id 1.

### Bước 4: Chạy inference

```python
with torch.no_grad():
    x = torch.randn(3, 400, 600)
    predictions = model([x])
p = predictions[0]
print(f"boxes:  {tuple(p['boxes'].shape)}")
print(f"labels: {tuple(p['labels'].shape)}")
print(f"scores: {tuple(p['scores'].shape)}")
print(f"masks:  {tuple(p['masks'].shape)}")
```

Tensor mask có shape `(N, 1, H, W)`. Áp ngưỡng 0.5 để có mask nhị phân cho mỗi object:

```python
binary_masks = (p['masks'] > 0.5).squeeze(1)  # (N, H, W) boolean
```

### Bước 5: Thay các head để phù hợp với số class tùy chỉnh

Công thức fine-tuning phổ biến: tái sử dụng backbone, FPN, và RPN; thay hai classifier head.

```python
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

def build_custom_maskrcnn(num_classes):
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    return model

custom = build_custom_maskrcnn(num_classes=5)
print(f"custom cls_score.out_features: {custom.roi_heads.box_predictor.cls_score.out_features}")
```

`num_classes` phải bao gồm cả class background, vì vậy một dataset có 4 object class sẽ dùng `num_classes=5`.

### Bước 6: Đóng băng những phần không cần train

Trên các dataset nhỏ, hãy đóng băng backbone và FPN. Chỉ có phần objectness + regression của RPN và hai head còn học tiếp.

```python
def freeze_backbone_and_fpn(model):
    # torchvision Mask R-CNN packs the FPN inside `model.backbone` (as
    # `model.backbone.fpn`), so iterating `model.backbone.parameters()` covers
    # both the ResNet feature layers and the FPN lateral/output convs.
    for p in model.backbone.parameters():
        p.requires_grad = False
    return model

custom = freeze_backbone_and_fpn(custom)
trainable = sum(p.numel() for p in custom.parameters() if p.requires_grad)
print(f"trainable after freeze: {trainable:,}")
```

Với dataset 500 ảnh, đây chính là sự khác biệt giữa việc hội tụ (convergence) và việc overfitting.

## Ứng dụng

Toàn bộ training loop cho Mask R-CNN trong torchvision chỉ dài 40 dòng và không thay đổi nhiều giữa các task khác nhau, chỉ cần đổi dataset là chạy được.

```python
def train_step(model, images, targets, optimizer):
    model.train()
    loss_dict = model(images, targets)
    losses = sum(loss for loss in loss_dict.values())
    optimizer.zero_grad()
    losses.backward()
    optimizer.step()
    return {k: v.item() for k, v in loss_dict.items()}
```

Danh sách `targets` phải có các dict cho từng ảnh với `boxes`, `labels`, và `masks` (dưới dạng tensor nhị phân `(num_instances, H, W)`). Model trả về một dict gồm bốn loss trong quá trình train và một list các prediction trong quá trình eval, tùy vào giá trị của `model.training`.

Bộ đánh giá `pycocotools` tạo ra mAP@IoU=0.5:0.95 cho cả box lẫn mask; bạn cần cả hai con số này để biết liệu box head hay mask head đang là điểm nghẽn (bottleneck).

## Triển khai

Bài học này tạo ra:

- `outputs/prompt-instance-vs-semantic-router.md`, một prompt đặt ba câu hỏi và chọn giữa instance, semantic, hoặc panoptic segmentation, cùng với model cụ thể nên bắt đầu.
- `outputs/skill-mask-rcnn-head-swapper.md`, một skill sinh ra 10 dòng code để thay các head trên bất kỳ model detection nào của torchvision, với `num_classes` mới được cho trước.

## Bài tập

1. **(Dễ)** Kiểm chứng RoIAlign của bạn với `torchvision.ops.roi_align` trên 100 box ngẫu nhiên. Báo cáo sai khác tuyệt đối lớn nhất. Đồng thời chạy thử RoIPool (hành vi trước năm 2017) và cho thấy nó lệch khoảng 1-2 pixel feature map đối với các box nằm gần biên.
2. **(Trung bình)** Fine-tune `maskrcnn_resnet50_fpn_v2` trên một custom dataset 50 ảnh (chọn hai class bất kỳ: balloons, fish, pothole, logos). Đóng băng backbone, train trong 20 epoch, báo cáo mask AP@0.5.
3. **(Khó)** Thay mask head của Mask R-CNN bằng một head dự đoán ở độ phân giải 56x56 thay vì 28x28. Đo mAP@IoU=0.75 trước và sau khi thay. Giải thích vì sao mức cải thiện (hoặc việc không có cải thiện) khớp với đánh đổi kỳ vọng giữa độ chính xác biên (boundary-precision) và bộ nhớ.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Mask R-CNN | "Detection cộng với mask" | Faster R-CNN cộng thêm một FCN head nhỏ dự đoán mask 28x28 cho mỗi proposal, mỗi class |
| FPN | "Feature pyramid" | Các kết nối top-down cộng với lateral, cho mỗi level stride C channel chứa feature giàu ngữ nghĩa |
| RPN | "Bộ đề xuất region" | Một conv head nhỏ tạo ra ~1000 proposal object/không-phải-object cho mỗi ảnh |
| RoIAlign | "Crop không làm tròn" | Lấy mẫu bilinear một lưới feature kích thước cố định từ bất kỳ box tọa độ float nào |
| RoIPool | "Crop kiểu trước năm 2017" | Cùng mục đích với RoIAlign nhưng làm tròn tọa độ box, đã lỗi thời |
| Mask AP | "Instance mAP" | Average precision được tính bằng mask IoU thay vì box IoU; là metric instance segmentation của COCO |
| Binary mask head | "Mask theo từng class" | Dự đoán một mask nhị phân cho mỗi class, cho mỗi proposal; chỉ giữ lại channel của class được dự đoán |
| Background class | "Class 0" | Class "không phải object" gộp chung tất cả; chỉ số của các class thật bắt đầu từ 1 |

## Đọc thêm

- [Mask R-CNN (He et al., 2017)](https://arxiv.org/abs/1703.06870), bài báo gốc; phần 3 về RoIAlign là phần đọc quan trọng nhất
- [FPN: Feature Pyramid Networks (Lin et al., 2017)](https://arxiv.org/abs/1612.03144), bài báo về FPN; mọi detector hiện đại đều dùng nó
- [torchvision Mask R-CNN tutorial](https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html), tài liệu tham khảo cho training loop fine-tuning
- [Detectron2 model zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md), các implementation cho production với trọng số đã train sẵn cho gần như mọi biến thể detection và segmentation
