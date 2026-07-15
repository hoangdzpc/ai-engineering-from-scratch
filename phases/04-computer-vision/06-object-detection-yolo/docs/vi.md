# Object Detection - YOLO from Scratch

> Detection là classification cộng với regression, chạy tại mọi vị trí trong feature map, sau đó được dọn dẹp bằng non-maximum suppression.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 4 Lesson 03 (CNNs), Phase 4 Lesson 04 (Image Classification), Phase 4 Lesson 05 (Transfer Learning)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Giải thích thiết kế grid-and-anchor biến detection thành một bài toán dense prediction, và nêu được ý nghĩa của từng con số trong output tensor
- Tính Intersection-over-Union giữa các box và tự cài đặt non-maximum suppression từ đầu
- Xây dựng một YOLO head tối giản trên nền một backbone đã pretrain, bao gồm các loss cho classification, objectness, và box-regression
- Đọc một dòng detection metric (precision@0.5, recall, mAP@0.5, mAP@0.5:0.95) và chọn được nút vặn nào cần chỉnh tiếp theo

## Vấn đề

Classification nói "bức ảnh này là một con chó." Detection nói "có một con chó tại pixel (112, 40, 280, 210), có một con mèo tại (400, 180, 560, 310), và không còn gì khác trong khung hình." Sự thay đổi cấu trúc đó, dự đoán một số lượng box có nhãn thay đổi được thay vì một nhãn cho mỗi ảnh, chính là thứ mà mọi hệ thống tự hành, mọi sản phẩm giám sát, mọi bộ phân tích layout tài liệu, và mọi dây chuyền thị giác nhà máy đều phụ thuộc vào.

Detection cũng là nơi mọi đánh đổi kỹ thuật trong vision xuất hiện cùng một lúc. Bạn muốn box chính xác (regression head), bạn muốn đúng class cho mỗi box (classification head), bạn muốn model biết khi nào không có gì để phát hiện (objectness score), và bạn muốn đúng một dự đoán cho mỗi vật thể thật (non-maximum suppression). Bỏ sót bất kỳ điều nào trong số này, pipeline sẽ hoặc bỏ sót vật thể, báo cáo các box ảo, hoặc dự đoán cùng một vật thể mười lăm lần ở các vị trí hơi khác nhau.

YOLO (You Only Look Once, Redmon et al. 2016) là thiết kế đã khiến tất cả điều này chạy được theo thời gian thực bằng cách thực hiện chỉ với một lượt forward duy nhất của conv net, và những quyết định cấu trúc tương tự vẫn là xương sống của các detector hiện đại (YOLOv8, YOLOv9, YOLO-NAS, RT-DETR). Học được cốt lõi thì mọi biến thể chỉ còn là sự sắp xếp lại của cùng những phần đó.

## Khái niệm

### Detection như một bài toán dense prediction

Một classifier xuất ra C con số cho mỗi ảnh. Một detector kiểu YOLO xuất ra `(S x S x (5 + C))` con số cho mỗi ảnh, trong đó S là kích thước grid không gian.

```mermaid
flowchart LR
    IMG["Input 416x416 RGB"] --> BB["Backbone<br/>(ResNet, DarkNet, ...)"]
    BB --> FM["Feature map<br/>(C_feat, 13, 13)"]
    FM --> HEAD["Detection head<br/>(1x1 convs)"]
    HEAD --> OUT["Output tensor<br/>(13, 13, B * (5 + C))"]
    OUT --> DEC["Decode<br/>(grid + sigmoid + exp)"]
    DEC --> NMS["Non-max suppression"]
    NMS --> RESULT["Final boxes"]

    style IMG fill:#dbeafe,stroke:#2563eb
    style HEAD fill:#fef3c7,stroke:#d97706
    style NMS fill:#fecaca,stroke:#dc2626
    style RESULT fill:#dcfce7,stroke:#16a34a
```

Mỗi ô trong `S * S` ô grid dự đoán `B` box. Với mỗi box:

- 4 con số mô tả hình học: `tx, ty, tw, th`.
- 1 con số là objectness score: "có vật thể nào có tâm nằm trong ô này không?"
- C con số là xác suất class.

Tổng mỗi ô: `B * (5 + C)`. Với VOC dùng `S=13, B=2, C=20`, đó là 50 con số cho mỗi ô.

### Vì sao cần grid và anchor

Regression trần trụi sẽ dự đoán `(x, y, w, h)` cho mọi vật thể dưới dạng tọa độ tuyệt đối. Điều đó khó cho một conv network vì việc dịch chuyển ảnh không nên làm dịch chuyển tất cả dự đoán theo cùng một lượng, mỗi vật thể được neo tại một vị trí không gian riêng. Grid trả lời vấn đề này bằng cách gán mỗi ground-truth box cho ô grid mà tâm của nó rơi vào; chỉ ô đó chịu trách nhiệm cho vật thể đó.

Anchor giải quyết một vấn đề thứ hai. Một conv 3x3 không thể dễ dàng hồi quy ra một box rộng 500 pixel từ một ô feature có receptive field chỉ 16 pixel. Thay vào đó, chúng ta định nghĩa trước `B` hình dạng box mẫu (anchor) cho mỗi ô và dự đoán các độ lệch nhỏ so với mỗi anchor. Model học cách chọn đúng anchor và điều chỉnh nó thay vì hồi quy từ con số không.

```
Anchor box priors (ví dụ cho input 416x416):

  small:   (30,  60)
  medium:  (75,  170)
  large:   (200, 380)

Tại mỗi ô grid, mỗi anchor xuất ra (tx, ty, tw, th, obj, c_1, ..., c_C).
```

Các detector hiện đại thường dùng FPN với các bộ anchor khác nhau cho mỗi độ phân giải, anchor nhỏ trên các feature map nông có độ phân giải cao, anchor lớn trên các feature map sâu có độ phân giải thấp. Cùng một ý tưởng, chỉ là nhiều scale hơn.

### Giải mã dự đoán

`tx, ty, tw, th` thô không phải là tọa độ box; chúng là các mục tiêu regression cần được biến đổi trước khi vẽ ra:

```
centre x  = (sigmoid(tx) + cell_x) * stride
centre y  = (sigmoid(ty) + cell_y) * stride
width     = anchor_w * exp(tw)
height    = anchor_h * exp(th)
```

`sigmoid` giữ độ lệch tâm nằm trong ô. `exp` cho phép chiều rộng tự do co giãn so với anchor mà không bị đảo dấu. `stride` chuyển tọa độ grid trở lại thành pixel. Bước giải mã này giống nhau ở mọi phiên bản YOLO kể từ v2.

### IoU

Chỉ số tương đồng phổ quát của detection giữa hai box:

```
IoU(A, B) = area(A intersect B) / area(A union B)
```

IoU = 1 nghĩa là giống hệt nhau; IoU = 0 nghĩa là không chồng lấn. IoU giữa dự đoán và ground-truth box quyết định một dự đoán có được tính là true positive hay không (thường IoU >= 0.5). IoU giữa hai dự đoán là thứ mà NMS dùng để loại bỏ trùng lặp.

### Non-maximum suppression

Một conv network được huấn luyện trên các anchor liền kề thường sẽ dự đoán các box chồng lấn cho cùng một vật thể. NMS giữ lại dự đoán có độ tin cậy cao nhất và xóa mọi dự đoán khác có IoU vượt ngưỡng.

```
NMS(boxes, scores, iou_threshold):
    sort boxes by score descending
    keep = []
    while boxes not empty:
        pick the top-scoring box, add to keep
        remove every box with IoU > iou_threshold to the picked box
    return keep
```

Ngưỡng thường dùng: 0.45 cho object detection. Các detector gần đây thay NMS chuẩn bằng `soft-NMS`, `DIoU-NMS`, hoặc học trực tiếp việc suppression (RT-DETR) nhưng mục đích cấu trúc thì vẫn như vậy.

### Loss

Loss của YOLO là ba loss được cộng lại với trọng số:

```
L = lambda_coord * L_box(pred, target, where obj=1)
  + lambda_obj   * L_obj(pred, 1,     where obj=1)
  + lambda_noobj * L_obj(pred, 0,     where obj=0)
  + lambda_cls   * L_cls(pred, target, where obj=1)
```

Chỉ những ô chứa vật thể mới đóng góp vào loss box-regression và classification. Những ô không có vật thể chỉ đóng góp vào objectness loss (dạy model im lặng). `lambda_noobj` thường nhỏ (~0.5) vì phần lớn các ô là rỗng và nếu không sẽ chi phối tổng loss.

Các biến thể hiện đại thay MSE box loss bằng CIoU / DIoU (tối ưu trực tiếp IoU), dùng focal loss cho mất cân bằng class, và cân bằng objectness bằng quality focal loss. Cấu trúc ba thành phần thì không đổi.

### Các chỉ số detection

Accuracy không áp dụng được cho detection. Bốn con số làm được điều đó:

- **Precision@IoU=0.5** - trong số các dự đoán được tính là positive, bao nhiêu cái thực sự đúng.
- **Recall@IoU=0.5** - trong số các vật thể thật, chúng ta tìm được bao nhiêu.
- **AP@0.5** - diện tích đường cong precision-recall tại ngưỡng IoU 0.5; một con số cho mỗi class.
- **mAP@0.5:0.95** - trung bình của AP qua các ngưỡng IoU 0.5, 0.55, ..., 0.95. Đây là metric của COCO; khắt khe nhất và cho nhiều thông tin nhất.

Hãy báo cáo cả bốn con số. Một detector mạnh về mAP@0.5 nhưng yếu về mAP@0.5:0.95 là đang định vị đại khái chứ không chặt chẽ; sửa bằng loss box-regression tốt hơn. Một detector có precision cao nhưng recall thấp là quá thận trọng; hạ ngưỡng confidence hoặc tăng trọng số objectness.

## Xây dựng nó

### Bước 1: IoU

Con ngựa thồ của cả bài học. Hoạt động trên hai mảng box theo định dạng `(x1, y1, x2, y2)`.

```python
import numpy as np

def box_iou(boxes_a, boxes_b):
    ax1, ay1, ax2, ay2 = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2], boxes_a[:, 3]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])

    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-8, None)
```

Trả về một ma trận `(N_a, N_b)` chứa IoU theo từng cặp. Dùng nó với một ground-truth box đơn lẻ bằng cách làm cho một trong hai mảng có shape `(1, 4)`.

### Bước 2: Non-max suppression

```python
def nms(boxes, scores, iou_threshold=0.45):
    order = np.argsort(-scores)
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ious = box_iou(boxes[[i]], boxes[rest])[0]
        order = rest[ious <= iou_threshold]
    return np.array(keep, dtype=np.int64)
```

Tất định, `O(N log N)` nhờ bước sắp xếp, và khớp với hành vi của `torchvision.ops.nms` trên cùng một input.

### Bước 3: Mã hóa và giải mã box

Chuyển đổi giữa tọa độ pixel và các mục tiêu `(tx, ty, tw, th)` mà network thực sự hồi quy.

```python
def encode(box_xyxy, cell_x, cell_y, stride, anchor_wh):
    x1, y1, x2, y2 = box_xyxy
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = x2 - x1
    h = y2 - y1
    tx = cx / stride - cell_x
    ty = cy / stride - cell_y
    tw = np.log(w / anchor_wh[0] + 1e-8)
    th = np.log(h / anchor_wh[1] + 1e-8)
    return np.array([tx, ty, tw, th])


def decode(tx_ty_tw_th, cell_x, cell_y, stride, anchor_wh):
    tx, ty, tw, th = tx_ty_tw_th
    cx = (sigmoid(tx) + cell_x) * stride
    cy = (sigmoid(ty) + cell_y) * stride
    w = anchor_wh[0] * np.exp(tw)
    h = anchor_wh[1] * np.exp(th)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
```

Kiểm tra: encode một box rồi decode lại, bạn sẽ nhận lại được thứ gì đó rất gần với ban đầu (sai khác đến từ việc nghịch đảo của sigmoid không hoàn toàn chính xác khi `tx` không nằm trong khoảng post-sigmoid).

### Bước 4: Một YOLO head tối giản

Một conv 1x1 trên feature map, reshape thành `(B, S, S, num_anchors, 5 + C)`.

```python
import torch
import torch.nn as nn

class YOLOHead(nn.Module):
    def __init__(self, in_c, num_anchors, num_classes):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        self.conv = nn.Conv2d(in_c, num_anchors * (5 + num_classes), kernel_size=1)

    def forward(self, x):
        n, _, h, w = x.shape
        y = self.conv(x)
        y = y.view(n, self.num_anchors, 5 + self.num_classes, h, w)
        y = y.permute(0, 3, 4, 1, 2).contiguous()
        return y
```

Shape output: `(N, H, W, num_anchors, 5 + C)`. Chiều cuối cùng chứa `[tx, ty, tw, th, obj, cls_0, ..., cls_{C-1}]`.

### Bước 5: Gán ground-truth

Với mỗi ground-truth box, quyết định `(cell, anchor)` nào chịu trách nhiệm.

```python
def assign_targets(boxes_xyxy, classes, anchors, stride, grid_size, num_classes):
    num_anchors = len(anchors)
    target = np.zeros((grid_size, grid_size, num_anchors, 5 + num_classes), dtype=np.float32)
    has_obj = np.zeros((grid_size, grid_size, num_anchors), dtype=bool)

    for box, cls in zip(boxes_xyxy, classes):
        x1, y1, x2, y2 = box
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        gx, gy = int(cx / stride), int(cy / stride)
        bw, bh = x2 - x1, y2 - y1

        ious = np.array([
            (min(bw, aw) * min(bh, ah)) / (bw * bh + aw * ah - min(bw, aw) * min(bh, ah))
            for aw, ah in anchors
        ])
        best = int(np.argmax(ious))
        aw, ah = anchors[best]

        target[gy, gx, best, 0] = cx / stride - gx
        target[gy, gx, best, 1] = cy / stride - gy
        target[gy, gx, best, 2] = np.log(bw / aw + 1e-8)
        target[gy, gx, best, 3] = np.log(bh / ah + 1e-8)
        target[gy, gx, best, 4] = 1.0
        target[gy, gx, best, 5 + cls] = 1.0
        has_obj[gy, gx, best] = True
    return target, has_obj
```

Việc chọn anchor dựa trên "hình dạng có IoU tốt nhất với ground truth", một proxy rẻ tiền khớp với cách gán của YOLOv2/v3. Từ v5 trở đi dùng các chiến lược tinh vi hơn (task-aligned matching, dynamic k) tinh chỉnh cùng ý tưởng này.

### Bước 6: Ba loss

```python
def yolo_loss(pred, target, has_obj, lambda_coord=5.0, lambda_obj=1.0, lambda_noobj=0.5, lambda_cls=1.0):
    has_obj_t = torch.from_numpy(has_obj).bool()
    target_t = torch.from_numpy(target).float()

    # box-regression loss: only on cells with objects
    box_pred = pred[..., :4][has_obj_t]
    box_true = target_t[..., :4][has_obj_t]
    loss_box = torch.nn.functional.mse_loss(box_pred, box_true, reduction="sum")

    # objectness loss
    obj_pred = pred[..., 4]
    obj_true = target_t[..., 4]
    loss_obj_pos = torch.nn.functional.binary_cross_entropy_with_logits(
        obj_pred[has_obj_t], obj_true[has_obj_t], reduction="sum")
    loss_obj_neg = torch.nn.functional.binary_cross_entropy_with_logits(
        obj_pred[~has_obj_t], obj_true[~has_obj_t], reduction="sum")

    # classification loss on cells with objects
    cls_pred = pred[..., 5:][has_obj_t]
    cls_true = target_t[..., 5:][has_obj_t]
    loss_cls = torch.nn.functional.binary_cross_entropy_with_logits(
        cls_pred, cls_true, reduction="sum")

    total = (lambda_coord * loss_box
             + lambda_obj * loss_obj_pos
             + lambda_noobj * loss_obj_neg
             + lambda_cls * loss_cls)
    return total, {"box": loss_box.item(), "obj_pos": loss_obj_pos.item(),
                   "obj_neg": loss_obj_neg.item(), "cls": loss_cls.item()}
```

Năm siêu tham số mà mọi tutorial YOLO hoặc gán cứng hoặc quét qua. Tỷ lệ giữa chúng quan trọng: `lambda_coord=5, lambda_noobj=0.5` phản ánh đúng bài báo YOLOv1 gốc và vẫn là mặc định hợp lý cho tới nay.

### Bước 7: Pipeline suy luận

Giải mã output thô của head, áp dụng sigmoid/exp, ngưỡng hóa theo objectness, và NMS.

```python
def postprocess(pred_tensor, anchors, stride, img_size, conf_threshold=0.25, iou_threshold=0.45):
    pred = pred_tensor.detach().cpu().numpy()
    grid_h, grid_w = pred.shape[1], pred.shape[2]
    num_anchors = len(anchors)

    boxes, scores, classes = [], [], []
    for gy in range(grid_h):
        for gx in range(grid_w):
            for a in range(num_anchors):
                tx, ty, tw, th, obj, *cls = pred[0, gy, gx, a]
                score = sigmoid(obj) * sigmoid(np.array(cls)).max()
                if score < conf_threshold:
                    continue
                cls_idx = int(np.argmax(cls))
                cx = (sigmoid(tx) + gx) * stride
                cy = (sigmoid(ty) + gy) * stride
                w = anchors[a][0] * np.exp(tw)
                h = anchors[a][1] * np.exp(th)
                boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                scores.append(float(score))
                classes.append(cls_idx)

    if not boxes:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
    boxes = np.array(boxes)
    scores = np.array(scores)
    classes = np.array(classes)
    keep = nms(boxes, scores, iou_threshold)
    return boxes[keep], scores[keep], classes[keep]
```

Đó là toàn bộ eval path: head -> decode -> threshold -> NMS.

## Sử dụng nó

`torchvision.models.detection` cung cấp sẵn các detector production với cùng cấu trúc khái niệm. Load một model pretrained chỉ mất ba dòng.

```python
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
model.eval()
with torch.no_grad():
    predictions = model([torch.randn(3, 400, 600)])
print(predictions[0].keys())
print(f"boxes:  {predictions[0]['boxes'].shape}")
print(f"scores: {predictions[0]['scores'].shape}")
print(f"labels: {predictions[0]['labels'].shape}")
```

Đối với các pipeline suy luận thời gian thực, `ultralytics` (YOLOv8/v9) là tiêu chuẩn: `from ultralytics import YOLO; model = YOLO('yolov8n.pt'); model(img)`. Model tự xử lý decoding và NMS bên trong và trả về cùng bộ ba `boxes / scores / labels` mà bạn vừa tự xây dựng ở trên.

## Triển khai nó

Bài học này tạo ra:

- `outputs/prompt-detection-metric-reader.md` - một prompt biến một dòng `precision, recall, AP, mAP@0.5:0.95` thành một chẩn đoán một dòng và thí nghiệm hữu ích nhất cần làm tiếp theo.
- `outputs/skill-anchor-designer.md` - một skill mà, cho một dataset các ground-truth box, chạy k-means trên `(w, h)` và trả về các bộ anchor cho từng FPN level cùng các thống kê độ bao phủ bạn cần để chọn đúng số lượng anchor.

## Bài tập

1. **(Dễ)** Cài đặt `box_iou` và chạy nó đối chiếu với `torchvision.ops.box_iou` trên 1.000 cặp box ngẫu nhiên. Xác minh sai khác tuyệt đối tối đa dưới `1e-6`.
2. **(Trung bình)** Chuyển `yolo_loss` sang phiên bản dùng box loss `CIoU` thay vì MSE. Chứng minh trên một bộ dữ liệu tổng hợp 100 ảnh rằng CIoU hội tụ về mAP@0.5:0.95 cuối cùng tốt hơn MSE trong cùng số epoch.
3. **(Khó)** Cài đặt multi-scale inference: đưa cùng một ảnh qua model ở ba độ phân giải, hợp nhất các dự đoán box, và chạy một lượt NMS duy nhất ở cuối. Đo mức tăng mAP so với inference đơn scale trên một tập held-out.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Anchor | "Box prior" | Một hình dạng box được định nghĩa trước tại mỗi ô grid, từ đó network dự đoán các độ lệch thay vì tọa độ tuyệt đối |
| IoU | "Overlap" | Intersection-over-union của hai box; thước đo tương đồng phổ quát trong detection |
| NMS | "Deduplicate" | Thuật toán tham lam giữ lại các dự đoán có score cao nhất và loại bỏ các dự đoán chồng lấn vượt ngưỡng |
| Objectness | "Is there something here" | Vô hướng theo từng anchor, từng ô, dự đoán liệu có vật thể nào có tâm nằm trong ô đó không |
| Grid stride | "Downsample factor" | Số pixel trên mỗi ô grid; một input 416px với head grid 13 có stride 32 |
| mAP | "Mean average precision" | Trung bình diện tích dưới đường cong precision-recall, tính trung bình qua các class và (với COCO) qua các ngưỡng IoU |
| AP@0.5 | "PASCAL VOC AP" | Average precision với ngưỡng IoU 0.5; phiên bản dễ dãi của metric |
| mAP@0.5:0.95 | "COCO AP" | Trung bình qua các ngưỡng IoU 0.5..0.95 bước 0.05; phiên bản khắt khe và là tiêu chuẩn hiện tại của cộng đồng |

## Đọc thêm

- [YOLOv1: You Only Look Once (Redmon et al., 2016)](https://arxiv.org/abs/1506.02640) - bài báo khai sinh; mọi YOLO từ sau đều là sự tinh chỉnh của cấu trúc này
- [YOLOv3 (Redmon & Farhadi, 2018)](https://arxiv.org/abs/1804.02767) - bài báo giới thiệu head kiểu multi-scale FPN; vẫn là sơ đồ rõ ràng nhất
- [Ultralytics YOLOv8 docs](https://docs.ultralytics.com) - tài liệu tham chiếu production hiện hành; bao quát định dạng dataset, augmentation, các công thức huấn luyện
- [The Illustrated Guide to Object Detection (Jonathan Hui)](https://jonathan-hui.medium.com/object-detection-series-24d03a12f904) - hành trình bằng tiếng Anh dễ hiểu nhất về toàn bộ "vườn thú" detector; vô giá để hiểu DETR, RetinaNet, FCOS, và YOLO liên hệ với nhau ra sao
