# Multi-Object Tracking & Video Memory

> Tracking là detection cộng với association. Detect ở mọi frame. Match các detection của frame này với các track của frame trước theo ID.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 4 Lesson 06 (YOLO Detection), Phase 4 Lesson 08 (Mask R-CNN), Phase 4 Lesson 24 (SAM 3)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Phân biệt tracking-by-detection với query-based tracking và gọi tên các họ thuật toán (SORT, DeepSORT, ByteTrack, BoT-SORT, SAM 2 memory tracker, SAM 3.1 Object Multiplex)
- Tự cài đặt IoU + Hungarian assignment từ đầu cho tracking-by-detection kiểu cổ điển
- Giải thích memory bank của SAM 2 và vì sao nó xử lý occlusion tốt hơn association dựa trên IoU
- Đọc hiểu ba metric tracking (MOTA, IDF1, HOTA) và chọn ra metric nào phù hợp cho từng use case cụ thể

## Vấn đề

Một detector cho bạn biết các object nằm ở đâu trong một frame đơn lẻ. Một tracker cho bạn biết detection nào ở frame `t` là cùng một object với detection ở frame `t-1`. Không có điều đó, bạn không thể đếm các object băng qua một vạch, theo dõi một quả bóng xuyên qua một lần bị che khuất (occlusion), hay biết "xe #4 đã ở trong làn đường 8 giây rồi".

Tracking là thành phần thiết yếu của mọi sản phẩm liên quan tới video: phân tích thể thao, giám sát an ninh, xe tự lái, phân tích video y tế, theo dõi động vật hoang dã, đếm số lần xuất hiện của logo/nhãn hiệu. Các khối xây dựng cốt lõi đều giống nhau: một detector theo từng frame, một motion model (Kalman filter hoặc thứ gì đó phức tạp hơn), một bước association (thuật toán Hungarian trên IoU / cosine / learned feature), và một vòng đời track (birth, update, death).

Năm 2026 mang tới hai pattern mới: **SAM 2 memory-based tracking** (dùng feature-memory thay vì association dựa trên motion model) và **SAM 3.1 Object Multiplex** (memory dùng chung cho nhiều instance của cùng một concept). Bài học này sẽ đi qua stack cổ điển trước, sau đó tới cách tiếp cận dựa trên memory.

## Khái niệm

### Tracking-by-detection

```mermaid
flowchart LR
    F1["Frame t"] --> DET["Detector"] --> D1["Detections at t"]
    PREV["Tracks up to t-1"] --> PREDICT["Motion predict<br/>(Kalman)"]
    PREDICT --> PRED["Predicted tracks at t"]
    D1 --> ASSOC["Hungarian assignment<br/>(IoU / cosine / motion)"]
    PRED --> ASSOC
    ASSOC --> UPDATE["Update matched tracks"]
    ASSOC --> NEW["Birth new tracks"]
    ASSOC --> DEAD["Age unmatched tracks; delete after N"]
    UPDATE --> NEXT["Tracks at t"]
    NEW --> NEXT
    DEAD --> NEXT

    style DET fill:#dbeafe,stroke:#2563eb
    style ASSOC fill:#fef3c7,stroke:#d97706
    style NEXT fill:#dcfce7,stroke:#16a34a
```

Mọi tracker bạn gặp trong năm 2026 đều là một biến thể của vòng lặp này. Sự khác biệt nằm ở:

- **SORT** (2016): Kalman filter + IoU Hungarian. Đơn giản, nhanh, không có appearance model.
- **DeepSORT** (2017): SORT + một appearance feature theo track dựa trên CNN (ReID embedding). Xử lý các trường hợp giao cắt (crossing) tốt hơn.
- **ByteTrack** (2021): associate các detection có confidence thấp như một stage thứ hai; không cần appearance feature nhưng vẫn là top performer trên MOT17.
- **BoT-SORT** (2022): Byte + camera motion compensation + ReID.
- **StrongSORT / OC-SORT** — các hậu duệ của ByteTrack với motion và appearance tốt hơn.

### Kalman filter trong một đoạn văn

Một Kalman filter duy trì một state theo từng track `(x, y, w, h, dx, dy, dw, dh)` cùng với một covariance. Ở mỗi frame, **predict** state bằng một constant-velocity model, sau đó **update** với detection đã match. Bước update tin tưởng detection nhiều hơn khi độ bất định (uncertainty) của predict cao. Điều này tạo ra các quỹ đạo mượt mà và khả năng duy trì một track xuyên qua một occlusion ngắn (1-5 frame).

Mọi tracker cổ điển đều dùng Kalman filter trong bước motion-prediction.

### Thuật toán Hungarian

Cho một ma trận chi phí `M x N` (tracks x detections), tìm phép gán một-một (one-to-one assignment) sao cho tổng chi phí là nhỏ nhất. Chi phí thường là `1 - IoU(track_bbox, detection_bbox)` hoặc negative cosine similarity của appearance feature. Runtime là O((M+N)^3); với M, N lên tới ~1000 thì đủ nhanh trong Python thông qua `scipy.optimize.linear_sum_assignment`.

### Ý tưởng cốt lõi của ByteTrack

Các tracker thông thường bỏ qua các detection có confidence thấp (< 0.5). ByteTrack giữ lại chúng như các **ứng viên stage thứ hai**: sau khi match các track với các detection confidence cao, các track chưa match sẽ thử match với các detection confidence thấp bằng một ngưỡng IoU nới lỏng hơn một chút. Cách này giúp phục hồi các occlusion ngắn, các ID switch gần đám đông.

### SAM 2 memory-based tracking

SAM 2 xử lý video bằng cách duy trì một **memory bank** gồm các feature không gian, thời gian (spatio-temporal) theo từng instance. Cho một prompt (click, box, text) trên một frame, nó encode instance đó vào memory. Ở các frame tiếp theo, memory được cross-attend với feature của frame mới, và decoder tạo ra một mask cho cùng instance đó trong frame mới.

Không có Kalman filter, không có Hungarian assignment. Association ở đây là ngầm định, nằm trong phép toán memory-attention.

Ưu điểm:
- Bền vững trước các occlusion lớn (memory mang theo identity của instance qua nhiều frame).
- Open-vocabulary khi kết hợp với text prompt của SAM 3.
- Hoạt động mà không cần một motion model riêng.

Nhược điểm:
- Chậm hơn ByteTrack khi tracking nhiều object.
- Memory bank ngày càng lớn dần; giới hạn context window.

### SAM 3.1 Object Multiplex

SAM 2 / SAM 3 tracking trước đây duy trì một memory bank riêng cho mỗi instance. Với 50 object, sẽ có 50 memory bank. Object Multiplex (tháng 3 năm 2026) gộp chúng lại thành một memory dùng chung với các **query token theo từng instance**. Chi phí tăng theo kiểu sub-linear so với số lượng instance.

Multiplex là mặc định mới cho crowd tracking trong năm 2026: đám đông concert, công nhân nhà kho, các giao lộ giao thông.

### Ba metric cần biết

- **MOTA (Multi-Object Tracking Accuracy)** — 1 - (FN + FP + ID switches) / GT. Được weighted theo loại lỗi; là một metric duy nhất gộp chung cả lỗi detection lẫn lỗi association.
- **IDF1 (ID F1)** — trung bình điều hòa (harmonic mean) giữa ID precision và recall. Tập trung cụ thể vào việc mỗi track ground-truth giữ được ID của nó tốt tới đâu theo thời gian. Tốt hơn MOTA cho các task nhạy cảm với ID-switch.
- **HOTA (Higher Order Tracking Accuracy)** — phân rã thành detection accuracy (DetA) và association accuracy (AssA). Là chuẩn của cộng đồng từ năm 2020; toàn diện nhất.

Với surveillance (ai là ai): IDF1 là thứ bạn nên report. Với phân tích thể thao (đếm số đường chuyền): HOTA. Với so sánh học thuật nói chung: HOTA.

## Thực hành

### Bước 1: Ma trận chi phí dựa trên IoU

```python
import numpy as np


def bbox_iou(a, b):
    """
    a, b: (N, 4) arrays of [x1, y1, x2, y2].
    Returns (N_a, N_b) IoU matrix.
    """
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-8, None)
```

### Bước 2: Tracker kiểu SORT tối giản

Bước Kalman constant-velocity đã lược bỏ để ngắn gọn, ở đây ta dùng association IoU đơn giản; trong production thì bước Kalman predict là thiết yếu. Package Python `sort` cung cấp phiên bản đầy đủ.

```python
from scipy.optimize import linear_sum_assignment


class Track:
    def __init__(self, tid, bbox, frame):
        self.id = tid
        self.bbox = bbox
        self.last_frame = frame
        self.hits = 1

    def update(self, bbox, frame):
        self.bbox = bbox
        self.last_frame = frame
        self.hits += 1


class SimpleTracker:
    def __init__(self, iou_threshold=0.3, max_age=5):
        self.tracks = []
        self.next_id = 1
        self.iou_threshold = iou_threshold
        self.max_age = max_age

    def step(self, detections, frame):
        if not self.tracks:
            for d in detections:
                self.tracks.append(Track(self.next_id, d, frame))
                self.next_id += 1
            return [(t.id, t.bbox) for t in self.tracks]

        track_boxes = np.array([t.bbox for t in self.tracks])
        det_boxes = np.array(detections) if len(detections) else np.empty((0, 4))

        iou = bbox_iou(track_boxes, det_boxes) if len(det_boxes) else np.zeros((len(track_boxes), 0))
        cost = 1 - iou
        cost[iou < self.iou_threshold] = 1e6

        matched_track = set()
        matched_det = set()
        if cost.size > 0:
            row, col = linear_sum_assignment(cost)
            for r, c in zip(row, col):
                if cost[r, c] < 1.0:
                    self.tracks[r].update(det_boxes[c], frame)
                    matched_track.add(r); matched_det.add(c)

        for i, d in enumerate(det_boxes):
            if i not in matched_det:
                self.tracks.append(Track(self.next_id, d, frame))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if frame - t.last_frame <= self.max_age]
        return [(t.id, t.bbox) for t in self.tracks]
```

60 dòng. Nhận detections theo từng frame, trả về track ID theo từng frame. Các hệ thống thực tế còn thêm bước Kalman predict, second-stage re-match kiểu ByteTrack, và appearance feature.

### Bước 3: Kiểm thử với quỹ đạo tổng hợp (synthetic)

```python
def synthetic_frames(num_frames=20, num_objects=3, H=240, W=320, seed=0):
    rng = np.random.default_rng(seed)
    starts = rng.uniform(20, 200, size=(num_objects, 2))
    velocities = rng.uniform(-5, 5, size=(num_objects, 2))
    frames = []
    for f in range(num_frames):
        dets = []
        for i in range(num_objects):
            cx, cy = starts[i] + f * velocities[i]
            dets.append([cx - 10, cy - 10, cx + 10, cy + 10])
        frames.append(dets)
    return frames


tracker = SimpleTracker()
for f, dets in enumerate(synthetic_frames()):
    tracks = tracker.step(dets, f)
```

Ba object di chuyển theo đường thẳng phải giữ nguyên ID xuyên suốt cả 20 frame.

### Bước 4: Metric ID-switch

```python
def count_id_switches(tracks_per_frame, gt_per_frame):
    """
    tracks_per_frame:  list of list of (track_id, bbox)
    gt_per_frame:      list of list of (gt_id, bbox)
    Returns number of ID switches.
    """
    prev_assignment = {}
    switches = 0
    for tracks, gts in zip(tracks_per_frame, gt_per_frame):
        if not tracks or not gts:
            continue
        t_boxes = np.array([b for _, b in tracks])
        g_boxes = np.array([b for _, b in gts])
        iou = bbox_iou(g_boxes, t_boxes)
        for g_idx, (gt_id, _) in enumerate(gts):
            j = iou[g_idx].argmax()
            if iou[g_idx, j] > 0.5:
                t_id = tracks[j][0]
                if gt_id in prev_assignment and prev_assignment[gt_id] != t_id:
                    switches += 1
                prev_assignment[gt_id] = t_id
    return switches
```

Đây là một metric đơn giản hóa, gần giống IDF1: đếm số lần một object ground-truth đổi track ID được gán cho nó. Bộ công cụ MOTA / IDF1 / HOTA thực thụ nằm ở `py-motmetrics` và `TrackEval`.

## Ứng dụng

Các tracker dùng trong production năm 2026:

- `ultralytics` — YOLOv8 + ByteTrack / BoT-SORT được tích hợp sẵn. `results = model.track(source, tracker="bytetrack.yaml")`. Đây là lựa chọn mặc định.
- `supervision` (Roboflow) — các wrapper cho ByteTrack cùng các tiện ích annotation.
- SAM 2 / SAM 3.1 — memory-based tracking thông qua `processor.track()`.
- Stack tùy chỉnh: detector (YOLOv8 / RT-DETR) + `sort-tracker` / `OC-SORT` / `StrongSORT`.

Cách chọn:

- Người đi bộ / xe cộ / hộp ở 30+ fps: **ByteTrack kết hợp ultralytics**.
- Nhiều instance của một class trong một đám đông: **SAM 3.1 Object Multiplex**.
- Occlusion nặng nhưng appearance có thể nhận dạng được: **DeepSORT / StrongSORT** (ReID feature).
- Thể thao / tương tác phức tạp: **BoT-SORT** hoặc các tracker học được (learned tracker) như MOTRv3.

## Sản phẩm bàn giao

Bài học này tạo ra:

- `outputs/prompt-tracker-picker.md` — chọn SORT / ByteTrack / BoT-SORT / SAM 2 / SAM 3.1 dựa trên loại scene, pattern occlusion, và ngân sách latency.
- `outputs/skill-mot-evaluator.md` — viết một harness đánh giá đầy đủ cho MOTA / IDF1 / HOTA so với các track ground-truth.

## Bài tập

1. **(Dễ)** Chạy tracker tổng hợp (synthetic) ở trên với 3, 10, và 30 object. Báo cáo số lượng ID-switch trong từng trường hợp. Xác định điểm mà association chỉ dùng IoU đơn giản bắt đầu thất bại.
2. **(Trung bình)** Thêm một bước Kalman predict constant-velocity trước khi association. Chứng minh rằng các occlusion ngắn (2-3 frame) không còn gây ra ID switch nữa.
3. **(Khó)** Tích hợp tracker memory-based của SAM 2 (thông qua `transformers`) như một tracker backend thay thế. Chạy cả SimpleTracker lẫn SAM 2 trên một clip đám đông dài 30 giây và so sánh số lượng ID-switch, tự gán nhãn ground-truth ID thủ công cho 5 người nổi bật.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Tracking-by-detection | "Detect rồi associate" | Detector theo từng frame + Hungarian assignment trên IoU / appearance |
| Kalman filter | "Motion predict" | Linear dynamics + covariance để dự đoán track mượt mà và xử lý occlusion |
| Hungarian algorithm | "Optimal assignment" | Giải bài toán bipartite matching chi phí tối thiểu; `scipy.optimize.linear_sum_assignment` |
| ByteTrack | "Second pass với confidence thấp" | Re-match các track chưa match với detection confidence thấp để phục hồi các occlusion ngắn |
| DeepSORT | "SORT + appearance" | Thêm một ReID feature để match xuyên frame; tốt hơn cho việc giữ ID |
| Memory bank | "Chiêu của SAM 2" | Các feature không gian, thời gian theo từng instance được lưu qua các frame; cross-attention thay thế cho association tường minh |
| Object Multiplex | "Memory dùng chung của SAM 3.1" | Một memory dùng chung duy nhất với các query theo từng instance để tracking nhiều object nhanh hơn |
| HOTA | "Metric tracking hiện đại" | Phân rã thành detection accuracy và association accuracy; chuẩn của cộng đồng |

## Đọc thêm

- [SORT (Bewley et al., 2016)](https://arxiv.org/abs/1602.00763) — bài báo tracking-by-detection tối giản
- [DeepSORT (Wojke et al., 2017)](https://arxiv.org/abs/1703.07402) — thêm appearance feature
- [ByteTrack (Zhang et al., 2022)](https://arxiv.org/abs/2110.06864) — second pass với confidence thấp
- [BoT-SORT (Aharon et al., 2022)](https://arxiv.org/abs/2206.14651) — camera motion compensation
- [HOTA (Luiten et al., 2020)](https://arxiv.org/abs/2009.07736) — metric tracking đã được phân rã
- [SAM 2 video segmentation (Meta, 2024)](https://ai.meta.com/sam2/) — tracker dựa trên memory
- [SAM 3.1 Object Multiplex (Meta, March 2026)](https://ai.meta.com/blog/segment-anything-model-3/)
