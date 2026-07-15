# Image Retrieval & Metric Learning

> Một hệ thống retrieval xếp hạng các ứng viên bằng một khoảng cách trong không gian embedding. Metric learning chính là bộ môn định hình không gian đó sao cho các khoảng cách mang đúng ý nghĩa bạn muốn.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 4 Lesson 14 (ViT), Phase 4 Lesson 18 (CLIP)
**Thời lượng:** ~45 phút

## Mục tiêu học tập

- Giải thích được triplet loss, contrastive loss, và các loss dựa trên proxy trong metric learning, đồng thời chọn đúng loss cho một dataset cụ thể
- Cài đặt đúng L2-normalisation và cosine similarity, và phân biệt rõ giữa retrieval "cùng một item" và retrieval "cùng một class"
- Xây dựng một FAISS index, truy vấn bằng text và bằng ảnh, và báo cáo recall@K trên một tập query held-out
- Dùng DINOv2, CLIP, và SigLIP làm backbone embedding có sẵn, và biết khi nào nên chọn cái nào

## Vấn đề

Retrieval xuất hiện ở khắp nơi trong vision production: phát hiện trùng lặp, reverse image search, visual search ("tìm sản phẩm tương tự"), re-identification khuôn mặt, person re-ID cho giám sát an ninh, matching ở cấp độ instance cho e-commerce. Câu hỏi sản phẩm luôn giống nhau: "với ảnh query này, hãy xếp hạng catalogue của tôi."

Hai quyết định thiết kế định hình toàn bộ hệ thống. Embedding, tức model nào tạo ra các vector. Index, tức cách tìm nearest neighbour ở quy mô lớn. Cả hai đều đã trở thành hàng hóa phổ thông vào năm 2026 (DINOv2 cho embedding, FAISS cho index), điều này lại nâng cao thanh chuẩn: phần khó nằm ở việc định nghĩa *thế nào được tính là tương tự* cho ứng dụng của bạn, rồi định hình không gian embedding sao cho các khoảng cách khớp với định nghĩa đó.

Việc định hình đó chính là metric learning. Đây là một bộ môn nhỏ nhưng có đòn bẩy cao.

## Khái niệm

### Nhìn nhanh về retrieval

```mermaid
flowchart LR
    Q["Query image<br/>or text"] --> ENC["Encoder"]
    ENC --> EMB["Query embedding"]
    EMB --> IDX["FAISS index"]
    CAT["Catalogue images"] --> ENC2["Encoder (same)"] --> IDX_BUILD["Build index"]
    IDX_BUILD --> IDX
    IDX --> RANK["Top-k nearest<br/>by cosine / L2"]
    RANK --> OUT["Ranked results"]

    style ENC fill:#dbeafe,stroke:#2563eb
    style IDX fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

### Bốn nhóm loss

| Loss | Cần | Ưu điểm | Nhược điểm |
|------|----------|------|------|
| **Contrastive** | (anchor, positive) + negatives | Đơn giản, hoạt động với mọi nhãn theo cặp | Hội tụ chậm nếu không có nhiều negative |
| **Triplet** | (anchor, positive, negative) | Trực quan; kiểm soát margin trực tiếp | Hard-triplet mining tốn kém |
| **NT-Xent / InfoNCE** | Các cặp + negative được mine theo batch | Scale tốt với batch lớn | Cần batch lớn hoặc momentum queue |
| **Dựa trên proxy (ProxyNCA)** | Chỉ cần nhãn class | Nhanh, ổn định, không cần mining | Có thể overfit vào proxy trên dataset nhỏ |

Với hầu hết use case production, hãy bắt đầu bằng một backbone pretrained và chỉ thêm bước fine-tune metric learning nếu embedding có sẵn hoạt động kém trên tập test của bạn.

### Triplet loss dưới dạng công thức

```
L = max(0, ||f(a) - f(p)||^2 - ||f(a) - f(n)||^2 + margin)
```

Kéo anchor `a` lại gần positive `p`, đẩy nó ra xa negative `n`, với một `margin` đảm bảo một khoảng cách nhất định. Cấu trúc ba ảnh này tổng quát hóa được cho mọi kiểu sắp xếp theo độ tương tự.

Mining rất quan trọng: các triplet dễ (`n` đã xa `a` sẵn) đóng góp loss bằng 0; chỉ các triplet khó mới thực sự dạy cho mạng. Semi-hard mining (`n` xa hơn `p` nhưng vẫn nằm trong margin) là công thức của FaceNet năm 2016 và đến nay vẫn thống trị.

### Cosine similarity so với L2

Hai độ đo, hai quy ước:

- **Cosine**: góc giữa các vector. Yêu cầu embedding đã được L2-normalise.
- **L2**: khoảng cách Euclidean. Hoạt động trên embedding thô hoặc đã normalise, nhưng thường đi kèm với L2-normalise cộng bình phương khoảng cách L2.

Với hầu hết các mạng hiện đại, hai độ đo này tương đương nhau: `||a - b||^2 = 2 - 2 cos(a, b)` khi `||a|| = ||b|| = 1`. Hãy chọn quy ước khớp với cách bạn train embedding; trộn lẫn chúng sẽ âm thầm thay đổi ý nghĩa của "gần nhất".

### Recall@K

Metric retrieval chuẩn:

```
recall@K = tỷ lệ query mà ít nhất một kết quả đúng nằm trong top K
```

Hãy báo cáo recall@1, @5, @10 cạnh nhau. Recall@10 trên 0.95 mà recall@1 dưới 0.5 nghĩa là không gian embedding có cấu trúc đúng nhưng thứ hạng bị nhiễu, hãy thử fine-tune lâu hơn hoặc thêm một bước re-ranking.

Với phát hiện trùng lặp, precision@K quan trọng hơn vì mỗi false positive là một lỗi mà người dùng nhìn thấy. Với visual search, recall@K mới là chỉ số sản phẩm quan trọng.

### FAISS trong một đoạn văn

Facebook AI Similarity Search. Thư viện mặc định trên thực tế cho tìm kiếm nearest-neighbour. Ba lựa chọn index:

- `IndexFlatIP` / `IndexFlatL2`, brute force, chính xác tuyệt đối, không cần train. Dùng cho tới khoảng 1 triệu vector.
- `IndexIVFFlat`, phân vùng thành K cell, chỉ tìm trong vài cell gần nhất. Xấp xỉ, nhanh, cần dữ liệu để train.
- `IndexHNSW`, dựa trên graph, nhanh nhất khi có nhiều query, kích thước index lớn.

Với 100 nghìn vector, bạn nên dùng `IndexFlatIP` trên cosine similarity. Với 10 triệu, hãy dùng `IndexIVFFlat`. Với 100 triệu trở lên thì kết hợp với product quantisation (`IndexIVFPQ`).

### Retrieval cấp độ instance so với cấp độ category

Hai bài toán rất khác nhau nhưng lại dùng chung một cái tên:

- **Cấp độ category**, "tìm mèo trong catalogue của tôi." Độ tương tự có điều kiện theo class; embedding có sẵn của CLIP / DINOv2 hoạt động tốt.
- **Cấp độ instance**, "tìm *đúng sản phẩm này* trong catalogue của tôi." Cần phân biệt chi tiết giữa các object trông tương tự nhau trong cùng một class; embedding có sẵn thường hoạt động kém; fine-tune bằng metric learning là điều quan trọng.

Luôn hỏi bạn đang giải bài toán nào trước khi chọn model.

## Build It

### Bước 1: Triplet loss

```python
import torch
import torch.nn.functional as F

def triplet_loss(anchor, positive, negative, margin=0.2):
    d_ap = F.pairwise_distance(anchor, positive, p=2)
    d_an = F.pairwise_distance(anchor, negative, p=2)
    return F.relu(d_ap - d_an + margin).mean()
```

Chỉ một dòng. Hoạt động trên embedding đã L2-normalise hoặc thô.

### Bước 2: Semi-hard mining

Với một batch embedding và nhãn cho trước, tìm negative bán khó (semi-hard) khó nhất cho mỗi anchor.

```python
def semi_hard_negatives(emb, labels, margin=0.2):
    dist = torch.cdist(emb, emb)
    same_class = labels[:, None] == labels[None, :]
    diff_class = ~same_class
    N = emb.size(0)

    positives = dist.clone()
    positives[~same_class] = float("-inf")
    positives.fill_diagonal_(float("-inf"))
    pos_idx = positives.argmax(dim=1)

    semi_hard = dist.clone()
    semi_hard[same_class] = float("inf")
    d_ap = dist[torch.arange(N), pos_idx].unsqueeze(1)
    semi_hard[dist <= d_ap] = float("inf")
    neg_idx = semi_hard.argmin(dim=1)

    fallback_mask = semi_hard[torch.arange(N), neg_idx] == float("inf")
    if fallback_mask.any():
        hardest = dist.clone()
        hardest[same_class] = float("inf")
        neg_idx = torch.where(fallback_mask, hardest.argmin(dim=1), neg_idx)
    return pos_idx, neg_idx
```

Mỗi anchor nhận được positive khó nhất trong cùng class và một negative bán khó, tức xa hơn positive nhưng vẫn nằm trong margin.

### Bước 3: Recall@K

```python
def recall_at_k(query_emb, gallery_emb, query_labels, gallery_labels, k=1):
    sim = query_emb @ gallery_emb.T
    _, top_k = sim.topk(k, dim=-1)
    matches = (gallery_labels[top_k] == query_labels[:, None]).any(dim=-1)
    return matches.float().mean().item()
```

Top-k theo inner product trên embedding đã L2-normalise tương đương với top-k theo cosine. Báo cáo tỷ lệ trung bình của các query có ít nhất một neighbour đúng.

### Bước 4: Ghép lại thành một pipeline hoàn chỉnh

```python
import torch
import torch.nn as nn
from torch.optim import Adam

class Encoder(nn.Module):
    def __init__(self, in_dim=128, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, emb_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

torch.manual_seed(0)
num_classes = 6
protos = F.normalize(torch.randn(num_classes, 128), dim=-1)

def sample_batch(bs=32):
    labels = torch.randint(0, num_classes, (bs,))
    x = protos[labels] + 0.15 * torch.randn(bs, 128)
    return x, labels

enc = Encoder()
opt = Adam(enc.parameters(), lr=3e-3)

for step in range(200):
    x, y = sample_batch(32)
    emb = enc(x)
    pos_idx, neg_idx = semi_hard_negatives(emb, y)
    loss = triplet_loss(emb, emb[pos_idx], emb[neg_idx])
    opt.zero_grad(); loss.backward(); opt.step()
```

Sau vài trăm step, các cụm embedding hình thành, mỗi class một cụm.

## Use It

Các stack production năm 2026:

- **DINOv2 + FAISS**, retrieval hình ảnh tổng quát. Hoạt động tốt ngay khi dùng sẵn.
- **CLIP + FAISS**, khi query là text.
- **DINOv2 đã fine-tune + FAISS**, retrieval cấp độ instance, re-ID khuôn mặt, thời trang, e-commerce.
- **Milvus / Weaviate / Qdrant**, các lớp bọc vector DB được quản lý, xây trên nền FAISS hoặc HNSW.

Để đạt SOTA cho instance retrieval, công thức là: backbone DINOv2, thêm một embedding head, fine-tune bằng triplet loss hoặc InfoNCE trên các cặp đã gán nhãn instance, rồi index bằng FAISS.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-retrieval-loss-picker.md`, một prompt chọn triplet / InfoNCE / ProxyNCA cho một bài toán retrieval cụ thể.
- `outputs/skill-recall-at-k-runner.md`, một skill viết sẵn một evaluation harness sạch cho recall@K, có train/val/gallery split và data contract đúng chuẩn.

## Bài tập

1. **(Dễ)** Chạy ví dụ đồ chơi ở trên. Vẽ các embedding bằng PCA trước và sau khi train để thấy sáu cụm hình thành.
2. **(Trung bình)** Thêm một cài đặt ProxyNCA loss: một "proxy" học được cho mỗi class, cross-entropy chuẩn trên cosine similarity. So sánh tốc độ hội tụ với triplet loss trên dữ liệu đồ chơi.
3. **(Khó)** Lấy 1.000 ảnh validation của ImageNet, embed bằng DINOv2 qua HuggingFace, xây một FAISS flat index, và báo cáo recall@{1, 5, 10} khi query bằng chính các ảnh đó (phải bằng 1.0) và khi query bằng một split held-out với nhãn ImageNet làm ground truth.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Metric learning | "Định hình không gian" | Train một encoder sao cho khoảng cách trong không gian output của nó phản ánh một độ tương tự mục tiêu |
| Triplet loss | "Kéo và đẩy" | L = max(0, d(a, p) - d(a, n) + margin); loss kinh điển của metric learning |
| Semi-hard mining | "Negative hữu ích" | Các negative xa anchor hơn positive nhưng vẫn nằm trong margin; theo thực nghiệm là loại mang nhiều thông tin nhất |
| Proxy-based loss | "Class prototype" | Một proxy học được cho mỗi class; cross-entropy trên độ tương tự với các proxy; không cần mining theo cặp |
| Recall@K | "Tỷ lệ trúng trong top-K" | Tỷ lệ query có ít nhất một kết quả đúng trong top K |
| Instance retrieval | "Tìm đúng cái này" | Matching chi tiết, tinh vi; feature có sẵn thường hoạt động kém |
| FAISS | "Thư viện NN" | Thư viện nearest-neighbour của Facebook; hỗ trợ index chính xác và xấp xỉ |
| HNSW | "Graph index" | Hierarchical navigable small world; NN xấp xỉ nhanh với overhead bộ nhớ nhỏ |

## Đọc thêm

- [FaceNet: A Unified Embedding for Face Recognition (Schroff et al., 2015)](https://arxiv.org/abs/1503.03832), bài báo về triplet loss / semi-hard mining
- [In Defense of the Triplet Loss for Person Re-Identification (Hermans et al., 2017)](https://arxiv.org/abs/1703.07737), hướng dẫn thực hành fine-tune triplet loss
- [FAISS documentation](https://github.com/facebookresearch/faiss/wiki), mọi index, mọi đánh đổi
- [SMoT: Metric Learning Taxonomy (Kim et al., 2021)](https://arxiv.org/abs/2010.06927), khảo sát các loss hiện đại và mối liên hệ giữa chúng
