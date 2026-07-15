# K-Nearest Neighbors và Distances

> Lưu lại tất cả. Dự đoán bằng cách nhìn vào các neighbor xung quanh. Thuật toán đơn giản nhất nhưng thực sự hoạt động.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 1 (Lesson 14 Norms and Distances)
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Triển khai KNN classification và regression từ đầu, với K có thể cấu hình và distance-weighted voting
- So sánh các distance metric L1, L2, cosine, và Minkowski, và chọn ra metric phù hợp cho từng loại dữ liệu
- Giải thích curse of dimensionality và chứng minh vì sao KNN suy giảm hiệu năng trong không gian nhiều chiều
- Xây dựng một KD-tree để tìm kiếm nearest neighbor hiệu quả, và phân tích khi nào nó vượt trội hơn brute-force

## Vấn đề

Bạn có một dataset. Một điểm dữ liệu mới xuất hiện. Bạn cần phân loại nó hoặc dự đoán giá trị của nó. Thay vì học các tham số từ dữ liệu (như linear regression hay SVM), bạn chỉ cần tìm K điểm training gần điểm mới nhất và để chúng "vote".

Đây chính là K-nearest neighbors. Không có giai đoạn training. Không có tham số cần học. Không có loss function cần minimize. Bạn lưu lại toàn bộ training set và tính distance ngay tại thời điểm dự đoán.

Nghe có vẻ đơn giản đến mức khó tin là nó hoạt động. Nhưng KNN lại cạnh tranh đáng ngạc nhiên với nhiều bài toán, đặc biệt với các dataset nhỏ đến trung bình, và việc hiểu sâu về nó sẽ hé lộ những khái niệm nền tảng: việc lựa chọn distance metric (liên hệ tới Phase 1 Lesson 14), curse of dimensionality, và sự khác biệt giữa lazy learning và eager learning.

KNN cũng xuất hiện khắp nơi trong AI hiện đại, chỉ là dưới những cái tên khác nhau. Vector database thực chất là KNN search trên embedding. Retrieval-augmented generation (RAG) tìm K đoạn tài liệu (document chunk) gần nhất. Recommendation system tìm những user hoặc item tương tự nhau. Thuật toán vẫn là một. Chỉ có quy mô và cấu trúc dữ liệu là khác.

## Khái niệm

### KNN hoạt động như thế nào

Cho một dataset gồm các điểm đã được gán nhãn và một điểm query mới:

1. Tính distance từ query đến mọi điểm trong dataset
2. Sắp xếp theo distance
3. Lấy K điểm gần nhất
4. Với classification: majority vote (bỏ phiếu theo số đông) trong số K neighbor
5. Với regression: lấy trung bình (hoặc trung bình có trọng số) giá trị của K neighbor

```mermaid
graph TD
    Q["Query point ?"] --> D["Compute distances<br>to all training points"]
    D --> S["Sort by distance"]
    S --> K["Select K nearest"]
    K --> C{"Classification<br>or Regression?"}
    C -->|Classification| V["Majority vote"]
    C -->|Regression| A["Average values"]
    V --> P["Prediction"]
    A --> P
```

Đó là toàn bộ thuật toán. Không có fitting. Không có gradient descent. Không có epoch.

### Chọn K

K là hyperparameter duy nhất. Nó kiểm soát bias-variance trade-off:

| K | Hành vi |
|---|----------|
| K = 1 | Decision boundary đi theo từng điểm một. Training error bằng 0. Variance cao. Overfit |
| K nhỏ (3-5) | Nhạy với cấu trúc cục bộ (local structure). Có thể nắm bắt các boundary phức tạp |
| K lớn | Boundary mượt hơn. Chống nhiễu tốt hơn. Có thể underfit |
| K = N | Dự đoán class chiếm đa số cho mọi điểm. Bias cao nhất |

Một điểm khởi đầu phổ biến là K = sqrt(N) với dataset gồm N điểm. Nên dùng K lẻ cho bài toán binary classification để tránh hòa phiếu (tie).

```mermaid
graph LR
    subgraph "K=1 (overfitting)"
        A["Jagged boundary<br>follows every point"]
    end
    subgraph "K=15 (good)"
        B["Smooth boundary<br>captures true pattern"]
    end
    subgraph "K=N (underfitting)"
        C["Flat boundary<br>predicts majority class"]
    end
    A -->|"increase K"| B -->|"increase K"| C
```

### Distance metric

Hàm distance định nghĩa "gần" nghĩa là gì. Metric khác nhau sẽ cho ra tập neighbor khác nhau, và do đó dự đoán khác nhau.

**L2 (Euclidean)** là lựa chọn mặc định. Đây là khoảng cách đường thẳng (straight-line distance).

```
d(a, b) = sqrt(sum((a_i - b_i)^2))
```

Nhạy cảm với scale của feature. Luôn chuẩn hóa (standardize) feature trước khi dùng L2 với KNN.

**L1 (Manhattan)** cộng dồn các sai khác tuyệt đối. Chống outlier tốt hơn L2 vì nó không bình phương sai khác.

```
d(a, b) = sum(|a_i - b_i|)
```

**Cosine distance** đo góc giữa các vector, bỏ qua độ lớn (magnitude). Rất cần thiết với dữ liệu text và embedding.

```
d(a, b) = 1 - (a . b) / (||a|| * ||b||)
```

**Minkowski** tổng quát hóa cả L1 và L2 thông qua tham số p.

```
d(a, b) = (sum(|a_i - b_i|^p))^(1/p)

p=1: Manhattan
p=2: Euclidean
p->inf: Chebyshev (max absolute difference)
```

Nên dùng metric nào phụ thuộc vào loại dữ liệu:

| Loại dữ liệu | Metric tốt nhất | Vì sao |
|-----------|------------|-----|
| Feature dạng số, cùng scale | L2 (Euclidean) | Mặc định, phù hợp với spatial data |
| Feature dạng số, có outlier | L1 (Manhattan) | Chống nhiễu, không khuếch đại sai khác lớn |
| Text embedding | Cosine | Magnitude là nhiễu, hướng (direction) mới là ý nghĩa |
| Dữ liệu sparse nhiều chiều | Cosine hoặc L1 | L2 chịu tác động nặng của curse of dimensionality |
| Nhiều loại trộn lẫn | Distance tùy biến | Kết hợp metric theo từng loại feature |

### Weighted KNN

KNN chuẩn cho mọi K neighbor trọng số ngang nhau. Nhưng một neighbor ở distance 0.1 rõ ràng phải quan trọng hơn một neighbor ở distance 5.0.

**Distance-weighted KNN** gán trọng số cho mỗi neighbor tỉ lệ nghịch với distance:

```
weight_i = 1 / (distance_i + epsilon)

For classification: weighted vote
For regression:     weighted average = sum(w_i * y_i) / sum(w_i)
```

Epsilon giúp tránh chia cho 0 khi query point trùng khớp hoàn toàn với một training point.

Weighted KNN ít nhạy cảm hơn với việc chọn K, vì các neighbor ở xa đóng góp rất ít, bất kể K là bao nhiêu.

### Curse of dimensionality

Hiệu năng KNN suy giảm trong không gian nhiều chiều. Đây không phải là một mối lo mơ hồ. Đây là một sự thật toán học.

**Vấn đề 1: distance hội tụ về nhau.** Khi số chiều tăng lên, tỉ lệ giữa distance lớn nhất và distance nhỏ nhất tiến gần về 1. Mọi điểm trở nên "xa" query gần như ngang nhau.

```
In d dimensions, for random uniform points:

d=2:    max_dist / min_dist = varies widely
d=100:  max_dist / min_dist ~ 1.01
d=1000: max_dist / min_dist ~ 1.001

When all distances are nearly equal, "nearest" is meaningless.
```

**Vấn đề 2: thể tích bùng nổ.** Để bao phủ được K neighbor trong một tỉ lệ cố định của dữ liệu, bạn cần mở rộng bán kính tìm kiếm để bao phủ một phần lớn hơn nhiều của feature space. "Vùng lân cận" (neighborhood) trong không gian nhiều chiều bao trùm gần như toàn bộ không gian.

**Vấn đề 3: các góc chiếm ưu thế.** Trong một hypercube đơn vị d chiều, phần lớn thể tích tập trung gần các góc chứ không phải ở tâm. Một hình cầu nội tiếp trong hình lập phương chỉ chứa một phần thể tích ngày càng nhỏ khi d tăng.

Hệ quả thực tế: KNN hoạt động tốt với khoảng 20-50 feature. Vượt quá mức đó, bạn cần giảm chiều dữ liệu (PCA, UMAP, t-SNE) trước khi áp dụng KNN, hoặc cần dùng các cấu trúc tìm kiếm dạng cây (tree-based search) khai thác được số chiều nội tại thấp hơn của dữ liệu.

### KD-tree: tìm kiếm nearest neighbor nhanh

Brute-force KNN tính distance từ query đến mọi training point. Chi phí là O(n * d) cho mỗi query. Với dataset lớn, cách này quá chậm.

KD-tree phân chia không gian một cách đệ quy dọc theo các trục feature. Ở mỗi level, nó chia dữ liệu theo một chiều tại giá trị trung vị (median).

```mermaid
graph TD
    R["Split on x1 at 5.0"] -->|"x1 <= 5.0"| L["Split on x2 at 3.0"]
    R -->|"x1 > 5.0"| RR["Split on x2 at 7.0"]
    L -->|"x2 <= 3.0"| LL["Leaf: 3 points"]
    L -->|"x2 > 3.0"| LR["Leaf: 4 points"]
    RR -->|"x2 <= 7.0"| RL["Leaf: 2 points"]
    RR -->|"x2 > 7.0"| RRR["Leaf: 5 points"]
```

Để tìm nearest neighbor, ta duyệt cây xuống đến leaf chứa query, sau đó quay lui (backtrack) và chỉ kiểm tra các partition lân cận nếu chúng có khả năng chứa điểm gần hơn.

Thời gian query trung bình: O(log n) với số chiều thấp. Nhưng KD-tree suy giảm về O(n) khi số chiều cao (d > 20), vì bước backtracking loại bỏ được ngày càng ít nhánh hơn.

### Ball tree: tốt hơn với số chiều trung bình

Ball tree phân chia dữ liệu thành các hình cầu (hypersphere) lồng nhau, thay vì các hộp thẳng theo trục (axis-aligned box). Mỗi node định nghĩa một quả bóng (center + radius) chứa toàn bộ điểm trong subtree đó.

Ưu điểm so với KD-tree:
- Hoạt động tốt hơn ở số chiều trung bình (lên đến ~50)
- Xử lý được cấu trúc không thẳng theo trục
- Bounding volume chặt hơn, giúp cắt tỉa (prune) được nhiều nhánh hơn khi tìm kiếm

Cả KD-tree lẫn ball tree đều là thuật toán chính xác (exact). Với tìm kiếm quy mô thực sự lớn (hàng triệu điểm, hàng trăm chiều), người ta dùng các phương pháp approximate nearest neighbor (HNSW, IVF, product quantization). Các phương pháp này được trình bày trong Phase 1 Lesson 14.

### Lazy learning và eager learning

KNN là một lazy learner: nó không làm gì ở thời điểm training, và làm toàn bộ công việc ở thời điểm dự đoán. Hầu hết các thuật toán khác (linear regression, SVM, neural network) là eager learner: chúng thực hiện tính toán nặng ở thời điểm training để xây dựng một model gọn nhẹ, để việc dự đoán sau đó diễn ra nhanh.

| Khía cạnh | Lazy (KNN) | Eager (SVM, neural net) |
|--------|------------|------------------------|
| Thời gian training | O(1), chỉ lưu dữ liệu | O(n * epochs) |
| Thời gian dự đoán | O(n * d) mỗi query | O(d) hoặc O(số tham số) |
| Bộ nhớ khi dự đoán | Lưu toàn bộ training set | Chỉ lưu tham số model |
| Thích ứng với dữ liệu mới | Thêm điểm ngay lập tức | Phải retrain model |
| Decision boundary | Ngầm định, tính ngay khi cần | Tường minh, cố định sau training |

Lazy learning là lựa chọn lý tưởng khi:
- Dataset thay đổi thường xuyên (thêm/xóa điểm mà không cần retrain)
- Bạn chỉ cần dự đoán cho rất ít query
- Bạn muốn thời gian training bằng 0
- Dataset đủ nhỏ để brute-force search vẫn đủ nhanh

### KNN cho regression

Thay vì majority voting, KNN cho regression lấy trung bình các giá trị target của K neighbor.

```
prediction = (1/K) * sum(y_i for i in K nearest neighbors)

Or with distance weighting:
prediction = sum(w_i * y_i) / sum(w_i)
where w_i = 1 / distance_i
```

KNN regression cho ra dự đoán dạng piecewise-constant (hoặc piecewise-smooth nếu có weighting). Nó không thể ngoại suy (extrapolate) vượt ra ngoài phạm vi của training data. Nếu training target đều nằm trong khoảng 0 đến 100, KNN sẽ không bao giờ dự đoán ra 200.

```figure
knn-smoothness
```

## Tự Thực Hiện

### Bước 1: Các hàm distance

Triển khai L1, L2, cosine, và Minkowski distance. Các hàm này liên hệ trực tiếp với Phase 1 Lesson 14.

```python
import math

def l2_distance(a, b):
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))

def l1_distance(a, b):
    return sum(abs(ai - bi) for ai, bi in zip(a, b))

def cosine_distance(a, b):
    dot_val = sum(ai * bi for ai, bi in zip(a, b))
    norm_a = math.sqrt(sum(ai ** 2 for ai in a))
    norm_b = math.sqrt(sum(bi ** 2 for bi in b))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - dot_val / (norm_a * norm_b)

def minkowski_distance(a, b, p=2):
    if p == float('inf'):
        return max(abs(ai - bi) for ai, bi in zip(a, b))
    return sum(abs(ai - bi) ** p for ai, bi in zip(a, b)) ** (1 / p)
```

### Bước 2: KNN classifier và regressor

Xây dựng KNN đầy đủ với K có thể cấu hình, distance metric tùy chọn, và distance weighting tùy chọn.

```python
class KNN:
    def __init__(self, k=5, distance_fn=l2_distance, weighted=False,
                 task="classification"):
        self.k = k
        self.distance_fn = distance_fn
        self.weighted = weighted
        self.task = task
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        return [self._predict_one(x) for x in X]
```

### Bước 3: KD-tree cho tìm kiếm hiệu quả

Xây dựng một KD-tree từ đầu, phân chia đệ quy theo trung vị (median) của từng chiều.

```python
class KDTree:
    def __init__(self, X, indices=None, depth=0):
        # Recursively partition the data
        self.axis = depth % len(X[0])
        # Split on median of the current axis
        ...

    def query(self, point, k=1):
        # Traverse to leaf, then backtrack
        ...
```

Xem `code/knn.py` để có bản triển khai đầy đủ, cùng toàn bộ helper method và demo.

### Bước 4: Feature scaling

KNN đòi hỏi feature scaling vì distance rất nhạy với độ lớn của feature. Một feature nằm trong khoảng 0 đến 1000 sẽ lấn át hoàn toàn một feature nằm trong khoảng 0 đến 1.

```python
def standardize(X):
    n = len(X)
    d = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = [
        max(1e-10, (sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n) ** 0.5)
        for j in range(d)
    ]
    return [[((X[i][j] - means[j]) / stds[j]) for j in range(d)] for i in range(n)], means, stds
```

## Ứng Dụng Thực Tế

Với scikit-learn:

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
])
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.4f}")
```

Scikit-learn tự động dùng KD-tree hoặc ball tree khi dataset đủ lớn và số chiều đủ thấp. Với dữ liệu nhiều chiều, nó sẽ chuyển về brute force. Bạn có thể kiểm soát việc này qua tham số `algorithm`.

Với tìm kiếm nearest neighbor quy mô lớn (hàng triệu vector), hãy dùng FAISS, Annoy, hoặc một vector database:

```python
import faiss

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
distances, indices = index.search(query_vectors, k=5)
```

## Bài Tập

1. Triển khai KNN classification trên một dataset 2D với 3 class. Vẽ decision boundary với K=1, K=5, K=15, và K=N. Quan sát quá trình chuyển từ overfitting sang underfitting.

2. Sinh 1000 điểm ngẫu nhiên trong không gian 2, 5, 10, 50, 100, và 500 chiều. Với mỗi số chiều, tính tỉ lệ giữa pairwise distance lớn nhất và nhỏ nhất. Vẽ đồ thị tỉ lệ này theo số chiều để minh họa curse of dimensionality.

3. So sánh distance L1, L2, và cosine cho KNN trên bài toán text classification (dùng vector TF-IDF). Metric nào cho accuracy tốt nhất? Vì sao cosine thường thắng thế với text?

4. Triển khai một KD-tree và đo thời gian query so với brute force cho dataset gồm 1k, 10k, và 100k điểm, ở số chiều 2D, 10D, và 50D. Ở số chiều nào thì KD-tree không còn nhanh hơn brute force nữa?

5. Xây dựng một weighted KNN regressor cho y = sin(x) + noise. So sánh với KNN không weighting ở K=3, 10, 30. Chứng minh rằng weighting cho ra dự đoán mượt hơn, đặc biệt với K lớn.

## Thuật Ngữ Chính

| Thuật ngữ | Ý nghĩa thực sự |
|------|----------------------|
| K-nearest neighbors | Thuật toán non-parametric, dự đoán bằng cách tìm K training point gần query nhất |
| Lazy learning | Không tính toán gì ở thời điểm training. Toàn bộ công việc diễn ra ở thời điểm dự đoán. KNN là ví dụ điển hình |
| Eager learning | Tính toán nặng ở thời điểm training để xây dựng một model gọn nhẹ. Hầu hết thuật toán ML đều là eager |
| Curse of dimensionality | Trong không gian nhiều chiều, các distance hội tụ về nhau và neighborhood mở rộng ra bao trùm gần hết không gian, khiến KNN mất hiệu quả |
| KD-tree | Cây nhị phân phân chia không gian đệ quy dọc theo các trục feature. Query O(log n) ở số chiều thấp |
| Ball tree | Cây gồm các hypersphere lồng nhau. Hoạt động tốt hơn KD-tree ở số chiều trung bình (lên đến ~50) |
| Weighted KNN | Neighbor được gán trọng số tỉ lệ nghịch với distance. Neighbor càng gần càng ảnh hưởng nhiều đến dự đoán |
| Feature scaling | Chuẩn hóa feature về các khoảng giá trị tương đương nhau. Bắt buộc với các phương pháp dựa trên distance như KNN |
| Majority vote | Phân loại bằng cách đếm xem class nào phổ biến nhất trong số K neighbor |
| Brute force search | Tính distance đến mọi training point. O(n*d) mỗi query. Chính xác nhưng chậm với n lớn |
| Approximate nearest neighbor | Các thuật toán (HNSW, LSH, IVF) tìm ra điểm gần đúng nearest nhanh hơn nhiều so với exact search |
| Voronoi diagram | Cách phân chia không gian mà mỗi vùng chứa toàn bộ các điểm gần một training point nhất định hơn bất kỳ training point nào khác. KNN với K=1 tạo ra các boundary kiểu Voronoi |

## Đọc Thêm

- [Cover & Hart: Nearest Neighbor Pattern Classification (1967)](https://ieeexplore.ieee.org/document/1053964) - bài báo nền tảng về KNN, chứng minh error rate của nó tối đa gấp đôi Bayes optimal
- [Friedman, Bentley, Finkel: An Algorithm for Finding Best Matches in Logarithmic Expected Time (1977)](https://dl.acm.org/doi/10.1145/355744.355745) - bài báo gốc về KD-tree
- [Beyer et al.: When Is "Nearest Neighbor" Meaningful? (1999)](https://link.springer.com/chapter/10.1007/3-540-49257-7_15) - phân tích hình thức về curse of dimensionality cho nearest neighbor
- [scikit-learn Nearest Neighbors documentation](https://scikit-learn.org/stable/modules/neighbors.html) - hướng dẫn thực hành với hướng dẫn chọn thuật toán
- [FAISS: A Library for Efficient Similarity Search](https://github.com/facebookresearch/faiss) - thư viện của Meta cho tìm kiếm approximate nearest neighbor quy mô tỷ điểm dữ liệu
