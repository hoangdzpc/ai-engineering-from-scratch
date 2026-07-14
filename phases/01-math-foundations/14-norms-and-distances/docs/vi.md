# Norm và Distance

> Distance function của bạn định nghĩa thế nào là "giống nhau" (similar). Chọn sai, mọi thứ phía sau đều hỏng theo.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors, Matrices & Operations)
**Time:** ~90 phút

## Learning Objectives

- Tự tay implement các distance function L1, L2, cosine, Mahalanobis, Jaccard, và edit distance
- Chọn đúng distance metric cho một bài toán ML cụ thể và giải thích được vì sao các lựa chọn khác thất bại
- Kết nối L1 và L2 norm với LASSO và Ridge regularization cùng vùng ràng buộc hình học (geometric constraint region) của chúng
- Chứng minh cách cùng một dataset lại cho ra các nearest neighbor khác nhau tùy theo metric sử dụng

## The Problem

Bạn có hai vector. Có thể chúng là word embedding. Có thể là user profile. Có thể là mảng pixel. Bạn cần biết: chúng gần nhau đến mức nào?

Câu trả lời phụ thuộc hoàn toàn vào distance function bạn chọn. Hai điểm dữ liệu có thể là nearest neighbor của nhau dưới metric này nhưng lại cách xa nhau dưới metric khác. KNN classifier, recommendation engine, vector database, clustering algorithm, loss function của bạn, tất cả đều phụ thuộc vào lựa chọn này. Chọn sai, model của bạn sẽ tối ưu cho một mục tiêu sai.

Không có distance nào là tốt nhất một cách tuyệt đối. L2 phù hợp với dữ liệu không gian (spatial). Cosine similarity thống trị NLP. Jaccard xử lý set. Edit distance xử lý string. Mahalanobis tính đến tương quan giữa các feature. Wasserstein di chuyển khối lượng xác suất. Mỗi cái mã hóa một giả định khác nhau về ý nghĩa của "giống nhau".

Lesson này xây dựng từ đầu mọi distance function quan trọng, chỉ ra khi nào mỗi loại là công cụ đúng, và chứng minh cách cùng một dữ liệu lại cho ra các nearest neighbor hoàn toàn khác nhau tùy theo metric bạn dùng.

## The Concept

### Norm: đo độ lớn của vector

Một norm đo "kích thước" của vector. Mọi distance function giữa hai vector đều có thể viết dưới dạng norm của hiệu giữa chúng: d(a, b) = ||a - b||. Vậy nên hiểu norm chính là hiểu distance.

### L1 Norm (Manhattan distance)

L1 norm cộng tổng giá trị tuyệt đối của tất cả các thành phần.

```
||x||_1 = |x_1| + |x_2| + ... + |x_n|
```

Nó được gọi là Manhattan distance vì đo quãng đường bạn đi trên một lưới đường phố, nơi bạn chỉ có thể di chuyển dọc theo các trục. Không có đường chéo.

```
Point A = (1, 1)
Point B = (4, 5)

L1 distance = |4-1| + |5-1| = 3 + 4 = 7

On a grid, you walk 3 blocks east and 4 blocks north.
```

Khi nào dùng L1:
- Dữ liệu sparse ở chiều cao (high-dimensional) (text feature, one-hot encoding)
- Khi bạn muốn robust trước outlier (một sai lệch cực lớn duy nhất không lấn át toàn bộ)
- Bài toán feature selection (L1 regularization thúc đẩy tính sparsity)

Kết nối với L1 regularization (Lasso): thêm ||w||_1 vào loss function sẽ phạt tổng giá trị tuyệt đối của weight. Điều này đẩy các weight nhỏ về đúng bằng 0, tạo ra feature selection tự động. L1 penalty tạo ra vùng ràng buộc hình thoi (diamond-shaped) trong không gian weight, và các góc của hình thoi nằm trên các trục, nơi một số weight bằng 0.

Kết nối với loss function: Mean Absolute Error (MAE) là L1 distance trung bình giữa prediction và target. Nó phạt mọi sai số theo hàm tuyến tính, nên robust trước outlier hơn so với MSE.

### L2 Norm (Euclidean distance)

L2 norm là khoảng cách đường thẳng. Căn bậc hai của tổng bình phương các thành phần.

```
||x||_2 = sqrt(x_1^2 + x_2^2 + ... + x_n^2)
```

Đây chính là khoảng cách bạn học trong hình học phổ thông. Pythagoras trong n chiều.

```
Point A = (1, 1)
Point B = (4, 5)

L2 distance = sqrt((4-1)^2 + (5-1)^2) = sqrt(9 + 16) = sqrt(25) = 5.0

The straight line, cutting diagonally through the grid.
```

Khi nào dùng L2:
- Dữ liệu liên tục ở chiều thấp đến trung bình
- Khi các feature có scale tương đương nhau
- Khoảng cách vật lý (dữ liệu không gian, số liệu cảm biến)
- So sánh độ giống nhau của ảnh ở mức pixel

Kết nối với L2 regularization (Ridge): thêm ||w||_2^2 vào loss function sẽ phạt các weight lớn. Khác với L1, nó không đẩy weight về đúng 0. Nó co (shrink) mọi weight về 0 theo tỷ lệ. L2 penalty tạo ra vùng ràng buộc hình tròn, nên không có góc nào nằm trên trục. Weight trở nên nhỏ nhưng hiếm khi bằng đúng 0.

Kết nối với loss function: Mean Squared Error (MSE) là trung bình của bình phương L2 distance. Việc bình phương phạt sai số lớn nặng hơn nhiều so với sai số nhỏ.

```
MAE (L1 loss):  |y - y_hat|         Linear penalty. Robust to outliers.
MSE (L2 loss):  (y - y_hat)^2       Quadratic penalty. Sensitive to outliers.
```

### Lp Norm: họ tổng quát

L1 và L2 chỉ là các trường hợp đặc biệt của Lp norm:

```
||x||_p = (|x_1|^p + |x_2|^p + ... + |x_n|^p)^(1/p)
```

Các giá trị p khác nhau tạo ra hình dạng "unit ball" khác nhau (tập hợp mọi điểm cách gốc tọa độ một khoảng bằng 1):

```
p=1:    Diamond shape      (corners on axes)
p=2:    Circle/sphere      (the usual round ball)
p=3:    Superellipse       (rounded square)
p=inf:  Square/hypercube   (flat sides along axes)
```

### L-infinity Norm (Chebyshev distance)

Khi p tiến tới vô cực, Lp norm hội tụ về giá trị tuyệt đối lớn nhất trong các thành phần.

```
||x||_inf = max(|x_1|, |x_2|, ..., |x_n|)
```

Khoảng cách giữa hai điểm được quyết định bởi chiều duy nhất mà chúng khác nhau nhiều nhất. Mọi chiều khác đều bị bỏ qua.

```
Point A = (1, 1)
Point B = (4, 5)

L-inf distance = max(|4-1|, |5-1|) = max(3, 4) = 4
```

Khi nào dùng L-infinity:
- Khi độ lệch worst-case ở bất kỳ chiều nào cũng quan trọng
- Bàn cờ trò chơi (một quân vua trong cờ vua di chuyển theo L-infinity: một bước theo bất kỳ hướng nào cũng tốn 1 chi phí)
- Dung sai sản xuất (manufacturing tolerance) (mọi chiều đều phải nằm trong spec)

### Cosine Similarity và Cosine Distance

Cosine similarity đo góc giữa hai vector, bỏ qua độ lớn (magnitude) của chúng.

```
cos_sim(a, b) = (a . b) / (||a||_2 * ||b||_2)
```

Nó nằm trong khoảng từ -1 (ngược hướng nhau) đến +1 (cùng hướng). Các vector vuông góc có cosine similarity bằng 0.

Cosine distance chuyển nó thành một distance: cosine_distance = 1 - cosine_similarity. Giá trị này nằm trong khoảng từ 0 (cùng hướng) đến 2 (ngược hướng).

```
a = (1, 0)    b = (1, 1)

cos_sim = (1*1 + 0*1) / (1 * sqrt(2)) = 1/sqrt(2) = 0.707
cos_dist = 1 - 0.707 = 0.293
```

Vì sao cosine thống trị NLP và embedding: trong văn bản, độ dài document không nên ảnh hưởng đến similarity. Một document nói về mèo dài gấp đôi một document khác cũng nói về mèo thì vẫn nên được coi là "giống nhau". Cosine similarity bỏ qua magnitude (độ dài) và chỉ quan tâm đến hướng (direction). Hai document có cùng phân bố từ nhưng độ dài khác nhau sẽ chỉ về cùng một hướng và có cosine similarity bằng 1.0.

Khi nào dùng cosine similarity:
- So sánh độ giống nhau của văn bản (TF-IDF vector, word embedding, sentence embedding)
- Bất kỳ lĩnh vực nào mà magnitude là nhiễu còn direction mới là tín hiệu
- Recommendation system (vector biểu diễn sở thích người dùng)
- Embedding search (vector database hầu như luôn dùng cosine hoặc dot product)

### Dot Product Similarity so với Cosine Similarity

Dot product của hai vector là:

```
a . b = a_1*b_1 + a_2*b_2 + ... + a_n*b_n
      = ||a|| * ||b|| * cos(angle)
```

Cosine similarity chính là dot product được chuẩn hóa theo cả hai magnitude. Khi cả hai vector đã được unit-normalized (magnitude = 1), dot product và cosine similarity hoàn toàn giống nhau.

```
If ||a|| = 1 and ||b|| = 1:
    a . b = cos(angle between a and b)
```

Khi chúng khác nhau: dot product chứa cả thông tin về magnitude. Vector có magnitude lớn hơn sẽ cho điểm dot product cao hơn. Điều này quan trọng trong một số hệ thống retrieval, nơi bạn muốn các item "phổ biến" được xếp hạng cao hơn. Magnitude đóng vai trò như một tín hiệu ngầm về chất lượng hoặc mức độ quan trọng.

```
a = (3, 0)    b = (1, 0)    c = (0, 1)

dot(a, b) = 3     dot(a, c) = 0
cos(a, b) = 1.0   cos(a, c) = 0.0

Both agree on direction, but dot product also reflects magnitude.
```

Trong thực tế:
- Dùng cosine similarity khi bạn muốn độ giống nhau thuần túy về hướng
- Dùng dot product khi magnitude mang thông tin có ý nghĩa
- Nhiều vector database (Pinecone, Weaviate, Qdrant) cho phép bạn chọn giữa hai loại này
- Nếu embedding của bạn đã được L2-normalized, việc chọn loại nào không còn quan trọng

### Mahalanobis Distance

Euclidean distance coi mọi chiều là như nhau. Nhưng nếu các feature của bạn có tương quan (correlated) hoặc có scale khác nhau, L2 sẽ cho kết quả gây hiểu lầm.

Mahalanobis distance tính đến cấu trúc covariance của dữ liệu.

```
d_M(x, y) = sqrt((x - y)^T * S^(-1) * (x - y))
```

trong đó S là ma trận covariance của dữ liệu.

Về mặt trực quan: Mahalanobis distance trước tiên khử tương quan và chuẩn hóa dữ liệu (whitening), sau đó tính L2 distance trong không gian đã biến đổi đó. Nếu S là ma trận identity (các feature không tương quan, phương sai đơn vị), Mahalanobis distance quy về đúng Euclidean distance.

```
Example: height and weight are correlated.
Someone 6'2" and 180 lbs is not unusual.
Someone 5'0" and 180 lbs is unusual.

Euclidean distance might say they are equally far from the mean.
Mahalanobis distance correctly identifies the second as an outlier
because it accounts for the height-weight correlation.
```

Khi nào dùng Mahalanobis distance:
- Phát hiện outlier (các điểm có Mahalanobis distance lớn so với mean là outlier)
- Classification khi các feature có scale và tương quan khác nhau
- Khi bạn có đủ dữ liệu để ước lượng một ma trận covariance đáng tin cậy
- Kiểm soát chất lượng trong sản xuất (giám sát quy trình đa biến, multivariate process monitoring)

### Jaccard Similarity (cho set)

Jaccard similarity đo độ chồng lấp (overlap) giữa hai set.

```
J(A, B) = |A intersect B| / |A union B|
```

Nó nằm trong khoảng từ 0 (không chồng lấp) đến 1 (hai set giống hệt nhau). Jaccard distance = 1 - Jaccard similarity.

```
A = {cat, dog, fish}
B = {cat, bird, fish, snake}

Intersection = {cat, fish}         size = 2
Union = {cat, dog, fish, bird, snake}  size = 5

Jaccard similarity = 2/5 = 0.4
Jaccard distance = 0.6
```

Khi nào dùng Jaccard:
- So sánh các set gồm tag, category, hoặc feature
- Độ giống nhau của document dựa trên sự hiện diện của từ (không phải tần suất)
- Phát hiện near-duplicate (xấp xỉ Jaccard bằng MinHash)
- So sánh các binary feature vector (dữ liệu có/không xuất hiện)
- Đánh giá mô hình segmentation (Intersection over Union chính là Jaccard)

### Edit Distance (Levenshtein Distance)

Edit distance đếm số phép biến đổi ký tự đơn tối thiểu cần thiết để biến chuỗi này thành chuỗi kia. Các phép biến đổi gồm: chèn (insert), xóa (delete), hoặc thay thế (substitute).

```
"kitten" -> "sitting"

kitten -> sitten  (substitute k -> s)
sitten -> sittin  (substitute e -> i)
sittin -> sitting (insert g)

Edit distance = 3
```

Được tính bằng dynamic programming. Điền vào một ma trận, trong đó phần tử (i, j) là edit distance giữa i ký tự đầu của chuỗi A và j ký tự đầu của chuỗi B.

```
        ""  s  i  t  t  i  n  g
    ""   0  1  2  3  4  5  6  7
    k    1  1  2  3  4  5  6  7
    i    2  2  1  2  3  4  5  6
    t    3  3  2  1  2  3  4  5
    t    4  4  3  2  1  2  3  4
    e    5  5  4  3  2  2  3  4
    n    6  6  5  4  3  3  2  3
```

Khi nào dùng edit distance:
- Kiểm tra và sửa lỗi chính tả
- Căn chỉnh trình tự DNA (với các phép biến đổi có trọng số)
- Fuzzy string matching
- Loại bỏ trùng lặp (deduplication) trong dữ liệu văn bản lộn xộn

### KL Divergence (không phải distance, nhưng được dùng như một distance)

KL divergence đo mức độ một phân phối xác suất khác với một phân phối khác. Đã được đề cập ở Lesson 09, nhưng nó thuộc về phần thảo luận này vì người ta hay dùng nó như một "distance" dù thực chất nó không phải vậy.

```
D_KL(P || Q) = sum(p(x) * log(p(x) / q(x)))
```

Tính chất quan trọng: KL divergence KHÔNG đối xứng.

```
D_KL(P || Q) != D_KL(Q || P)
```

Điều này có nghĩa là nó không thỏa mãn yêu cầu cơ bản của một distance metric. Nó cũng không thỏa mãn bất đẳng thức tam giác (triangle inequality). Đây là một divergence, không phải distance.

Forward KL (D_KL(P || Q)) mang tính "mean-seeking": Q cố gắng bao phủ tất cả các mode của P.
Reverse KL (D_KL(Q || P)) mang tính "mode-seeking": Q tập trung vào một mode duy nhất của P.

Khi bạn gặp KL divergence:
- VAE (thành phần KL trong ELBO đẩy latent distribution về gần một prior)
- Knowledge distillation (student cố gắng khớp phân phối của teacher)
- RLHF (KL penalty giữ cho model đã fine-tune ở gần base model)
- Các phương pháp policy gradient (ràng buộc việc cập nhật policy)

### Wasserstein Distance (Earth Mover's Distance)

Wasserstein distance đo lượng "công" tối thiểu cần thiết để biến một phân phối xác suất thành một phân phối khác. Hãy hình dung: nếu một phân phối là một đống đất và phân phối kia là một cái hố, bạn phải chuyển bao nhiêu đất và chuyển xa bao nhiêu?

```
W(P, Q) = inf over all transport plans gamma of E[d(x, y)]
```

Với phân phối 1D, công thức này rút gọn thành tích phân của giá trị tuyệt đối hiệu giữa các hàm phân phối tích lũy (CDF):

```
W_1(P, Q) = integral |CDF_P(x) - CDF_Q(x)| dx
```

Vì sao Wasserstein quan trọng:
- Nó là một metric thực sự (đối xứng, thỏa mãn bất đẳng thức tam giác)
- Nó cung cấp gradient ngay cả khi các phân phối không chồng lấp (trong khi KL divergence tiến tới vô cực)
- Tính chất này khiến nó trở thành trung tâm của Wasserstein GAN (WGAN), giải quyết vấn đề bất ổn khi huấn luyện GAN gốc

```
Distributions with no overlap:

P: [1, 0, 0, 0, 0]    Q: [0, 0, 0, 0, 1]

KL divergence: infinity (log of zero)
Wasserstein: 4 (move all mass 4 bins)

Wasserstein gives a meaningful gradient. KL does not.
```

Khi nào dùng Wasserstein:
- Huấn luyện GAN (WGAN, WGAN-GP)
- So sánh các phân phối có thể không chồng lấp
- Bài toán optimal transport
- Image retrieval (so sánh color histogram)

### Vì sao các tác vụ khác nhau cần các distance khác nhau

| Task | Best distance | Why |
|------|--------------|-----|
| Text similarity | Cosine | Magnitude là nhiễu, direction mới là ý nghĩa |
| Image pixel comparison | L2 | Quan hệ không gian quan trọng, các feature có scale tương đương |
| Sparse high-dim features | L1 | Robust, không khuếch đại các sai lệch lớn hiếm gặp |
| Set overlap (tags, categories) | Jaccard | Dữ liệu vốn ở dạng set, không phải vector |
| String matching | Edit distance | Các phép biến đổi khớp với trực giác chỉnh sửa của con người |
| Outlier detection | Mahalanobis | Tính đến tương quan và scale giữa các feature |
| Comparing distributions | KL divergence | Đo lượng thông tin mất đi khi dùng Q thay cho P |
| GAN training | Wasserstein | Cung cấp gradient ngay cả khi các phân phối không chồng lấp |
| Embeddings (vector DB) | Cosine or dot product | Embedding được huấn luyện để mã hóa ý nghĩa theo hướng (direction) |
| Recommendation | Dot product | Magnitude có thể mã hóa độ phổ biến hoặc độ tin cậy |
| DNA sequences | Weighted edit distance | Chi phí thay thế thay đổi theo từng cặp nucleotide |
| Manufacturing QC | L-infinity | Độ lệch worst-case ở bất kỳ chiều nào cũng quan trọng |

### Kết nối với Loss Function

Loss function chính là distance function áp dụng giữa prediction và target.

```
Loss function       Distance it uses       Behavior
MSE                 L2 squared             Penalizes large errors heavily
MAE                 L1                     Penalizes all errors equally
Huber loss          L1 for large errors,   Best of both: robust to outliers,
                    L2 for small errors    smooth gradient near zero
Cross-entropy       KL divergence          Measures distribution mismatch
Hinge loss          max(0, margin - d)     Only penalizes below margin
Triplet loss        L2 (typically)         Pulls positives close, pushes
                                           negatives away
Contrastive loss    L2                     Similar pairs close, dissimilar
                                           pairs beyond margin
```

### Kết nối với Regularization

Regularization thêm một penalty dựa trên norm của weight vào loss function.

```
L1 regularization (Lasso):   loss + lambda * ||w||_1
  -> Sparse weights. Some weights become exactly zero.
  -> Automatic feature selection.
  -> Solution has corners (non-differentiable at zero).

L2 regularization (Ridge):   loss + lambda * ||w||_2^2
  -> Small weights. All weights shrink toward zero.
  -> No feature selection (nothing goes to exactly zero).
  -> Smooth solution everywhere.

Elastic Net:                  loss + lambda_1 * ||w||_1 + lambda_2 * ||w||_2^2
  -> Combines sparsity of L1 with stability of L2.
  -> Groups of correlated features are kept or dropped together.
```

Vì sao L1 tạo ra sparsity còn L2 thì không: hãy hình dung vùng ràng buộc (constraint region) trong không gian weight 2D. L1 là một hình thoi, L2 là một hình tròn. Đường đồng mức (contour, dạng ellipse) của loss function nhiều khả năng chạm vào hình thoi tại một góc, nơi một weight bằng 0. Chúng chạm vào hình tròn tại một điểm trơn (smooth), nơi cả hai weight đều khác 0.

### Nearest Neighbor Search

Mỗi distance function đều kéo theo một bài toán tìm nearest neighbor: cho một query point, tìm các điểm gần nhất trong một dataset.

Exact nearest neighbor search có độ phức tạp O(n * d) cho mỗi query, với dataset gồm n điểm, d chiều. Với dataset lớn, cách này quá chậm.

Các thuật toán Approximate Nearest Neighbor (ANN) đánh đổi một chút độ chính xác để lấy tốc độ tăng vượt trội:

```
Algorithm         Approach                      Used by
KD-trees          Axis-aligned space partition   scikit-learn (low-dim)
Ball trees        Nested hyperspheres            scikit-learn (medium-dim)
LSH               Random hash projections        Near-duplicate detection
HNSW              Hierarchical navigable         FAISS, Qdrant, Weaviate
                  small-world graph
IVF               Inverted file index with       FAISS (billion-scale)
                  cluster-based search
Product quant.    Compress vectors, search       FAISS (memory-constrained)
                  in compressed space
```

HNSW (Hierarchical Navigable Small World) là thuật toán thống trị trong các vector database hiện đại. Nó xây dựng một graph nhiều tầng (multi-layer), trong đó mỗi node kết nối tới các nearest neighbor xấp xỉ của nó. Việc search bắt đầu ở tầng trên cùng (thưa, bước nhảy dài) rồi đi xuống tầng dưới cùng (dày, bước nhảy ngắn).

```figure
norm-unit-balls
```

## Build It

### Step 1: All norm and distance functions

Xem `code/distances.py` để có bản implementation đầy đủ. Mỗi function đều được tự tay xây dựng chỉ bằng các phép toán Python cơ bản.

### Step 2: Same data, different distances, different neighbors

Bản demo trong `distances.py` tạo một dataset, chọn một query point, và cho thấy nearest neighbor thay đổi thế nào tùy theo distance metric. Điểm "gần nhất" dưới L1 chưa chắc đã là điểm gần nhất dưới L2 hoặc cosine.

### Step 3: Embedding similarity search

Code bao gồm một bản mock embedding similarity search, tìm các "document" giống nhất với một query bằng cosine similarity so với L2 distance, cho thấy thứ hạng kết quả có thể khác nhau.

## Use It

Cách dùng thực tế phổ biến nhất: tìm các item giống nhau trong một vector database.

```python
import numpy as np

def cosine_similarity_matrix(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    X_normalized = X / norms
    return X_normalized @ X_normalized.T

embeddings = np.random.randn(1000, 768)

sim_matrix = cosine_similarity_matrix(embeddings)

query_idx = 0
similarities = sim_matrix[query_idx]
top_k = np.argsort(similarities)[::-1][1:6]
print(f"Top 5 most similar to item 0: {top_k}")
print(f"Similarities: {similarities[top_k]}")
```

Khi bạn gọi `model.encode(text)` rồi search trong một vector database, đây chính là những gì xảy ra bên trong. Embedding model ánh xạ văn bản thành vector. Vector database tính cosine similarity (hoặc dot product) giữa query vector của bạn và mọi vector đã lưu, dùng thuật toán ANN để tránh phải kiểm tra hết toàn bộ.

## Exercises

1. Tính L1, L2, và L-infinity distance giữa (1, 2, 3) và (4, 0, 6). Kiểm chứng rằng L-inf <= L2 <= L1 luôn đúng với mọi cặp điểm. Chứng minh vì sao thứ tự này luôn được đảm bảo.

2. Tạo hai vector có cosine similarity cao (> 0.9) nhưng L2 distance lớn (> 10). Giải thích về mặt hình học điều gì đang xảy ra. Sau đó tạo hai vector có cosine similarity thấp (< 0.3) nhưng L2 distance nhỏ (< 0.5).

3. Implement một function nhận vào một dataset và một query point, trả về nearest neighbor theo L1, L2, cosine, và Mahalanobis distance. Tìm một dataset mà cả bốn metric đều bất đồng về điểm nào là gần nhất.

4. Tính Wasserstein distance giữa [0.5, 0.5, 0, 0] và [0, 0, 0.5, 0.5] bằng tay, dùng phương pháp CDF. Sau đó tính giữa [0.25, 0.25, 0.25, 0.25] và [0, 0, 0.5, 0.5]. Giá trị nào lớn hơn và vì sao?

5. Implement MinHash để xấp xỉ Jaccard similarity. Sinh 100 set ngẫu nhiên, tính Jaccard chính xác cho mọi cặp, rồi so sánh với xấp xỉ MinHash dùng 50, 100, và 200 hash function. Vẽ biểu đồ sai số xấp xỉ.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Norm | "Kích thước của một vector" | Một function ánh xạ một vector thành một scalar không âm, thỏa mãn bất đẳng thức tam giác, tính thuần nhất tuyệt đối (absolute homogeneity), và chỉ bằng 0 với vector không |
| L1 norm | "Manhattan distance" | Tổng giá trị tuyệt đối của các thành phần. Tạo ra sparsity trong optimization. Robust trước outlier |
| L2 norm | "Euclidean distance" | Căn bậc hai của tổng bình phương các thành phần. Khoảng cách đường thẳng trong không gian Euclidean |
| Lp norm | "Norm tổng quát hóa" | Căn bậc p của tổng lũy thừa bậc p của các giá trị tuyệt đối thành phần. L1 và L2 là các trường hợp đặc biệt |
| L-infinity norm | "Max norm" hoặc "Chebyshev distance" | Giá trị tuyệt đối lớn nhất trong các thành phần. Giới hạn của Lp khi p tiến tới vô cực |
| Cosine similarity | "Góc giữa các vector" | Dot product được chuẩn hóa theo cả hai magnitude. Nằm trong khoảng -1 đến +1. Bỏ qua độ dài vector |
| Cosine distance | "1 trừ cosine similarity" | Chuyển cosine similarity thành một distance. Nằm trong khoảng 0 đến 2 |
| Dot product | "Cosine chưa chuẩn hóa" | Tổng các tích thành phần tương ứng. Bằng cosine similarity nhân với cả hai magnitude |
| Mahalanobis distance | "Distance có tính đến tương quan" | L2 distance trong một không gian đã được whitening (khử tương quan và chuẩn hóa) bằng ma trận covariance của dữ liệu |
| Jaccard similarity | "Độ chồng lấp của set" | Kích thước phần giao chia cho kích thước phần hợp. Dùng cho set, không phải vector |
| Edit distance | "Levenshtein distance" | Số phép chèn, xóa, và thay thế tối thiểu để biến chuỗi này thành chuỗi kia |
| KL divergence | "Distance giữa các phân phối" | Không phải một distance thực sự (không đối xứng). Đo số bit dư ra khi dùng Q để mã hóa P |
| Wasserstein distance | "Earth mover's distance" | Lượng công tối thiểu để vận chuyển khối lượng từ phân phối này sang phân phối khác. Một metric thực sự |
| Approximate nearest neighbor | "ANN search" | Các thuật toán (HNSW, LSH, IVF) tìm các điểm gần nhất xấp xỉ nhanh hơn nhiều so với search chính xác |
| HNSW | "Thuật toán của vector DB" | Hierarchical Navigable Small World graph. Graph nhiều tầng để tìm nearest neighbor xấp xỉ nhanh |
| L1 regularization | "Lasso" | Thêm L1 norm của weight vào loss. Đẩy weight về 0 (sparsity) |
| L2 regularization | "Ridge" hoặc "weight decay" | Thêm bình phương L2 norm của weight vào loss. Co weight về 0 nhưng không tạo sparsity |
| Elastic Net | "L1 + L2" | Kết hợp L1 và L2 regularization. Xử lý các nhóm feature tương quan tốt hơn so với dùng riêng lẻ |

## Further Reading

- [FAISS: A Library for Efficient Similarity Search](https://github.com/facebookresearch/faiss) - thư viện của Meta cho ANN search ở quy mô tỷ điểm dữ liệu
- [Wasserstein GAN (Arjovsky et al., 2017)](https://arxiv.org/abs/1701.07875) - bài báo giới thiệu Earth Mover's distance vào GAN
- [Locality-Sensitive Hashing (Indyk & Motwani, 1998)](https://dl.acm.org/doi/10.1145/276698.276876) - thuật toán ANN nền tảng
- [Efficient Estimation of Word Representations (Mikolov et al., 2013)](https://arxiv.org/abs/1301.3781) - Word2Vec, nơi cosine similarity trở thành lựa chọn mặc định cho embedding
- [sklearn.neighbors documentation](https://scikit-learn.org/stable/modules/neighbors.html) - hướng dẫn thực hành về distance metric và thuật toán neighbor trong scikit-learn
