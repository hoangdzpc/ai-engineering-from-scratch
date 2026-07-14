# Giảm chiều dữ liệu (Dimensionality Reduction)

> Dữ liệu nhiều chiều vẫn có cấu trúc bên trong. Bạn chỉ cần nhìn từ đúng góc độ là thấy được.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors, Matrices & Operations), 03 (Eigenvalues & Eigenvectors), 06 (Probability & Distributions)
**Time:** ~90 phút

## Learning Objectives

- Cài đặt PCA từ đầu: center dữ liệu, tính covariance matrix, eigendecompose, rồi project
- Dùng explained variance ratio và elbow method để chọn số principal component
- So sánh PCA, t-SNE và UMAP khi visualize các chữ số MNIST trong không gian 2D, và giải thích đánh đổi giữa chúng
- Áp dụng kernel PCA với RBF kernel để tách các cấu trúc dữ liệu phi tuyến (nonlinear) mà PCA thông thường không xử lý được

## The Problem

Bạn có một dataset với 784 feature cho mỗi sample. Có thể đó là giá trị pixel của các chữ số viết tay. Có thể là mức biểu hiện gen (gene expression). Có thể là tín hiệu hành vi người dùng. Bạn không thể hình dung 784 chiều. Bạn không thể vẽ đồ thị chúng. Thậm chí bạn cũng không thể tưởng tượng nổi.

Nhưng phần lớn trong số 784 feature đó là dư thừa. Thông tin thực sự chỉ nằm trên một bề mặt nhỏ hơn nhiều. Một chữ "7" viết tay không cần đến 784 con số độc lập để mô tả. Nó chỉ cần vài con số: góc nghiêng của nét bút, độ dài của gạch ngang, độ nghiêng của nó. Phần còn lại chỉ là nhiễu.

Dimensionality reduction đi tìm bề mặt nhỏ hơn đó. Nó lấy dữ liệu 784 chiều của bạn và nén lại còn 2, 10, hay 50 chiều, trong khi vẫn giữ được cấu trúc quan trọng.

## The Concept

### The curse of dimensionality (lời nguyền của số chiều)

Không gian nhiều chiều rất phản trực giác (unintuitive). Có ba điều xảy ra khi số chiều tăng lên.

**Khoảng cách trở nên vô nghĩa.** Trong không gian nhiều chiều, khoảng cách giữa hai điểm ngẫu nhiên bất kỳ hội tụ về cùng một giá trị. Nếu mọi điểm cách các điểm khác gần như cùng một khoảng cách, thì nearest-neighbor search sẽ không còn hoạt động.

```
Dimension    Avg distance ratio (max/min between random points)
2            ~5.0
10           ~1.8
100          ~1.2
1000         ~1.02
```

**Thể tích dồn về các góc.** Một unit hypercube trong d chiều có 2^d góc. Ở 100 chiều, gần như toàn bộ thể tích nằm ở các góc, cách xa tâm. Các điểm dữ liệu dạt hết ra rìa, khiến model của bạn "đói" dữ liệu ở phần bên trong.

**Bạn cần lượng dữ liệu tăng theo cấp số mũ.** Để giữ nguyên mật độ mẫu (density of samples) trong một không gian, đi từ 2D lên 20D nghĩa là bạn cần nhiều hơn 10^18 lần dữ liệu. Bạn sẽ không bao giờ có đủ. Giảm số chiều giúp đưa mật độ dữ liệu trở về mức khả thi.

### PCA: tìm những hướng quan trọng

Principal Component Analysis (PCA) tìm ra các trục mà dữ liệu của bạn biến thiên (vary) nhiều nhất. Nó xoay hệ tọa độ sao cho trục đầu tiên nắm bắt phần variance lớn nhất, trục thứ hai nắm bắt phần lớn tiếp theo, và cứ thế tiếp tục.

Thuật toán:

```
1. Center the data        (subtract the mean from each feature)
2. Compute covariance     (how features move together)
3. Eigendecomposition     (find the principal directions)
4. Sort by eigenvalue     (biggest variance first)
5. Project               (keep top k eigenvectors, drop the rest)
```

Tại sao lại dùng eigendecomposition? Covariance matrix là ma trận đối xứng (symmetric) và positive semi-definite. Các eigenvector của nó là những hướng trực giao (orthogonal) trong không gian feature. Eigenvalue cho biết mỗi hướng đó nắm bắt được bao nhiêu variance. Eigenvector có eigenvalue lớn nhất chỉ theo hướng có variance lớn nhất.

```mermaid
graph LR
    A["Original data (2D)\nData spread in both\nx and y directions"] -->|"PCA rotation"| B["After PCA\nPC1 captures the elongated spread\nPC2 captures the narrow spread\nDrop PC2 and you lose little info"]
```

- **Before PCA:** Đám mây dữ liệu trải rộng theo đường chéo trên cả trục x và y
- **After PCA:** Hệ tọa độ được xoay sao cho PC1 trùng với hướng có variance lớn nhất (phần trải dài) và PC2 trùng với hướng có variance nhỏ nhất (phần hẹp)
- **Dimensionality reduction:** Bỏ PC2 và project dữ liệu lên PC1 chỉ làm mất rất ít thông tin

### Explained variance ratio

Mỗi principal component nắm bắt một phần của tổng variance. Explained variance ratio cho biết phần đó là bao nhiêu.

```
Component    Eigenvalue    Explained ratio    Cumulative
PC1          4.73          0.473              0.473
PC2          2.51          0.251              0.724
PC3          1.12          0.112              0.836
PC4          0.89          0.089              0.925
...
```

Khi cumulative explained variance đạt tới 0.95, nghĩa là chừng đó component đã nắm bắt được 95% thông tin. Mọi thứ sau đó phần lớn chỉ là nhiễu.

### Chọn số lượng component

Ba chiến lược:

1. **Threshold.** Giữ đủ số component để giải thích được 90-95% variance.
2. **Elbow method.** Vẽ đồ thị explained variance theo từng component. Tìm điểm giảm mạnh đột ngột (sharp drop-off).
3. **Downstream performance.** Dùng PCA như bước tiền xử lý (preprocessing). Quét qua các giá trị k và đo accuracy của model. k tốt nhất là nơi accuracy chững lại (plateau).

### t-SNE: giữ lại các neighborhood (vùng lân cận)

t-Distributed Stochastic Neighbor Embedding (t-SNE) được thiết kế cho mục đích visualization. Nó ánh xạ dữ liệu nhiều chiều xuống 2D (hoặc 3D) trong khi vẫn giữ nguyên mối quan hệ "điểm nào gần điểm nào".

Trực giác đằng sau: trong không gian gốc, tính một phân phối xác suất (probability distribution) trên các cặp điểm dựa theo khoảng cách giữa chúng. Các điểm gần nhau nhận xác suất cao. Các điểm xa nhau nhận xác suất thấp. Sau đó tìm một cách sắp xếp trong 2D sao cho cùng phân phối xác suất đó vẫn đúng. Những điểm là hàng xóm của nhau trong không gian 784 chiều sẽ vẫn là hàng xóm trong 2D.

Các tính chất chính của t-SNE:
- Phi tuyến (non-linear). Nó có thể "trải phẳng" các manifold phức tạp mà PCA không làm được.
- Ngẫu nhiên (stochastic). Mỗi lần chạy cho ra một layout khác nhau.
- Tham số perplexity kiểm soát số lượng hàng xóm được xét đến (khoảng phổ biến: 5-50).
- Khoảng cách giữa các cluster trong kết quả đầu ra không có ý nghĩa gì. Chỉ bản thân các cluster mới có ý nghĩa.
- Chậm với dataset lớn. Mặc định có độ phức tạp O(n^2).

### UMAP: nhanh hơn, giữ cấu trúc toàn cục tốt hơn

Uniform Manifold Approximation and Projection (UMAP) hoạt động tương tự t-SNE nhưng có hai ưu điểm:
- Nhanh hơn. Nó dùng approximate nearest-neighbor graph thay vì tính toàn bộ khoảng cách theo từng cặp điểm.
- Cấu trúc toàn cục (global structure) tốt hơn. Vị trí tương đối giữa các cluster trong kết quả đầu ra thường có ý nghĩa hơn so với t-SNE.

UMAP xây dựng một weighted graph trong không gian nhiều chiều (gọi là "fuzzy topological representation"), rồi tìm một layout ít chiều hơn sao cho giữ được graph này tốt nhất có thể.

Các tham số quan trọng:
- `n_neighbors`: số lượng hàng xóm dùng để định nghĩa cấu trúc cục bộ (local structure), tương tự perplexity. Giá trị càng cao thì càng giữ được nhiều cấu trúc toàn cục.
- `min_dist`: mức độ các điểm túm lại gần nhau trong kết quả đầu ra. Giá trị càng thấp thì cluster càng dày đặc (dense).

### Khi nào dùng phương pháp nào

| Method | Use case | Preserves | Speed |
|--------|----------|-----------|-------|
| PCA | Preprocessing before training | Global variance | Fast (exact), works on millions of samples |
| PCA | Quick exploratory visualization | Linear structure | Fast |
| t-SNE | Publication-quality 2D plots | Local neighborhoods | Slow (< 10k samples ideal) |
| UMAP | 2D visualization at scale | Local + some global structure | Medium (handles millions) |
| PCA | Feature reduction for models | Variance-ranked features | Fast |
| t-SNE / UMAP | Understanding cluster structure | Cluster separation | Medium to slow |

Quy tắc chung: dùng PCA cho preprocessing và nén dữ liệu (data compression). Dùng t-SNE hoặc UMAP khi bạn cần visualize cấu trúc trong 2D.

### Kernel PCA

PCA thông thường chỉ tìm được các linear subspace. Nó xoay hệ tọa độ và bỏ bớt trục. Nhưng nếu dữ liệu nằm trên một manifold phi tuyến thì sao? Một vòng tròn trong 2D không thể tách bằng bất kỳ đường thẳng nào. PCA thông thường sẽ bó tay.

Kernel PCA áp dụng PCA trong một không gian feature nhiều chiều được sinh ra bởi một kernel function, mà không cần tính tường minh tọa độ trong không gian đó. Đây chính là kernel trick, ý tưởng giống hệt cái đứng sau SVM.

Thuật toán:
1. Tính kernel matrix K với K_ij = k(x_i, x_j)
2. Center kernel matrix trong không gian feature
3. Eigendecompose kernel matrix đã được center
4. Các eigenvector đứng đầu (scale theo 1/sqrt(eigenvalue)) chính là các phép project

Một số kernel function phổ biến:

| Kernel | Formula | Good for |
|--------|---------|----------|
| RBF (Gaussian) | exp(-gamma * \|\|x - y\|\|^2) | Most nonlinear data, smooth manifolds |
| Polynomial | (x . y + c)^d | Polynomial relationships |
| Sigmoid | tanh(alpha * x . y + c) | Neural network-like mappings |

Khi nào dùng kernel PCA so với PCA thông thường:

| Criterion | Standard PCA | Kernel PCA |
|-----------|-------------|------------|
| Data structure | Linear subspace | Nonlinear manifold |
| Speed | O(min(n^2 d, d^2 n)) | O(n^2 d + n^3) |
| Interpretability | Components are linear combinations of features | Components lack direct feature interpretation |
| Scalability | Works on millions of samples | Kernel matrix is n x n, memory-limited |
| Reconstruction | Direct inverse transform | Requires pre-image approximation |

Ví dụ kinh điển: hai vòng tròn đồng tâm (concentric circles) trong 2D, một vòng nằm trong vòng kia. PCA thông thường project cả hai lên cùng một đường thẳng, vô dụng cho bài toán classification. Kernel PCA với RBF kernel ánh xạ vòng tròn trong và vòng tròn ngoài vào hai vùng khác nhau, khiến chúng trở nên phân tách tuyến tính được (linearly separable).

### Reconstruction Error

Dimensionality reduction của bạn tốt đến đâu? Bạn đã nén 784 chiều xuống còn 50. Vậy bạn đã mất gì?

Đo reconstruction error:
1. Project dữ liệu xuống k chiều: X_reduced = X @ W_k
2. Reconstruct lại: X_hat = X_reduced @ W_k^T
3. Tính MSE: mean((X - X_hat)^2)

Với PCA, reconstruction error có một mối quan hệ rất rõ ràng với explained variance:

```
Reconstruction error = sum of eigenvalues NOT included
Total variance = sum of ALL eigenvalues
Fraction lost = (sum of dropped eigenvalues) / (sum of all eigenvalues)
```

Explained variance ratio của mỗi component là:

```
explained_ratio_k = eigenvalue_k / sum(all eigenvalues)
```

Vẽ đồ thị cumulative explained variance theo số lượng component sẽ cho bạn đường cong "elbow". Số component phù hợp là nơi:
- Đường cong bắt đầu bằng phẳng lại (lợi ích thu hẹp dần, diminishing returns)
- Cumulative variance vượt qua ngưỡng bạn đặt ra (thường là 0.90 hoặc 0.95)
- Hiệu năng của downstream task chững lại (plateau)

Reconstruction error còn hữu ích ngoài việc chọn k. Bạn có thể dùng nó cho anomaly detection: những sample có reconstruction error cao là các outlier không khớp với subspace đã học được. Đây chính là nền tảng của các hệ thống PCA-based anomaly detection trong production.

```figure
pca-axes
```

## Build It

### Step 1: PCA from scratch

```python
import numpy as np

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.eigenvalues = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        cov_matrix = np.cov(X_centered, rowvar=False)

        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        sorted_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_idx]
        eigenvectors = eigenvectors[:, sorted_idx]

        self.components = eigenvectors[:, :self.n_components].T
        self.eigenvalues = eigenvalues[:self.n_components]
        total_var = np.sum(eigenvalues)
        self.explained_variance_ratio_ = self.eigenvalues / total_var

        return self

    def transform(self, X):
        X_centered = X - self.mean
        return X_centered @ self.components.T

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
```

### Step 2: Test on synthetic data

```python
np.random.seed(42)
n_samples = 500

t = np.random.uniform(0, 2 * np.pi, n_samples)
x1 = 3 * np.cos(t) + np.random.normal(0, 0.2, n_samples)
x2 = 3 * np.sin(t) + np.random.normal(0, 0.2, n_samples)
x3 = 0.5 * x1 + 0.3 * x2 + np.random.normal(0, 0.1, n_samples)

X_synthetic = np.column_stack([x1, x2, x3])

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X_synthetic)

print(f"Original shape: {X_synthetic.shape}")
print(f"Reduced shape:  {X_reduced.shape}")
print(f"Explained variance ratios: {pca.explained_variance_ratio_}")
print(f"Total variance captured: {sum(pca.explained_variance_ratio_):.4f}")
```

### Step 3: MNIST digits in 2D

```python
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
X_mnist = mnist.data[:5000].astype(float)
y_mnist = mnist.target[:5000].astype(int)

pca_mnist = PCA(n_components=50)
X_pca50 = pca_mnist.fit_transform(X_mnist)
print(f"50 components capture {sum(pca_mnist.explained_variance_ratio_):.2%} of variance")

pca_2d = PCA(n_components=2)
X_pca2d = pca_2d.fit_transform(X_mnist)
print(f"2 components capture {sum(pca_2d.explained_variance_ratio_):.2%} of variance")
```

### Step 4: Compare with sklearn

```python
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.manifold import TSNE

sklearn_pca = SklearnPCA(n_components=2)
X_sklearn_pca = sklearn_pca.fit_transform(X_mnist)

print(f"\nOur PCA explained variance:     {pca_2d.explained_variance_ratio_}")
print(f"Sklearn PCA explained variance: {sklearn_pca.explained_variance_ratio_}")

diff = np.abs(np.abs(X_pca2d) - np.abs(X_sklearn_pca))
print(f"Max absolute difference: {diff.max():.10f}")

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_mnist)
print(f"\nt-SNE output shape: {X_tsne.shape}")
```

### Step 5: UMAP comparison

```python
try:
    from umap import UMAP

    reducer = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    X_umap = reducer.fit_transform(X_mnist)
    print(f"UMAP output shape: {X_umap.shape}")
except ImportError:
    print("Install umap-learn: pip install umap-learn")
```

## Use It

Dùng PCA làm bước tiền xử lý trước một classifier:

```python
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X_mnist, y_mnist, test_size=0.2, random_state=42
)

results = {}
for k in [10, 30, 50, 100, 200]:
    pca_k = SklearnPCA(n_components=k)
    X_tr = pca_k.fit_transform(X_train)
    X_te = pca_k.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_train)
    acc = accuracy_score(y_test, clf.predict(X_te))
    var_captured = sum(pca_k.explained_variance_ratio_)
    results[k] = (acc, var_captured)
    print(f"k={k:>3d}  accuracy={acc:.4f}  variance={var_captured:.4f}")
```

Hiệu năng chững lại (plateau) từ rất lâu trước khi đạt tới 784 chiều. Điểm chững lại đó chính là điểm vận hành (operating point) của bạn.

## Ship It

Lesson này tạo ra:
- `outputs/skill-dimensionality-reduction.md` - một skill giúp chọn đúng kỹ thuật dimensionality reduction cho một tác vụ cụ thể

## Exercises

1. Chỉnh sửa class PCA để hỗ trợ `inverse_transform`. Reconstruct lại các chữ số MNIST từ 10, 50, và 200 component. In ra reconstruction error (sai khác bình phương trung bình so với bản gốc) cho mỗi trường hợp.

2. Chạy t-SNE trên cùng tập con MNIST đó với các giá trị perplexity là 5, 30, và 100. Mô tả kết quả đầu ra thay đổi như thế nào. Tại sao perplexity lại ảnh hưởng đến độ chặt (tightness) của cluster?

3. Lấy một dataset có 50 feature, trong đó chỉ 5 feature là có ý nghĩa (sinh dữ liệu bằng `sklearn.datasets.make_classification`). Áp dụng PCA và kiểm tra xem đường cong explained variance có nhận diện đúng rằng dữ liệu thực chất chỉ có 5 chiều hay không.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Curse of dimensionality | "Too many features" | Distances, volumes, and data density all behave counterintuitively as dimensions grow. Models need exponentially more data to compensate. |
| PCA | "Reduce dimensions" | Rotate your coordinate system so the axes align with the directions of maximum variance, then drop the low-variance axes. |
| Principal component | "An important direction" | An eigenvector of the covariance matrix. The direction in feature space along which the data varies most. |
| Explained variance ratio | "How much info this component has" | The fraction of total variance captured by one principal component. Sum the top k ratios to see how much k components preserve. |
| Covariance matrix | "How features correlate" | A symmetric matrix where entry (i,j) measures how feature i and feature j move together. Diagonal entries are individual variances. |
| t-SNE | "That cluster plot" | A nonlinear method that maps high-dimensional data to 2D by preserving pairwise neighborhood probabilities. Good for visualization, not for preprocessing. |
| UMAP | "Faster t-SNE" | A nonlinear method based on topological data analysis. Preserves both local and some global structure. Scales better than t-SNE. |
| Perplexity | "A t-SNE knob" | Controls the effective number of neighbors each point considers. Low perplexity focuses on very local structure. High perplexity captures broader patterns. |
| Manifold | "The surface the data lives on" | A lower-dimensional surface embedded in a higher-dimensional space. A sheet of paper crumpled in 3D is a 2D manifold. |

## Further Reading

- [A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100) (Shlens) - lời giải chi tiết, dễ hiểu về PCA từ những nguyên lý cơ bản nhất
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) (Wattenberg et al.) - hướng dẫn tương tác về các cạm bẫy và cách chọn tham số của t-SNE
- [UMAP documentation](https://umap-learn.readthedocs.io/) - lý thuyết và hướng dẫn thực hành từ chính các tác giả của UMAP
