# Phân rã giá trị kỳ dị (Singular Value Decomposition)

> SVD là con dao đa năng của đại số tuyến tính. Ma trận nào cũng có một bản SVD. Data scientist nào cũng cần nó.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors & Matrices Operations), 03 (Matrix Transformations)
**Time:** ~120 phút

## Learning Objectives

- Implement SVD bằng power iteration và giải thích ý nghĩa hình học của U, Sigma, và V^T
- Áp dụng truncated SVD để nén ảnh và đo compression ratio so với reconstruction error
- Tính Moore-Penrose pseudoinverse qua SVD để giải các hệ least-squares overdetermined
- Kết nối SVD với PCA, recommendation system (latent factor), và Latent Semantic Analysis trong NLP

## The Problem

Bạn có một ma trận 1000x2000. Có thể đó là bảng rating user-movie. Có thể là bảng tần suất document-term. Có thể là giá trị pixel của một ảnh. Bạn cần nén nó, khử nhiễu nó, tìm cấu trúc ẩn bên trong, hoặc giải một hệ least-squares dùng nó. Eigendecomposition chỉ hoạt động trên ma trận vuông. Ngay cả khi đó, nó còn đòi hỏi ma trận phải có đủ một bộ eigenvector độc lập tuyến tính.

SVD hoạt động trên mọi ma trận. Bất kỳ shape nào. Bất kỳ rank nào. Không điều kiện gì cả. Nó phân rã ma trận thành ba thành phần, phơi bày ra hình học của những gì ma trận đó làm với không gian. Đây là phép phân rã tổng quát nhất và hữu dụng nhất trong toàn bộ đại số tuyến tính.

## The Concept

### SVD làm gì về mặt hình học

Mọi ma trận, bất kể shape gì, đều thực hiện ba phép biến đổi theo thứ tự: xoay, scale, xoay. SVD biến phép phân rã này thành tường minh.

```
A = U * Sigma * V^T

      m x n     m x m    m x n    n x n
     (any)    (rotate)  (scale)  (rotate)
```

Cho một ma trận A bất kỳ, SVD phân rã nó thành:
- V^T xoay các vector trong input space (n chiều)
- Sigma scale theo từng trục (kéo dãn hoặc nén lại)
- U xoay kết quả vào output space (m chiều)

```mermaid
graph LR
    A["Input space (n-dim)\nData cloud\n(arbitrary orientation)"] -->|"V^T\n(rotate)"| B["Scaled space\nAligned with axes\nthen scaled by Sigma"]
    B -->|"U\n(rotate)"| C["Output space (m-dim)\nRotated to output\norientation"]
```

Hãy hình dung thế này. Bạn đưa cho SVD một ma trận. Nó trả lời: "Ma trận này lấy một hình cầu các input, đầu tiên xoay nó bằng V^T, sau đó kéo dãn thành một ellipsoid bằng Sigma, rồi xoay ellipsoid đó bằng U." Các singular value chính là độ dài các trục của ellipsoid.

### Phép phân rã đầy đủ

Với ma trận A có shape m x n:

```
A = U * Sigma * V^T

where:
  U     is m x m, orthogonal (U^T U = I)
  Sigma is m x n, diagonal (singular values on the diagonal)
  V     is n x n, orthogonal (V^T V = I)

The singular values sigma_1 >= sigma_2 >= ... >= sigma_r > 0
where r = rank(A)
```

Các cột của U được gọi là left singular vector. Các cột của V được gọi là right singular vector. Các phần tử trên đường chéo của Sigma được gọi là singular value. Chúng luôn không âm và theo quy ước được sắp giảm dần.

### Left singular vector, singular value, right singular vector

Mỗi thành phần của SVD mang một ý nghĩa hình học riêng biệt.

**Right singular vector (các cột của V):** Chúng tạo thành một orthonormal basis cho input space (R^n). Đây là những hướng trong input space mà ma trận ánh xạ tới các hướng trực giao trong output space. Hãy coi chúng như hệ tọa độ tự nhiên của domain.

**Singular value (đường chéo của Sigma):** Đây là các hệ số scale. Singular value thứ i cho biết ma trận kéo dãn vector theo hướng right singular vector thứ i bao nhiêu. Singular value bằng 0 nghĩa là ma trận triệt tiêu hoàn toàn hướng đó.

**Left singular vector (các cột của U):** Chúng tạo thành một orthonormal basis cho output space (R^m). Left singular vector thứ i là hướng trong output space mà right singular vector thứ i đáp xuống (sau khi đã scale).

Mối quan hệ giữa chúng:

```
A * v_i = sigma_i * u_i

The matrix A takes the i-th right singular vector v_i,
scales it by sigma_i, and maps it to the i-th left singular vector u_i.
```

Điều này cho bạn một bức tranh chi tiết, tọa độ theo tọa độ, về những gì bất kỳ ma trận nào làm.

### Dạng outer product

SVD có thể viết dưới dạng tổng của các ma trận rank-1:

```
A = sigma_1 * u_1 * v_1^T + sigma_2 * u_2 * v_2^T + ... + sigma_r * u_r * v_r^T

Each term sigma_i * u_i * v_i^T is a rank-1 matrix (an outer product).
The full matrix is the sum of r such matrices, where r is the rank.
```

Dạng này là nền tảng của low-rank approximation. Mỗi số hạng thêm vào một lớp cấu trúc. Số hạng đầu tiên nắm bắt pattern quan trọng nhất. Số hạng thứ hai nắm bắt pattern quan trọng kế tiếp. Cứ thế tiếp tục. Cắt bớt (truncate) tổng này cho bạn phép xấp xỉ tốt nhất có thể ở bất kỳ rank nào.

```
Rank-1 approx:    A_1 = sigma_1 * u_1 * v_1^T
                  (captures the dominant pattern)

Rank-2 approx:    A_2 = sigma_1 * u_1 * v_1^T + sigma_2 * u_2 * v_2^T
                  (captures the two most important patterns)

Rank-k approx:    A_k = sum of top k terms
                  (optimal by the Eckart-Young theorem)
```

### Quan hệ với eigendecomposition

SVD và eigendecomposition có liên hệ sâu sắc với nhau. Các singular value và singular vector của A đến trực tiếp từ eigenvalue và eigenvector của A^T A và A A^T.

```
A^T A = V * Sigma^T * U^T * U * Sigma * V^T
      = V * Sigma^T * Sigma * V^T
      = V * D * V^T

where D = Sigma^T * Sigma is a diagonal matrix with sigma_i^2 on the diagonal.

So:
- The right singular vectors (V) are eigenvectors of A^T A
- The singular values squared (sigma_i^2) are eigenvalues of A^T A

Similarly:
A A^T = U * Sigma * V^T * V * Sigma^T * U^T
      = U * Sigma * Sigma^T * U^T

So:
- The left singular vectors (U) are eigenvectors of A A^T
- The eigenvalues of A A^T are also sigma_i^2
```

Mối liên hệ này cho bạn biết ba điều:
1. Singular value luôn là số thực và không âm (chúng là căn bậc hai của eigenvalue của một ma trận positive semi-definite).
2. Bạn có thể tính SVD qua eigendecomposition của A^T A, nhưng làm vậy sẽ bình phương condition number và mất độ chính xác số học. Các thuật toán SVD chuyên dụng tránh được điều này.
3. Khi A vuông và là symmetric positive semi-definite, SVD và eigendecomposition là cùng một thứ.

### Truncated SVD: xấp xỉ low-rank

Định lý Eckart-Young-Mirsky phát biểu rằng phép xấp xỉ rank-k tốt nhất cho A (theo cả Frobenius norm và spectral norm) đạt được bằng cách chỉ giữ lại k singular value lớn nhất cùng các vector tương ứng:

```
A_k = U_k * Sigma_k * V_k^T

where:
  U_k     is m x k  (first k columns of U)
  Sigma_k is k x k  (top-left k x k block of Sigma)
  V_k     is n x k  (first k columns of V)

Approximation error = sigma_{k+1}  (in spectral norm)
                    = sqrt(sigma_{k+1}^2 + ... + sigma_r^2)  (in Frobenius norm)
```

Đây không chỉ là "một" phép xấp xỉ tốt. Nó được chứng minh là phép xấp xỉ tốt nhất có thể ở rank k. Không ma trận rank-k nào khác gần A hơn được.

| Component | Relative magnitude | Kept in rank-3 approx? |
|-----------|-------------------|------------------------|
| sigma_1 | Largest | Yes |
| sigma_2 | Large | Yes |
| sigma_3 | Medium-large | Yes |
| sigma_4 | Medium | No (error) |
| sigma_5 | Medium-small | No (error) |
| sigma_6 | Small | No (error) |
| sigma_7 | Very small | No (error) |
| sigma_8 | Tiny | No (error) |

Giữ lại top 3: A_3 nắm bắt ba singular value lớn nhất. Error = các giá trị còn lại (sigma_4 đến sigma_8).

Nếu singular value giảm nhanh, một k nhỏ đã nắm bắt được phần lớn ma trận. Nếu chúng giảm chậm, ma trận không có cấu trúc low-rank.

### Nén ảnh bằng SVD

Một ảnh grayscale là một ma trận các giá trị cường độ pixel. Một ảnh 800x600 có 480.000 giá trị. SVD cho phép bạn xấp xỉ nó với ít giá trị hơn nhiều.

```
Original image: 800 x 600 = 480,000 values

SVD with rank k:
  U_k:      800 x k values
  Sigma_k:  k values
  V_k:      600 x k values
  Total:    k * (800 + 600 + 1) = k * 1401 values

  k=10:   14,010 values   (2.9% of original)
  k=50:   70,050 values  (14.6% of original)
  k=100: 140,100 values  (29.2% of original)

  The compression ratio improves as k gets smaller,
  but visual quality degrades.
```

Insight then chốt: ảnh tự nhiên có singular value giảm rất nhanh. Vài singular value đầu tiên nắm bắt cấu trúc tổng thể (hình dạng, gradient). Những cái sau nắm bắt chi tiết nhỏ và noise. Cắt ở rank 50 thường cho ra một ảnh trông gần như y hệt bản gốc mà chỉ dùng ít hơn 85% dung lượng lưu trữ.

### SVD cho recommendation system

Netflix Prize làm cho kỹ thuật này nổi tiếng. Bạn có một ma trận rating user-movie mà đa số ô đều thiếu.

```
             Movie1  Movie2  Movie3  Movie4  Movie5
  User1      [  5      ?       3       ?       1  ]
  User2      [  ?      4       ?       2       ?  ]
  User3      [  3      ?       5       ?       ?  ]
  User4      [  ?      ?       ?       4       3  ]

  ? = unknown rating
```

Ý tưởng: ma trận rating này có low rank. Người dùng không có sở thích hoàn toàn độc lập với nhau. Có một số latent factor (hành động vs. tâm lý, cũ vs. mới, trí tuệ vs. giật gân) giải thích được phần lớn sở thích.

SVD trên ma trận rating (đã điền đầy) phân rã nó thành:
- U: profile người dùng trong latent factor space
- Sigma: độ quan trọng của từng latent factor
- V^T: profile phim trong latent factor space

Rating dự đoán của một người dùng cho một bộ phim là dot product giữa profile người dùng đó với profile bộ phim (có trọng số theo singular value). Phép xấp xỉ low-rank sẽ điền vào các ô còn thiếu.

Trong thực tế, bạn dùng các biến thể như incremental SVD của Simon Funk hoặc ALS (alternating least squares), vốn xử lý dữ liệu thiếu trực tiếp. Nhưng ý tưởng cốt lõi vẫn vậy: phân rã latent factor qua SVD.

### SVD trong NLP: Latent Semantic Analysis

Latent Semantic Analysis (LSA), còn gọi là Latent Semantic Indexing (LSI), áp dụng SVD lên một ma trận term-document.

```
             Doc1   Doc2   Doc3   Doc4
  "cat"      [  3      0      1      0  ]
  "dog"      [  2      0      0      1  ]
  "fish"     [  0      4      1      0  ]
  "pet"      [  1      1      1      1  ]
  "ocean"    [  0      3      0      0  ]

After SVD with rank k=2:

  Each document becomes a point in 2D "concept space."
  Each term becomes a point in the same 2D space.
  Documents about similar topics cluster together.
  Terms with similar meanings cluster together.

  "cat" and "dog" end up near each other (land pets).
  "fish" and "ocean" end up near each other (water concepts).
  Doc1 and Doc3 cluster if they share similar topics.
```

LSA là một trong những phương pháp đầu tiên thành công trong việc nắm bắt sự tương đồng ngữ nghĩa từ văn bản thô. Nó hoạt động được vì các từ đồng nghĩa có xu hướng xuất hiện trong các document giống nhau, nên SVD gom chúng vào cùng những latent dimension. Các word embedding hiện đại (Word2Vec, GloVe) có thể coi là hậu duệ của ý tưởng này.

### SVD để khử nhiễu

Dữ liệu nhiễu có tín hiệu tập trung ở các singular value lớn nhất và noise trải đều trên tất cả singular value. Cắt bớt (truncate) sẽ loại bỏ được noise floor.

**Singular value của tín hiệu sạch:**

| Component | Magnitude | Type |
|-----------|-----------|------|
| sigma_1 | Very large | Signal |
| sigma_2 | Large | Signal |
| sigma_3 | Medium | Signal |
| sigma_4 | Near zero | Negligible |
| sigma_5 | Near zero | Negligible |

**Singular value của tín hiệu nhiễu (noise cộng vào tất cả):**

| Component | Magnitude | Type |
|-----------|-----------|------|
| sigma_1 | Very large | Signal |
| sigma_2 | Large | Signal |
| sigma_3 | Medium | Signal |
| sigma_4 | Small | Noise |
| sigma_5 | Small | Noise |
| sigma_6 | Small | Noise |
| sigma_7 | Small | Noise |

```mermaid
graph TD
    A["All singular values"] --> B{"Clear gap?"}
    B -->|"Above gap"| C["Signal: keep these (top k)"]
    B -->|"Below gap"| D["Noise: discard these"]
    C --> E["Reconstruct with A_k to get denoised version"]
```

Kỹ thuật này được dùng trong xử lý tín hiệu, đo lường khoa học, và làm sạch dữ liệu. Bất cứ khi nào bạn có một ma trận bị nhiễu thêm vào (additive noise), truncated SVD là một cách có nguyên lý rõ ràng để tách tín hiệu khỏi noise.

### Pseudoinverse qua SVD

Moore-Penrose pseudoinverse A+ tổng quát hóa phép nghịch đảo ma trận cho các ma trận không vuông và singular. SVD khiến việc tính nó trở nên đơn giản.

```
If A = U * Sigma * V^T, then:

A+ = V * Sigma+ * U^T

where Sigma+ is formed by:
  1. Transpose Sigma (swap rows and columns)
  2. Replace each non-zero diagonal entry sigma_i with 1/sigma_i
  3. Leave zeros as zeros

For A (m x n):      A+ is (n x m)
For Sigma (m x n):  Sigma+ is (n x m)
```

Pseudoinverse giải các bài toán least-squares. Nếu Ax = b không có nghiệm chính xác (hệ overdetermined), thì x = A+ b là nghiệm least-squares (cực tiểu hóa ||Ax - b||).

```
Overdetermined system (more equations than unknowns):

  [1  1]         [3]
  [2  1] x   =   [5]       No exact solution exists.
  [3  1]         [6]

  x_ls = A+ b = V * Sigma+ * U^T * b

  This gives the x that minimizes the sum of squared residuals.
  Same result as the normal equations (A^T A)^(-1) A^T b,
  but numerically more stable.
```

### Ưu điểm về ổn định số học

Tính eigendecomposition của A^T A sẽ bình phương các singular value (eigenvalue của A^T A là sigma_i^2). Điều này bình phương condition number, khuếch đại các sai số số học.

```
Example:
  A has singular values [1000, 1, 0.001]
  Condition number of A: 1000 / 0.001 = 10^6

  A^T A has eigenvalues [10^6, 1, 10^{-6}]
  Condition number of A^T A: 10^6 / 10^{-6} = 10^{12}

  Computing SVD directly: works with condition number 10^6
  Computing via A^T A:     works with condition number 10^{12}
                           (6 extra digits of precision lost)
```

Các thuật toán SVD hiện đại (Golub-Kahan bidiagonalization) làm việc trực tiếp trên A, không bao giờ tạo ra A^T A. Đây là lý do bạn luôn nên ưu tiên `np.linalg.svd(A)` thay vì `np.linalg.eig(A.T @ A)`.

### Quan hệ với PCA

PCA CHÍNH LÀ SVD trên dữ liệu đã centered. Đây không phải một phép so sánh ẩn dụ. Nó thực sự là cùng một phép tính.

```
Given data matrix X (n_samples x n_features), centered (mean subtracted):

Covariance matrix: C = (1/(n-1)) * X^T X

PCA finds eigenvectors of C. But:

  X = U * Sigma * V^T    (SVD of X)

  X^T X = V * Sigma^2 * V^T

  C = (1/(n-1)) * V * Sigma^2 * V^T

So the principal components are exactly the right singular vectors V.
The explained variance for each component is sigma_i^2 / (n-1).

In sklearn, PCA is implemented using SVD, not eigendecomposition.
It is faster and more numerically stable.
```

Điều này nghĩa là mọi thứ bạn học về dimensionality reduction ở Lesson 10 thực chất là SVD chạy bên dưới. PCA là ứng dụng phổ biến nhất của SVD trong machine learning.

```figure
svd-rank-reconstruction
```

## Build It

### Step 1: SVD từ đầu bằng power iteration

Ý tưởng: để tìm singular value lớn nhất cùng các vector của nó, dùng power iteration trên A^T A (hoặc A A^T). Sau đó deflate ma trận rồi lặp lại cho singular value kế tiếp.

```python
import numpy as np

def power_iteration(M, num_iters=100):
    n = M.shape[1]
    v = np.random.randn(n)
    v = v / np.linalg.norm(v)

    for _ in range(num_iters):
        Mv = M @ v
        v = Mv / np.linalg.norm(Mv)

    eigenvalue = v @ M @ v
    return eigenvalue, v

def svd_from_scratch(A, k=None):
    m, n = A.shape
    if k is None:
        k = min(m, n)

    sigmas = []
    us = []
    vs = []

    A_residual = A.copy().astype(float)

    for _ in range(k):
        AtA = A_residual.T @ A_residual
        eigenvalue, v = power_iteration(AtA, num_iters=200)

        if eigenvalue < 1e-10:
            break

        sigma = np.sqrt(eigenvalue)
        u = A_residual @ v / sigma

        sigmas.append(sigma)
        us.append(u)
        vs.append(v)

        A_residual = A_residual - sigma * np.outer(u, v)

    U = np.column_stack(us) if us else np.empty((m, 0))
    S = np.array(sigmas)
    V = np.column_stack(vs) if vs else np.empty((n, 0))

    return U, S, V
```

### Step 2: Kiểm tra và so sánh với NumPy

```python
np.random.seed(42)
A = np.random.randn(5, 4)

U_ours, S_ours, V_ours = svd_from_scratch(A)
U_np, S_np, Vt_np = np.linalg.svd(A, full_matrices=False)

print("Our singular values:", np.round(S_ours, 4))
print("NumPy singular values:", np.round(S_np, 4))

A_reconstructed = U_ours @ np.diag(S_ours) @ V_ours.T
print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed):.8f}")
```

### Step 3: Demo nén ảnh

```python
def compress_image_svd(image_matrix, k):
    U, S, Vt = np.linalg.svd(image_matrix, full_matrices=False)
    compressed = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    return compressed

image = np.random.seed(42)
rows, cols = 200, 300
image = np.random.randn(rows, cols)

for k in [1, 5, 10, 20, 50]:
    compressed = compress_image_svd(image, k)
    error = np.linalg.norm(image - compressed) / np.linalg.norm(image)
    original_size = rows * cols
    compressed_size = k * (rows + cols + 1)
    ratio = compressed_size / original_size
    print(f"k={k:>3d}  error={error:.4f}  storage={ratio:.1%}")
```

### Step 4: Khử nhiễu

```python
np.random.seed(42)
clean = np.outer(np.sin(np.linspace(0, 4*np.pi, 100)),
                 np.cos(np.linspace(0, 2*np.pi, 80)))
noise = 0.3 * np.random.randn(100, 80)
noisy = clean + noise

U, S, Vt = np.linalg.svd(noisy, full_matrices=False)
denoised = U[:, :5] @ np.diag(S[:5]) @ Vt[:5, :]

print(f"Noisy error:    {np.linalg.norm(noisy - clean):.4f}")
print(f"Denoised error: {np.linalg.norm(denoised - clean):.4f}")
print(f"Improvement:    {(1 - np.linalg.norm(denoised - clean) / np.linalg.norm(noisy - clean)):.1%}")
```

### Step 5: Pseudoinverse

```python
A = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)
b = np.array([3, 5, 6], dtype=float)

U, S, Vt = np.linalg.svd(A, full_matrices=False)
S_inv = np.diag(1.0 / S)
A_pinv = Vt.T @ S_inv @ U.T

x_svd = A_pinv @ b
x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
x_pinv = np.linalg.pinv(A) @ b

print(f"SVD pseudoinverse solution:  {x_svd}")
print(f"np.linalg.lstsq solution:   {x_lstsq}")
print(f"np.linalg.pinv solution:    {x_pinv}")
```

## Use It

Các demo hoạt động đầy đủ nằm ở `code/svd.py`. Chạy nó để xem SVD được áp dụng vào nén ảnh, recommendation system, latent semantic analysis, và khử nhiễu.

```bash
python svd.py
```

Bản Julia trong `code/svd.jl` minh họa cùng các khái niệm này bằng hàm `svd()` gốc của Julia và package `LinearAlgebra`.

```bash
julia svd.jl
```

## Ship It

Lesson này tạo ra:
- `outputs/skill-svd.md` - một skill để biết khi nào và cách nào áp dụng SVD trong các dự án thực tế

## Exercises

1. Implement SVD đầy đủ từ đầu mà không dùng power iteration. Thay vào đó, tính eigendecomposition của A^T A để lấy V và các singular value, sau đó tính U = A V Sigma^{-1}. So sánh độ chính xác số học với phiên bản power iteration của bạn và với NumPy.

2. Load một ảnh grayscale thật (hoặc chuyển một ảnh sang grayscale). Nén nó ở rank 1, 5, 10, 25, 50, 100. Với mỗi rank, tính compression ratio và relative error. Tìm rank mà ảnh trở nên chấp nhận được về mặt thị giác.

3. Xây một recommendation system nhỏ. Tạo một ma trận rating user-movie 10x8 với một số ô đã biết. Điền các ô thiếu bằng row mean. Tính SVD và tái tạo một phép xấp xỉ rank-3. Dùng ma trận tái tạo để dự đoán các rating còn thiếu. Kiểm tra xem các dự đoán có hợp lý không.

4. Tạo một ma trận document-term 100x50 với 3 chủ đề tổng hợp (synthetic). Mỗi chủ đề có 5 term liên quan. Thêm noise. Áp dụng SVD và kiểm tra xem 3 singular value lớn nhất có lớn hơn hẳn phần còn lại không. Chiếu các document vào latent space 3 chiều và kiểm tra xem document cùng chủ đề có gom cụm lại với nhau không.

5. Sinh một ma trận low-rank sạch (rank 3, kích thước 50x40) và thêm Gaussian noise ở nhiều mức khác nhau (sigma = 0.1, 0.5, 1.0, 2.0). Với mỗi mức noise, tìm rank cắt (truncation) tối ưu bằng cách quét k từ 1 đến 40 và đo reconstruction error so với ma trận sạch. Vẽ đồ thị xem k tối ưu thay đổi thế nào theo mức noise.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| SVD | "Factor any matrix" | Phân rã A thành U Sigma V^T, trong đó U và V là orthogonal và Sigma là ma trận đường chéo với các phần tử không âm. Hoạt động với mọi ma trận, mọi shape. |
| Singular value | "How important this component is" | Phần tử đường chéo thứ i của Sigma. Đo mức độ ma trận kéo dãn theo hướng chính thứ i. Luôn không âm, sắp giảm dần. |
| Left singular vector | "Output direction" | Một cột của U. Hướng trong output space mà right singular vector thứ i ánh xạ tới (sau khi scale bằng sigma_i). |
| Right singular vector | "Input direction" | Một cột của V. Hướng trong input space mà ma trận ánh xạ tới left singular vector thứ i (sau khi scale bằng sigma_i). |
| Truncated SVD | "Low-rank approximation" | Chỉ giữ lại k singular value lớn nhất cùng các vector tương ứng. Cho ra phép xấp xỉ rank-k được chứng minh là tốt nhất với ma trận gốc (định lý Eckart-Young). |
| Rank | "True dimensionality" | Số lượng singular value khác không. Cho biết ma trận thực sự dùng bao nhiêu hướng độc lập. |
| Pseudoinverse | "Generalized inverse" | V Sigma+ U^T. Nghịch đảo các singular value khác không, để nguyên các giá trị 0. Giải các bài toán least-squares cho ma trận không vuông hoặc singular. |
| Condition number | "How sensitive to errors" | sigma_max / sigma_min. Condition number lớn nghĩa là thay đổi nhỏ ở input gây ra thay đổi lớn ở output. SVD phơi bày điều này trực tiếp. |
| Latent factor | "Hidden variable" | Một dimension trong không gian low-rank được SVD phát hiện ra. Trong recommendation, một latent factor có thể tương ứng với sở thích thể loại. Trong NLP, nó có thể tương ứng với một chủ đề. |
| Frobenius norm | "Total matrix size" | Căn bậc hai của tổng bình phương các phần tử. Bằng căn bậc hai của tổng bình phương các singular value. Dùng để đo approximation error. |
| Eckart-Young theorem | "SVD gives the best compression" | Với bất kỳ rank mục tiêu k nào, truncated SVD cực tiểu hóa approximation error trên mọi ma trận rank-k có thể có. |
| Power iteration | "Find the biggest eigenvector" | Nhân lặp đi lặp lại một vector ngẫu nhiên với ma trận rồi chuẩn hóa. Hội tụ về eigenvector có eigenvalue lớn nhất. Đây là khối xây dựng nền tảng của nhiều thuật toán SVD. |

## Further Reading

- [Gilbert Strang: Linear Algebra and Its Applications, Chapter 7](https://math.mit.edu/~gs/linearalgebra/) - trình bày đầy đủ về SVD cùng các ứng dụng
- [3Blue1Brown: But what is the SVD?](https://www.youtube.com/watch?v=vSczTbgc8Rc) - trực giác hình học cho SVD
- [We Recommend a Singular Value Decomposition](https://www.ams.org/publicoutreach/feature-column/fcarc-svd) - tổng quan dễ tiếp cận từ American Mathematical Society
- [Netflix Prize and Matrix Factorization](https://sifter.org/~simon/journal/20061211.html) - bài blog gốc của Simon Funk về SVD cho recommendation
- [Latent Semantic Analysis](https://en.wikipedia.org/wiki/Latent_semantic_analysis) - ứng dụng NLP gốc của SVD
- [Numerical Linear Algebra by Trefethen and Bau](https://people.maths.ox.ac.uk/trefethen/text.html) - tài liệu chuẩn mực để hiểu các thuật toán SVD và tính chất số học của chúng
