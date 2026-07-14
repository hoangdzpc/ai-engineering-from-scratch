# Hệ phương trình tuyến tính (Linear Systems)

> Giải Ax = b là bài toán lâu đời nhất trong toán học, vậy mà vẫn đang chạy ngầm bên trong neural network của bạn.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors & Matrices), 03 (Matrix Transformations)
**Time:** ~120 phút

## Learning Objectives

- Giải Ax = b bằng Gaussian elimination với partial pivoting và back substitution
- Phân tích matrix bằng LU, QR, và Cholesky decomposition, và giải thích khi nào nên dùng phương pháp nào
- Suy ra normal equations cho least squares và liên hệ chúng với linear regression và ridge regression
- Chẩn đoán hệ ill-conditioned bằng condition number và áp dụng regularization để ổn định chúng

## The Problem

Mỗi lần bạn train một linear regression, bạn đang giải một linear system. Mỗi lần bạn tính một least-squares fit, bạn đang giải một linear system. Mỗi lần một layer của neural network tính `y = Wx + b`, nó đang tính một vế của linear system. Khi bạn thêm regularization, bạn đang chỉnh sửa hệ đó. Khi bạn dùng Gaussian processes, bạn phân tích (factor) một matrix. Khi bạn nghịch đảo covariance matrix để tính Mahalanobis distance, bạn cũng đang giải một linear system.

Phương trình Ax = b xuất hiện ở khắp mọi nơi. A là matrix chứa các hệ số đã biết. b là vector chứa các output đã biết. x là vector các ẩn số bạn cần tìm. Trong linear regression, A là data matrix của bạn, b là target vector, và x là weight vector. Toàn bộ model quy về một câu hỏi: tìm x sao cho Ax càng gần b càng tốt.

Lesson này xây dựng từ đầu mọi phương pháp chính để giải phương trình đó. Bạn sẽ hiểu vì sao một số phương pháp nhanh còn số khác lại ổn định (stable), vì sao một số chỉ hoạt động với hệ vuông (square system) còn số khác xử lý được cả hệ overdetermined, và vì sao condition number của matrix quyết định câu trả lời của bạn có ý nghĩa hay không.

## The Concept

### Ax = b có ý nghĩa hình học gì

Một hệ phương trình tuyến tính có một cách diễn giải hình học. Mỗi phương trình định nghĩa một hyperplane. Nghiệm là điểm (hoặc tập điểm) mà tại đó tất cả các hyperplane giao nhau.

```
2x + y = 5          Two lines in 2D.
x - y  = 1          They intersect at x=2, y=1.
```

```mermaid
graph LR
    A["2x + y = 5"] --- S["Solution: (2, 1)"]
    B["x - y = 1"] --- S
```

Ba tình huống có thể xảy ra:

```mermaid
graph TD
    subgraph "One Solution"
        A1["Lines intersect at a single point"]
    end
    subgraph "No Solution"
        A2["Lines are parallel — no intersection"]
    end
    subgraph "Infinite Solutions"
        A3["Lines are identical — every point is a solution"]
    end
```

Ở dạng matrix, "một nghiệm" nghĩa là A khả nghịch (invertible). "Không có nghiệm" nghĩa là hệ vô nghiệm (inconsistent). "Vô số nghiệm" nghĩa là A có null space. Đa số bài toán ML rơi vào nhóm "không có nghiệm chính xác" vì bạn có nhiều phương trình (data point) hơn số ẩn (parameter). Đây chính là lúc least squares xuất hiện.

### Column picture vs row picture

Có hai cách để đọc Ax = b.

**Row picture.** Mỗi hàng của A định nghĩa một phương trình. Mỗi phương trình là một hyperplane. Nghiệm là điểm mà tất cả chúng giao nhau.

**Column picture.** Mỗi cột của A là một vector. Câu hỏi trở thành: tổ hợp tuyến tính (linear combination) nào của các cột trong A tạo ra b?

```
A = | 2  1 |    b = | 5 |
    | 1 -1 |        | 1 |

Row picture: solve 2x + y = 5 and x - y = 1 simultaneously.

Column picture: find x1, x2 such that:
  x1 * [2, 1] + x2 * [1, -1] = [5, 1]
  2 * [2, 1] + 1 * [1, -1] = [4+1, 2-1] = [5, 1]   check.
```

Column picture là cách nhìn căn bản hơn. Nếu b nằm trong column space của A, hệ có nghiệm. Nếu b không nằm trong đó, bạn tìm điểm gần nhất trong column space. Điểm gần nhất đó chính là nghiệm least-squares.

### Gaussian elimination

Gaussian elimination biến đổi Ax = b thành một hệ tam giác trên (upper triangular) Ux = c, sau đó bạn giải bằng back substitution. Đây là phương pháp trực tiếp nhất.

Thuật toán:

```
1. For each column k (the pivot column):
   a. Find the largest entry in column k at or below row k (partial pivoting).
   b. Swap that row with row k.
   c. For each row i below k:
      - Compute multiplier m = A[i][k] / A[k][k]
      - Subtract m times row k from row i.
2. Back substitute: solve from the last equation upward.
```

Ví dụ:

```
Original:
| 2  1  1 | 8 |       R2 = R2 - (2)R1     | 2  1   1 |  8 |
| 4  3  3 |20 |  -->  R3 = R3 - (1)R1 --> | 0  1   1 |  4 |
| 2  3  1 |12 |                            | 0  2   0 |  4 |

                       R3 = R3 - (2)R2     | 2  1   1 |  8 |
                                       --> | 0  1   1 |  4 |
                                           | 0  0  -2 | -4 |

Back substitute:
  -2 * x3 = -4    -->  x3 = 2
  x2 + 2  = 4     -->  x2 = 2
  2*x1 + 2 + 2 = 8 --> x1 = 2
```

Gaussian elimination tốn O(n^3) phép toán. Với một hệ 1000x1000, đó là khoảng một tỷ phép tính dấu phẩy động (floating-point operations). Đủ nhanh, nhưng bạn có thể làm tốt hơn nếu cần giải nhiều hệ có cùng A.

### Partial pivoting: vì sao nó quan trọng

Nếu không pivoting, Gaussian elimination có thể thất bại hoặc cho ra kết quả vô nghĩa. Nếu một pivot bằng 0, bạn sẽ chia cho 0. Nếu nó nhỏ, bạn khuếch đại sai số làm tròn (rounding error).

```
Bad pivot:                       With partial pivoting:
| 0.001  1 | 1.001 |            Swap rows first:
| 1      1 | 2     |            | 1      1 | 2     |
                                 | 0.001  1 | 1.001 |
m = 1/0.001 = 1000              m = 0.001/1 = 0.001
R2 = R2 - 1000*R1               R2 = R2 - 0.001*R1
| 0.001  1     | 1.001   |      | 1      1     | 2     |
| 0     -999   | -999.0  |      | 0      0.999 | 0.999 |

x2 = 1.000 (correct)            x2 = 1.000 (correct)
x1 = (1.001 - 1)/0.001          x1 = (2 - 1)/1 = 1.000 (correct)
   = 0.001/0.001 = 1.000        Stable because the multiplier is small.
```

Trong floating-point arithmetic với độ chính xác giới hạn, phiên bản không pivoting có thể mất nhiều chữ số có nghĩa. Partial pivoting luôn chọn pivot lớn nhất khả dụng để giảm thiểu việc khuếch đại sai số.

### LU decomposition

LU decomposition phân tích A thành một matrix tam giác dưới (lower triangular) L và một matrix tam giác trên U: A = LU. Matrix L lưu các multiplier từ Gaussian elimination. Matrix U là kết quả của quá trình elimination.

```
A = L @ U

| 2  1  1 |   | 1  0  0 |   | 2  1   1 |
| 4  3  3 | = | 2  1  0 | @ | 0  1   1 |
| 2  3  1 |   | 1  2  1 |   | 0  0  -2 |
```

Vì sao phải phân tích thay vì chỉ elimination bình thường? Vì một khi đã có L và U, giải Ax = b cho bất kỳ b mới nào chỉ tốn O(n^2):

```
Ax = b
LUx = b
Let y = Ux:
  Ly = b    (forward substitution, O(n^2))
  Ux = y    (back substitution, O(n^2))
```

Chi phí O(n^3) chỉ phải trả một lần trong bước factorization. Mọi lần giải sau đó chỉ tốn O(n^2). Nếu bạn cần giải 1000 hệ có cùng A nhưng khác vector b, LU tiết kiệm được một hệ số 1000/3 tổng khối lượng tính toán.

Với partial pivoting, bạn có PA = LU, trong đó P là permutation matrix ghi lại các phép hoán đổi hàng (row swap).

### QR decomposition

QR decomposition phân tích A thành một matrix trực giao (orthogonal) Q và một matrix tam giác trên R: A = QR.

Một orthogonal matrix có tính chất Q^T Q = I. Các cột của nó là các vector orthonormal. Nhân với Q sẽ giữ nguyên độ dài (length) và góc (angle).

```
A = Q @ R

Q has orthonormal columns: Q^T Q = I
R is upper triangular

To solve Ax = b:
  QRx = b
  Rx = Q^T b    (just multiply by Q^T, no inversion needed)
  Back substitute to get x.
```

QR ổn định về mặt số học (numerically stable) hơn LU khi giải bài toán least-squares. Gram-Schmidt process xây dựng Q từng cột một:

```
Given columns a1, a2, ... of A:

q1 = a1 / ||a1||

q2 = a2 - (a2 . q1) * q1        (subtract projection onto q1)
q2 = q2 / ||q2||                (normalize)

q3 = a3 - (a3 . q1) * q1 - (a3 . q2) * q2
q3 = q3 / ||q3||

R[i][j] = qi . aj    for i <= j
```

Mỗi bước loại bỏ thành phần dọc theo tất cả các vector q trước đó, chỉ giữ lại hướng orthogonal mới.

### Cholesky decomposition

Khi A đối xứng (symmetric, A = A^T) và positive definite (mọi eigenvalue đều dương), bạn có thể phân tích nó thành A = L L^T, trong đó L là lower triangular. Đây là Cholesky decomposition.

```
A = L @ L^T

| 4  2 |   | 2  0 |   | 2  1 |
| 2  5 | = | 1  2 | @ | 0  2 |

L[i][i] = sqrt(A[i][i] - sum(L[i][k]^2 for k < i))
L[i][j] = (A[i][j] - sum(L[i][k]*L[j][k] for k < j)) / L[j][j]    for i > j
```

Cholesky nhanh gấp đôi LU và chỉ tốn một nửa dung lượng lưu trữ. Nó chỉ hoạt động với ma trận đối xứng positive definite, nhưng loại matrix này xuất hiện thường xuyên:

- Covariance matrix là symmetric positive semi-definite (thành positive definite khi có regularization).
- Kernel matrix trong Gaussian processes là symmetric positive definite.
- Hessian của một hàm lồi (convex function) tại điểm cực tiểu là symmetric positive definite.
- A^T A luôn luôn là symmetric positive semi-definite.

Trong Gaussian processes, bạn phân tích kernel matrix K bằng Cholesky, rồi giải K alpha = y để tính predictive mean. Cholesky factor cũng cho bạn log-determinant dùng trong marginal likelihood: log det(K) = 2 * sum(log(diag(L))).

### Least squares: khi Ax = b không có nghiệm chính xác

Nếu A có kích thước m x n với m > n (nhiều phương trình hơn ẩn số), hệ được gọi là overdetermined. Không tồn tại nghiệm chính xác. Thay vào đó, bạn tối thiểu hóa squared error:

```
minimize ||Ax - b||^2

This is the sum of squared residuals:
  sum((A[i,:] @ x - b[i])^2 for i in range(m))
```

Nghiệm tối thiểu hóa thỏa mãn normal equations:

```
A^T A x = A^T b
```

Suy ra: khai triển ||Ax - b||^2 = (Ax - b)^T (Ax - b) = x^T A^T A x - 2 x^T A^T b + b^T b. Lấy gradient theo x, cho bằng 0: 2 A^T A x - 2 A^T b = 0.

```
Original system (overdetermined, 4 equations, 2 unknowns):
| 1  1 |         | 3 |
| 1  2 | x     = | 5 |       No exact x satisfies all 4 equations.
| 1  3 |         | 6 |
| 1  4 |         | 8 |

Normal equations:
A^T A = | 4  10 |    A^T b = | 22 |
        | 10 30 |            | 63 |

Solve: x = [1.5, 1.7]

This is linear regression. x[0] is the intercept, x[1] is the slope.
```

### Normal equations = linear regression

Mối liên hệ này là chính xác tuyệt đối. Trong linear regression, data matrix X của bạn có một hàng cho mỗi sample và một cột cho mỗi feature. Target vector y có một phần tử cho mỗi sample. Weight vector w thỏa mãn:

```
X^T X w = X^T y
w = (X^T X)^(-1) X^T y
```

Đây chính là nghiệm dạng closed-form của linear regression. Mỗi lần bạn gọi `sklearn.linear_model.LinearRegression.fit()`, nó đang tính chính công thức này (hoặc một cách tương đương thông qua QR hoặc SVD).

Thêm một term regularization lambda * I vào matrix, bạn sẽ có ridge regression:

```
(X^T X + lambda * I) w = X^T y
w = (X^T X + lambda * I)^(-1) X^T y
```

Regularization giúp matrix có điều kiện tốt hơn (better conditioned, tức dễ nghịch đảo chính xác hơn) và ngăn overfitting bằng cách co các weight về gần 0. Matrix X^T X + lambda * I luôn luôn là symmetric positive definite khi lambda > 0, nên bạn có thể dùng Cholesky để giải nó.

### Pseudoinverse (Moore-Penrose)

Pseudoinverse A+ tổng quát hóa phép nghịch đảo matrix cho cả các matrix không vuông và singular. Với bất kỳ matrix A nào:

```
x = A+ b

where A+ = V Sigma+ U^T    (computed via SVD)
```

Sigma+ được tạo bằng cách lấy nghịch đảo (reciprocal) của mỗi singular value khác 0 rồi transpose kết quả. Nếu A = U Sigma V^T, thì A+ = V Sigma+ U^T.

```
A = U Sigma V^T        (SVD)

Sigma = | 5  0 |       Sigma+ = | 1/5  0  0 |
        | 0  2 |                | 0  1/2  0 |
        | 0  0 |

A+ = V Sigma+ U^T
```

Pseudoinverse cho ra nghiệm least-squares có minimum-norm. Nếu hệ có:
- Một nghiệm: A+ b chính là nghiệm đó.
- Không có nghiệm: A+ b cho nghiệm least-squares.
- Vô số nghiệm: A+ b cho nghiệm có ||x|| nhỏ nhất.

`np.linalg.lstsq` và `np.linalg.pinv` của NumPy đều dùng SVD bên trong.

### Condition number

Condition number đo mức độ nhạy cảm của nghiệm trước những thay đổi nhỏ ở input. Với một matrix A, condition number là:

```
kappa(A) = ||A|| * ||A^(-1)|| = sigma_max / sigma_min
```

trong đó sigma_max và sigma_min lần lượt là singular value lớn nhất và nhỏ nhất.

```
Well-conditioned (kappa ~ 1):        Ill-conditioned (kappa ~ 10^15):
Small change in b -->                Small change in b -->
small change in x                    huge change in x

| 2  0 |   kappa = 2/1 = 2          | 1   1          |   kappa ~ 10^15
| 0  1 |   safe to solve            | 1   1+10^(-15) |   solution is garbage
```

Quy tắc thực dụng:
- kappa < 100: an toàn, nghiệm chính xác.
- kappa ~ 10^k: bạn mất khoảng k chữ số chính xác từ floating-point arithmetic.
- kappa ~ 10^16 (với float64): nghiệm hoàn toàn vô nghĩa. Matrix về cơ bản là singular.

Trong ML, ill-conditioning xảy ra khi các feature gần như collinear (cộng tuyến). Regularization (thêm lambda * I) cải thiện condition number từ sigma_max / sigma_min thành (sigma_max + lambda) / (sigma_min + lambda).

### Iterative methods: conjugate gradient

Với các hệ sparse rất lớn (hàng triệu ẩn số), các phương pháp trực tiếp như LU hay Cholesky trở nên quá tốn kém. Iterative methods xấp xỉ nghiệm bằng cách cải thiện dần một dự đoán ban đầu qua nhiều vòng lặp.

Conjugate gradient (CG) giải Ax = b khi A là symmetric positive definite. Nó tìm ra nghiệm chính xác trong tối đa n vòng lặp (trong arithmetic chính xác tuyệt đối), nhưng thường hội tụ nhanh hơn nhiều nếu các eigenvalue của A tập trung gần nhau (clustered).

```
Algorithm sketch:
  x0 = initial guess (often zero)
  r0 = b - A x0           (residual)
  p0 = r0                 (search direction)

  For k = 0, 1, 2, ...:
    alpha = (rk . rk) / (pk . A pk)
    x_{k+1} = xk + alpha * pk
    r_{k+1} = rk - alpha * A pk
    beta = (r_{k+1} . r_{k+1}) / (rk . rk)
    p_{k+1} = r_{k+1} + beta * pk
    if ||r_{k+1}|| < tolerance: stop
```

CG được dùng trong:
- Large-scale optimization (phương pháp Newton-CG)
- Giải các discretization của PDE
- Kernel methods khi kernel matrix quá lớn để phân tích
- Preconditioning cho các iterative solver khác

Tốc độ hội tụ phụ thuộc vào condition number. Hệ có condition number tốt hơn hội tụ nhanh hơn, đây là lý do khác giải thích vì sao regularization hữu ích.

### Bức tranh toàn cảnh: khi nào dùng phương pháp nào

| Method | Requirements | Cost | Use case |
|--------|-------------|------|----------|
| Gaussian elimination | Square, nonsingular A | O(n^3) | Giải một lần cho hệ vuông |
| LU decomposition | Square, nonsingular A | O(n^3) factor + O(n^2) solve | Nhiều lần giải với cùng A |
| QR decomposition | Any A (m >= n) | O(mn^2) | Least squares, ổn định về số học |
| Cholesky | Symmetric positive definite A | O(n^3/3) | Covariance matrix, Gaussian processes, ridge regression |
| Normal equations | Overdetermined (m > n) | O(mn^2 + n^3) | Linear regression (n nhỏ) |
| SVD / pseudoinverse | Any A | O(mn^2) | Hệ rank-deficient, nghiệm minimum-norm |
| Conjugate gradient | Symmetric positive definite, sparse A | O(n * k * nnz) | Hệ sparse lớn, k = số vòng lặp |

### Liên hệ với ML

Mọi phương pháp trong lesson này đều xuất hiện trong ML thực tế:

**Linear regression.** Nghiệm dạng closed-form giải normal equations X^T X w = X^T y. Việc này được thực hiện qua Cholesky (nếu n nhỏ) hoặc QR (nếu cần sự ổn định số học) hoặc SVD (nếu matrix có thể rank-deficient).

**Ridge regression.** Thêm lambda * I vào X^T X. Hệ đã regularize (X^T X + lambda * I) w = X^T y luôn giải được bằng Cholesky vì X^T X + lambda * I là symmetric positive definite khi lambda > 0.

**Gaussian processes.** Predictive mean đòi hỏi giải K alpha = y trong đó K là kernel matrix. Cholesky factorization của K là cách tiếp cận chuẩn. Log marginal likelihood dùng công thức log det(K) = 2 sum(log(diag(L))).

**Neural network initialization.** Orthogonal initialization dùng QR decomposition để tạo ra các weight matrix có cột orthonormal. Điều này ngăn tín hiệu bị suy sập (signal collapse) trong các mạng sâu.

**Preconditioning.** Các optimizer quy mô lớn dùng incomplete Cholesky hoặc incomplete LU làm preconditioner cho các conjugate gradient solver.

**Feature engineering.** Condition number của X^T X cho bạn biết các feature của mình có collinear hay không. Nếu kappa lớn, hãy bỏ bớt feature hoặc thêm regularization.

```figure
linear-system-conditioning
```

## Build It

### Step 1: Gaussian elimination with partial pivoting

```python
import numpy as np

def gaussian_elimination(A, b):
    n = len(b)
    Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

    for k in range(n):
        max_row = k + np.argmax(np.abs(Ab[k:, k]))
        Ab[[k, max_row]] = Ab[[max_row, k]]

        if abs(Ab[k, k]) < 1e-12:
            raise ValueError(f"Matrix is singular or nearly singular at pivot {k}")

        for i in range(k + 1, n):
            m = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= m * Ab[k, k:]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - Ab[i, i+1:n] @ x[i+1:n]) / Ab[i, i]

    return x
```

### Step 2: LU decomposition

```python
def lu_decompose(A):
    n = A.shape[0]
    L = np.eye(n)
    U = A.astype(float).copy()
    P = np.eye(n)

    for k in range(n):
        max_row = k + np.argmax(np.abs(U[k:, k]))
        if max_row != k:
            U[[k, max_row]] = U[[max_row, k]]
            P[[k, max_row]] = P[[max_row, k]]
            if k > 0:
                L[[k, max_row], :k] = L[[max_row, k], :k]

        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]

    return P, L, U

def lu_solve(P, L, U, b):
    n = len(b)
    Pb = P @ b.astype(float)

    y = np.zeros(n)
    for i in range(n):
        y[i] = Pb[i] - L[i, :i] @ y[:i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]

    return x
```

### Step 3: Cholesky decomposition

```python
def cholesky(A):
    n = A.shape[0]
    L = np.zeros_like(A, dtype=float)

    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            if i == j:
                if s <= 0:
                    raise ValueError("Matrix is not positive definite")
                L[i, j] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]

    return L
```

### Step 4: Least squares via normal equations

```python
def least_squares_normal(A, b):
    AtA = A.T @ A
    Atb = A.T @ b
    return gaussian_elimination(AtA, Atb)

def ridge_regression(A, b, lam):
    n = A.shape[1]
    AtA = A.T @ A + lam * np.eye(n)
    Atb = A.T @ b
    L = cholesky(AtA)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (Atb[i] - L[i, :i] @ y[:i]) / L[i, i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - L.T[i, i+1:] @ x[i+1:]) / L.T[i, i]
    return x
```

### Step 5: Condition number

```python
def condition_number(A):
    U, S, Vt = np.linalg.svd(A)
    return S[0] / S[-1]
```

## Use It

Ghép các phần lại với nhau cho linear regression và ridge regression trên dữ liệu thực:

```python
np.random.seed(42)
X_raw = np.random.randn(100, 3)
w_true = np.array([2.0, -1.0, 0.5])
y = X_raw @ w_true + np.random.randn(100) * 0.1

X = np.column_stack([np.ones(100), X_raw])

w_ols = least_squares_normal(X, y)
print(f"OLS weights (ours):    {w_ols}")

w_np = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"OLS weights (numpy):   {w_np}")
print(f"Max difference: {np.max(np.abs(w_ols - w_np)):.2e}")

w_ridge = ridge_regression(X, y, lam=1.0)
print(f"Ridge weights (ours):  {w_ridge}")

from sklearn.linear_model import Ridge
ridge_sk = Ridge(alpha=1.0, fit_intercept=False)
ridge_sk.fit(X, y)
print(f"Ridge weights (sklearn): {ridge_sk.coef_}")
```

## Ship It

Lesson này tạo ra:
- `code/linear_systems.py` chứa các cài đặt từ đầu (from-scratch) của Gaussian elimination, LU decomposition, Cholesky decomposition, least squares, và ridge regression
- Một bản demo cho thấy normal equations và sklearn's LinearRegression cho ra cùng một bộ weight

## Exercises

1. Giải hệ `[[1,2,3],[4,5,6],[7,8,10]] x = [6, 15, 27]` bằng Gaussian elimination của bạn, LU solver của bạn, và `np.linalg.solve`. Kiểm tra xem cả ba có cho cùng kết quả trong khoảng dung sai floating-point hay không.

2. Tạo một random matrix X kích thước 50x5 và target y = X @ w_true + noise. Giải tìm w bằng normal equations, QR (qua `np.linalg.qr`), SVD (qua `np.linalg.svd`), và `np.linalg.lstsq`. So sánh cả bốn nghiệm. Đo condition number của X^T X và giải thích nó ảnh hưởng thế nào đến việc bạn tin tưởng phương pháp nào.

3. Tạo một matrix gần singular bằng cách làm hai cột gần như giống hệt nhau (ví dụ: cột 2 = cột 1 + 1e-10 * noise). Tính condition number của nó. Giải Ax = b có và không có regularization (thêm 0.01 * I). So sánh các nghiệm và residual. Giải thích vì sao regularization giúp ích.

4. Cài đặt thuật toán conjugate gradient cho một random symmetric positive definite matrix kích thước 100x100. Đếm xem cần bao nhiêu vòng lặp để hội tụ tới tolerance 1e-8. So sánh với con số tối đa lý thuyết là n vòng lặp.

5. Đo thời gian chạy của Cholesky solver so với LU solver và `np.linalg.solve` trên các symmetric positive definite matrix kích thước 10, 50, 200, 500. Vẽ đồ thị kết quả. Kiểm chứng xem Cholesky có nhanh hơn LU khoảng 2 lần hay không.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Linear system | "Solve for x" | Một tập các phương trình tuyến tính Ax = b. Tìm x nghĩa là tìm input tạo ra output b dưới phép biến đổi A. |
| Gaussian elimination | "Row reduce" | Hệ thống hóa việc đưa các phần tử dưới đường chéo về 0 bằng các phép biến đổi hàng, tạo ra hệ tam giác trên giải được bằng back substitution. O(n^3). |
| Partial pivoting | "Swap rows for stability" | Trước khi elimination ở cột k, hoán đổi hàng có giá trị tuyệt đối lớn nhất trong cột đó về vị trí pivot. Ngăn việc chia cho số quá nhỏ. |
| LU decomposition | "Factor into triangles" | Viết A = LU trong đó L là lower triangular (lưu các multiplier) và U là upper triangular (matrix sau khi elimination). Khấu hao chi phí O(n^3) qua nhiều lần giải. |
| QR decomposition | "Orthogonal factorization" | Viết A = QR trong đó Q có các cột orthonormal và R là upper triangular. Ổn định hơn LU khi giải least squares. |
| Cholesky decomposition | "Square root of a matrix" | Với A symmetric positive definite, viết A = LL^T. Chi phí bằng một nửa LU. Dùng cho covariance matrix, kernel matrix, và ridge regression. |
| Least squares | "Best fit when exact is impossible" | Tối thiểu hóa tổng squared residual ||Ax - b||^2 khi hệ overdetermined (nhiều phương trình hơn ẩn số). |
| Normal equations | "The calculus shortcut" | A^T A x = A^T b. Cho gradient của ||Ax - b||^2 bằng 0. Đây CHÍNH LÀ nghiệm closed-form của linear regression. |
| Pseudoinverse | "Inversion for non-square matrices" | A+ = V Sigma+ U^T qua SVD. Cho ra nghiệm least-squares minimum-norm cho bất kỳ matrix nào, vuông hay chữ nhật, singular hay không. |
| Condition number | "How trustworthy is this answer" | kappa = sigma_max / sigma_min. Đo độ nhạy trước các nhiễu loạn (perturbation) ở input. Mất khoảng log10(kappa) chữ số chính xác. |
| Ridge regression | "Regularized least squares" | Giải (X^T X + lambda I) w = X^T y. Thêm lambda I cải thiện conditioning và co các weight về gần 0. Ngăn overfitting. |
| Conjugate gradient | "Iterative Ax=b for big matrices" | Một iterative solver cho hệ symmetric positive definite. Hội tụ trong tối đa n bước. Thực dụng cho các hệ sparse lớn khi factorization quá tốn kém. |
| Overdetermined system | "More data than parameters" | m > n trong hệ m-by-n. Không tồn tại nghiệm chính xác. Least squares tìm ra xấp xỉ tốt nhất. Đây chính là mọi bài toán regression. |
| Back substitution | "Solve from the bottom up" | Với một hệ upper triangular, giải phương trình cuối cùng trước, rồi thế ngược lên trên. O(n^2). |
| Forward substitution | "Solve from the top down" | Với một hệ lower triangular, giải phương trình đầu tiên trước, rồi thế xuôi xuống dưới. O(n^2). Dùng trong bước L của LU solve. |

## Further Reading

- [MIT 18.06: Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) (Gilbert Strang), khóa học kinh điển về linear system và matrix factorization
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html) (Trefethen & Bau), tài liệu tham khảo chuẩn để hiểu về numerical stability, conditioning, và vì sao thuật toán thất bại
- [Matrix Computations](https://www.cs.cornell.edu/cv/GolubVanLoan4/golubandvanloan.htm) (Golub & Van Loan), tài liệu tham khảo bách khoa cho mọi thuật toán matrix
- [3Blue1Brown: Inverse Matrices](https://www.3blue1brown.com/lessons/inverse-matrices), trực giác hình ảnh về ý nghĩa của việc giải Ax = b
