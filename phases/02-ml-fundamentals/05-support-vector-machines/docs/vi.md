# Support Vector Machines

> Tìm con đường rộng nhất giữa hai class. Toàn bộ ý tưởng chỉ có vậy.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1 (Lessons 08 Optimization, 14 Norms and Distances, 18 Convex Optimization)
**Time:** ~90 phút

## Learning Objectives

- Tự tay implement một linear SVM từ đầu, dùng hinge loss và gradient descent trên primal formulation
- Giải thích nguyên lý maximum margin và xác định support vectors từ một model đã train
- So sánh linear, polynomial và RBF kernel, giải thích cách kernel trick tránh việc phải mapping tường minh sang không gian nhiều chiều
- Đánh giá sự đánh đổi (tradeoff) do tham số C điều khiển giữa độ rộng margin và số lỗi phân loại

## The Problem

Bạn có hai class dữ liệu và cần vẽ một đường thẳng (hoặc hyperplane) để tách chúng ra. Có vô số đường thẳng có thể làm được việc này. Vậy nên chọn đường nào?

Đường có margin lớn nhất. Margin là khoảng cách giữa decision boundary và các điểm dữ liệu gần nhất ở mỗi phía. Margin càng rộng thì classifier càng tự tin và generalize tốt hơn trên dữ liệu chưa từng thấy.

Trực giác này dẫn đến Support Vector Machines, một trong những thuật toán ML thanh lịch nhất về mặt toán học. SVM từng là phương pháp phân loại thống trị trước khi deep learning xuất hiện, và đến nay vẫn là lựa chọn tốt nhất cho dataset nhỏ, dữ liệu nhiều chiều, và các bài toán cần một model có nền tảng lý thuyết rõ ràng, được hiểu kỹ.

SVM kết nối trực tiếp với Phase 1: bài toán optimization là convex (Lesson 18), margin được đo bằng norm (Lesson 14), và kernel trick khai thác dot product để xử lý các boundary phi tuyến mà không bao giờ phải tính toán trong không gian nhiều chiều.

## The Concept

### Maximum margin classifier

Cho dữ liệu linearly separable với label y_i thuộc {-1, +1} và feature vector x_i, ta muốn tìm một hyperplane w^T x + b = 0 tách hai class.

Khoảng cách từ một điểm x_i đến hyperplane là:

```
distance = |w^T x_i + b| / ||w||
```

Với một điểm được phân loại đúng: y_i * (w^T x_i + b) > 0. Margin bằng hai lần khoảng cách từ hyperplane đến điểm gần nhất ở mỗi phía.

```mermaid
graph LR
    subgraph Margin
        direction TB
        A["w^T x + b = +1"] ~~~ B["w^T x + b = 0"] ~~~ C["w^T x + b = -1"]
    end
    D["+ class points"] --> A
    E["- class points"] --> C
    B --- F["Decision boundary"]
```

Bài toán optimization:

```
maximize    2 / ||w||     (the margin width)
subject to  y_i * (w^T x_i + b) >= 1  for all i
```

Tương đương (minimize ||w||^2 dễ tối ưu hơn):

```
minimize    (1/2) ||w||^2
subject to  y_i * (w^T x_i + b) >= 1  for all i
```

Đây là một convex quadratic program. Nó có duy nhất một nghiệm global. Các điểm dữ liệu nằm đúng trên margin boundary (nơi y_i * (w^T x_i + b) = 1) chính là support vectors. Đây là những điểm duy nhất quyết định decision boundary. Di chuyển hoặc xóa bất kỳ điểm nào không phải support vector, boundary vẫn không đổi.

### Support vectors: số ít quan trọng

```mermaid
graph TD
    subgraph Classification
        SV1["Support Vector (+ class)<br>y(w'x+b) = 1"] --- DB["Decision Boundary<br>w'x+b = 0"]
        DB --- SV2["Support Vector (- class)<br>y(w'x+b) = 1"]
    end
    O1["Other + points<br>(do not affect boundary)"] -.-> SV1
    O2["Other - points<br>(do not affect boundary)"] -.-> SV2
```

Phần lớn các điểm training không có ý nghĩa gì. Chỉ support vectors mới quan trọng. Đây là lý do SVM tiết kiệm bộ nhớ khi predict: bạn chỉ cần lưu support vectors, không cần lưu toàn bộ training set.

Số lượng support vectors cũng cho một chặn (bound) về generalization error. Số support vectors càng ít so với kích thước dataset thì generalization càng tốt.

### Soft margin: xử lý nhiễu bằng tham số C

Dữ liệu thực tế hiếm khi separable hoàn hảo. Một số điểm có thể nằm sai phía boundary, hoặc nằm bên trong margin. Soft margin formulation cho phép các vi phạm này bằng cách đưa vào slack variables.

```
minimize    (1/2) ||w||^2 + C * sum(xi_i)
subject to  y_i * (w^T x_i + b) >= 1 - xi_i
            xi_i >= 0  for all i
```

Slack variable xi_i đo mức độ vi phạm margin của điểm i. C điều khiển sự đánh đổi:

| C value | Behavior |
|---------|----------|
| Large C | Phạt nặng các vi phạm. Margin hẹp, ít điểm phân loại sai. Overfit |
| Small C | Cho phép nhiều vi phạm hơn. Margin rộng, nhiều điểm phân loại sai. Underfit |

C chính là độ mạnh regularization, nhưng theo chiều ngược. C lớn nghĩa là ít regularization hơn. C nhỏ nghĩa là nhiều regularization hơn.

### Hinge loss: hàm loss của SVM

Soft margin SVM có thể được viết lại thành một bài toán optimization không ràng buộc (unconstrained):

```
minimize    (1/2) ||w||^2 + C * sum(max(0, 1 - y_i * (w^T x_i + b)))
```

Số hạng max(0, 1 - y_i * f(x_i)) chính là hinge loss. Nó bằng 0 khi điểm được phân loại đúng và nằm ngoài margin. Nó tuyến tính khi điểm nằm bên trong margin hoặc bị phân loại sai.

```
Hinge loss for a single point:

loss
  |
  | \
  |  \
  |   \
  |    \
  |     \_______________
  |
  +-----|-----|-------->  y * f(x)
       0     1

Zero loss when y*f(x) >= 1 (correctly classified, outside margin).
Linear penalty when y*f(x) < 1.
```

So sánh với logistic loss (của logistic regression):

```
Hinge:     max(0, 1 - y*f(x))          Hard cutoff at margin
Logistic:  log(1 + exp(-y*f(x)))        Smooth, never exactly zero
```

Hinge loss tạo ra nghiệm sparse (chỉ support vectors mới đóng góp giá trị khác 0). Logistic loss sử dụng tất cả các điểm dữ liệu. Điều này khiến SVM tiết kiệm bộ nhớ hơn khi predict.

### Train một linear SVM bằng gradient descent

Bạn có thể train một linear SVM bằng gradient descent trên hinge loss cộng với L2 regularization, mà không cần giải constrained QP:

```
L(w, b) = (lambda/2) * ||w||^2 + (1/n) * sum(max(0, 1 - y_i * (w^T x_i + b)))

Gradient with respect to w:
  If y_i * (w^T x_i + b) >= 1:  dL/dw = lambda * w
  If y_i * (w^T x_i + b) < 1:   dL/dw = lambda * w - y_i * x_i

Gradient with respect to b:
  If y_i * (w^T x_i + b) >= 1:  dL/db = 0
  If y_i * (w^T x_i + b) < 1:   dL/db = -y_i
```

Đây được gọi là primal formulation. Nó chạy với độ phức tạp O(n * d) mỗi epoch, trong đó n là số sample và d là số feature. Với dữ liệu lớn, sparse, nhiều chiều (như text classification), cách này rất nhanh.

### Dual formulation và kernel trick

Lagrangian dual của bài toán SVM (từ Phase 1 Lesson 18, KKT conditions) là:

```
maximize    sum(alpha_i) - (1/2) * sum_ij(alpha_i * alpha_j * y_i * y_j * (x_i . x_j))
subject to  0 <= alpha_i <= C
            sum(alpha_i * y_i) = 0
```

Dual chỉ liên quan đến dot product x_i . x_j giữa các điểm dữ liệu. Đây chính là insight then chốt. Thay mỗi dot product bằng một kernel function K(x_i, x_j), và SVM có thể học các boundary phi tuyến mà không bao giờ phải tính toán phép biến đổi đó một cách tường minh.

```
Linear kernel:      K(x, z) = x . z
Polynomial kernel:  K(x, z) = (x . z + c)^d
RBF (Gaussian):     K(x, z) = exp(-gamma * ||x - z||^2)
```

RBF kernel mapping dữ liệu vào một không gian vô hạn chiều. Các điểm gần nhau trong không gian input có kernel value gần 1. Các điểm cách xa nhau có kernel value gần 0. Nó có thể học bất kỳ decision boundary trơn (smooth) nào.

```mermaid
graph LR
    subgraph "Input Space (not separable)"
        A["Data points in 2D<br>circular boundary"]
    end
    subgraph "Feature Space (separable)"
        B["Data points in higher dim<br>linear boundary"]
    end
    A -->|"Kernel trick<br>K(x,z) = phi(x).phi(z)"| B
```

Kernel trick tính dot product trong không gian nhiều chiều mà không bao giờ thực sự đi vào không gian đó. Với polynomial kernel bậc d trong D chiều, feature space tường minh có O(D^d) chiều. Nhưng K(x, z) được tính chỉ trong O(D) thời gian.

### SVM cho regression (SVR)

Support Vector Regression fit một "ống" (tube) có độ rộng epsilon quanh dữ liệu. Các điểm nằm trong ống có loss bằng 0. Các điểm nằm ngoài ống bị phạt tuyến tính.

```
minimize    (1/2) ||w||^2 + C * sum(xi_i + xi_i*)
subject to  y_i - (w^T x_i + b) <= epsilon + xi_i
            (w^T x_i + b) - y_i <= epsilon + xi_i*
            xi_i, xi_i* >= 0
```

Tham số epsilon điều khiển độ rộng ống. Ống rộng hơn nghĩa là ít support vectors hơn, fit mượt hơn. Ống hẹp hơn nghĩa là nhiều support vectors hơn, fit sát hơn.

### Vì sao SVM thua deep learning (và khi nào SVM vẫn thắng)

SVM thống trị ML từ cuối những năm 1990 đến đầu những năm 2010. Deep learning vượt qua SVM vì nhiều lý do:

| Factor | SVMs | Deep learning |
|--------|------|---------------|
| Feature engineering | Cần feature engineering | Tự học feature |
| Scalability | O(n^2) đến O(n^3) cho kernel | O(n) mỗi epoch với SGD |
| Image/text/audio | Cần feature thủ công | Học trực tiếp từ raw data |
| Large datasets (>100k) | Chậm | Scale tốt |
| GPU acceleration | Lợi ích hạn chế | Tăng tốc rất lớn |

SVM vẫn thắng trong những tình huống sau:
- Dataset nhỏ (từ vài trăm đến vài nghìn sample)
- Dữ liệu sparse nhiều chiều (text với TF-IDF feature)
- Khi cần các đảm bảo toán học (margin bounds)
- Khi thời gian train phải tối thiểu (linear SVM rất nhanh)
- Binary classification với cấu trúc margin rõ ràng
- Anomaly detection (one-class SVM)

```figure
svm-margin
```

## Build It

### Step 1: Hinge loss và gradient

Nền tảng. Tính hinge loss cho một batch và gradient của nó.

```python
def hinge_loss(X, y, w, b):
    n = len(X)
    total_loss = 0.0
    for i in range(n):
        margin = y[i] * (dot(w, X[i]) + b)
        total_loss += max(0.0, 1.0 - margin)
    return total_loss / n
```

### Step 2: Linear SVM bằng gradient descent

Train bằng cách minimize regularized hinge loss. Không cần QP solver.

```python
class LinearSVM:
    def __init__(self, lr=0.001, lambda_param=0.01, n_epochs=1000):
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_epochs = n_epochs
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        n_features = len(X[0])
        self.w = [0.0] * n_features
        self.b = 0.0

        for epoch in range(self.n_epochs):
            for i in range(len(X)):
                margin = y[i] * (dot(self.w, X[i]) + self.b)
                if margin >= 1:
                    self.w = [wj - self.lr * self.lambda_param * wj
                              for wj in self.w]
                else:
                    self.w = [wj - self.lr * (self.lambda_param * wj - y[i] * X[i][j])
                              for j, wj in enumerate(self.w)]
                    self.b -= self.lr * (-y[i])

    def predict(self, X):
        return [1 if dot(self.w, x) + self.b >= 0 else -1 for x in X]
```

### Step 3: Kernel functions

Implement linear, polynomial và RBF kernel.

```python
def linear_kernel(x, z):
    return dot(x, z)

def polynomial_kernel(x, z, degree=3, c=1.0):
    return (dot(x, z) + c) ** degree

def rbf_kernel(x, z, gamma=0.5):
    diff = [xi - zi for xi, zi in zip(x, z)]
    return math.exp(-gamma * dot(diff, diff))
```

### Step 4: Xác định margin và support vector

Sau khi train xong, xác định điểm nào là support vector và tính độ rộng margin.

```python
def find_support_vectors(X, y, w, b, tol=1e-3):
    support_vectors = []
    for i in range(len(X)):
        margin = y[i] * (dot(w, X[i]) + b)
        if abs(margin - 1.0) < tol:
            support_vectors.append(i)
    return support_vectors
```

Xem `code/svm.py` để có implementation đầy đủ cùng tất cả các demo.

## Use It

Với scikit-learn:

```python
from sklearn.svm import SVC, LinearSVC, SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale")),
])
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.4f}")
print(f"Support vectors: {clf['svm'].n_support_}")
```

Quan trọng: luôn scale feature trước khi train một SVM. SVM nhạy với magnitude của feature vì margin phụ thuộc vào ||w||, và feature chưa scale sẽ làm méo hình học (geometry) của bài toán.

Với dataset lớn, dùng `LinearSVC` (primal formulation, O(n) mỗi epoch) thay vì `SVC` (dual formulation, O(n^2) đến O(n^3)):

```python
from sklearn.svm import LinearSVC

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", LinearSVC(C=1.0, max_iter=10000)),
])
```

## Exercises

1. Tạo một dataset 2D linearly separable. Train LinearSVM của bạn và xác định support vectors. Kiểm chứng rằng support vectors chính là các điểm gần decision boundary nhất.

2. Thay đổi C từ 0.001 đến 1000 trên một dataset nhiễu. Vẽ decision boundary cho mỗi giá trị C. Quan sát sự chuyển đổi từ margin rộng (underfitting) sang margin hẹp (overfitting).

3. Tạo một dataset mà class boundary có dạng hình tròn (không phải tuyến tính). Cho thấy linear SVM thất bại. Tính kernel matrix của RBF và cho thấy các class trở nên separable trong feature space do kernel tạo ra.

4. So sánh hinge loss với logistic loss trên cùng một dataset. Train một linear SVM và một logistic regression. Đếm xem có bao nhiêu điểm training đóng góp vào decision boundary của mỗi model (support vectors so với tất cả các điểm).

5. Implement SVR (epsilon-insensitive loss). Fit nó với y = sin(x) + noise. Vẽ ống epsilon quanh các dự đoán và làm nổi bật support vectors (các điểm nằm ngoài ống).

## Key Terms

| Term | What it actually means |
|------|----------------------|
| Support vectors | Các điểm training gần decision boundary nhất. Những điểm duy nhất quyết định hyperplane |
| Margin | Khoảng cách giữa decision boundary và support vectors gần nhất. SVM maximize đại lượng này |
| Hinge loss | max(0, 1 - y*f(x)). Bằng 0 khi phân loại đúng và nằm ngoài margin. Phạt tuyến tính trong trường hợp còn lại |
| C parameter | Sự đánh đổi giữa độ rộng margin và số lỗi phân loại. C lớn nghĩa là margin hẹp, C nhỏ nghĩa là margin rộng |
| Soft margin | Formulation của SVM cho phép vi phạm margin thông qua slack variables. Xử lý được dữ liệu non-separable |
| Kernel trick | Tính dot product trong một feature space nhiều chiều mà không cần mapping tường minh sang không gian đó |
| Linear kernel | K(x, z) = x . z. Tương đương dot product thông thường. Dùng cho dữ liệu linearly separable |
| RBF kernel | K(x, z) = exp(-gamma * \|\|x-z\|\|^2). Mapping sang không gian vô hạn chiều. Học được bất kỳ boundary trơn nào |
| Polynomial kernel | K(x, z) = (x . z + c)^d. Mapping sang một feature space gồm các tổ hợp đa thức |
| Dual formulation | Cách viết lại bài toán SVM chỉ phụ thuộc vào dot product giữa các điểm dữ liệu. Cho phép dùng kernel |
| SVR | Support Vector Regression. Fit một ống epsilon quanh dữ liệu. Các điểm trong ống có loss bằng 0 |
| Slack variables | xi_i: đo mức độ một điểm vi phạm margin. Bằng 0 với các điểm phân loại đúng nằm ngoài margin |
| Maximum margin | Nguyên lý chọn hyperplane maximize khoảng cách đến các điểm gần nhất của mỗi class |

## Further Reading

- [Vapnik: The Nature of Statistical Learning Theory (1995)](https://link.springer.com/book/10.1007/978-1-4757-3264-1) - văn bản nền tảng về SVM và statistical learning
- [Cortes & Vapnik: Support-vector networks (1995)](https://link.springer.com/article/10.1007/BF00994018) - bài báo gốc về SVM
- [Platt: Sequential Minimal Optimization (1998)](https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/) - thuật toán SMO giúp việc train SVM trở nên thực tiễn
- [scikit-learn SVM documentation](https://scikit-learn.org/stable/modules/svm.html) - hướng dẫn thực hành với chi tiết implementation
- [LIBSVM: A Library for Support Vector Machines](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) - thư viện C++ đứng sau phần lớn các implementation SVM
