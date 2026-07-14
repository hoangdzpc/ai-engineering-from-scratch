# Tối ưu hóa Convex

> Bài toán convex chỉ có một thung lũng. Neural network có hàng triệu. Biết được sự khác biệt này rất quan trọng.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 04 (Calculus for ML), 08 (Optimization)
**Time:** ~90 phút

## Learning Objectives

- Kiểm tra một hàm số có convex hay không bằng cách dùng định nghĩa, đạo hàm bậc hai, và tiêu chí Hessian
- Cài đặt Newton's method và so sánh tốc độ hội tụ bậc hai (quadratic convergence) của nó với gradient descent
- Giải các bài toán tối ưu có ràng buộc bằng Lagrange multipliers và diễn giải KKT conditions
- Giải thích tại sao loss landscape của neural network là non-convex nhưng SGD vẫn tìm được nghiệm tốt

## The Problem

Bài 08 đã dạy bạn gradient descent, momentum, và Adam. Các optimizer này đi xuống dốc trên bất kỳ bề mặt nào, nhưng chúng không đi kèm bảo đảm nào cả. Gradient descent trên một landscape non-convex có thể rơi vào local minimum tồi, bị kẹt tại saddle point, hoặc dao động mãi không dừng. Bạn vẫn phải dùng nó vì neural network vốn dĩ là non-convex và không có lựa chọn nào khác.

Nhưng nhiều bài toán trong machine learning lại là convex: linear regression, logistic regression, SVM, LASSO, ridge regression. Với những bài toán này, tồn tại một thứ mạnh hơn nhiều: tối ưu hóa có bảo đảm toán học. Một bài toán convex chỉ có đúng một thung lũng. Bất kỳ thuật toán nào đi xuống dốc cũng sẽ đến được global minimum. Không cần restart. Không cần learning rate schedule. Không cần cầu nguyện.

Hiểu về convexity (tính chất convex) mang lại ba lợi ích. Thứ nhất, nó cho bạn biết khi nào bài toán của mình dễ (convex) hay khó (non-convex). Thứ hai, nó cung cấp những công cụ nhanh hơn như Newton's method cho các bài toán convex. Thứ ba, nó giải thích những khái niệm xuất hiện xuyên suốt ML: regularization như một constraint, duality trong SVM, và tại sao deep learning vẫn hoạt động tốt dù vi phạm hầu như mọi tính chất đẹp mà convexity mang lại.

## The Concept

### Convex sets

Một set S là convex nếu với hai điểm bất kỳ trong S, đoạn thẳng nối chúng cũng nằm hoàn toàn trong S.

| Convex sets | Not convex |
|---|---|
| **Hình chữ nhật**: hai điểm bất kỳ bên trong đều có thể nối bằng một đoạn thẳng nằm hoàn toàn bên trong | **Hình sao/lưỡi liềm**: đường thẳng nối hai điểm bên trong có thể đi ra ngoài set |
| **Hình tam giác**: tính chất tương tự đúng với mọi điểm bên trong | **Hình vành khuyên (donut)**: lỗ ở giữa khiến một số đoạn thẳng đi ra ngoài set |
| Đoạn thẳng nối hai điểm bất kỳ luôn nằm trong set | Đoạn thẳng nối một số cặp điểm sẽ đi ra ngoài set |

Kiểm tra hình thức: với mọi điểm x, y trong S và mọi t trong [0, 1], điểm tx + (1-t)y cũng nằm trong S.

Ví dụ về convex set:
- Một đường thẳng, một mặt phẳng, toàn bộ R^n
- Một hình cầu (ball): đường tròn, mặt cầu, hypersphere
- Một halfspace (nửa không gian): {x : a^T x <= b}
- Giao của bất kỳ số lượng convex set nào

Ví dụ về non-convex set:
- Một hình vành khuyên (donut/annulus)
- Hợp của hai hình tròn rời nhau
- Bất kỳ set nào có "vết lõm" hay "lỗ"

### Convex functions

Một hàm f là convex nếu domain của nó là một convex set và với hai điểm bất kỳ x, y trong domain và mọi t trong [0, 1]:

```
f(tx + (1-t)y) <= t*f(x) + (1-t)*f(y)
```

Về mặt hình học: đoạn thẳng nối hai điểm bất kỳ trên đồ thị luôn nằm trên hoặc trùng với đồ thị.

| Property | Convex function | Non-convex function |
|---|---|---|
| **Line segment test** | Đường thẳng nối hai điểm bất kỳ trên đồ thị nằm **trên hoặc trùng** với đường cong | Đường thẳng nối một số điểm trên đồ thị lại lõm **xuống dưới** đường cong |
| **Shape** | Một bồn/thung lũng duy nhất, cong lên trên | Nhiều đỉnh và thung lũng với độ cong hỗn hợp |
| **Local minima** | Mọi local minimum đều là global minimum | Có thể tồn tại nhiều local minima ở các độ cao khác nhau |

Các convex function thường gặp:
- f(x) = x^2 (parabol)
- f(x) = |x| (giá trị tuyệt đối)
- f(x) = e^x (hàm mũ)
- f(x) = max(0, x) (ReLU, dù là piecewise linear)
- f(x) = -log(x) với x > 0 (log âm)
- Bất kỳ hàm tuyến tính nào f(x) = a^T x + b (vừa convex vừa concave)

### Kiểm tra tính convex

Ba cách kiểm tra thực tế, từ dễ nhất đến chặt chẽ nhất.

**Cách 1: Kiểm tra đạo hàm bậc hai (1D).** Nếu f''(x) >= 0 với mọi x, thì f là convex.

- f(x) = x^2: f''(x) = 2 >= 0. Convex.
- f(x) = x^3: f''(x) = 6x. Âm khi x < 0. Không convex.
- f(x) = e^x: f''(x) = e^x > 0. Convex.

**Cách 2: Kiểm tra Hessian (đa biến).** Nếu ma trận Hessian H(x) là positive semidefinite (nửa xác định dương) với mọi x, thì f là convex. Hessian là ma trận các đạo hàm riêng bậc hai.

**Cách 3: Kiểm tra bằng định nghĩa.** Kiểm tra trực tiếp bất đẳng thức f(tx + (1-t)y) <= t*f(x) + (1-t)*f(y). Hữu ích với những hàm khó tính đạo hàm.

### Tại sao convexity lại quan trọng

Định lý trung tâm của convex optimization:

**Với một convex function, mọi local minimum đều là global minimum.**

Điều này có nghĩa gradient descent không thể bị mắc kẹt. Bất kỳ đường đi xuống dốc nào cũng dẫn đến cùng một đáp án. Thuật toán được đảm bảo hội tụ về nghiệm tối ưu.

```mermaid
graph LR
    subgraph "Convex: ONE answer"
        direction TB
        C1["Loss surface has a single valley"] --> C2["Gradient descent ALWAYS finds the global minimum"]
    end
    subgraph "Non-convex: MANY traps"
        direction TB
        N1["Loss surface has multiple valleys and peaks"] --> N2["Gradient descent may get stuck in a local minimum"]
        N2 --> N3["Global minimum might be missed"]
    end
```

Hệ quả:
- Không cần random restart
- Không cần learning rate schedule phức tạp
- Có thể chứng minh convergence (tốc độ phụ thuộc vào tính chất của hàm)
- Nghiệm là duy nhất (trừ những vùng phẳng)

### Convex và non-convex trong ML

| Problem | Convex? | Why |
|---------|---------|-----|
| Linear regression (MSE) | Có | Loss là hàm bậc hai theo weight |
| Logistic regression | Có | Log-loss là convex theo weight |
| SVM (hinge loss) | Có | Là max của các hàm tuyến tính |
| LASSO (L1 regression) | Có | Tổng các convex function vẫn convex |
| Ridge regression (L2) | Có | Bậc hai + bậc hai = convex |
| Neural network (bất kỳ loss nào) | Không | Activation phi tuyến tạo ra landscape non-convex |
| k-means clustering | Không | Bước gán rời rạc (discrete assignment) |
| Matrix factorization | Không | Tích của các ẩn số |

Model tuyến tính với convex loss thì convex. Ngay khi bạn thêm hidden layer với activation phi tuyến, tính convex sẽ bị phá vỡ.

### Ma trận Hessian

Hessian H của một hàm f: R^n -> R là ma trận n x n chứa các đạo hàm riêng bậc hai.

```
H[i][j] = d^2 f / (dx_i dx_j)
```

Với f(x, y) = x^2 + 3xy + y^2:

```
df/dx = 2x + 3y       d^2f/dx^2 = 2      d^2f/dxdy = 3
df/dy = 3x + 2y       d^2f/dydx = 3      d^2f/dy^2 = 2

H = [ 2  3 ]
    [ 3  2 ]
```

Hessian cho bạn biết về độ cong (curvature):
- Mọi eigenvalue đều dương: hàm cong lên ở mọi hướng (convex tại điểm đó)
- Mọi eigenvalue đều âm: cong xuống ở mọi hướng (concave, một local max)
- Dấu hỗn hợp: saddle point (cong lên ở một số hướng, cong xuống ở hướng khác)
- Eigenvalue bằng 0: phẳng theo hướng đó (suy biến)

Để convex, Hessian phải là positive semidefinite (mọi eigenvalue >= 0) tại mọi điểm, không chỉ tại một điểm.

### Newton's method

Gradient descent dùng thông tin bậc một (gradient). Newton's method dùng thông tin bậc hai (Hessian). Nó xây dựng một xấp xỉ bậc hai (quadratic approximation) tại điểm hiện tại rồi nhảy thẳng đến minimum của xấp xỉ đó.

```
Update rule:
  x_new = x - H^(-1) * gradient

Compare to gradient descent:
  x_new = x - lr * gradient
```

Newton's method thay learning rate vô hướng bằng nghịch đảo của Hessian. Điều này tự động điều chỉnh cả kích thước bước đi lẫn hướng đi dựa trên độ cong cục bộ.

```mermaid
graph TD
    subgraph "Gradient Descent"
        GD1["Start"] --> GD2["Step 1"]
        GD2 --> GD3["Step 2"]
        GD3 --> GD4["..."]
        GD4 --> GD5["Step ~500: Converged"]
        GD_note["Follows gradient blindly — many small steps"]
    end
    subgraph "Newton's Method"
        NM1["Start"] --> NM2["Step 1"]
        NM2 --> NM3["..."]
        NM3 --> NM4["Step ~5: Converged"]
        NM_note["Uses curvature for optimal steps"]
    end
```

Ưu điểm:
- Hội tụ bậc hai (quadratic convergence) gần minimum (sai số bình phương sau mỗi bước)
- Không cần tinh chỉnh learning rate
- Bất biến theo scale (hoạt động bất kể bạn tham số hóa bài toán thế nào)

Nhược điểm:
- Tính Hessian tốn O(n^2) bộ nhớ và O(n^3) để nghịch đảo
- Với một neural network có 1 triệu weight, đó là 10^12 phần tử và 10^18 phép tính
- Không khả thi cho deep learning

### Tối ưu hóa có ràng buộc

Tối ưu hóa không ràng buộc (unconstrained optimization): minimize f(x) trên mọi x.
Tối ưu hóa có ràng buộc (constrained optimization): minimize f(x) với các constraint.

Bài toán thực tế luôn có constraint. Bạn muốn giảm chi phí nhưng ngân sách có hạn. Bạn muốn giảm sai số nhưng độ phức tạp của model bị giới hạn.

```mermaid
graph LR
    subgraph "Unconstrained"
        U1["Loss function"] --> U2["Free minimum: lowest point of the loss surface"]
    end
    subgraph "Constrained"
        C1["Loss function"] --> C2["Constrained minimum: lowest point within the feasible region"]
        C3["Constraint boundary limits the search space"]
    end
```

### Lagrange multipliers

Phương pháp Lagrange multipliers biến một bài toán có ràng buộc thành bài toán không ràng buộc.

Bài toán: minimize f(x) với g(x) = 0.

Lời giải: đưa thêm một biến mới (Lagrange multiplier lambda) và giải bài toán không ràng buộc:

```
L(x, lambda) = f(x) + lambda * g(x)
```

Tại nghiệm, gradient của L bằng 0:

```
dL/dx = df/dx + lambda * dg/dx = 0
dL/dlambda = g(x) = 0
```

Trực giác hình học: tại điểm minimum có ràng buộc, gradient của f phải song song với gradient của constraint g. Nếu chúng không song song, bạn vẫn có thể di chuyển dọc theo bề mặt constraint để giảm f hơn nữa.

```mermaid
graph LR
    A["Contours of f(x,y): concentric ellipses"] --- S["Solution point"]
    B["Constraint curve g(x,y) = 0"] --- S
    S --- C["At the solution, gradient of f is parallel to gradient of g"]
```

Ví dụ: minimize f(x,y) = x^2 + y^2 với ràng buộc x + y = 1.

```
L = x^2 + y^2 + lambda(x + y - 1)

dL/dx = 2x + lambda = 0  =>  x = -lambda/2
dL/dy = 2y + lambda = 0  =>  y = -lambda/2
dL/dlambda = x + y - 1 = 0

From first two: x = y
Substituting: 2x = 1, so x = y = 0.5, lambda = -1
```

Điểm gần gốc tọa độ nhất trên đường thẳng x + y = 1 là (0.5, 0.5).

### KKT conditions

KKT conditions (Karush-Kuhn-Tucker) mở rộng Lagrange multipliers sang các constraint dạng bất đẳng thức.

Bài toán: minimize f(x) với g_i(x) <= 0 với i = 1, ..., m.

Các KKT conditions (điều kiện cần cho tính tối ưu):

```
1. Stationarity:    df/dx + sum(lambda_i * dg_i/dx) = 0
2. Primal feasibility:  g_i(x) <= 0  for all i
3. Dual feasibility:    lambda_i >= 0  for all i
4. Complementary slackness:  lambda_i * g_i(x) = 0  for all i
```

Complementary slackness chính là insight quan trọng nhất: hoặc constraint đang active (g_i = 0, nghiệm nằm trên biên), hoặc multiplier bằng 0 (constraint không quan trọng). Một constraint không ảnh hưởng đến nghiệm sẽ có lambda = 0.

KKT conditions là trung tâm của SVM. Support vector là những điểm dữ liệu nơi constraint đang active (lambda > 0). Mọi điểm dữ liệu khác có lambda = 0 và không ảnh hưởng đến decision boundary.

### Regularization như bài toán tối ưu có ràng buộc

L1 và L2 regularization không phải là những thủ thuật tùy tiện. Chúng thực chất là các bài toán tối ưu có ràng buộc được ngụy trang.

**L2 regularization (Ridge):**

```
minimize  Loss(w)  subject to  ||w||^2 <= t

Equivalent unconstrained form:
minimize  Loss(w) + lambda * ||w||^2
```

Constraint ||w||^2 <= t định nghĩa một hình cầu (circle trong 2D, sphere trong 3D). Nghiệm là điểm mà contour của loss chạm vào hình cầu này đầu tiên.

**L1 regularization (LASSO):**

```
minimize  Loss(w)  subject to  ||w||_1 <= t

Equivalent unconstrained form:
minimize  Loss(w) + lambda * ||w||_1
```

Constraint ||w||_1 <= t định nghĩa một hình thoi (hình vuông xoay trong 2D).

| Property | L2 constraint (circle) | L1 constraint (diamond) |
|---|---|---|
| **Constraint shape** | Hình tròn (hình cầu ở chiều cao hơn) | Hình thoi (hình vuông xoay trong 2D) |
| **Where loss contour touches** | Biên trơn, bất kỳ điểm nào trên hình tròn | Góc, thẳng hàng với một trục |
| **Solution behavior** | Weight nhỏ nhưng khác 0 | Một số weight bằng 0 chính xác (sparse) |
| **Result** | Weight shrinkage (co weight lại) | Feature selection |

Điều này giải thích tại sao L1 tạo ra model sparse (feature selection) trong khi L2 chỉ co weight lại. Hình thoi có các góc thẳng hàng với trục tọa độ. Contour của loss nhiều khả năng chạm vào một góc, khiến một hoặc nhiều weight bằng 0 chính xác.

### Duality

Mọi bài toán tối ưu có ràng buộc (gọi là primal) đều có một bài toán song hành (gọi là dual). Với các bài toán convex, primal và dual có cùng giá trị tối ưu. Đây gọi là strong duality.

Hàm Lagrangian dual:

```
Primal: minimize f(x) subject to g(x) <= 0
Lagrangian: L(x, lambda) = f(x) + lambda * g(x)
Dual function: d(lambda) = min_x L(x, lambda)
Dual problem: maximize d(lambda) subject to lambda >= 0
```

Tại sao duality lại quan trọng:
- Bài toán dual đôi khi dễ giải hơn primal
- SVM được giải ở dạng dual, nơi bài toán phụ thuộc vào dot product giữa các điểm dữ liệu (giúp áp dụng được kernel trick)
- Dual cho một chặn dưới (lower bound) của giá trị tối ưu primal, hữu ích để kiểm tra chất lượng nghiệm

Riêng với SVM:

```
Primal: find w, b that maximize the margin 2/||w|| subject to
        y_i(w^T x_i + b) >= 1 for all i

Dual:   maximize sum(alpha_i) - 0.5 * sum_ij(alpha_i * alpha_j * y_i * y_j * x_i^T x_j)
        subject to alpha_i >= 0 and sum(alpha_i * y_i) = 0

The dual only involves dot products x_i^T x_j.
Replace x_i^T x_j with K(x_i, x_j) to get the kernel trick.
```

### Tại sao deep learning vẫn hoạt động dù non-convex

Loss function của neural network có tính non-convex rất mạnh. Theo mọi thước đo cổ điển, việc tối ưu chúng lẽ ra phải thất bại. Vậy mà stochastic gradient descent vẫn tìm được nghiệm tốt một cách đáng tin cậy. Một vài yếu tố giải thích điều này.

**Hầu hết local minima đều đủ tốt.** Trong không gian nhiều chiều, các critical point ngẫu nhiên (nơi gradient bằng 0) phần lớn là saddle point, chứ không phải local minimum. Số ít local minima tồn tại thường có giá trị loss gần với global minimum. Việc bị mắc kẹt ở một local minimum tồi cực kỳ hiếm khi parameter space có hàng triệu chiều.

**Saddle point, chứ không phải local minimum, mới là trở ngại thực sự.** Trong một hàm có n tham số, saddle point có sự pha trộn giữa các hướng cong dương và cong âm. Với một critical point ngẫu nhiên trong không gian nhiều chiều, xác suất để cả n eigenvalue đều dương (tức local minimum) xấp xỉ 2^(-n). Gần như toàn bộ critical point đều là saddle point. Nhiễu của SGD giúp thoát khỏi chúng.

**Overparameterization làm mượt landscape.** Network có nhiều tham số hơn số lượng training example sẽ có loss surface mượt hơn và liên thông hơn. Network rộng hơn có ít local minima tồi hơn. Điều này nghe có vẻ phản trực giác nhưng lại nhất quán trên thực nghiệm.

**Cấu trúc loss landscape:**

| Property | Low-dimensional space | High-dimensional space |
|---|---|---|
| **Landscape** | Nhiều đỉnh và thung lũng tách biệt | Các thung lũng liên thông mượt mà |
| **Minima** | Nhiều local minima tách biệt | Ít local minima tồi; hầu hết gần tối ưu |
| **Navigation** | Khó tìm global minimum | Nhiều đường dẫn đến nghiệm tốt |
| **Critical points** | Pha trộn giữa local minima và saddle point | Áp đảo là saddle point, không phải local minima |

**Nhiễu ngẫu nhiên (stochastic noise) đóng vai trò như regularization ngầm.** Mini-batch SGD thêm nhiễu giúp ngăn model rơi vào các sharp minima. Sharp minima thì overfit; flat minima thì generalize tốt. Nhiễu này khiến quá trình tối ưu thiên về các vùng phẳng của loss landscape.

### Các phương pháp bậc hai trong thực tế

Newton's method thuần túy không khả thi với các model lớn. Một số phương pháp xấp xỉ giúp thông tin bậc hai trở nên dùng được.

**L-BFGS (Limited-memory BFGS):** Xấp xỉ nghịch đảo Hessian bằng cách dùng m hiệu gradient gần nhất. Chỉ cần O(mn) bộ nhớ thay vì O(n^2). Hoạt động tốt với bài toán lên tới khoảng 10.000 tham số. Được dùng trong ML cổ điển (logistic regression, CRF) nhưng không dùng cho deep learning.

**Natural gradient:** Dùng ma trận Fisher information (kỳ vọng của Hessian của log-likelihood) thay vì Hessian chuẩn. Cách này tính đến hình học của các phân phối xác suất. K-FAC (Kronecker-Factored Approximate Curvature) xấp xỉ ma trận Fisher dưới dạng tích Kronecker, giúp nó khả thi với neural network.

**Hessian-free optimization:** Dùng conjugate gradient để giải Hx = g mà không bao giờ tạo ra H tường minh. Chỉ cần tích Hessian-vector, có thể tính trong O(n) qua automatic differentiation.

**Xấp xỉ đường chéo (diagonal approximation):** Second moment của Adam là một xấp xỉ đường chéo của Hessian. AdaHessian mở rộng ý tưởng này bằng cách dùng các phần tử đường chéo thật của Hessian qua Hutchinson's estimator.

| Method | Memory | Per-step cost | When to use |
|--------|--------|--------------|-------------|
| Gradient descent | O(n) | O(n) | Baseline, model lớn |
| Newton's method | O(n^2) | O(n^3) | Bài toán convex nhỏ |
| L-BFGS | O(mn) | O(mn) | Bài toán convex vừa |
| Adam | O(n) | O(n) | Mặc định cho deep learning |
| K-FAC | O(n) | O(n) mỗi layer | Nghiên cứu, training batch lớn |

```figure
convex-vs-nonconvex
```

## Build It

### Step 1: Convexity checker

Xây dựng một hàm kiểm tra tính convex bằng thực nghiệm: lấy mẫu các điểm và kiểm tra định nghĩa.

```python
import random
import math

def check_convexity(f, dim, bounds=(-5, 5), samples=1000):
    violations = 0
    for _ in range(samples):
        x = [random.uniform(*bounds) for _ in range(dim)]
        y = [random.uniform(*bounds) for _ in range(dim)]
        t = random.uniform(0, 1)
        mid = [t * xi + (1 - t) * yi for xi, yi in zip(x, y)]
        lhs = f(mid)
        rhs = t * f(x) + (1 - t) * f(y)
        if lhs > rhs + 1e-10:
            violations += 1
    return violations == 0, violations
```

### Step 2: Newton's method for 2D

Cài đặt Newton's method dùng Hessian tường minh. So sánh tốc độ hội tụ với gradient descent.

```python
def newtons_method(f, grad_f, hessian_f, x0, steps=50, tol=1e-12):
    x = list(x0)
    history = [x[:]]
    for _ in range(steps):
        g = grad_f(x)
        H = hessian_f(x)
        det = H[0][0] * H[1][1] - H[0][1] * H[1][0]
        if abs(det) < 1e-15:
            break
        H_inv = [
            [H[1][1] / det, -H[0][1] / det],
            [-H[1][0] / det, H[0][0] / det],
        ]
        dx = [
            H_inv[0][0] * g[0] + H_inv[0][1] * g[1],
            H_inv[1][0] * g[0] + H_inv[1][1] * g[1],
        ]
        x = [x[0] - dx[0], x[1] - dx[1]]
        history.append(x[:])
        if sum(gi ** 2 for gi in g) < tol:
            break
    return history
```

### Step 3: Lagrange multiplier solver

Giải bài toán tối ưu có ràng buộc bằng gradient descent trên Lagrangian.

```python
def lagrange_solve(f_grad, g_val, g_grad, x0, lr=0.01,
                   lr_lambda=0.01, steps=5000):
    x = list(x0)
    lam = 0.0
    history = []
    for _ in range(steps):
        fg = f_grad(x)
        gv = g_val(x)
        gg = g_grad(x)
        x = [
            xi - lr * (fgi + lam * ggi)
            for xi, fgi, ggi in zip(x, fg, gg)
        ]
        lam = lam + lr_lambda * gv
        history.append((x[:], lam, gv))
    return history
```

### Step 4: Compare first-order vs second-order

Chạy gradient descent và Newton's method trên cùng một hàm bậc hai (quadratic function). Đếm số bước để hội tụ.

```python
def quadratic(x):
    return 5 * x[0] ** 2 + x[1] ** 2

def quadratic_grad(x):
    return [10 * x[0], 2 * x[1]]

def quadratic_hessian(x):
    return [[10, 0], [0, 2]]
```

Newton's method sẽ hội tụ trong 1 bước (nó là chính xác tuyệt đối với hàm bậc hai). Gradient descent sẽ mất hàng trăm bước vì eigenvalue của Hessian chênh lệch nhau 5 lần, tạo ra một thung lũng dài và hẹp (elongated valley).

## Use It

Phân tích convexity áp dụng trực tiếp khi chọn model ML và solver.

Với bài toán convex (logistic regression, SVM, LASSO):
- Dùng solver chuyên dụng (liblinear, CVXPY, scipy.optimize.minimize với method='L-BFGS-B')
- Kỳ vọng một nghiệm global duy nhất
- Các phương pháp bậc hai khả thi và nhanh

Với bài toán non-convex (neural network):
- Dùng phương pháp bậc một (SGD, Adam)
- Chấp nhận rằng nghiệm phụ thuộc vào initialization và tính ngẫu nhiên
- Dùng overparameterization, nhiễu, và learning rate schedule như một dạng regularization ngầm
- Đừng phí thời gian đi tìm global minimum. Một local minimum tốt là đủ.

```python
from scipy.optimize import minimize

result = minimize(
    fun=lambda w: sum((y - X @ w) ** 2) + 0.1 * sum(w ** 2),
    x0=np.zeros(d),
    method='L-BFGS-B',
    jac=lambda w: -2 * X.T @ (y - X @ w) + 0.2 * w,
)
```

Với SVM, công thức dual cho phép bạn dùng kernel trick:

```python
from sklearn.svm import SVC

svm = SVC(kernel='rbf', C=1.0)
svm.fit(X_train, y_train)
print(f"Support vectors: {svm.n_support_}")
```

## Exercises

1. **Convexity gallery.** Kiểm tra tính convex của các hàm sau bằng checker: f(x) = x^4, f(x) = sin(x), f(x,y) = x^2 + y^2, f(x,y) = x*y, f(x) = max(x, 0). Giải thích tại sao mỗi kết quả lại hợp lý.

2. **Newton vs gradient descent race.** Chạy cả hai phương pháp trên f(x,y) = 50*x^2 + y^2, xuất phát từ điểm (10, 10). Mỗi phương pháp cần bao nhiêu bước để đạt loss < 1e-10? Điều gì xảy ra với gradient descent khi condition number (tỉ lệ giữa eigenvalue lớn nhất và nhỏ nhất của Hessian) tăng lên?

3. **Lagrange multiplier geometry.** Minimize f(x,y) = (x-3)^2 + (y-3)^2 với ràng buộc x + 2y = 4. Xác nhận nghiệm bằng cách kiểm tra gradient của f có song song với gradient của g tại nghiệm hay không.

4. **Regularization constraint.** Cài đặt tối ưu có ràng buộc L1: minimize (x-3)^2 + (y-2)^2 với |x| + |y| <= 1. Chỉ ra rằng nghiệm có một tọa độ bằng 0 chính xác (tính sparse đến từ constraint hình thoi).

5. **Hessian eigenvalue analysis.** Tính Hessian của hàm Rosenbrock tại (1,1) và tại (-1,1). Tính eigenvalue tại cả hai điểm. Các eigenvalue này cho bạn biết gì về độ cong tại minimum so với ở xa minimum?

## Key Terms

| Term | What it means |
|------|---------------|
| Convex set | Một set mà đoạn thẳng nối hai điểm bất kỳ trong set luôn nằm trong set |
| Convex function | Một hàm mà đường thẳng nối hai điểm bất kỳ trên đồ thị nằm trên hoặc trùng với đồ thị. Tương đương với việc Hessian là positive semidefinite ở mọi nơi |
| Local minimum | Một điểm thấp hơn mọi điểm lân cận. Với convex function, mọi local minimum đều là global minimum |
| Global minimum | Điểm thấp nhất của một hàm trên toàn bộ domain |
| Hessian matrix | Ma trận chứa tất cả các đạo hàm riêng bậc hai. Mã hóa thông tin về độ cong |
| Positive semidefinite | Một ma trận có mọi eigenvalue không âm. Đây là phiên bản nhiều chiều của "đạo hàm bậc hai >= 0" |
| Condition number | Tỉ lệ giữa eigenvalue lớn nhất và nhỏ nhất của Hessian. Condition number cao nghĩa là thung lũng dài hẹp và gradient descent chậm |
| Newton's method | Optimizer bậc hai dùng nghịch đảo Hessian để xác định hướng và kích thước bước đi. Hội tụ bậc hai gần minimum |
| Lagrange multiplier | Một biến được thêm vào để biến bài toán tối ưu có ràng buộc thành bài toán không ràng buộc |
| KKT conditions | Điều kiện cần cho tính tối ưu khi có constraint dạng bất đẳng thức. Tổng quát hóa Lagrange multipliers |
| Complementary slackness | Tại nghiệm, hoặc một constraint đang active, hoặc multiplier của nó bằng 0. Không bao giờ cả hai cùng khác 0 |
| Duality | Mọi bài toán có ràng buộc đều có một bài toán dual song hành. Với bài toán convex, cả hai có cùng giá trị tối ưu |
| Strong duality | Giá trị tối ưu của primal và dual bằng nhau. Đúng với bài toán convex thỏa Slater's condition |
| L-BFGS | Phương pháp bậc hai xấp xỉ, lưu m hiệu gradient gần nhất thay vì toàn bộ Hessian |
| Saddle point | Một điểm mà gradient bằng 0 nhưng là minimum theo một số hướng và maximum theo hướng khác |
| Overparameterization | Dùng nhiều tham số hơn số training example. Làm mượt loss landscape và giảm số local minima tồi |

## Further Reading

- [Boyd & Vandenberghe: Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/) - giáo trình kinh điển, có sẵn miễn phí trực tuyến
- [Bottou, Curtis, Nocedal: Optimization Methods for Large-Scale Machine Learning (2018)](https://arxiv.org/abs/1606.04838) - kết nối lý thuyết convex optimization với thực hành deep learning
- [Choromanska et al.: The Loss Surfaces of Multilayer Networks (2015)](https://arxiv.org/abs/1412.0233) - lý giải vì sao loss landscape non-convex của neural network không tệ như tưởng tượng
- [Nocedal & Wright: Numerical Optimization](https://link.springer.com/book/10.1007/978-0-387-40065-5) - tài liệu tham khảo toàn diện về Newton's method, L-BFGS, và tối ưu có ràng buộc
