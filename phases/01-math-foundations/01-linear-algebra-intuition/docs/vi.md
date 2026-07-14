# Trực giác Linear Algebra

> Suy cho cùng, mọi AI model đều chỉ là matrix math khoác một lớp áo hoa mỹ.

**Type:** Learn
**Languages:** Python, Julia
**Prerequisites:** Phase 0
**Time:** ~60 phút

## Learning Objectives

- Tự tay cài đặt các phép toán vector và matrix (addition, dot product, matrix multiply) từ đầu bằng Python
- Giải thích về mặt hình học ý nghĩa của dot product, projection, và Gram-Schmidt process
- Xác định linear independence, rank, và basis của một tập vector bằng row reduction
- Liên hệ các khái niệm linear algebra với ứng dụng AI thực tế: embeddings, attention scores, và LoRA

## The Problem

Mở bất kỳ paper ML nào. Ngay trang đầu tiên, bạn sẽ thấy vector, matrix, dot product, và transformation. Nếu không có trực giác về linear algebra, đây chỉ là các ký hiệu vô nghĩa. Nhưng nếu có, bạn sẽ thấy được neural network thực sự đang làm gì, đó là di chuyển các điểm trong không gian.

Bạn không cần phải là một nhà toán học. Bạn chỉ cần thấy được ý nghĩa hình học của các phép toán này, rồi tự tay code chúng.

## The Concept

### Vector là các điểm (và hướng)

Vector đơn giản là một danh sách các con số. Nhưng những con số đó mang ý nghĩa, chúng là tọa độ trong không gian.

**Vector 2D [3, 2]:**

| x | y | Điểm |
|---|---|-------|
| 3 | 2 | Vector này trỏ từ gốc tọa độ (0,0) đến điểm (3, 2) trên mặt phẳng |

Vector này có magnitude (độ lớn) bằng sqrt(3^2 + 2^2) = sqrt(13) và hướng lên trên, sang phải.

Trong AI, vector biểu diễn mọi thứ:
- Một từ → một vector gồm 768 con số (biểu diễn "ý nghĩa" của nó trong embedding space)
- Một hình ảnh → một vector gồm hàng triệu giá trị pixel
- Một người dùng → một vector biểu diễn sở thích

### Matrix là các Transformation

Matrix biến đổi một vector thành một vector khác. Nó có thể rotate (xoay), scale (co giãn), stretch (kéo dãn), hoặc project (chiếu).

```mermaid
graph LR
    subgraph Before
        A["Point A"]
        B["Point B"]
    end
    subgraph Matrix["Matrix Multiplication"]
        M["M (transformation)"]
    end
    subgraph After
        A2["Point A'"]
        B2["Point B'"]
    end
    A --> M
    B --> M
    M --> A2
    M --> B2
```

Trong AI, matrix CHÍNH LÀ model:
- Weights của neural network → các matrix biến đổi input thành output
- Attention scores → các matrix quyết định nên tập trung vào đâu
- Embeddings → các matrix ánh xạ từ ngữ thành vector

### Dot Product đo độ tương đồng

Dot product của hai vector cho biết chúng tương đồng với nhau đến mức nào.

```
a · b = a₁×b₁ + a₂×b₂ + ... + aₙ×bₙ

Same direction:      a · b > 0  (similar)
Perpendicular:       a · b = 0  (unrelated)
Opposite direction:  a · b < 0  (dissimilar)
```

Đây chính xác là cách các search engine, hệ thống recommendation, và RAG hoạt động, tìm các vector có dot product cao.

### Linear Independence

Các vector linearly independent (độc lập tuyến tính) khi không vector nào trong tập hợp có thể được viết thành tổ hợp của các vector còn lại. Nếu v1, v2, v3 độc lập với nhau, chúng sẽ span (trải) một không gian 3D. Nếu một vector là tổ hợp của các vector còn lại, chúng chỉ span một mặt phẳng.

Tại sao điều này quan trọng với AI: feature matrix của bạn nên có các cột linearly independent. Nếu hai feature tương quan hoàn toàn với nhau (linearly dependent), model sẽ không thể phân biệt được tác động riêng của từng feature. Điều này gây ra multicollinearity trong regression, weight matrix trở nên không ổn định, và chỉ một thay đổi nhỏ ở input cũng khiến output dao động dữ dội.

**Ví dụ cụ thể:**

```
v1 = [1, 0, 0]
v2 = [0, 1, 0]
v3 = [2, 1, 0]   # v3 = 2*v1 + v2
```

v1 và v2 độc lập với nhau, không vector nào là bội số scalar hay tổ hợp của vector kia. Nhưng v3 = 2*v1 + v2, nên {v1, v2, v3} là một tập dependent (phụ thuộc tuyến tính). Cả ba vector này đều nằm trên mặt phẳng xy. Dù bạn tổ hợp chúng thế nào, bạn cũng không thể đạt tới [0, 0, 1]. Bạn có ba vector nhưng chỉ có hai bậc tự do (dimension of freedom).

Trong một dataset: nếu feature_3 = 2*feature_1 + feature_2, việc thêm feature_3 không mang lại thông tin mới nào cho model. Tệ hơn, nó khiến normal equations trở thành singular (suy biến), không tồn tại nghiệm duy nhất cho weights.

### Basis và Rank

Basis là một tập tối thiểu gồm các vector linearly independent, span toàn bộ không gian. Số lượng vector trong basis chính là dimension (số chiều) của không gian đó.

Basis chuẩn cho không gian 3D là {[1,0,0], [0,1,0], [0,0,1]}. Nhưng bất kỳ ba vector độc lập nào trong không gian 3D cũng tạo thành một basis hợp lệ. Việc chọn basis chính là việc chọn hệ tọa độ.

Rank của một matrix = số cột linearly independent = số hàng linearly independent. Nếu rank < min(rows, cols), matrix đó là rank-deficient (thiếu hạng). Điều này có nghĩa là:
- Hệ phương trình có vô số nghiệm (hoặc vô nghiệm)
- Thông tin bị mất trong quá trình transformation
- Matrix không thể inverted (nghịch đảo)

| Situation | Rank | Ý nghĩa đối với ML |
|-----------|------|---------------------|
| Full rank (rank = min(m, n)) | Tối đa có thể | Tồn tại nghiệm least-squares duy nhất. Model well-conditioned (điều kiện tốt). |
| Rank deficient (rank < min(m, n)) | Dưới mức tối đa | Các feature bị dư thừa. Có vô số nghiệm weight. Cần Regularization. |
| Rank 1 | 1 | Mọi cột đều là bản sao được scale của một vector duy nhất. Toàn bộ dữ liệu nằm trên một đường thẳng. |
| Near rank-deficient (singular values nhỏ) | Thấp về mặt số học | Matrix ill-conditioned (điều kiện kém). Nhiễu nhỏ ở input gây ra thay đổi lớn ở output. Nên dùng SVD truncation hoặc ridge regression. |

### Projection

Việc project vector **a** lên vector **b** cho ta thành phần của **a** theo hướng của **b**:

```
proj_b(a) = (a dot b / b dot b) * b
```

Phần dư (residual) (a - proj_b(a)) vuông góc với b. Phép phân rã trực giao (orthogonal decomposition) này chính là nền tảng của least-squares fitting.

Projection xuất hiện ở khắp nơi trong ML:
- Linear regression tối thiểu hóa khoảng cách từ các observation đến column space, nghiệm CHÍNH LÀ một projection
- PCA project dữ liệu lên các hướng có variance lớn nhất
- Attention trong transformer tính projection của query lên key

```mermaid
graph LR
    subgraph Projection["Projection of a onto b"]
        direction TB
        O["Origin"] --> |"b (direction)"| B["b"]
        O --> |"a (original)"| A["a"]
        O --> |"proj_b(a)"| P["projection"]
        A -.-> |"residual (perpendicular)"| P
    end
```

**Ví dụ:** a = [3, 4], b = [1, 0]

proj_b(a) = (3*1 + 4*0) / (1*1 + 0*0) * [1, 0] = 3 * [1, 0] = [3, 0]

Projection này loại bỏ thành phần y. Đây là dạng đơn giản nhất của dimensionality reduction (giảm chiều dữ liệu), chỉ đơn giản là bỏ đi những hướng bạn không quan tâm.

### Gram-Schmidt Process

Gram-Schmidt Process biến đổi bất kỳ tập vector independent nào thành một orthonormal basis. Orthonormal nghĩa là mỗi vector đều có độ dài 1 và mọi cặp vector đều vuông góc với nhau.

Thuật toán:
1. Lấy vector đầu tiên, normalize (chuẩn hóa) nó
2. Lấy vector thứ hai, trừ đi projection của nó lên vector đầu, rồi normalize
3. Lấy vector thứ ba, trừ đi projection của nó lên tất cả các vector trước đó, rồi normalize
4. Lặp lại cho các vector còn lại

```
Input:  v1, v2, v3, ... (linearly independent)

u1 = v1 / |v1|

w2 = v2 - (v2 dot u1) * u1
u2 = w2 / |w2|

w3 = v3 - (v3 dot u1) * u1 - (v3 dot u2) * u2
u3 = w3 / |w3|

Output: u1, u2, u3, ... (orthonormal basis)
```

Đây chính là cách QR decomposition hoạt động bên trong. Q là orthonormal basis, R lưu các hệ số projection. QR decomposition được dùng trong:
- Giải hệ phương trình tuyến tính (ổn định hơn Gaussian elimination)
- Tính eigenvalue (QR algorithm)
- Least-squares regression (phương pháp số tiêu chuẩn)

```figure
eigen-directions
```

## Build It

### Step 1: Vector từ đầu (Python)

```python
class Vector:
    def __init__(self, components):
        self.components = list(components)
        self.dim = len(self.components)

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.components, other.components)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.components, other.components)])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.components, other.components))

    def magnitude(self):
        return sum(x**2 for x in self.components) ** 0.5

    def normalize(self):
        mag = self.magnitude()
        return Vector([x / mag for x in self.components])

    def cosine_similarity(self, other):
        return self.dot(other) / (self.magnitude() * other.magnitude())

    def __repr__(self):
        return f"Vector({self.components})"


a = Vector([1, 2, 3])
b = Vector([4, 5, 6])

print(f"a + b = {a + b}")
print(f"a · b = {a.dot(b)}")
print(f"|a| = {a.magnitude():.4f}")
print(f"cosine similarity = {a.cosine_similarity(b):.4f}")
```

### Step 2: Matrix từ đầu (Python)

```python
class Matrix:
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))

    def __matmul__(self, other):
        if isinstance(other, Vector):
            return Vector([
                sum(self.rows[i][j] * other.components[j] for j in range(self.shape[1]))
                for i in range(self.shape[0])
            ])
        rows = []
        for i in range(self.shape[0]):
            row = []
            for j in range(other.shape[1]):
                row.append(sum(
                    self.rows[i][k] * other.rows[k][j]
                    for k in range(self.shape[1])
                ))
            rows.append(row)
        return Matrix(rows)

    def transpose(self):
        return Matrix([
            [self.rows[j][i] for j in range(self.shape[0])]
            for i in range(self.shape[1])
        ])

    def __repr__(self):
        return f"Matrix({self.rows})"


rotation_90 = Matrix([[0, -1], [1, 0]])
point = Vector([3, 1])

rotated = rotation_90 @ point
print(f"Original: {point}")
print(f"Rotated 90°: {rotated}")
```

### Step 3: Tại sao điều này quan trọng với AI

```python
import random

random.seed(42)
weights = Matrix([[random.gauss(0, 0.1) for _ in range(3)] for _ in range(2)])
input_vector = Vector([1.0, 0.5, -0.3])

output = weights @ input_vector
print(f"Input (3D): {input_vector}")
print(f"Output (2D): {output}")
print("This is what a neural network layer does -- matrix multiplication.")
```

### Step 4: Phiên bản Julia

```julia
a = [1.0, 2.0, 3.0]
b = [4.0, 5.0, 6.0]

println("a + b = ", a + b)
println("a · b = ", a ⋅ b)       # Julia supports unicode operators
println("|a| = ", √(a ⋅ a))
println("cosine = ", (a ⋅ b) / (√(a ⋅ a) * √(b ⋅ b)))

# Matrix-vector multiplication
W = [0.1 -0.2 0.3; 0.4 0.5 -0.1]
x = [1.0, 0.5, -0.3]
println("Wx = ", W * x)
println("This is a neural network layer.")
```

### Step 5: Linear independence và projection từ đầu (Python)

```python
def is_linearly_independent(vectors):
    n = len(vectors)
    dim = len(vectors[0].components)
    mat = Matrix([v.components[:] for v in vectors])
    rows = [row[:] for row in mat.rows]
    rank = 0
    for col in range(dim):
        pivot = None
        for row in range(rank, len(rows)):
            if abs(rows[row][col]) > 1e-10:
                pivot = row
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        scale = rows[rank][col]
        rows[rank] = [x / scale for x in rows[rank]]
        for row in range(len(rows)):
            if row != rank and abs(rows[row][col]) > 1e-10:
                factor = rows[row][col]
                rows[row] = [rows[row][j] - factor * rows[rank][j] for j in range(dim)]
        rank += 1
    return rank == n


def project(a, b):
    scalar = a.dot(b) / b.dot(b)
    return Vector([scalar * x for x in b.components])


def gram_schmidt(vectors):
    orthonormal = []
    for v in vectors:
        w = v
        for u in orthonormal:
            proj = project(w, u)
            w = w - proj
        if w.magnitude() < 1e-10:
            continue
        orthonormal.append(w.normalize())
    return orthonormal


v1 = Vector([1, 0, 0])
v2 = Vector([1, 1, 0])
v3 = Vector([1, 1, 1])
basis = gram_schmidt([v1, v2, v3])
for i, u in enumerate(basis):
    print(f"u{i+1} = {u}")
    print(f"  |u{i+1}| = {u.magnitude():.6f}")

print(f"u1 · u2 = {basis[0].dot(basis[1]):.6f}")
print(f"u1 · u3 = {basis[0].dot(basis[2]):.6f}")
print(f"u2 · u3 = {basis[1].dot(basis[2]):.6f}")
```

## Use It

Bây giờ hãy làm điều tương tự với NumPy, thứ mà bạn sẽ thực sự dùng trong thực tế:

```python
import numpy as np

a = np.array([1, 2, 3], dtype=float)
b = np.array([4, 5, 6], dtype=float)

print(f"a + b = {a + b}")
print(f"a · b = {np.dot(a, b)}")
print(f"|a| = {np.linalg.norm(a):.4f}")
print(f"cosine = {np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)):.4f}")

W = np.random.randn(2, 3) * 0.1
x = np.array([1.0, 0.5, -0.3])
print(f"Wx = {W @ x}")
```

### Rank, Projection, và QR với NumPy

```python
import numpy as np

A = np.array([[1, 2], [2, 4]])
print(f"Rank: {np.linalg.matrix_rank(A)}")

a = np.array([3, 4])
b = np.array([1, 0])
proj = (np.dot(a, b) / np.dot(b, b)) * b
print(f"Projection of {a} onto {b}: {proj}")

Q, R = np.linalg.qr(np.random.randn(3, 3))
print(f"Q is orthogonal: {np.allclose(Q @ Q.T, np.eye(3))}")
print(f"R is upper triangular: {np.allclose(R, np.triu(R))}")
```

### PyTorch, Tensor là Vector có Autodiff

```python
import torch

x = torch.randn(3, requires_grad=True)
y = torch.tensor([1.0, 0.0, 0.0])

similarity = torch.dot(x, y)
similarity.backward()

print(f"x = {x.data}")
print(f"y = {y.data}")
print(f"dot product = {similarity.item():.4f}")
print(f"d(dot)/dx = {x.grad}")
```

Gradient của dot product theo x chính là y. PyTorch tự động tính toán điều này. Mọi phép toán trong một neural network đều được xây dựng từ những phép toán như thế này, matrix multiply, dot product, projection, và autodiff theo dõi gradient xuyên suốt tất cả.

Bạn vừa tự tay xây dựng từ đầu thứ mà NumPy chỉ làm trong một dòng lệnh. Giờ bạn đã biết chuyện gì đang thực sự diễn ra bên trong.

## Ship It

Lesson này tạo ra:
- `outputs/prompt-linear-algebra-tutor.md`, một prompt để các AI assistant dạy linear algebra thông qua trực giác hình học

## Connections

Mọi thứ trong lesson này đều liên hệ đến những phần cụ thể của AI hiện đại:

| Concept | Xuất hiện ở đâu |
|---------|------------------|
| Dot product | Attention scores trong transformer, cosine similarity trong RAG |
| Matrix multiply | Mọi neural network layer, mọi linear transformation |
| Linear independence | Feature selection, tránh multicollinearity |
| Rank | Xác định một hệ có giải được hay không, LoRA (low-rank adaptation) |
| Projection | Linear regression (project lên column space), PCA |
| Gram-Schmidt / QR | Các bộ giải số (numerical solver), tính eigenvalue |
| Orthonormal basis | Tính toán số ổn định, whitening transform |

LoRA xứng đáng được nhắc riêng. Nó fine-tune các large language model bằng cách phân rã weight update thành các matrix low-rank. Thay vì cập nhật toàn bộ một weight matrix 4096x4096 (16 triệu parameter), LoRA chỉ cập nhật hai matrix kích thước 4096x16 và 16x4096 (131 nghìn parameter). Ràng buộc rank-16 này có nghĩa là LoRA giả định weight update nằm trong một subspace 16 chiều của không gian đầy đủ 4096 chiều. Đó chính là linear algebra đang làm việc thực sự.

## Exercises

1. Cài đặt `Vector.angle_between(other)` trả về góc (tính bằng độ) giữa hai vector
2. Tạo một scaling matrix 2D nhân đôi tọa độ x và nhân ba tọa độ y, rồi áp dụng nó lên vector [1, 1]
3. Cho 5 vector giống từ ngẫu nhiên (dimension 50), tìm ra hai vector tương đồng nhất bằng cosine similarity
4. Kiểm chứng rằng output của Gram-Schmidt thực sự orthonormal: kiểm tra mọi cặp đều có dot product bằng 0 và mọi vector đều có magnitude bằng 1
5. Tạo một matrix 3x3 có rank 2. Kiểm chứng bằng method `rank()`. Sau đó giải thích các cột span nên đối tượng hình học nào.
6. Project vector [1, 2, 3] lên [1, 1, 1]. Kết quả này mang ý nghĩa hình học gì?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Vector | "Một mũi tên" | Một danh sách các con số biểu diễn một điểm hoặc một hướng trong không gian n chiều |
| Matrix | "Một bảng số" | Một transformation ánh xạ vector từ không gian này sang không gian khác |
| Dot product | "Nhân rồi cộng lại" | Thước đo mức độ hai vector cùng hướng với nhau, cốt lõi của similarity search |
| Embedding | "Phép màu nào đó của AI" | Một vector biểu diễn ý nghĩa của một thứ gì đó (từ, hình ảnh, người dùng) |
| Linear independence | "Chúng không trùng nhau" | Không vector nào trong tập hợp có thể viết thành tổ hợp của các vector còn lại |
| Rank | "Có bao nhiêu chiều" | Số cột (hoặc hàng) linearly independent trong một matrix |
| Projection | "Cái bóng" | Thành phần của một vector theo hướng của vector khác |
| Basis | "Các trục tọa độ" | Một tập tối thiểu các vector độc lập span nên toàn bộ không gian |
| Orthonormal | "Các vector đơn vị vuông góc" | Các vector vuông góc với nhau từng đôi một và mỗi vector có độ dài 1 |
