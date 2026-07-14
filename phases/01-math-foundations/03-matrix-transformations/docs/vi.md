# Phép biến đổi Matrix

> Matrix là một cỗ máy định hình lại không gian. Hiểu nó làm gì với từng điểm, bạn sẽ hiểu toàn bộ phép biến đổi.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Phase 1, Lessons 01-02 (Linear Algebra Intuition, Vectors & Matrices Operations)
**Time:** ~75 phút

## Learning Objectives

- Xây dựng các ma trận rotation, scaling, shearing, và reflection, rồi áp dụng chúng lên các điểm 2D và 3D
- Kết hợp (compose) nhiều phép biến đổi bằng matrix multiplication và kiểm chứng rằng thứ tự có ảnh hưởng
- Tính eigenvalues và eigenvectors của ma trận 2x2 từ characteristic equation (phương trình đặc trưng)
- Giải thích tại sao eigenvalues quyết định các hướng PCA, độ ổn định của RNN, và hành vi của spectral clustering

## The Problem

Bạn đọc về PCA và thấy dòng "tìm eigenvectors của covariance matrix." Bạn đọc về độ ổn định của model và thấy "kiểm tra xem tất cả eigenvalues có magnitude nhỏ hơn 1 hay không." Bạn đọc về data augmentation và thấy "áp dụng một phép rotation ngẫu nhiên." Tất cả những điều này chỉ thực sự có ý nghĩa khi bạn hiểu matrix làm gì với không gian, xét về mặt hình học.

Matrix không chỉ là một bảng số. Chúng là những cỗ máy không gian. Một rotation matrix xoay các điểm. Một scaling matrix kéo giãn chúng. Một shearing matrix làm nghiêng chúng. Mọi phép biến đổi mà neural network áp dụng lên dữ liệu đều là một trong các phép toán này, hoặc là sự kết hợp (composition) của chúng. Lesson này sẽ giúp các phép toán đó trở nên cụ thể, dễ hình dung.

## The Concept

### Phép biến đổi dưới dạng matrix

Mọi linear transformation trong 2D đều có thể viết dưới dạng một ma trận 2x2. Ma trận này cho bạn biết chính xác các basis vector [1, 0] và [0, 1] sẽ đi về đâu. Mọi thứ khác đều suy ra từ đó.

```mermaid
graph LR
    subgraph Before["Standard Basis"]
        e1["e1 = [1, 0] (along x)"]
        e2["e2 = [0, 1] (along y)"]
    end
    subgraph Transform["Matrix M"]
        M["M = columns are new basis vectors"]
    end
    subgraph After["After Transformation M"]
        e1p["e1' = new x-basis"]
        e2p["e2' = new y-basis"]
    end
    e1 --> M --> e1p
    e2 --> M --> e2p
```

### Rotation

Một phép rotation 2D theo góc theta giữ nguyên khoảng cách và góc. Nó di chuyển từng điểm dọc theo một cung tròn.

```mermaid
graph LR
    subgraph Before["Before Rotation"]
        A["A(2, 1)"]
        B["B(0, 2)"]
    end
    subgraph Rot["Rotate 45 degrees"]
        R["R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]"]
    end
    subgraph After["After Rotation"]
        Ap["A'(0.71, 2.12)"]
        Bp["B'(-1.41, 1.41)"]
    end
    A --> R --> Ap
    B --> R --> Bp
```

Trong 3D, bạn rotate quanh một trục (axis). Mỗi trục có rotation matrix riêng của nó:

```
Rz(theta) = | cos  -sin  0 |     Rotate around z-axis
            | sin   cos  0 |     (x-y plane spins, z stays)
            |  0     0   1 |

Rx(theta) = | 1   0     0    |   Rotate around x-axis
            | 0  cos  -sin   |   (y-z plane spins, x stays)
            | 0  sin   cos   |

Ry(theta) = |  cos  0  sin |     Rotate around y-axis
            |   0   1   0  |     (x-z plane spins, y stays)
            | -sin  0  cos |
```

### Scaling

Scaling kéo giãn hoặc nén lại dọc theo từng trục một cách độc lập.

```mermaid
graph LR
    subgraph Before["Before Scaling"]
        A["A(2, 1)"]
        B["B(0, 2)"]
    end
    subgraph Scale["Scale sx=2, sy=0.5"]
        S["S = [[2, 0], [0, 0.5]]"]
    end
    subgraph After["After Scaling"]
        Ap["A'(4, 0.5)"]
        Bp["B'(0, 1)"]
    end
    A --> S --> Ap
    B --> S --> Bp
```

### Shearing

Shearing làm nghiêng một trục trong khi giữ nguyên trục còn lại. Nó biến hình chữ nhật thành hình bình hành (parallelogram).

```mermaid
graph LR
    subgraph Before["Before Shear"]
        A["A(1, 0)"]
        B["B(0, 1)"]
    end
    subgraph Shear["Shear in x, k=1"]
        Sh["Shx = [[1, k], [0, 1]]"]
    end
    subgraph After["After Shear"]
        Ap["A(1, 0) unchanged"]
        Bp["B'(1, 1) shifted"]
    end
    A --> Sh --> Ap
    B --> Sh --> Bp
```

Các shear matrix:
- `Shx = [[1, k], [0, 1]]` dịch x đi một lượng k * y
- `Shy = [[1, 0], [k, 1]]` dịch y đi một lượng k * x

### Reflection

Reflection phản chiếu các điểm qua một trục hoặc một đường thẳng.

```mermaid
graph LR
    subgraph Before["Before Reflection"]
        A["A(2, 1)"]
    end
    subgraph Reflect["Reflect across y-axis"]
        R["[[-1, 0], [0, 1]]"]
    end
    subgraph After["After Reflection"]
        Ap["A'(-2, 1)"]
    end
    A --> R --> Ap
```

Các reflection matrix:
- Phản chiếu qua trục y: `[[-1, 0], [0, 1]]`
- Phản chiếu qua trục x: `[[1, 0], [0, -1]]`

### Composition: kết hợp chuỗi phép biến đổi

Áp dụng transformation A rồi đến B tương đương với việc nhân các matrix của chúng lại: `result = B @ A @ point`. Thứ tự có ảnh hưởng. Rotate rồi scale sẽ cho kết quả khác với scale rồi rotate.

```mermaid
graph LR
    subgraph Path1["Rotate 90 then Scale (2, 0.5)"]
        P1["(1, 0)"] -->|"Rotate 90"| P2["(0, 1)"] -->|"Scale"| P3["(0, 0.5)"]
    end
```

Kết hợp lại: `S @ R = [[0, -2], [0.5, 0]]`

```mermaid
graph LR
    subgraph Path2["Scale (2, 0.5) then Rotate 90"]
        Q1["(1, 0)"] -->|"Scale"| Q2["(2, 0)"] -->|"Rotate 90"| Q3["(0, 2)"]
    end
```

Kết hợp lại: `R @ S = [[0, -0.5], [2, 0]]`

Kết quả khác nhau. Matrix multiplication không có tính commutative (giao hoán).

### Eigenvalues and eigenvectors

Hầu hết các vector sẽ đổi hướng khi bị một matrix tác động lên. Eigenvector thì đặc biệt: matrix chỉ scale (co giãn) chúng, không bao giờ rotate chúng. Hệ số co giãn đó chính là eigenvalue.

```
A @ v = lambda * v

v is the eigenvector (direction that survives)
lambda is the eigenvalue (how much it stretches)

Example: A = | 2  1 |
             | 1  2 |

Eigenvector [1, 1] with eigenvalue 3:
  A @ [1,1] = [3, 3] = 3 * [1, 1]     (same direction, scaled by 3)

Eigenvector [1, -1] with eigenvalue 1:
  A @ [1,-1] = [1, -1] = 1 * [1, -1]  (same direction, unchanged)
```

Matrix này kéo giãn không gian gấp 3 lần dọc theo [1, 1] và giữ nguyên [1, -1]. Mọi hướng khác đều là sự kết hợp của hai hướng này.

### Eigendecomposition

Nếu một matrix có n eigenvector độc lập tuyến tính (linearly independent), nó có thể được phân rã (decompose) như sau:

```
A = V @ D @ V^(-1)

V = matrix whose columns are eigenvectors
D = diagonal matrix of eigenvalues
V^(-1) = inverse of V

This says: rotate into eigenvector coordinates, scale along each axis, rotate back.
```

### Vì sao eigenvalues quan trọng

**PCA.** Các eigenvector của covariance matrix chính là các principal component. Eigenvalue cho bạn biết mỗi component nắm giữ bao nhiêu variance. Sắp xếp theo eigenvalue, giữ lại top k, thế là bạn có dimensionality reduction.

**Stability (độ ổn định).** Trong recurrent network và dynamical system, eigenvalue có magnitude > 1 sẽ khiến output bùng nổ (explode). Magnitude < 1 khiến chúng biến mất dần (vanish). Đây chính là vấn đề vanishing/exploding gradient, phát biểu gọn trong một câu.

**Spectral methods.** Graph neural network sử dụng eigenvalue của adjacency matrix. Spectral clustering sử dụng eigenvalue của Laplacian. Eigenvector tiết lộ cấu trúc của graph.

### Determinant, hệ số scaling cho diện tích/thể tích

Determinant của một transformation matrix cho bạn biết nó scale diện tích (2D) hay thể tích (3D) lên bao nhiêu.

```
det = 1:   area preserved (rotation)
det = 2:   area doubled
det = 0:   space crushed to lower dimension (singular)
det = -1:  area preserved but orientation flipped (reflection)

| det(Rotation) | = 1        (always)
| det(Scale sx, sy) | = sx * sy
| det(Shear) | = 1           (area preserved)
| det(Reflection) | = -1     (orientation flipped)
```

```figure
matrix-transform
```

## Build It

### Step 1: Transformation matrices from scratch (Python)

```python
import math

def rotation_2d(theta):
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s], [s, c]]

def scaling_2d(sx, sy):
    return [[sx, 0], [0, sy]]

def shearing_2d(kx, ky):
    return [[1, kx], [ky, 1]]

def reflection_x():
    return [[1, 0], [0, -1]]

def reflection_y():
    return [[-1, 0], [0, 1]]

def mat_vec_mul(matrix, vector):
    return [
        sum(matrix[i][j] * vector[j] for j in range(len(vector)))
        for i in range(len(matrix))
    ]

def mat_mul(a, b):
    rows_a, cols_b = len(a), len(b[0])
    cols_a = len(a[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(cols_a)) for j in range(cols_b)]
        for i in range(rows_a)
    ]

point = [1.0, 0.0]
angle = math.pi / 4

rotated = mat_vec_mul(rotation_2d(angle), point)
print(f"Rotate (1,0) by 45 deg: ({rotated[0]:.4f}, {rotated[1]:.4f})")

scaled = mat_vec_mul(scaling_2d(2, 3), [1.0, 1.0])
print(f"Scale (1,1) by (2,3): ({scaled[0]:.1f}, {scaled[1]:.1f})")

sheared = mat_vec_mul(shearing_2d(1, 0), [1.0, 1.0])
print(f"Shear (1,1) kx=1: ({sheared[0]:.1f}, {sheared[1]:.1f})")

reflected = mat_vec_mul(reflection_y(), [2.0, 1.0])
print(f"Reflect (2,1) across y: ({reflected[0]:.1f}, {reflected[1]:.1f})")
```

### Step 2: Composition of transformations

```python
R = rotation_2d(math.pi / 2)
S = scaling_2d(2, 0.5)

rotate_then_scale = mat_mul(S, R)
scale_then_rotate = mat_mul(R, S)

point = [1.0, 0.0]
result1 = mat_vec_mul(rotate_then_scale, point)
result2 = mat_vec_mul(scale_then_rotate, point)

print(f"Rotate 90 then scale: ({result1[0]:.2f}, {result1[1]:.2f})")
print(f"Scale then rotate 90: ({result2[0]:.2f}, {result2[1]:.2f})")
print(f"Same? {result1 == result2}")
```

### Step 3: Eigenvalues from scratch (2x2)

Với một matrix 2x2 `[[a, b], [c, d]]`, eigenvalues là nghiệm của characteristic equation: `lambda^2 - (a+d)*lambda + (ad - bc) = 0`.

```python
def eigenvalues_2x2(matrix):
    a, b = matrix[0]
    c, d = matrix[1]
    trace = a + d
    det = a * d - b * c
    discriminant = trace ** 2 - 4 * det
    if discriminant < 0:
        real = trace / 2
        imag = (-discriminant) ** 0.5 / 2
        return (complex(real, imag), complex(real, -imag))
    sqrt_disc = discriminant ** 0.5
    return ((trace + sqrt_disc) / 2, (trace - sqrt_disc) / 2)

def eigenvector_2x2(matrix, eigenvalue):
    a, b = matrix[0]
    c, d = matrix[1]
    if abs(b) > 1e-10:
        v = [b, eigenvalue - a]
    elif abs(c) > 1e-10:
        v = [eigenvalue - d, c]
    else:
        if abs(a - eigenvalue) < 1e-10:
            v = [1, 0]
        else:
            v = [0, 1]
    mag = (v[0] ** 2 + v[1] ** 2) ** 0.5
    return [v[0] / mag, v[1] / mag]

A = [[2, 1], [1, 2]]
vals = eigenvalues_2x2(A)
print(f"Matrix: {A}")
print(f"Eigenvalues: {vals[0]:.4f}, {vals[1]:.4f}")

for val in vals:
    vec = eigenvector_2x2(A, val)
    result = mat_vec_mul(A, vec)
    scaled = [val * vec[0], val * vec[1]]
    print(f"  lambda={val:.1f}, v={[round(x,4) for x in vec]}")
    print(f"    A@v = {[round(x,4) for x in result]}")
    print(f"    l*v = {[round(x,4) for x in scaled]}")
```

### Step 4: Determinant as volume scaling factor

```python
def det_2x2(matrix):
    return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]

print(f"det(rotation 45) = {det_2x2(rotation_2d(math.pi/4)):.4f}")
print(f"det(scale 2,3)   = {det_2x2(scaling_2d(2, 3)):.1f}")
print(f"det(shear kx=1)  = {det_2x2(shearing_2d(1, 0)):.1f}")
print(f"det(reflect y)   = {det_2x2(reflection_y()):.1f}")

singular = [[1, 2], [2, 4]]
print(f"det(singular)     = {det_2x2(singular):.1f}")
print("Singular: columns are proportional, space collapses to a line.")
```

## Use It

NumPy xử lý tất cả những việc này bằng các routine đã được tối ưu.

```python
import numpy as np

theta = np.pi / 4
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])

point = np.array([1.0, 0.0])
print(f"Rotate (1,0) by 45 deg: {R @ point}")

S = np.diag([2.0, 3.0])
composed = S @ R
print(f"Scale(2,3) after Rotate(45): {composed @ point}")

A = np.array([[2, 1], [1, 2]], dtype=float)
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"\nEigenvalues: {eigenvalues}")
print(f"Eigenvectors (columns):\n{eigenvectors}")

for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]
    lam = eigenvalues[i]
    print(f"  A @ v{i} = {A @ v}, lambda * v{i} = {lam * v}")

print(f"\ndet(R) = {np.linalg.det(R):.4f}")
print(f"det(S) = {np.linalg.det(S):.1f}")

B = np.array([[3, 1], [0, 2]], dtype=float)
vals, vecs = np.linalg.eig(B)
D = np.diag(vals)
V = vecs
reconstructed = V @ D @ np.linalg.inv(V)
print(f"\nEigendecomposition A = V @ D @ V^-1:")
print(f"Original:\n{B}")
print(f"Reconstructed:\n{reconstructed}")
```

### Rotation 3D với NumPy

```python
def rotation_3d_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def rotation_3d_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

point_3d = np.array([1.0, 0.0, 0.0])
rotated_z = rotation_3d_z(np.pi / 2) @ point_3d
rotated_x = rotation_3d_x(np.pi / 2) @ point_3d

print(f"\n3D point: {point_3d}")
print(f"Rotate 90 around z: {np.round(rotated_z, 4)}")
print(f"Rotate 90 around x: {np.round(rotated_x, 4)}")
```

## Ship It

Lesson này xây dựng nền tảng hình học cho PCA (Phase 2) và cho việc phân tích weight của neural network. Đoạn code eigenvalue/eigenvector xây dựng ở đây chính là thuật toán đứng sau dimensionality reduction, spectral clustering, và stability analysis trong các hệ thống ML production thực tế.

## Exercises

1. Áp dụng rotation, scaling, và shearing lên một unit square (các đỉnh tại [0,0], [1,0], [1,1], [0,1]). In ra các đỉnh sau khi biến đổi cho từng phép toán. Kiểm chứng rằng rotation giữ nguyên khoảng cách giữa các đỉnh.

2. Tìm eigenvalues của matrix [[4, 2], [1, 3]] bằng tay, sử dụng characteristic equation. Sau đó kiểm chứng lại bằng hàm bạn tự viết từ đầu (from-scratch) và bằng NumPy.

3. Tạo một composition gồm ba phép biến đổi (rotate 30 độ, scale theo [1.5, 0.8], shear với kx=0.3) và áp dụng nó lên 8 điểm được sắp xếp thành một vòng tròn. In ra tọa độ trước và sau khi biến đổi. Tính determinant của matrix đã kết hợp và kiểm chứng rằng nó bằng tích các determinant riêng lẻ.

## Key Terms

| Term | Người ta hay nói | Ý nghĩa thực sự là gì |
|------|----------------|----------------------|
| Rotation matrix | "Xoay mọi thứ" | Một orthogonal matrix di chuyển các điểm dọc theo cung tròn trong khi vẫn giữ nguyên khoảng cách và góc. Determinant luôn bằng 1. |
| Scaling matrix | "Làm mọi thứ to hơn" | Một diagonal matrix kéo giãn hoặc nén lại độc lập theo từng trục. Determinant bằng tích các scale factor. |
| Shearing matrix | "Làm nghiêng mọi thứ" | Một matrix dịch một tọa độ tỷ lệ theo tọa độ còn lại, biến hình chữ nhật thành hình bình hành. Determinant bằng 1. |
| Reflection | "Phản chiếu mọi thứ" | Một matrix lật không gian qua một trục hoặc một mặt phẳng. Determinant bằng -1. |
| Composition | "Làm hai việc cùng lúc" | Nhân các transformation matrix lại với nhau để nối chuỗi các phép toán. Thứ tự có ảnh hưởng: B @ A nghĩa là áp dụng A trước, rồi mới đến B. |
| Eigenvector | "Hướng đặc biệt" | Một hướng mà matrix chỉ scale, không bao giờ rotate. Đây là "dấu vân tay" của phép biến đổi. |
| Eigenvalue | "Co giãn bao nhiêu" | Hệ số scalar mà matrix dùng để scale eigenvector tương ứng của nó. Có thể âm (lật hướng) hoặc phức (complex, ứng với rotation). |
| Eigendecomposition | "Tách matrix ra từng phần" | Viết một matrix dưới dạng V @ D @ V^(-1), tách nó thành các hướng scale cơ bản và độ lớn tương ứng. |
| Determinant | "Một con số duy nhất từ matrix" | Hệ số mà phép biến đổi dùng để scale diện tích (2D) hay thể tích (3D). Bằng 0 nghĩa là phép biến đổi không thể đảo ngược. |
| Characteristic equation | "Nguồn gốc của eigenvalues" | det(A - lambda * I) = 0. Đa thức mà nghiệm của nó chính là các eigenvalues. |

## Further Reading

- [3Blue1Brown: Linear Transformations](https://www.3blue1brown.com/lessons/linear-transformations) -- trực giác hình ảnh cho việc matrix định hình lại không gian như thế nào
- [3Blue1Brown: Eigenvectors and Eigenvalues](https://www.3blue1brown.com/lessons/eigenvalues) -- lời giải thích trực quan hay nhất về ý nghĩa hình học của eigenvector
- [MIT 18.06 Lecture 21: Eigenvalues and Eigenvectors](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) -- bài giảng kinh điển của Gilbert Strang
