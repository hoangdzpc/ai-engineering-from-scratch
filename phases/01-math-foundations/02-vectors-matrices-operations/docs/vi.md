# Vectors, Matrices & Operations

> Nói cho cùng, mọi neural network chỉ là các phép matrix multiplication ghép lại, thêm vài bước nữa là thành.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Phase 1, Lesson 01 (Linear Algebra Intuition)
**Time:** ~60 phút

## Learning Objectives

- Xây dựng một Matrix class với các phép element-wise, matrix multiplication, transpose, determinant, và inverse
- Phân biệt element-wise multiplication với matrix multiplication và giải thích khi nào dùng phép nào
- Cài đặt một dense neural network layer đơn (`relu(W @ x + b)`) chỉ dùng Matrix class tự xây dựng từ đầu
- Giải thích quy tắc broadcasting và cách bias được cộng vào trong các framework neural network

## The Problem

Bạn muốn xây dựng một neural network. Bạn đọc code và thấy dòng này:

```
output = activation(weights @ input + bias)
```

Dấu `@` đó chính là matrix multiplication. `weights` là một matrix. `input` là một vector. Nếu bạn không biết các phép toán này làm gì, dòng code trên chẳng khác gì phép thuật. Nếu bạn biết, đây chính là toàn bộ forward pass của một layer, gói gọn trong ba phép toán.

Mỗi bức ảnh mà model của bạn xử lý là một matrix các giá trị pixel. Mỗi word embedding là một vector. Mỗi layer trong mọi neural network đều là một phép biến đổi matrix. Bạn không thể xây dựng hệ thống AI nếu chưa thành thạo các phép toán matrix, cũng giống như bạn không thể viết code nếu chưa hiểu về biến (variables).

Bài học này sẽ xây dựng cho bạn sự thành thạo đó từ đầu.

## The Concept

### Vectors: danh sách số có thứ tự

Một vector là một danh sách các số có hướng và độ lớn. Trong AI, vector đại diện cho data point, feature, hoặc parameter.

```
v = [3, 4]        -- a 2D vector
w = [1, 0, -2]    -- a 3D vector
```

Một vector 2D `[3, 4]` trỏ tới tọa độ (3, 4) trên mặt phẳng. Độ dài (magnitude) của nó là 5 (tam giác 3-4-5).

### Matrices: lưới số

Một matrix là một lưới 2 chiều, gồm hàng (rows) và cột (columns). Một matrix m x n có m hàng và n cột.

```
A = | 1  2  3 |     -- 2x3 matrix (2 rows, 3 columns)
    | 4  5  6 |
```

Trong neural network, weight matrix biến đổi input vector thành output vector. Một layer với 784 input và 128 output sẽ dùng weight matrix kích thước 128x784.

### Tại sao shape lại quan trọng

Matrix multiplication có một quy tắc nghiêm ngặt: `(m x n) @ (n x p) = (m x p)`. Chiều bên trong (inner dimensions) phải khớp nhau.

```
(128 x 784) @ (784 x 1) = (128 x 1)
  weights       input       output

Inner dimensions: 784 = 784  -- valid
```

Nếu bạn từng gặp lỗi shape mismatch trong PyTorch, đây chính là lý do.

### Bản đồ các phép toán

| Operation | What it does | Neural network use |
|-----------|-------------|-------------------|
| Addition | Kết hợp element-wise | Cộng bias vào output |
| Scalar multiply | Nhân mọi phần tử với cùng một hệ số | Learning rate * gradients |
| Matrix multiply | Biến đổi vector | Layer forward pass |
| Transpose | Đảo hàng và cột | Backpropagation |
| Determinant | Một con số tóm tắt cho cả matrix | Kiểm tra tính khả nghịch (invertibility) |
| Inverse | Đảo ngược một phép biến đổi | Giải hệ phương trình tuyến tính |
| Identity | Matrix "không làm gì cả" | Khởi tạo (initialization), residual connections |

### Element-wise và matrix multiplication

Sự khác biệt này khiến người mới hay nhầm.

Element-wise: nhân các phần tử ở cùng vị trí. Cả hai matrix phải có cùng shape.

```
| 1  2 |   | 5  6 |   | 5  12 |
| 3  4 | * | 7  8 | = | 21 32 |
```

Matrix multiplication: dot product giữa các hàng và cột. Chiều bên trong phải khớp nhau.

```
| 1  2 |   | 5  6 |   | 1*5+2*7  1*6+2*8 |   | 19  22 |
| 3  4 | @ | 7  8 | = | 3*5+4*7  3*6+4*8 | = | 43  50 |
```

Hai phép toán khác nhau, cho kết quả khác nhau, tuân theo quy tắc khác nhau.

### Broadcasting

Khi bạn cộng một bias vector vào một matrix output, shape của chúng không khớp nhau. Broadcasting sẽ "kéo giãn" mảng nhỏ hơn để nó vừa khít.

```
| 1  2  3 |   +   [10, 20, 30]
| 4  5  6 |

Broadcasting stretches the vector across rows:

| 1  2  3 |   | 10  20  30 |   | 11  22  33 |
| 4  5  6 | + | 10  20  30 | = | 14  25  36 |
```

Mọi framework hiện đại đều tự động làm việc này. Hiểu rõ cơ chế này giúp bạn không bối rối khi shape trông có vẻ sai nhưng code vẫn chạy được.

```figure
vector-projection
```

## Build It

### Step 1: Vector class

```python
class Vector:
    def __init__(self, data):
        self.data = list(data)
        self.size = len(self.data)

    def __repr__(self):
        return f"Vector({self.data})"

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.data, other.data)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.data, other.data)])

    def __mul__(self, scalar):
        return Vector([x * scalar for x in self.data])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.data, other.data))

    def magnitude(self):
        return sum(x ** 2 for x in self.data) ** 0.5
```

### Step 2: Matrix class với các phép toán cốt lõi

```python
class Matrix:
    def __init__(self, data):
        self.data = [list(row) for row in data]
        self.rows = len(self.data)
        self.cols = len(self.data[0])
        self.shape = (self.rows, self.cols)

    def __repr__(self):
        rows_str = "\n  ".join(str(row) for row in self.data)
        return f"Matrix({self.shape}):\n  {rows_str}"

    def __add__(self, other):
        return Matrix([
            [self.data[i][j] + other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def __sub__(self, other):
        return Matrix([
            [self.data[i][j] - other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def scalar_multiply(self, scalar):
        return Matrix([
            [self.data[i][j] * scalar for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def element_wise_multiply(self, other):
        return Matrix([
            [self.data[i][j] * other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def matmul(self, other):
        return Matrix([
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                for j in range(other.cols)
            ]
            for i in range(self.rows)
        ])

    def transpose(self):
        return Matrix([
            [self.data[j][i] for j in range(self.rows)]
            for i in range(self.cols)
        ])

    def determinant(self):
        if self.shape == (1, 1):
            return self.data[0][0]
        if self.shape == (2, 2):
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        det = 0
        for j in range(self.cols):
            minor = Matrix([
                [self.data[i][k] for k in range(self.cols) if k != j]
                for i in range(1, self.rows)
            ])
            det += ((-1) ** j) * self.data[0][j] * minor.determinant()
        return det

    def inverse_2x2(self):
        det = self.determinant()
        if det == 0:
            raise ValueError("Matrix is singular, no inverse exists")
        return Matrix([
            [self.data[1][1] / det, -self.data[0][1] / det],
            [-self.data[1][0] / det, self.data[0][0] / det]
        ])

    @staticmethod
    def identity(n):
        return Matrix([
            [1 if i == j else 0 for j in range(n)]
            for i in range(n)
        ])
```

### Step 3: Kiểm chứng bằng thực nghiệm

```python
A = Matrix([[1, 2], [3, 4]])
B = Matrix([[5, 6], [7, 8]])

print("A + B =", (A + B).data)
print("A @ B =", A.matmul(B).data)
print("A^T =", A.transpose().data)
print("det(A) =", A.determinant())
print("A^-1 =", A.inverse_2x2().data)

I = Matrix.identity(2)
print("A @ A^-1 =", A.matmul(A.inverse_2x2()).data)
```

### Step 4: Kết nối với neural networks

```python
import random

inputs = Matrix([[0.5], [0.8], [0.2]])
weights = Matrix([
    [random.uniform(-1, 1) for _ in range(3)]
    for _ in range(2)
])
bias = Matrix([[0.1], [0.1]])

def relu_matrix(m):
    return Matrix([[max(0, val) for val in row] for row in m.data])

pre_activation = weights.matmul(inputs) + bias
output = relu_matrix(pre_activation)

print(f"Input shape: {inputs.shape}")
print(f"Weight shape: {weights.shape}")
print(f"Output shape: {output.shape}")
print(f"Output: {output.data}")
```

Đây chính là một dense layer đơn: `output = relu(W @ x + b)`. Mọi dense layer trong mọi neural network đều làm đúng việc này.

## Use It

NumPy làm mọi thứ ở trên chỉ với ít dòng code hơn hẳn, và nhanh hơn nhiều bậc.

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("A + B =\n", A + B)
print("A * B (element-wise) =\n", A * B)
print("A @ B (matrix multiply) =\n", A @ B)
print("A^T =\n", A.T)
print("det(A) =", np.linalg.det(A))
print("A^-1 =\n", np.linalg.inv(A))
print("I =\n", np.eye(2))

inputs = np.random.randn(3, 1)
weights = np.random.randn(2, 3)
bias = np.array([[0.1], [0.1]])
output = np.maximum(0, weights @ inputs + bias)

print(f"\nNeural network layer: {weights.shape} @ {inputs.shape} = {output.shape}")
print(f"Output:\n{output}")
```

Toán tử `@` trong Python gọi tới `__matmul__`. NumPy cài đặt nó bằng các routine BLAS đã được tối ưu, viết bằng C và Fortran. Cùng một phép toán, nhưng nhanh hơn 100 lần.

Broadcasting trong NumPy:

```python
matrix = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
print(matrix + bias)
```

NumPy tự động broadcast bias 1D ra khắp các hàng. Đây chính là cách bias được cộng vào trong mọi framework neural network.

## Ship It

Bài học này tạo ra một prompt để dạy các phép toán matrix thông qua trực giác hình học. Xem `outputs/prompt-matrix-operations.md`.

Matrix class được xây dựng ở đây chính là nền tảng cho mini neural network framework mà chúng ta sẽ xây ở Phase 3, Lesson 10.

## Exercises

1. **Kiểm chứng phép inverse.** Nhân `A @ A.inverse_2x2()` và xác nhận bạn nhận được identity matrix. Thử với ba matrix 2x2 khác nhau. Điều gì xảy ra khi determinant bằng 0?

2. **Cài đặt inverse cho matrix 3x3.** Mở rộng Matrix class để tính inverse cho matrix 3x3 bằng phương pháp adjugate. Kiểm tra kết quả với `np.linalg.inv` của NumPy.

3. **Xây dựng một mạng hai layer.** Chỉ dùng Matrix class của bạn (không dùng NumPy), tạo một neural network hai layer: input (3) -> hidden (4) -> output (2). Khởi tạo weight ngẫu nhiên, chạy một forward pass, và kiểm tra tất cả shape đều đúng.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Vector | "Một mũi tên" | Một danh sách số có thứ tự. Trong AI: một điểm trong không gian nhiều chiều. |
| Matrix | "Một bảng số" | Một phép biến đổi tuyến tính (linear transformation). Nó ánh xạ vector từ không gian này sang không gian khác. |
| Matrix multiply | "Chỉ là nhân các số với nhau" | Dot product giữa mỗi hàng của matrix thứ nhất và mỗi cột của matrix thứ hai. Thứ tự có ý nghĩa quan trọng. |
| Transpose | "Lật nó lại" | Hoán đổi hàng và cột. Biến một matrix m x n thành n x m. Có vai trò then chốt trong backpropagation. |
| Determinant | "Một con số nào đó từ matrix" | Đo mức độ matrix co giãn diện tích (2D) hoặc thể tích (3D). Bằng 0 nghĩa là phép biến đổi làm "sập" một chiều nào đó. |
| Inverse | "Đảo ngược matrix" | Matrix đảo ngược lại phép biến đổi ban đầu. Chỉ tồn tại khi determinant khác 0. |
| Identity matrix | "Matrix vô vị" | Tương đương của phép nhân với 1 trong thế giới matrix. Được dùng trong residual connections (ResNets). |
| Broadcasting | "Phép thuật tự sửa shape" | Kéo giãn một mảng nhỏ hơn để khớp với mảng lớn hơn, bằng cách lặp lại dọc theo các chiều còn thiếu. |
| Element-wise | "Phép nhân thông thường" | Nhân các phần tử ở cùng vị trí. Cả hai mảng phải có cùng shape (hoặc broadcastable được với nhau). |

## Further Reading

- [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) - trực giác hình ảnh cho từng phép toán được đề cập trong bài này
- [NumPy documentation on broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) - các quy tắc chính xác mà NumPy tuân theo
- [Stanford CS229 Linear Algebra Review](http://cs229.stanford.edu/section/cs229-linalg.pdf) - tài liệu tham khảo súc tích về đại số tuyến tính dành riêng cho ML
