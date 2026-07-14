# Các phép toán trên Tensor

> Tensor là ngôn ngữ chung giữa dữ liệu và deep learning. Mọi bức ảnh, mọi câu văn, mọi gradient đều chảy qua chúng.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors, Matrices & Operations)
**Time:** ~90 phút

## Learning Objectives

- Tự tay xây dựng một tensor class với shape, strides, reshape, transpose, và các phép element-wise từ đầu
- Áp dụng các quy tắc broadcasting để thao tác trên các tensor có shape khác nhau mà không cần copy dữ liệu
- Viết các biểu thức einsum cho dot product, matrix multiplication, outer product, và các phép batched
- Theo dõi chính xác shape của tensor qua từng bước trong multi-head attention

## The Problem

Bạn xây dựng một transformer. Forward pass nhìn có vẻ gọn gàng. Bạn chạy thử và nhận được: `RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x768 and 512x768)`. Bạn nhìn chằm chằm vào các shape. Bạn thử thêm một transpose. Giờ nó báo `Expected 4D input (got 3D input)`. Bạn thêm một unsqueeze. Thứ khác lại hỏng.

Lỗi shape là bug phổ biến nhất trong code deep learning. Về mặt khái niệm chúng không khó, mỗi phép toán đều có một "hợp đồng" shape riêng, nhưng chúng nhân lên rất nhanh. Một transformer có hàng chục lần reshape, transpose, và broadcast nối tiếp nhau. Chỉ cần sai một axis là lỗi sẽ lan theo cấp số nhân. Tệ hơn, một số lỗi shape còn không hề báo lỗi. Chúng âm thầm tạo ra kết quả rác vì broadcast nhầm dimension hoặc sum nhầm axis.

Matrix chỉ xử lý được quan hệ theo cặp giữa hai tập hợp. Dữ liệu thực tế không gói gọn trong hai chiều. Một batch 32 ảnh RGB kích thước 224x224 là một tensor 4D: `(32, 3, 224, 224)`. Self-attention với 12 head cũng là 4D: `(batch, heads, seq_len, head_dim)`. Bạn cần một cấu trúc dữ liệu tổng quát hóa được cho bất kỳ số chiều nào, với các phép toán kết hợp gọn gàng trên tất cả các chiều đó. Cấu trúc đó chính là tensor. Nắm vững các phép toán trên tensor thì lỗi shape sẽ trở nên dễ debug đến mức tầm thường.

## The Concept

### Tensor là gì

Tensor là một mảng số nhiều chiều với kiểu dữ liệu đồng nhất. Số chiều được gọi là **rank** (hay **order**). Mỗi chiều là một **axis**. **Shape** là một tuple liệt kê kích thước theo từng axis.

```mermaid
graph LR
    S["Scalar<br/>rank 0<br/>shape: ()"] --> V["Vector<br/>rank 1<br/>shape: (3,)"]
    V --> M["Matrix<br/>rank 2<br/>shape: (2,3)"]
    M --> T3["3D Tensor<br/>rank 3<br/>shape: (2,2,2)"]
    T3 --> T4["4D Tensor<br/>rank 4<br/>shape: (B,C,H,W)"]
```

Tổng số phần tử bằng tích của tất cả các kích thước. Shape `(2, 3, 4)` chứa `2 * 3 * 4 = 24` phần tử.

### Shape của tensor trong deep learning

Các loại dữ liệu khác nhau ánh xạ sang các shape tensor cụ thể theo quy ước.

```mermaid
graph TD
    subgraph Vision
        V1["(B, C, H, W)<br/>32, 3, 224, 224"]
    end
    subgraph NLP
        N1["(B, T, D)<br/>16, 128, 768"]
    end
    subgraph Attention
        A1["(B, H, T, D)<br/>16, 12, 128, 64"]
    end
    subgraph Weights
        W1["Linear: (out, in)<br/>Conv2D: (out_c, in_c, kH, kW)<br/>Embedding: (vocab, dim)"]
    end
```

PyTorch dùng NCHW (channels-first). TensorFlow mặc định dùng NHWC (channels-last). Layout không khớp nhau sẽ gây chậm âm thầm hoặc lỗi.

### Memory layout hoạt động ra sao

Một mảng 2D trong bộ nhớ thực chất là một chuỗi byte 1D. **Strides** cho biết cần bỏ qua bao nhiêu phần tử để tiến một bước theo từng axis.

```mermaid
graph LR
    subgraph "Row-major (C order)"
        R["a b c d e f<br/>strides: (3, 1)"]
    end
    subgraph "Column-major (F order)"
        C["a d b e c f<br/>strides: (1, 2)"]
    end
```

Transpose không di chuyển dữ liệu. Nó chỉ hoán đổi strides, khiến tensor trở nên **non-contiguous**, nghĩa là các phần tử của một hàng không còn nằm liền kề nhau trong bộ nhớ.

### Quy tắc broadcasting

Broadcasting cho phép bạn thao tác trên các tensor có shape khác nhau mà không cần copy dữ liệu. Căn chỉnh các shape từ bên phải. Hai dimension tương thích khi chúng bằng nhau hoặc một trong hai bằng 1. Shape có ít dimension hơn sẽ được đệm thêm số 1 ở bên trái.

```
Tensor A:     (8, 1, 6, 1)
Tensor B:        (7, 1, 5)
Padded B:     (1, 7, 1, 5)
Result:       (8, 7, 6, 5)
```

### Einsum: phép toán tensor vạn năng

Einstein summation gán cho mỗi axis một chữ cái. Các axis xuất hiện ở input nhưng không xuất hiện ở output sẽ bị sum lại. Các axis xuất hiện ở cả hai bên được giữ nguyên.

```mermaid
graph LR
    subgraph "matmul: ik,kj -> ij"
        A["A(I,K)"] --> |"sum over k"| C["C(I,J)"]
        B["B(K,J)"] --> |"sum over k"| C
    end
```

Các pattern chính: `i,i->` (dot product), `i,j->ij` (outer product), `ii->` (trace), `ij->ji` (transpose), `bij,bjk->bik` (batch matmul), `bhtd,bhsd->bhts` (attention scores).

```figure
tensor-broadcast
```

## Build It

Code nằm trong `code/tensors.py`. Mỗi bước dưới đây tham chiếu đến phần implementation tương ứng ở đó.

### Step 1: Tensor storage và strides

Một tensor lưu trữ một danh sách số phẳng (flat list) cùng metadata về shape. Strides cho logic indexing biết cách ánh xạ chỉ số nhiều chiều thành vị trí phẳng.

```python
class Tensor:
    def __init__(self, data, shape=None):
        if isinstance(data, (list, tuple)):
            self._data, self._shape = self._flatten_nested(data)
        elif isinstance(data, np.ndarray):
            self._data = data.flatten().tolist()
            self._shape = tuple(data.shape)
        else:
            self._data = [data]
            self._shape = ()

        if shape is not None:
            total = reduce(lambda a, b: a * b, shape, 1)
            if total != len(self._data):
                raise ValueError(
                    f"Cannot reshape {len(self._data)} elements into shape {shape}"
                )
            self._shape = tuple(shape)

        self._strides = self._compute_strides(self._shape)

    @staticmethod
    def _compute_strides(shape):
        if len(shape) == 0:
            return ()
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        return tuple(strides)
```

Với shape `(3, 4)`, strides là `(4, 1)`, nghĩa là bỏ qua 4 phần tử để tiến một hàng, bỏ qua 1 phần tử để tiến một cột.

### Step 2: Reshape, squeeze, unsqueeze

Reshape thay đổi shape mà không thay đổi thứ tự phần tử. Tổng số phần tử phải giữ nguyên. Dùng `-1` cho một dimension để tự suy ra kích thước.

```python
t = Tensor(list(range(12)), shape=(2, 6))
r = t.reshape((3, 4))
r = t.reshape((-1, 3))
```

Squeeze loại bỏ các axis có size 1. Unsqueeze thêm vào một axis như vậy. Unsqueeze rất quan trọng cho broadcasting, ví dụ một bias vector `(D,)` cộng vào một batch `(B, T, D)` cần được unsqueeze thành `(1, 1, D)`.

```python
t = Tensor(list(range(6)), shape=(1, 3, 1, 2))
s = t.squeeze()
v = Tensor([1, 2, 3])
u = v.unsqueeze(0)
```

### Step 3: Transpose và permute

Transpose hoán đổi hai axis. Permute sắp xếp lại tất cả các axis. Đây chính là cách bạn chuyển đổi giữa NCHW và NHWC.

```python
mat = Tensor(list(range(6)), shape=(2, 3))
tr = mat.transpose(0, 1)

t4d = Tensor(list(range(24)), shape=(1, 2, 3, 4))
perm = t4d.permute((0, 2, 3, 1))
```

Sau khi transpose hoặc permute, tensor sẽ non-contiguous trong bộ nhớ. Trong PyTorch, `view` sẽ báo lỗi trên tensor non-contiguous, hãy dùng `reshape` hoặc gọi `.contiguous()` trước.

### Step 4: Các phép element-wise và reduction

Các phép element-wise (add, multiply, subtract) áp dụng độc lập lên từng phần tử và giữ nguyên shape. Reduction (sum, mean, max) thu gọn một hoặc nhiều axis.

```python
a = Tensor([[1, 2], [3, 4]])
b = Tensor([[10, 20], [30, 40]])
c = a + b
d = a * 2
s = a.sum(axis=0)
```

Global average pooling trong CNN: `(B, C, H, W).mean(axis=[2, 3])` cho ra `(B, C)`. Sequence mean pooling trong NLP: `(B, T, D).mean(axis=1)` cho ra `(B, D)`.

### Step 5: Broadcasting với NumPy

Hàm `demo_broadcasting_numpy()` trong `tensors.py` minh họa các pattern cốt lõi.

```python
activations = np.random.randn(4, 3)
bias = np.array([0.1, 0.2, 0.3])
result = activations + bias

images = np.random.randn(2, 3, 4, 4)
scale = np.array([0.5, 1.0, 1.5]).reshape(1, 3, 1, 1)
result = images * scale

a = np.array([1, 2, 3]).reshape(-1, 1)
b = np.array([10, 20, 30, 40]).reshape(1, -1)
outer = a * b
```

Tính pairwise distance bằng broadcasting: reshape `(M, 2)` thành `(M, 1, 2)` và `(N, 2)` thành `(1, N, 2)`, trừ nhau, bình phương, sum theo axis cuối, rồi lấy căn bậc hai. Kết quả: `(M, N)`.

### Step 6: Các phép einsum

Hàm `demo_einsum()` và `demo_einsum_gallery()` đi qua từng pattern phổ biến.

```python
a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])
dot = np.einsum("i,i->", a, b)

A = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
B = np.array([[7, 8, 9], [10, 11, 12]], dtype=float)
matmul = np.einsum("ik,kj->ij", A, B)

batch_A = np.random.randn(4, 3, 5)
batch_B = np.random.randn(4, 5, 2)
batch_mm = np.einsum("bij,bjk->bik", batch_A, batch_B)
```

Chi phí tính toán của một contraction bằng tích của tất cả kích thước index (cả những index được giữ và những index bị sum). Với `bij,bjk->bik` khi B=32, I=128, J=64, K=128: `32 * 128 * 64 * 128 = 33,554,432` phép multiply-add.

### Step 7: Cơ chế attention thông qua einsum

Hàm `demo_attention_einsum()` implement multi-head attention từ đầu đến cuối.

```python
B, H, T, D = 2, 4, 8, 16
E = H * D

X = np.random.randn(B, T, E)
W_q = np.random.randn(E, E) * 0.02

Q = np.einsum("bte,ek->btk", X, W_q)
Q = Q.reshape(B, T, H, D).transpose(0, 2, 1, 3)

scores = np.einsum("bhtd,bhsd->bhts", Q, K) / np.sqrt(D)
weights = softmax(scores, axis=-1)
attn_output = np.einsum("bhts,bhsd->bhtd", weights, V)

concat = attn_output.transpose(0, 2, 1, 3).reshape(B, T, E)
output = np.einsum("bte,ek->btk", concat, W_o)
```

Mỗi bước đều là một phép toán tensor: projection (matmul thông qua einsum), tách head (reshape + transpose), attention scores (batch matmul thông qua einsum), weighted sum (batch matmul thông qua einsum), gộp head lại (transpose + reshape), output projection (matmul thông qua einsum).

## Use It

### Scratch vs NumPy

| Operation | Scratch (Tensor class) | NumPy |
|---|---|---|
| Create | `Tensor([[1,2],[3,4]])` | `np.array([[1,2],[3,4]])` |
| Reshape | `t.reshape((3,4))` | `a.reshape(3,4)` |
| Transpose | `t.transpose(0,1)` | `a.T` or `a.transpose(0,1)` |
| Squeeze | `t.squeeze(0)` | `np.squeeze(a, 0)` |
| Sum | `t.sum(axis=0)` | `a.sum(axis=0)` |
| Einsum | N/A | `np.einsum("ij,jk->ik", a, b)` |

### Scratch vs PyTorch

```python
import torch

t = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
t.shape
t.stride()
t.is_contiguous()

t.reshape(3, 2)
t.unsqueeze(0)
t.transpose(0, 1)
t.transpose(0, 1).contiguous()

torch.einsum("ik,kj->ij", A, B)
```

PyTorch bổ sung thêm autograd, hỗ trợ GPU, và các kernel BLAS được tối ưu hóa. Nhưng ngữ nghĩa shape thì hoàn toàn giống nhau. Nếu bạn hiểu rõ bản scratch, lỗi shape trong PyTorch sẽ trở nên dễ đọc.

### Mọi neural network layer đều là một phép toán tensor

| Operation | Tensor Form | Einsum |
|---|---|---|
| Linear layer | `Y = X @ W.T + b` | `"bd,od->bo"` + bias |
| Attention QKV | `Q = X @ W_q` | `"btd,dh->bth"` |
| Attention scores | `Q @ K.T / sqrt(d)` | `"bhtd,bhsd->bhts"` |
| Attention output | `softmax(scores) @ V` | `"bhts,bhsd->bhtd"` |
| Batch norm | `(X - mu) / sigma * gamma` | element-wise + broadcast |
| Softmax | `exp(x) / sum(exp(x))` | element-wise + reduction |

## Ship It

Lesson này tạo ra hai prompt tái sử dụng được:

1. **`outputs/prompt-tensor-shapes.md`**, một prompt có hệ thống để debug các lỗi lệch shape (shape mismatch) của tensor. Bao gồm các bảng quyết định cho từng phép toán phổ biến (matmul, broadcast, cat, Linear, Conv2d, BatchNorm, softmax) và một bảng tra cứu cách sửa lỗi.

2. **`outputs/prompt-tensor-debugger.md`**, một prompt debug từng bước mà bạn có thể dán vào bất kỳ AI assistant nào khi gặp lỗi shape chặn tiến độ. Đưa cho nó thông báo lỗi và các shape tensor của bạn, nó sẽ trả về cách sửa chính xác.

## Exercises

1. **Easy, Reshape round-trip.** Lấy một tensor có shape `(2, 3, 4)`. Reshape nó thành `(6, 4)`, rồi thành `(24,)`, rồi trở lại `(2, 3, 4)`. Kiểm chứng thứ tự phần tử được giữ nguyên ở mỗi bước bằng cách in ra dữ liệu phẳng.

2. **Medium, Implement broadcasting.** Mở rộng `Tensor` class với một method `broadcast_to(shape)` để mở rộng các dimension có size 1 sao cho khớp với shape mục tiêu. Sau đó chỉnh sửa `_elementwise_op` để tự động broadcast trước khi thực hiện phép toán. Kiểm thử với các shape `(3, 1)` và `(1, 4)` cho ra `(3, 4)`.

3. **Hard, Build einsum from scratch.** Tự implement một hàm `einsum(subscripts, *tensors)` cơ bản, xử lý được ít nhất: dot product (`i,i->`), matrix multiply (`ij,jk->ik`), outer product (`i,j->ij`), và transpose (`ij->ji`). Parse chuỗi subscript, xác định các index bị contract, và lặp qua tất cả các tổ hợp index. So sánh kết quả của bạn với `np.einsum`.

4. **Hard, Attention shape tracker.** Viết một hàm nhận vào `batch_size`, `seq_len`, `embed_dim`, và `num_heads`, rồi in ra shape chính xác ở từng bước của multi-head attention: input, Q/K/V projection, head split, attention scores, softmax weights, weighted sum, head merge, output projection. Đối chiếu với output của `demo_attention_einsum()`.

## Key Terms

| Term | What people say | What it actually means |
|---|---|---|
| Tensor | "A matrix but more dimensions" | Một mảng nhiều chiều với kiểu dữ liệu đồng nhất, cùng shape, strides, và các phép toán được định nghĩa rõ ràng |
| Rank | "The number of dimensions" | Số lượng axis. Một matrix có rank 2, không phải rank bằng matrix rank của nó |
| Shape | "The size of the tensor" | Một tuple liệt kê kích thước theo từng axis. `(2, 3)` nghĩa là 2 hàng, 3 cột |
| Stride | "How memory is laid out" | Số phần tử cần bỏ qua để tiến một vị trí theo từng axis |
| Broadcasting | "It just works when shapes differ" | Một bộ quy tắc chặt chẽ: căn chỉnh từ bên phải, các dimension phải bằng nhau hoặc một trong hai phải bằng 1 |
| Contiguous | "The tensor is normal" | Các phần tử được lưu tuần tự trong bộ nhớ, không có khoảng trống hay xáo trộn so với layout logic |
| Einsum | "A fancy way to write matmul" | Một ký hiệu tổng quát biểu diễn bất kỳ phép contraction, outer product, trace, hay transpose nào của tensor chỉ trong một dòng |
| View | "Same as reshape" | Một tensor chia sẻ cùng buffer bộ nhớ nhưng có metadata shape/stride khác. Sẽ báo lỗi trên dữ liệu non-contiguous |
| Contraction | "Summing over an index" | Phép toán tổng quát trong đó một index chung giữa các tensor được nhân rồi sum lại, cho ra kết quả có rank thấp hơn |
| NCHW / NHWC | "PyTorch vs TensorFlow format" | Các quy ước layout bộ nhớ cho tensor ảnh. NCHW đặt channel trước các chiều không gian, NHWC đặt channel sau |

## Further Reading

- [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) - Các quy tắc chuẩn kèm ví dụ trực quan
- [PyTorch Tensor Views](https://pytorch.org/docs/stable/tensor_view.html) - Khi nào view hoạt động và khi nào nó copy dữ liệu
- [einops](https://github.com/arogozhnikov/einops) - Một thư viện giúp việc reshape tensor trở nên dễ đọc và an toàn
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Minh họa trực quan các shape tensor chảy qua attention
- [Einstein Summation in NumPy](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) - Tài liệu einsum đầy đủ kèm ví dụ
