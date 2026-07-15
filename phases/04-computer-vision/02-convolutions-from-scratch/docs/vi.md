# Convolutions from Scratch

> Convolution là một dense layer thu nhỏ, được trượt qua toàn bộ ảnh, dùng chung trọng số tại mọi vị trí.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 3 (Deep Learning Core), Phase 4 Lesson 01 (Image Fundamentals)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Cài đặt 2D convolution from scratch chỉ dùng NumPy, bao gồm cả phiên bản nested-loop lẫn phiên bản vector hóa `im2col`
- Tính output spatial size cho mọi tổ hợp input size, kernel size, padding, và stride, đồng thời giải thích được công thức `(H - K + 2P) / S + 1`
- Tự thiết kế kernel (edge, blur, sharpen, Sobel) và giải thích vì sao mỗi kernel tạo ra pattern activation như vậy
- Xếp chồng các convolution thành một feature extractor và liên hệ độ sâu của chồng lớp với kích thước của receptive field

## Vấn đề

Một fully connected layer trên ảnh RGB 224x224 sẽ cần 224 * 224 * 3 = 150.528 trọng số input cho mỗi neuron. Chỉ một hidden layer với 1.000 unit đã là 150 triệu tham số, trước khi mô hình học được bất cứ điều gì hữu ích. Tệ hơn, layer đó không có khái niệm rằng một con chó ở góc trên bên trái và một con chó ở góc dưới bên phải là cùng một pattern. Nó coi mỗi vị trí pixel là độc lập, điều này hoàn toàn sai với ảnh: dịch một con mèo đi ba pixel không nên bắt mạng phải học lại khái niệm đó từ đầu.

Hai đặc tính mà một image model cần là **translation equivariance** (output dịch chuyển khi input dịch chuyển) và **parameter sharing** (cùng một feature detector chạy ở khắp mọi nơi). Dense layer không cho bạn cái nào cả. Convolution cho bạn cả hai, miễn phí.

Convolution không được phát minh cho deep learning. Đó là phép toán vẫn vận hành JPEG compression, Gaussian blur trong Photoshop, edge detection trong industrial vision, và mọi audio filter từng được ra mắt. Lý do CNN thống trị ImageNet từ 2012 đến 2020 là vì convolution chính là prior đúng đắn cho loại dữ liệu mà các giá trị lân cận có liên hệ với nhau và cùng một pattern có thể xuất hiện ở bất cứ đâu.

## Khái niệm

### Một kernel, trượt qua ảnh

2D convolution lấy một ma trận trọng số nhỏ gọi là kernel (hay filter), trượt nó qua input, và tại mỗi vị trí tính tổng các tích element-wise. Tổng đó trở thành một pixel output.

```mermaid
flowchart LR
    subgraph IN["Input (H x W)"]
        direction LR
        I1["5 x 5 image"]
    end
    subgraph K["Kernel (3 x 3)"]
        K1["learned<br/>weights"]
    end
    subgraph OUT["Output (H-2 x W-2)"]
        O1["3 x 3 map"]
    end
    I1 --> |"slide kernel<br/>compute dot product<br/>at each position"| O1
    K1 --> O1

    style IN fill:#dbeafe,stroke:#2563eb
    style K fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

Một ví dụ cụ thể với kernel 3x3 trên input 5x5 (không padding, stride 1):

```
Input X (5 x 5):                Kernel W (3 x 3):

  1  2  0  1  2                   1  0 -1
  0  1  3  1  0                   2  0 -2
  2  1  0  2  1                   1  0 -1
  1  0  2  1  3
  2  1  1  0  1

The kernel slides across every valid 3 x 3 window. Output Y is 3 x 3:

 Y[0,0] = sum( W * X[0:3, 0:3] )
 Y[0,1] = sum( W * X[0:3, 1:4] )
 Y[0,2] = sum( W * X[0:3, 2:5] )
 Y[1,0] = sum( W * X[1:4, 0:3] )
 ... and so on
```

Chỉ một công thức đó, **shared weights, locality, sliding window**, chính là toàn bộ ý tưởng. Mọi thứ còn lại chỉ là bookkeeping.

### Công thức output size

Cho input spatial size `H`, kernel size `K`, padding `P`, stride `S`:

```
H_out = floor( (H - K + 2P) / S ) + 1
```

Hãy học thuộc công thức này. Bạn sẽ phải tính nó hàng chục lần cho mỗi kiến trúc.

| Kịch bản | H | K | P | S | H_out |
|----------|---|---|---|---|-------|
| Valid conv, không padding | 32 | 3 | 0 | 1 | 30 |
| Same conv (giữ nguyên size) | 32 | 3 | 1 | 1 | 32 |
| Downsample theo hệ số 2 | 32 | 3 | 1 | 2 | 16 |
| Pool 2x2 | 32 | 2 | 0 | 2 | 16 |
| Receptive field lớn | 32 | 7 | 3 | 2 | 16 |

"Same padding" nghĩa là chọn P sao cho H_out == H khi S == 1. Với K lẻ, đó là P = (K - 1) / 2. Đây là lý do vì sao kernel 3x3 thống trị, chúng là kernel lẻ nhỏ nhất mà vẫn có tâm.

### Padding

Không có padding, mỗi convolution sẽ làm co lại feature map. Xếp chồng 20 lớp như vậy, ảnh 224x224 của bạn sẽ co thành 184x184, lãng phí compute ở vùng biên và làm phức tạp thêm các residual connection vốn cần shape khớp nhau.

```
Zero padding (P = 1) on a 5 x 5 input:

  0  0  0  0  0  0  0
  0  1  2  0  1  2  0
  0  0  1  3  1  0  0
  0  2  1  0  2  1  0       Now the kernel can centre on pixel
  0  1  0  2  1  3  0       (0, 0) and still have three rows and
  0  2  1  1  0  1  0       three columns of values to multiply.
  0  0  0  0  0  0  0
```

Các mode bạn sẽ gặp trong thực tế: `zero` (phổ biến nhất), `reflect` (phản chiếu qua biên, tránh tạo biên cứng trong các generative model), `replicate` (sao chép giá trị biên), `circular` (cuộn vòng, dùng trong các bài toán dạng toroidal).

### Stride

Stride là bước nhảy của thao tác trượt. `stride=1` là mặc định. `stride=2` giảm một nửa các chiều không gian và là cách kinh điển để downsample bên trong một CNN mà không cần một pooling layer riêng, mọi kiến trúc hiện đại (ResNet, ConvNeXt, MobileNet) đều dùng strided conv thay cho max-pool ở đâu đó.

```
Stride 1 on a 5 x 5 input, 3 x 3 kernel:

  starts: (0,0) (0,1) (0,2)        -> output row 0
          (1,0) (1,1) (1,2)        -> output row 1
          (2,0) (2,1) (2,2)        -> output row 2

  Output: 3 x 3

Stride 2 on the same input:

  starts: (0,0) (0,2)              -> output row 0
          (2,0) (2,2)              -> output row 1

  Output: 2 x 2
```

### Nhiều input channel

Ảnh thực tế có ba channel. Một convolution 3x3 trên input RGB thực chất là một khối 3x3x3: một lát cắt 3x3 cho mỗi input channel. Tại mỗi vị trí không gian, bạn nhân và cộng dồn qua cả ba lát cắt rồi cộng thêm bias.

```
Input:   (C_in,  H,  W)        3 x 5 x 5
Kernel:  (C_in,  K,  K)        3 x 3 x 3 (one kernel)
Output:  (1,     H', W')       2D map

For a layer that produces C_out output channels, you stack C_out kernels:

Weight:  (C_out, C_in, K, K)   e.g. 64 x 3 x 3 x 3
Output:  (C_out, H', W')       64 x 3 x 3

Parameter count: C_out * C_in * K * K + C_out   (the + C_out is biases)
```

Dòng cuối cùng đó là thứ bạn sẽ phải tính khi lên kế hoạch cho một model. Một conv 3x3 với 64 channel trên input 3 channel có `64 * 3 * 3 * 3 + 64 = 1.792` tham số. Rất rẻ.

### Thủ thuật im2col

Nested loop dễ đọc nhưng chậm. GPU muốn các phép nhân ma trận lớn. Thủ thuật ở đây là: trải phẳng mỗi cửa sổ receptive-field của input thành một cột trong một ma trận lớn, trải phẳng kernel thành một hàng, và toàn bộ convolution trở thành một phép matmul duy nhất.

```mermaid
flowchart LR
    X["Input<br/>(C_in, H, W)"] --> IM2COL["im2col<br/>(extract patches)"]
    IM2COL --> COLS["Cols matrix<br/>(C_in * K * K, H_out * W_out)"]
    W["Weight<br/>(C_out, C_in, K, K)"] --> FLAT["Flatten<br/>(C_out, C_in * K * K)"]
    FLAT --> MM["matmul"]
    COLS --> MM
    MM --> OUT["Output<br/>(C_out, H_out * W_out)<br/>reshape to (C_out, H_out, W_out)"]

    style X fill:#dbeafe,stroke:#2563eb
    style W fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

Mọi cài đặt conv trong sản xuất đều là một biến thể của cách này cộng thêm các thủ thuật cache-tiling (direct conv, Winograd, FFT conv cho kernel lớn). Hiểu im2col là bạn đã hiểu được cốt lõi.

### Receptive field

Một conv 3x3 duy nhất nhìn thấy 9 pixel input. Xếp chồng hai conv 3x3 thì một neuron ở layer thứ hai sẽ nhìn thấy 5x5 pixel input. Ba conv 3x3 cho ra 7x7. Tổng quát:

```
RF after L stacked K x K convs (stride 1) = 1 + L * (K - 1)

With strides:   RF grows multiplicatively with stride along each layer.
```

Toàn bộ lý do vì sao "3x3 xuyên suốt" hiệu quả (VGG, ResNet, ConvNeXt) là vì hai conv 3x3 nhìn thấy cùng một vùng input như một conv 5x5 nhưng với ít tham số hơn và có thêm một non-linearity xen giữa.

```figure
convolution-kernel
```

## Xây dựng

### Bước 1: Pad một mảng

Bắt đầu với primitive nhỏ nhất: một hàm pad các số 0 xung quanh một mảng H x W.

```python
import numpy as np

def pad2d(x, p):
    if p == 0:
        return x
    h, w = x.shape[-2:]
    out = np.zeros(x.shape[:-2] + (h + 2 * p, w + 2 * p), dtype=x.dtype)
    out[..., p:p + h, p:p + w] = x
    return out

x = np.arange(9).reshape(3, 3)
print(x)
print()
print(pad2d(x, 1))
```

Thủ thuật trailing-axes `x.shape[:-2]` nghĩa là cùng một hàm này hoạt động được trên cả `(H, W)`, `(C, H, W)`, hay `(N, C, H, W)` mà không cần chỉnh sửa gì.

### Bước 2: 2D convolution với nested loop

Cài đặt tham chiếu, chậm nhưng rõ ràng không mơ hồ. Đây chính là những gì `torch.nn.functional.conv2d` làm về mặt nguyên lý.

```python
def conv2d_naive(x, w, b=None, stride=1, padding=0):
    c_in, h, w_in = x.shape
    c_out, c_in_w, kh, kw = w.shape
    assert c_in == c_in_w

    x_pad = pad2d(x, padding)
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w_in + 2 * padding - kw) // stride + 1

    out = np.zeros((c_out, h_out, w_out), dtype=np.float32)
    for oc in range(c_out):
        for i in range(h_out):
            for j in range(w_out):
                hs = i * stride
                ws = j * stride
                patch = x_pad[:, hs:hs + kh, ws:ws + kw]
                out[oc, i, j] = np.sum(patch * w[oc])
        if b is not None:
            out[oc] += b[oc]
    return out
```

Bốn nested loop (output channel, row, column, cộng thêm tổng ngầm định qua C_in, kh, kw). Đây là ground truth mà bạn sẽ dùng để kiểm chứng mọi cài đặt nhanh hơn sau này.

### Bước 3: Kiểm chứng với một kernel tự thiết kế

Xây một kernel Sobel dọc, áp dụng nó lên một ảnh step tổng hợp, và quan sát cạnh dọc sáng lên.

```python
def synthetic_step_image():
    img = np.zeros((1, 16, 16), dtype=np.float32)
    img[:, :, 8:] = 1.0
    return img

sobel_x = np.array([
    [[-1, 0, 1],
     [-2, 0, 2],
     [-1, 0, 1]]
], dtype=np.float32)[None]

x = synthetic_step_image()
y = conv2d_naive(x, sobel_x, padding=1)
print(y[0].round(1))
```

Kỳ vọng: các giá trị dương lớn ở cột thứ 7 (nơi độ sáng tăng từ trái sang phải) và giá trị 0 ở mọi chỗ khác. Chỉ một lệnh print đó thôi là bài kiểm tra sanity check cho bạn biết phần toán học đã đúng.

### Bước 4: im2col

Chuyển mỗi cửa sổ kích thước kernel trong input thành một cột của một ma trận. Với `C_in=3, K=3`, mỗi cột là 27 con số.

```python
def im2col(x, kh, kw, stride=1, padding=0):
    c_in, h, w = x.shape
    x_pad = pad2d(x, padding)
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w + 2 * padding - kw) // stride + 1

    cols = np.zeros((c_in * kh * kw, h_out * w_out), dtype=x.dtype)
    col = 0
    for i in range(h_out):
        for j in range(w_out):
            hs = i * stride
            ws = j * stride
            patch = x_pad[:, hs:hs + kh, ws:ws + kw]
            cols[:, col] = patch.reshape(-1)
            col += 1
    return cols, h_out, w_out
```

Đây vẫn là một Python loop, nhưng giờ phần việc nặng nhất sẽ là một phép matmul vector hóa duy nhất.

### Bước 5: Conv nhanh qua im2col + matmul

Thay bốn tầng loop bằng một phép nhân ma trận duy nhất.

```python
def conv2d_im2col(x, w, b=None, stride=1, padding=0):
    c_out, c_in, kh, kw = w.shape
    cols, h_out, w_out = im2col(x, kh, kw, stride, padding)
    w_flat = w.reshape(c_out, -1)
    out = w_flat @ cols
    if b is not None:
        out += b[:, None]
    return out.reshape(c_out, h_out, w_out)
```

Kiểm tra tính đúng đắn: chạy cả hai cài đặt và so sánh.

```python
rng = np.random.default_rng(0)
x = rng.normal(0, 1, (3, 16, 16)).astype(np.float32)
w = rng.normal(0, 1, (8, 3, 3, 3)).astype(np.float32)
b = rng.normal(0, 1, (8,)).astype(np.float32)

y_naive = conv2d_naive(x, w, b, padding=1)
y_im2col = conv2d_im2col(x, w, b, padding=1)

print(f"max abs diff: {np.max(np.abs(y_naive - y_im2col)):.2e}")
```

`max abs diff` nên nằm quanh mức `1e-5`, chênh lệch này đến từ thứ tự cộng dồn floating-point, chứ không phải một lỗi.

### Bước 6: Một bộ kernel tự thiết kế

Năm filter cho thấy một conv layer đơn lẻ có thể biểu diễn được gì trước khi được huấn luyện.

```python
KERNELS = {
    "identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32),
    "blur_3x3": np.ones((3, 3), dtype=np.float32) / 9.0,
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
    "sobel_x": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),
    "sobel_y": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
}

def apply_kernel(img2d, kernel):
    x = img2d[None].astype(np.float32)
    w = kernel[None, None]
    return conv2d_im2col(x, w, padding=1)[0]
```

Áp dụng lên bất kỳ ảnh grayscale nào, blur làm mềm ảnh, sharpen làm cạnh sắc nét hơn, sobel-x làm sáng các cạnh dọc, sobel-y làm sáng các cạnh ngang. Đây chính xác là những pattern mà conv layer *đầu tiên* được huấn luyện trong AlexNet và VGG cuối cùng học được, vì một image model tốt cần các bộ dò edge và blob bất kể task về sau là gì.

## Sử dụng

`nn.Conv2d` của PyTorch bọc lại cùng một phép toán này với autograd, CUDA kernel, và tối ưu hóa cuDNN. Ngữ nghĩa shape giống hệt.

```python
import torch
import torch.nn as nn

conv = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
print(conv)
print(f"weight shape: {tuple(conv.weight.shape)}   # (C_out, C_in, K, K)")
print(f"bias shape:   {tuple(conv.bias.shape)}")
print(f"param count:  {sum(p.numel() for p in conv.parameters())}")

x = torch.randn(8, 3, 224, 224)
y = conv(x)
print(f"\ninput  shape: {tuple(x.shape)}")
print(f"output shape: {tuple(y.shape)}")
```

Đổi `padding=1` thành `padding=0` thì output giảm còn 222x222. Đổi `stride=1` thành `stride=2` thì output giảm còn 112x112. Vẫn là công thức bạn đã học thuộc ở trên.

## Sản phẩm bàn giao

Bài học này tạo ra:

- `outputs/prompt-cnn-architect.md`, một prompt mà, cho trước input size, ngân sách tham số, và receptive field mục tiêu, sẽ thiết kế một chồng các layer `Conv2d` với K/S/P đúng ở mỗi bước.
- `outputs/skill-conv-shape-calculator.md`, một skill duyệt qua một network spec theo từng layer và trả về output shape, receptive field, và số lượng tham số cho mỗi block.

## Bài tập

1. **(Dễ)** Cho trước một input grayscale 128x128 và một chồng `[Conv3x3(s=1,p=1), Conv3x3(s=2,p=1), Conv3x3(s=1,p=1), Conv3x3(s=2,p=1)]`, tính bằng tay output spatial size và receptive field tại mỗi layer. Kiểm chứng bằng một `nn.Sequential` các conv giả lập trong PyTorch.
2. **(Trung bình)** Mở rộng `conv2d_naive` và `conv2d_im2col` để nhận thêm tham số `groups`. Chứng minh rằng `groups=C_in=C_out` tái tạo lại một depthwise convolution và số tham số của nó là `C * K * K` thay vì `C * C * K * K`.
3. **(Khó)** Tự cài đặt backward pass của `conv2d_im2col`: cho trước gradient của output, tính gradient của `x` và `w`. Kiểm chứng với `torch.autograd.grad` trên cùng input và trọng số. Thủ thuật ở đây: gradient của im2col chính là `col2im`, và nó phải cộng dồn các cửa sổ chồng lấn lên nhau.

## Thuật ngữ chính

| Thuật ngữ | Mọi người hay nói | Nó thực sự nghĩa là gì |
|------|----------------|----------------------|
| Convolution | "Trượt một filter" | Một phép dot product có thể học được, áp dụng tại mọi vị trí không gian với trọng số dùng chung; về mặt toán học đây là cross-correlation, nhưng ai cũng gọi nó là convolution |
| Kernel / filter | "Bộ dò feature" | Một weight tensor nhỏ có shape (C_in, K, K), mà phép dot product của nó với một cửa sổ input tạo ra một pixel output |
| Stride | "Nhảy xa bao nhiêu" | Bước nhảy giữa các vị trí đặt kernel liên tiếp; stride 2 giảm một nửa mỗi chiều không gian |
| Padding | "Số 0 ở các cạnh" | Các giá trị thêm vào xung quanh input để kernel có thể lấy tâm tại các pixel biên; `same` padding giữ output size bằng input size |
| Receptive field | "Neuron nhìn thấy bao nhiêu" | Vùng của input gốc mà một activation output cụ thể phụ thuộc vào, tăng dần theo độ sâu và stride |
| im2col | "Thủ thuật GEMM" | Sắp xếp lại mỗi cửa sổ receptive thành các cột để convolution trở thành một phép nhân ma trận lớn duy nhất, đây là cốt lõi của mọi conv kernel nhanh |
| Depthwise conv | "Một kernel cho mỗi channel" | Một conv với `groups == C_in`, tính mỗi output channel chỉ từ input channel tương ứng của nó; là xương sống của MobileNet và ConvNeXt |
| Translation equivariance | "Dịch vào, dịch ra" | Đặc tính rằng dịch input đi k pixel thì dịch output đi k pixel; có được miễn phí nhờ shared weights |

## Đọc thêm

- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285), bộ hình minh họa kinh điển về padding/stride/dilation mà mọi khóa học đều âm thầm sao chép lại
- [CS231n: Convolutional Neural Networks for Visual Recognition](https://cs231n.github.io/convolutional-networks/), tài liệu ghi chú bài giảng kinh điển, bao gồm cả giải thích gốc về im2col
- [The Annotated ConvNet (fast.ai)](https://nbviewer.org/github/fastai/fastbook/blob/master/13_convolutions.ipynb), một notebook đi từ convolution thủ công đến một bộ phân loại chữ số đã huấn luyện
- [Receptive Field Arithmetic for CNNs (Dang Ha The Hien)](https://distill.pub/2019/computing-receptive-fields/), bài giải thích tương tác chất lượng như một paper về cách tính receptive field
