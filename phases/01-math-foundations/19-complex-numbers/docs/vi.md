# Số phức cho AI

> Căn bậc hai của -1 không hề "tưởng tượng". Đó là chìa khóa cho các phép rotation, tần số (frequency), và một nửa của lĩnh vực signal processing.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-04 (linear algebra, calculus)
**Time:** ~60 phút

## Learning Objectives

- Thực hiện các phép toán số phức (cộng, nhân, chia, conjugate) ở cả dạng rectangular lẫn dạng polar
- Áp dụng Euler's formula để chuyển đổi giữa complex exponential và các hàm lượng giác
- Cài đặt Discrete Fourier Transform bằng complex roots of unity
- Giải thích cách complex rotation là nền tảng của RoPE và sinusoidal positional encoding trong transformer

## The Problem

Bạn mở một paper về Fourier transform và thấy `i` xuất hiện khắp nơi. Bạn nhìn vào positional encoding của transformer và thấy `sin` với `cos` ở các tần số khác nhau, đó chính là phần thực và phần ảo của complex exponential. Bạn đọc về quantum computing và thấy mọi thứ được biểu diễn trong complex vector space.

Số phức (complex number) nghe có vẻ trừu tượng. Một hệ thống số dựa trên căn bậc hai của -1 nghe như một trò mẹo toán học. Nhưng không phải vậy. Đây chính là ngôn ngữ tự nhiên của các phép rotation và dao động (oscillation). Bất cứ khi nào có thứ gì đó quay, rung, hay dao động, số phức luôn là công cụ phù hợp nhất.

Nếu không hiểu số phức, bạn không thể hiểu Discrete Fourier Transform. Bạn không thể hiểu FFT. Bạn không thể hiểu cách RoPE (Rotary Position Embedding) hoạt động trong các language model hiện đại. Bạn cũng không thể hiểu tại sao sinusoidal positional encoding trong paper Transformer gốc lại dùng đúng những tần số như vậy.

Lesson này xây dựng các phép toán số phức từ đầu, kết nối chúng với hình học, và chỉ ra chính xác nơi số phức xuất hiện trong machine learning.

## The Concept

### Số phức là gì?

Một số phức (complex number) gồm hai phần: phần thực (real part) và phần ảo (imaginary part).

```
z = a + bi

where:
  a is the real part
  b is the imaginary part
  i is the imaginary unit, defined by i^2 = -1
```

Chỉ đơn giản vậy thôi. Bạn đang mở rộng trục số thành một mặt phẳng. Các số thực nằm trên một trục, các số ảo nằm trên trục còn lại. Mỗi số phức là một điểm trong mặt phẳng này.

### Các phép toán số phức

**Phép cộng (Addition).** Cộng phần thực với nhau, cộng phần ảo với nhau.

```
(a + bi) + (c + di) = (a + c) + (b + d)i

Example: (3 + 2i) + (1 + 4i) = 4 + 6i
```

**Phép nhân (Multiplication).** Dùng luật phân phối (distributive law) và nhớ rằng i^2 = -1.

```
(a + bi)(c + di) = ac + adi + bci + bdi^2
                 = ac + adi + bci - bd
                 = (ac - bd) + (ad + bc)i

Example: (3 + 2i)(1 + 4i) = 3 + 12i + 2i + 8i^2
                            = 3 + 14i - 8
                            = -5 + 14i
```

**Conjugate.** Đảo dấu phần ảo.

```
conjugate of (a + bi) = a - bi
```

Tích của một số phức với conjugate của nó luôn là số thực:

```
(a + bi)(a - bi) = a^2 + b^2
```

**Phép chia (Division).** Nhân cả tử và mẫu với conjugate của mẫu số.

```
(a + bi) / (c + di) = (a + bi)(c - di) / (c^2 + d^2)
```

Cách này loại bỏ phần ảo khỏi mẫu số, cho ra một số phức "sạch".

### Mặt phẳng phức (The complex plane)

Mặt phẳng phức ánh xạ mỗi số phức thành một điểm 2D. Trục ngang là trục thực (real axis), trục dọc là trục ảo (imaginary axis).

```
z = 3 + 2i  corresponds to the point (3, 2)
z = -1 + 0i corresponds to the point (-1, 0) on the real axis
z = 0 + 4i  corresponds to the point (0, 4) on the imaginary axis
```

Một số phức đồng thời vừa là một điểm, vừa là một vector xuất phát từ gốc tọa độ. Cách diễn giải kép này chính là lý do số phức hữu ích cho hình học.

### Dạng polar (Polar form)

Bất kỳ điểm nào trong mặt phẳng đều có thể mô tả bằng khoảng cách từ gốc tọa độ và góc tính từ trục thực dương.

```
z = r * (cos(theta) + i*sin(theta))

where:
  r = |z| = sqrt(a^2 + b^2)     (magnitude, or modulus)
  theta = atan2(b, a)             (phase, or argument)
```

Dạng rectangular (a + bi) thích hợp cho phép cộng. Dạng polar (r, theta) thích hợp cho phép nhân.

**Phép nhân ở dạng polar.** Nhân các magnitude, cộng các góc lại.

```
z1 = r1 * e^(i*theta1)
z2 = r2 * e^(i*theta2)

z1 * z2 = (r1 * r2) * e^(i*(theta1 + theta2))
```

Đây là lý do số phức rất hợp để biểu diễn phép rotation. Nhân với một số phức có magnitude bằng 1 chính là một phép quay thuần túy.

### Euler's formula

Cây cầu nối giữa complex exponential và lượng giác:

```
e^(i*theta) = cos(theta) + i*sin(theta)
```

Đây là công thức quan trọng nhất trong lesson này. Khi theta = pi:

```
e^(i*pi) = cos(pi) + i*sin(pi) = -1 + 0i = -1

Therefore: e^(i*pi) + 1 = 0
```

Năm hằng số nền tảng (e, i, pi, 1, 0) được liên kết trong một phương trình duy nhất.

### Tại sao Euler's formula lại quan trọng với ML

Euler's formula cho biết `e^(i*theta)` vẽ nên đường tròn đơn vị (unit circle) khi theta thay đổi. Tại theta = 0, bạn ở điểm (1, 0). Tại theta = pi/2, bạn ở điểm (0, 1). Tại theta = pi, bạn ở điểm (-1, 0). Tại theta = 3*pi/2, bạn ở điểm (0, -1). Một vòng quay đầy đủ ứng với theta = 2*pi.

Điều này nghĩa là complex exponential CHÍNH LÀ các phép rotation. Và rotation thì xuất hiện khắp nơi trong signal processing và ML.

### Kết nối với phép rotation 2D

Nhân số phức (x + yi) với e^(i*theta) sẽ xoay điểm (x, y) một góc theta quanh gốc tọa độ.

```
Rotation via complex multiplication:
  (x + yi) * (cos(theta) + i*sin(theta))
  = (x*cos(theta) - y*sin(theta)) + (x*sin(theta) + y*cos(theta))i

Rotation via matrix multiplication:
  [cos(theta)  -sin(theta)] [x]   [x*cos(theta) - y*sin(theta)]
  [sin(theta)   cos(theta)] [y] = [x*sin(theta) + y*cos(theta)]
```

Hai cách này cho ra kết quả giống hệt nhau. Phép nhân số phức CHÍNH LÀ phép rotation 2D. Rotation matrix chỉ là phép nhân số phức được viết lại dưới dạng ký hiệu ma trận.

```mermaid
graph TD
    subgraph "Complex Multiplication = 2D Rotation"
        A["z = x + yi<br/>Point (x, y)"] -->|"multiply by e^(i*theta)"| B["z' = z * e^(i*theta)<br/>Point rotated by theta"]
    end
    subgraph "Equivalent Matrix Form"
        C["vector [x, y]"] -->|"multiply by rotation matrix"| D["[x cos theta - y sin theta,<br/> x sin theta + y cos theta]"]
    end
    B -.->|"same result"| D
```

### Phasor và tín hiệu quay (rotating signals)

Một complex exponential e^(i*omega*t) là một điểm quay quanh đường tròn đơn vị với tần số góc (angular frequency) omega. Khi t tăng dần, điểm đó vẽ nên đường tròn.

Phần thực của điểm đang quay này là cos(omega*t). Phần ảo là sin(omega*t). Một tín hiệu hình sin (sinusoidal signal) chính là "cái bóng" của một số phức đang quay.

```
e^(i*omega*t) = cos(omega*t) + i*sin(omega*t)

Real part:      cos(omega*t)    -- a cosine wave
Imaginary part: sin(omega*t)    -- a sine wave
```

Đây gọi là biểu diễn phasor. Thay vì phải theo dõi một sóng sin ngoằn ngoèo, bạn theo dõi một mũi tên quay đều mượt mà. Dịch pha (phase shift) trở thành lệch góc. Thay đổi biên độ (amplitude) trở thành thay đổi magnitude. Cộng các tín hiệu trở thành cộng vector.

### Roots of unity

N-th roots of unity là N điểm cách đều nhau trên đường tròn đơn vị:

```
w_k = e^(2*pi*i*k/N)    for k = 0, 1, 2, ..., N-1
```

Với N = 4, các root là: 1, i, -1, -i (bốn điểm la bàn: đông, bắc, tây, nam).
Với N = 8, bạn có thêm bốn điểm nằm trên các đường chéo.

Roots of unity là nền tảng của Discrete Fourier Transform. DFT phân rã một tín hiệu thành các thành phần tại N tần số cách đều nhau này.

### Kết nối với DFT

Discrete Fourier Transform của một tín hiệu x[0], x[1], ..., x[N-1] là:

```
X[k] = sum_{n=0}^{N-1} x[n] * e^(-2*pi*i*k*n/N)
```

Mỗi X[k] đo mức độ tương quan giữa tín hiệu và root of unity thứ k, tức một complex sinusoid ở tần số k. DFT tách một tín hiệu thành N phasor đang quay và cho biết amplitude cùng phase của từng phasor đó.

### Tại sao i không phải là "tưởng tượng"

Từ "imaginary" (tưởng tượng) là một tai nạn lịch sử. Descartes dùng từ này với hàm ý coi thường. Nhưng i không hề "tưởng tượng" hơn số âm khi con người lần đầu từ chối chấp nhận chúng. Số âm trả lời câu hỏi "lấy 3 trừ 5 thì được gì?". Đơn vị ảo (imaginary unit) trả lời câu hỏi "bình phương cái gì thì được -1?".

Cách hiểu hữu ích hơn: i là một toán tử xoay 90 độ (90-degree rotation operator). Nhân một số thực với i một lần, bạn xoay 90 độ để tới trục ảo. Nhân với i thêm lần nữa (i^2), bạn xoay thêm 90 độ nữa, giờ bạn đang chỉ về hướng thực âm. Đó là lý do i^2 = -1. Không có gì bí ẩn cả. Đó chỉ là một nửa vòng quay được ghép từ hai phần tư vòng quay.

Đây là lý do số phức xuất hiện khắp nơi trong kỹ thuật. Bất cứ thứ gì có tính chất quay, như sóng điện từ, trạng thái lượng tử, dao động tín hiệu, hay positional encoding, đều được mô tả một cách tự nhiên bằng số phức.

### Complex exponential so với hàm lượng giác

Trước khi có Euler's formula, các kỹ sư viết tín hiệu dưới dạng A*cos(omega*t + phi), với biên độ A, tần số omega, pha phi. Cách này hoạt động được nhưng khiến việc tính toán rất phiền phức. Cộng hai hàm cosine có pha khác nhau đòi hỏi phải dùng các đẳng thức lượng giác (trigonometric identity).

Với complex exponential, cùng tín hiệu đó được viết là A*e^(i*(omega*t + phi)). Cộng hai tín hiệu chỉ đơn giản là cộng hai số phức. Nhân (điều chế/modulate) chỉ đơn giản là nhân các magnitude và cộng các góc. Dịch pha trở thành phép cộng góc. Dịch tần số trở thành phép nhân với phasor.

Cả lĩnh vực signal processing đã chuyển sang dùng ký hiệu complex exponential vì toán học trở nên gọn gàng hơn hẳn. "Tín hiệu thực" (real signal) luôn chỉ là phần thực của biểu diễn phức. Phần ảo được mang theo như một công cụ sổ sách (bookkeeping), giúp mọi phép đại số diễn ra suôn sẻ một cách tự nhiên.

### Kết nối với transformer

**Sinusoidal positional encoding** (trong paper Transformer gốc):

```
PE(pos, 2i) = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```

Cặp sin và cos chính là phần thực và phần ảo của complex exponential ở các tần số khác nhau. Mỗi tần số cung cấp một "độ phân giải" khác nhau để mã hóa vị trí (position). Tần số thấp thay đổi chậm (vị trí thô). Tần số cao thay đổi nhanh (vị trí tinh). Kết hợp lại, chúng tạo cho mỗi vị trí một "dấu vân tay tần số" (frequency fingerprint) riêng biệt.

**RoPE (Rotary Position Embedding)** đẩy ý tưởng này đi xa hơn. Nó nhân trực tiếp các vector query và key với các complex rotation matrix. Vị trí tương đối (relative position) giữa hai token trở thành một góc quay. Attention được tính toán dựa trên các vector đã được xoay này, khiến model nhạy với vị trí tương đối thông qua phép nhân số phức.

| Operation | Algebraic Form | Geometric Meaning |
|-----------|---------------|-------------------|
| Addition | (a+c) + (b+d)i | Vector addition in the plane |
| Multiplication | (ac-bd) + (ad+bc)i | Rotate and scale |
| Conjugate | a - bi | Reflect over real axis |
| Magnitude | sqrt(a^2 + b^2) | Distance from origin |
| Phase | atan2(b, a) | Angle from positive real axis |
| Division | multiply by conjugate | Reverse rotation and rescale |
| Power | r^n * e^(i*n*theta) | Rotate n times, scale by r^n |

```mermaid
graph LR
    subgraph "Unit Circle"
        direction TB
        U1["e^(i*0) = 1"] -.-> U2["e^(i*pi/2) = i"]
        U2 -.-> U3["e^(i*pi) = -1"]
        U3 -.-> U4["e^(i*3pi/2) = -i"]
        U4 -.-> U1
    end
    subgraph "Applications"
        A1["Euler's formula:<br/>e^(i*theta) = cos + i*sin"]
        A2["DFT uses roots of unity:<br/>e^(2*pi*i*k/N)"]
        A3["RoPE uses rotation:<br/>q * e^(i*m*theta)"]
    end
    U1 --> A1
    U1 --> A2
    U1 --> A3
```

```figure
roots-of-unity
```

## Build It

### Step 1: Complex class

Xây dựng một class Complex hỗ trợ các phép toán số học, magnitude, phase, và chuyển đổi qua lại giữa dạng rectangular và dạng polar.

```python
import math

class Complex:
    def __init__(self, real, imag=0.0):
        self.real = real
        self.imag = imag

    def __add__(self, other):
        return Complex(self.real + other.real, self.imag + other.imag)

    def __mul__(self, other):
        r = self.real * other.real - self.imag * other.imag
        i = self.real * other.imag + self.imag * other.real
        return Complex(r, i)

    def __truediv__(self, other):
        denom = other.real ** 2 + other.imag ** 2
        r = (self.real * other.real + self.imag * other.imag) / denom
        i = (self.imag * other.real - self.real * other.imag) / denom
        return Complex(r, i)

    def magnitude(self):
        return math.sqrt(self.real ** 2 + self.imag ** 2)

    def phase(self):
        return math.atan2(self.imag, self.real)

    def conjugate(self):
        return Complex(self.real, -self.imag)
```

### Step 2: Chuyển đổi sang polar và Euler's formula

```python
def to_polar(z):
    return z.magnitude(), z.phase()

def from_polar(r, theta):
    return Complex(r * math.cos(theta), r * math.sin(theta))

def euler(theta):
    return Complex(math.cos(theta), math.sin(theta))
```

Kiểm tra lại: `euler(theta).magnitude()` phải luôn bằng 1.0. `euler(0)` phải cho ra (1, 0). `euler(pi)` phải cho ra (-1, 0).

### Step 3: Rotation

Xoay một điểm (x, y) một góc theta chỉ cần một phép nhân số phức:

```python
point = Complex(3, 4)
rotated = point * euler(math.pi / 4)
```

Magnitude không đổi. Chỉ có góc là thay đổi.

### Step 4: DFT từ các phép toán số phức

```python
def dft(signal):
    N = len(signal)
    result = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            total = total + Complex(signal[n], 0) * euler(angle)
        result.append(total)
    return result
```

Đây là DFT với độ phức tạp O(N^2). Mỗi output X[k] là tổng của các sample tín hiệu nhân với các root of unity.

### Step 5: Inverse DFT

Inverse DFT tái tạo lại tín hiệu gốc từ phổ (spectrum) của nó. Thay đổi duy nhất so với forward DFT: đảo dấu trong số mũ và chia cho N.

```python
def idft(spectrum):
    N = len(spectrum)
    result = []
    for n in range(N):
        total = Complex(0, 0)
        for k in range(N):
            angle = 2 * math.pi * k * n / N
            total = total + spectrum[k] * euler(angle)
        result.append(Complex(total.real / N, total.imag / N))
    return result
```

Cách này cho bạn khả năng tái tạo hoàn hảo (perfect reconstruction). Áp dụng DFT rồi tới IDFT, bạn sẽ nhận lại tín hiệu gốc với độ chính xác gần như tuyệt đối (machine precision). Không có thông tin nào bị mất.

### Step 6: Roots of unity

```python
def roots_of_unity(N):
    return [euler(2 * math.pi * k / N) for k in range(N)]
```

Kiểm tra hai tính chất sau:
- Mọi root đều có magnitude chính xác bằng 1.
- Tổng của tất cả N root bằng 0 (chúng triệt tiêu lẫn nhau nhờ tính đối xứng).

Chính hai tính chất này khiến DFT có thể đảo ngược được. Các roots of unity tạo thành một orthogonal basis cho miền tần số (frequency domain).

## Use It

Python có sẵn hỗ trợ số phức. Ký hiệu literal `j` đại diện cho imaginary unit.

```python
z = 3 + 2j
w = 1 + 4j

print(z + w)
print(z * w)
print(abs(z))

import cmath
print(cmath.phase(z))
print(cmath.exp(1j * cmath.pi))
```

Với mảng dữ liệu, numpy xử lý số phức một cách native:

```python
import numpy as np

z = np.array([1+2j, 3+4j, 5+6j])
print(np.abs(z))
print(np.angle(z))
print(np.conj(z))
print(np.real(z))
print(np.imag(z))

signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 128))
spectrum = np.fft.fft(signal)
freqs = np.fft.fftfreq(128, d=1/128)
```

## Ship It

Chạy `code/complex_numbers.py` để tạo ra `outputs/skill-complex-arithmetic.md`.

## Exercises

1. **Tính số phức bằng tay.** Tính (2 + 3i) * (4 - i) rồi kiểm chứng lại bằng code. Sau đó tính (5 + 2i) / (1 - 3i). Vẽ cả hai kết quả lên mặt phẳng phức và kiểm tra xem phép nhân đã xoay và scale số phức đầu tiên như thế nào.

2. **Chuỗi rotation.** Bắt đầu từ điểm (1, 0). Nhân với e^(i*pi/6) mười hai lần. Kiểm chứng rằng bạn quay lại điểm (1, 0) sau đúng 12 phép nhân. In ra tọa độ ở từng bước và xác nhận chúng vẽ nên một hình 12 cạnh đều (regular 12-gon).

3. **DFT của một tín hiệu đã biết.** Tạo một tín hiệu là tổng của sin(2*pi*3*t) và 0.5*sin(2*pi*7*t), lấy mẫu tại 32 điểm. Chạy hàm DFT của bạn. Kiểm chứng rằng phổ magnitude (magnitude spectrum) có đỉnh tại tần số 3 và 7, với đỉnh tại tần số 7 có chiều cao bằng một nửa đỉnh tại tần số 3.

4. **Trực quan hóa roots of unity.** Tính 8th roots of unity. Kiểm chứng rằng tổng của chúng bằng 0. Kiểm chứng rằng nhân bất kỳ root nào với primitive root e^(2*pi*i/8) sẽ cho ra root tiếp theo.

5. **Sự tương đương với rotation matrix.** Với 10 góc ngẫu nhiên và 10 điểm ngẫu nhiên, kiểm chứng rằng phép nhân số phức cho ra kết quả giống hệt phép nhân matrix-vector với rotation matrix 2x2. In ra sai số số học (numerical difference) lớn nhất.

## Key Terms

| Term | What it means |
|------|---------------|
| Complex number | Một số dạng a + bi, trong đó a là phần thực, b là phần ảo, và i^2 = -1 |
| Imaginary unit | Số i, được định nghĩa bởi i^2 = -1. Không "tưởng tượng" theo nghĩa triết học, nó là một toán tử xoay (rotation operator) |
| Complex plane | Mặt phẳng 2D trong đó trục x là trục thực và trục y là trục ảo. Còn gọi là Argand plane |
| Magnitude (modulus) | Khoảng cách từ gốc tọa độ: sqrt(a^2 + b^2). Ký hiệu là \|z\| |
| Phase (argument) | Góc tính từ trục thực dương: atan2(b, a). Ký hiệu là arg(z) |
| Conjugate | Ảnh phản chiếu qua trục thực: conjugate của a + bi là a - bi |
| Polar form | Biểu diễn z dưới dạng r * e^(i*theta) thay vì a + bi. Giúp phép nhân trở nên đơn giản |
| Euler's formula | e^(i*theta) = cos(theta) + i*sin(theta). Kết nối complex exponential với lượng giác |
| Phasor | Một số phức đang quay e^(i*omega*t) đại diện cho một tín hiệu sinusoidal |
| Roots of unity | N số phức e^(2*pi*i*k/N) với k = 0 đến N-1. N điểm cách đều nhau trên đường tròn đơn vị |
| DFT | Discrete Fourier Transform. Phân rã một tín hiệu thành các thành phần sinusoidal phức bằng roots of unity |
| RoPE | Rotary Position Embedding. Dùng phép nhân số phức để mã hóa vị trí tương đối trong attention của transformer |

## Further Reading

- [Visual Introduction to Euler's Formula](https://betterexplained.com/articles/intuitive-understanding-of-eulers-formula/) - xây dựng trực giác hình học mà không cần quá nhiều ký hiệu phức tạp
- [Su et al.: RoFormer (2021)](https://arxiv.org/abs/2104.09864) - paper giới thiệu Rotary Position Embedding dùng complex rotation
- [Vaswani et al.: Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) - paper Transformer gốc với sinusoidal positional encoding
- [3Blue1Brown: Euler's formula with introductory group theory](https://www.youtube.com/watch?v=mvmuCPvRoWQ) - giải thích trực quan tại sao e^(i*pi) = -1
- [Needham: Visual Complex Analysis](https://global.oup.com/academic/product/visual-complex-analysis-9780198534464) - cuốn sách trình bày số phức bằng hình ảnh hay nhất, đầy ắp trực giác hình học
- [Strang: Introduction to Linear Algebra, Ch. 10](https://math.mit.edu/~gs/linearalgebra/) - số phức trong bối cảnh linear algebra và eigenvalue
