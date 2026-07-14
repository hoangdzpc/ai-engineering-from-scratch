# Phép biến đổi Fourier (The Fourier Transform)

> Mọi tín hiệu đều là tổng của các sóng sine. Fourier transform cho bạn biết đó là những sóng nào.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-04, 19 (số phức)
**Time:** ~90 phút

## Learning Objectives

- Tự tay cài đặt DFT và kiểm chứng nó với FFT Cooley-Tukey có độ phức tạp O(N log N)
- Diễn giải các hệ số tần số: trích xuất amplitude, phase, và power spectrum từ một tín hiệu
- Áp dụng convolution theorem để thực hiện convolution thông qua phép nhân FFT
- Kết nối việc phân rã tần số Fourier với positional encoding của transformer và các lớp convolution của CNN

## The Problem

Một bản ghi âm thanh là một chuỗi các phép đo áp suất theo thời gian. Giá cổ phiếu là một chuỗi giá trị theo từng ngày. Một bức ảnh là một lưới cường độ pixel trải theo không gian. Tất cả những dữ liệu này đều nằm trong time domain (hay space domain). Bạn thấy các giá trị thay đổi theo một chỉ số nào đó.

Nhưng nhiều pattern lại vô hình trong time domain. Tín hiệu âm thanh này là một tông thuần (pure tone) hay một hợp âm (chord)? Giá cổ phiếu này có chu kỳ theo tuần không? Bức ảnh này có texture lặp lại không? Đây đều là những câu hỏi về nội dung tần số (frequency content), và time domain lại che giấu mất điều đó.

Fourier transform chuyển đổi dữ liệu từ time domain sang frequency domain. Nó lấy một tín hiệu và phân rã thành các sóng sine ở nhiều tần số khác nhau. Mỗi sóng sine có một amplitude (độ mạnh của nó) và một phase (điểm nó bắt đầu). Fourier transform cho bạn biết cả hai.

Điều này quan trọng với ML vì cách tư duy theo frequency domain xuất hiện ở khắp nơi. Convolutional neural network thực hiện convolution, về bản chất là phép nhân trong frequency domain. Positional encoding của transformer dùng phân rã tần số để biểu diễn vị trí. Các mô hình âm thanh (nhận dạng giọng nói, tạo nhạc) hoạt động trên spectrogram, tức là các biểu diễn tần số của âm thanh. Các mô hình time series tìm kiếm các pattern có tính chu kỳ. Hiểu Fourier transform cho bạn vốn từ vựng để làm việc với tất cả những thứ này.

## The Concept

### Định nghĩa DFT

Cho N mẫu x[0], x[1], ..., x[N-1], Discrete Fourier Transform tạo ra N hệ số tần số X[0], X[1], ..., X[N-1]:

```
X[k] = sum_{n=0}^{N-1} x[n] * e^(-2*pi*i*k*n/N)

for k = 0, 1, ..., N-1
```

Mỗi X[k] là một số phức. Magnitude |X[k]| của nó cho biết amplitude của tần số k. Góc phase angle(X[k]) của nó cho biết độ lệch pha của tần số đó.

Insight cốt lõi: `e^(-2*pi*i*k*n/N)` là một phasor xoay ở tần số k. DFT tính độ tương quan giữa tín hiệu và mỗi tần số trong N tần số cách đều nhau. Nếu tín hiệu chứa năng lượng ở tần số k, độ tương quan sẽ lớn. Nếu không, nó gần bằng 0.

### Ý nghĩa của từng hệ số

**X[0]: thành phần DC.** Đây là tổng của tất cả các mẫu, tỉ lệ thuận với giá trị trung bình. Nó biểu diễn độ lệch hằng số (tần số bằng 0) của tín hiệu.

```
X[0] = sum_{n=0}^{N-1} x[n] * e^0 = sum of all samples
```

**X[k] với 1 <= k <= N/2: các tần số dương.** X[k] biểu diễn tần số k chu kỳ trên N mẫu. k càng lớn thì tần số càng cao (dao động càng nhanh).

**X[N/2]: tần số Nyquist.** Tần số cao nhất mà bạn có thể biểu diễn với N mẫu. Vượt qua ngưỡng này, bạn gặp hiện tượng aliasing, tức là các tần số cao giả dạng thành tần số thấp.

**X[k] với N/2 < k < N: các tần số âm.** Với tín hiệu giá trị thực, X[N-k] = conj(X[k]). Các tần số âm là ảnh gương của các tần số dương. Đó là lý do thông tin hữu ích nằm trong N/2 + 1 hệ số đầu tiên.

### Inverse DFT

Inverse DFT tái tạo lại tín hiệu gốc từ các hệ số tần số của nó:

```
x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * e^(2*pi*i*k*n/N)

for n = 0, 1, ..., N-1
```

Khác biệt duy nhất so với DFT thuận: dấu trong số mũ là dương (thay vì âm), và có thêm hệ số chuẩn hóa 1/N.

Inverse DFT tái tạo hoàn hảo. Không có thông tin nào bị mất. Bạn có thể đi từ time domain sang frequency domain rồi quay lại mà không có sai số nào. DFT là một phép đổi cơ sở (change of basis), nó chỉ biểu diễn lại cùng một thông tin dưới một hệ tọa độ khác.

### FFT: làm cho nó nhanh hơn

DFT như định nghĩa ở trên có độ phức tạp O(N^2): với mỗi hệ số đầu ra trong N hệ số, bạn phải cộng dồn qua N mẫu đầu vào. Với N = 1 triệu, đó là 10^12 phép tính.

Fast Fourier Transform (FFT) tính ra cùng một kết quả với độ phức tạp O(N log N). Với N = 1 triệu, đó là khoảng 20 triệu phép tính thay vì một nghìn tỷ. Đây chính là điều làm cho phân tích tần số trở nên khả thi trong thực tế.

Thuật toán Cooley-Tukey (thuật toán FFT phổ biến nhất) hoạt động theo kiểu chia để trị (divide and conquer):

1. Chia tín hiệu thành các mẫu ở chỉ số chẵn và các mẫu ở chỉ số lẻ.
2. Tính DFT của mỗi nửa một cách đệ quy.
3. Kết hợp hai DFT nửa kích thước lại bằng "twiddle factor" e^(-2*pi*i*k/N).

```
X[k] = E[k] + e^(-2*pi*i*k/N) * O[k]          for k = 0, ..., N/2 - 1
X[k + N/2] = E[k] - e^(-2*pi*i*k/N) * O[k]    for k = 0, ..., N/2 - 1

where E = DFT of even-indexed samples
      O = DFT of odd-indexed samples
```

Tính đối xứng này có nghĩa là mỗi tầng đệ quy chỉ tốn O(N) công việc, và có log2(N) tầng. Tổng cộng: O(N log N).

```mermaid
graph TD
    subgraph "8-point FFT (Cooley-Tukey)"
        X["x[0..7]<br/>8 samples"] -->|"split even/odd"| E["Even: x[0,2,4,6]"]
        X -->|"split even/odd"| O["Odd: x[1,3,5,7]"]
        E -->|"4-pt FFT"| EK["E[0..3]"]
        O -->|"4-pt FFT"| OK["O[0..3]"]
        EK -->|"combine with twiddle factors"| XK["X[0..7]"]
        OK -->|"combine with twiddle factors"| XK
    end
    subgraph "Complexity"
        C1["DFT: O(N^2) = 64 multiplications"]
        C2["FFT: O(N log N) = 24 multiplications"]
    end
```

FFT yêu cầu độ dài tín hiệu phải là lũy thừa của 2. Trong thực tế, tín hiệu được zero-pad thêm cho tới lũy thừa của 2 gần nhất.

### Phân tích phổ (spectral analysis)

**Power spectrum** là |X[k]|^2, tức bình phương magnitude của từng hệ số tần số. Nó cho biết có bao nhiêu năng lượng ở mỗi tần số.

**Phase spectrum** là angle(X[k]), tức độ lệch pha của từng tần số. Với hầu hết các tác vụ phân tích, bạn chỉ cần quan tâm power spectrum và bỏ qua phase.

```
Power at frequency k:  P[k] = |X[k]|^2 = X[k].real^2 + X[k].imag^2
Phase at frequency k:  phi[k] = atan2(X[k].imag, X[k].real)
```

### Độ phân giải tần số

Độ phân giải tần số của DFT phụ thuộc vào số mẫu N và tần số lấy mẫu (sampling rate) fs.

```
Frequency of bin k:      f_k = k * fs / N
Frequency resolution:    delta_f = fs / N
Maximum frequency:       f_max = fs / 2  (Nyquist)
```

Để phân biệt được hai tần số gần nhau, bạn cần nhiều mẫu hơn. Để nắm bắt được tần số cao, bạn cần tần số lấy mẫu cao hơn.

### Convolution theorem

Đây là một trong những kết quả quan trọng nhất của signal processing, và liên quan trực tiếp tới CNN.

**Convolution trong time domain tương đương với phép nhân theo từng điểm (pointwise multiplication) trong frequency domain.**

```
x * h = IFFT(FFT(x) . FFT(h))

where * is convolution and . is element-wise multiplication
```

Vì sao điều này quan trọng:

- Convolution trực tiếp giữa hai tín hiệu độ dài N và M tốn O(N*M) phép tính.
- Convolution dựa trên FFT chỉ tốn O(N log N): biến đổi cả hai, nhân lại, rồi biến đổi ngược.
- Với các kernel lớn, FFT convolution nhanh hơn hẳn.
- Đây chính xác là những gì diễn ra trong các lớp convolution có receptive field lớn.

Lưu ý: DFT tính circular convolution (tín hiệu bị "cuộn vòng"). Với linear convolution (không cuộn vòng), hãy zero-pad cả hai tín hiệu tới độ dài N + M - 1 trước khi tính.

```mermaid
graph LR
    subgraph "Time Domain"
        TA["Signal x[n]"] -->|"convolve (slow: O(NM))"| TC["Output y[n]"]
        TB["Filter h[n]"] -->|"convolve"| TC
    end
    subgraph "Frequency Domain"
        FA["FFT(x)"] -->|"multiply (fast: O(N))"| FC["FFT(x) * FFT(h)"]
        FB["FFT(h)"] -->|"multiply"| FC
        FC -->|"IFFT"| FD["y[n]"]
    end
    TA -.->|"FFT"| FA
    TB -.->|"FFT"| FB
    FD -.->|"same result"| TC
```

### Windowing

DFT giả định rằng tín hiệu có tính tuần hoàn, nó coi N mẫu như một chu kỳ của một tín hiệu lặp lại vô hạn. Nếu tín hiệu không bắt đầu và kết thúc ở cùng một giá trị, điều này tạo ra một điểm gián đoạn (discontinuity) ở biên, và điều đó xuất hiện dưới dạng nội dung tần số cao giả tạo. Hiện tượng này gọi là spectral leakage.

Windowing giảm leakage bằng cách làm thu nhỏ dần (taper) tín hiệu về 0 ở cả hai đầu trước khi tính DFT.

Các loại window phổ biến:

| Window | Shape | Main lobe width | Side lobe level | Use case |
|--------|-------|----------------|-----------------|----------|
| Rectangular | Phẳng (không dùng window) | Hẹp nhất | Cao nhất (-13 dB) | Khi tín hiệu tuần hoàn chính xác trong N mẫu |
| Hann | Raised cosine | Trung bình | Thấp (-31 dB) | Phân tích phổ mục đích chung |
| Hamming | Modified cosine | Trung bình | Thấp hơn (-42 dB) | Xử lý âm thanh, phân tích giọng nói |
| Blackman | Triple cosine | Rộng | Rất thấp (-58 dB) | Khi việc triệt tiêu side lobe là yếu tố quan trọng |

```
Hann window:    w[n] = 0.5 * (1 - cos(2*pi*n / (N-1)))
Hamming window: w[n] = 0.54 - 0.46 * cos(2*pi*n / (N-1))
```

Áp dụng window bằng cách nhân theo từng phần tử (element-wise) với tín hiệu trước khi tính DFT: `X = DFT(x * w)`.

### Các tính chất của DFT

| Property | Time Domain | Frequency Domain |
|----------|-------------|-----------------|
| Linearity | a*x + b*y | a*X + b*Y |
| Time shift | x[n - k] | X[f] * e^(-2*pi*i*f*k/N) |
| Frequency shift | x[n] * e^(2*pi*i*f0*n/N) | X[f - f0] |
| Convolution | x * h | X * H (pointwise) |
| Multiplication | x * h (pointwise) | X * H (circular convolution, scaled by 1/N) |
| Parseval's theorem | sum \|x[n]\|^2 | (1/N) * sum \|X[k]\|^2 |
| Conjugate symmetry (real input) | x[n] real | X[k] = conj(X[N-k]) |

Parseval's theorem nói rằng tổng năng lượng là như nhau ở cả hai domain. Năng lượng được bảo toàn qua phép biến đổi.

### Liên hệ với positional encoding

Transformer nguyên bản dùng sinusoidal positional encoding:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Mỗi cặp chiều (2i, 2i+1) dao động ở một tần số khác nhau. Các tần số được sắp xếp cách đều theo cấp số nhân (geometrically spaced), từ cao (chiều 0,1) tới thấp (các chiều cuối). Điều này cho mỗi vị trí một pattern độc nhất trên toàn bộ dải tần số, tương tự cách các hệ số Fourier xác định một tín hiệu một cách duy nhất.

Các tính chất quan trọng mà cách này mang lại:

- **Tính duy nhất:** Không có hai vị trí nào có cùng encoding.
- **Giá trị bị chặn:** sin và cos luôn nằm trong [-1, 1].
- **Vị trí tương đối:** Encoding của vị trí p+k có thể được biểu diễn dưới dạng một hàm tuyến tính của encoding tại vị trí p. Model có thể học cách attend tới các vị trí tương đối.

### Liên hệ với CNN

Một lớp convolution áp dụng một filter (kernel) đã học vào đầu vào bằng cách trượt nó qua tín hiệu hoặc ảnh. Về mặt toán học, đây chính là phép toán convolution.

Theo convolution theorem, điều này tương đương với:
1. FFT đầu vào
2. FFT kernel
3. Nhân trong frequency domain
4. IFFT kết quả

Các cài đặt CNN tiêu chuẩn dùng convolution trực tiếp (nhanh hơn với các kernel nhỏ 3x3). Nhưng với kernel lớn hoặc global convolution, các cách tiếp cận dựa trên FFT nhanh hơn đáng kể. Một số kiến trúc (như FNet) thay thế hoàn toàn attention bằng FFT, đạt độ chính xác cạnh tranh với độ phức tạp O(N log N) thay vì O(N^2).

### Spectrogram và Short-Time Fourier Transform

Một FFT đơn lẻ cho bạn nội dung tần số của toàn bộ tín hiệu, nhưng không cho biết các tần số đó xuất hiện lúc nào. Một chirp (tín hiệu có tần số tăng dần theo thời gian) và một hợp âm (chord, tất cả các tần số xuất hiện đồng thời) có thể có cùng magnitude spectrum.

Short-Time Fourier Transform (STFT) giải quyết vấn đề này bằng cách tính FFT trên các window chồng lấn (overlapping) của tín hiệu. Kết quả là một spectrogram: một biểu diễn 2D với một trục là thời gian và trục kia là tần số. Cường độ tại mỗi điểm cho biết năng lượng ở tần số đó vào thời điểm đó.

```
STFT procedure:
1. Choose a window size (e.g., 1024 samples)
2. Choose a hop size (e.g., 256 samples -- 75% overlap)
3. For each window position:
   a. Extract the windowed segment
   b. Apply a Hann/Hamming window
   c. Compute FFT
   d. Store the magnitude spectrum as one column of the spectrogram
```

Spectrogram là dạng biểu diễn đầu vào tiêu chuẩn cho các mô hình ML về âm thanh. Các mô hình nhận dạng giọng nói (Whisper, DeepSpeech) hoạt động trên mel-spectrogram, tức spectrogram với tần số được ánh xạ sang thang mel, khớp tốt hơn với cách con người cảm nhận cao độ (pitch).

### Aliasing

Nếu một tín hiệu chứa các tần số cao hơn fs/2 (tần số Nyquist), việc lấy mẫu ở tốc độ fs sẽ tạo ra các bản sao bị aliased. Một tín hiệu 90 Hz lấy mẫu ở 100 Hz trông giống hệt một tín hiệu 10 Hz. Không có cách nào phân biệt chúng chỉ từ các mẫu.

```
Example:
  True signal: 90 Hz sine wave
  Sampling rate: 100 Hz
  Apparent frequency: 100 - 90 = 10 Hz

  The samples from the 90 Hz signal at 100 Hz sampling rate
  are identical to the samples from a 10 Hz signal.
  No amount of math can recover the original 90 Hz.
```

Đó là lý do các bộ chuyển đổi analog-to-digital có tích hợp bộ lọc anti-aliasing để loại bỏ các tần số trên Nyquist trước khi lấy mẫu. Trong ML, aliasing xuất hiện khi downsample feature map mà không lọc thông thấp (low-pass filter) đúng cách, một số kiến trúc giải quyết việc này bằng các lớp anti-aliased pooling.

### Zero-padding không làm tăng độ phân giải

Một hiểu lầm thường gặp: zero-pad một tín hiệu trước khi FFT sẽ cải thiện độ phân giải tần số. Điều đó không đúng. Zero-padding chỉ nội suy (interpolate) giữa các bin tần số hiện có, cho bạn một spectrum trông mượt hơn. Nhưng nó không thể tiết lộ chi tiết tần số vốn không có trong các mẫu gốc.

Độ phân giải tần số thật sự chỉ phụ thuộc vào thời gian quan sát T = N / fs. Để phân biệt hai tần số cách nhau delta_f, bạn cần ít nhất T = 1 / delta_f giây dữ liệu. Không có lượng zero-padding nào thay đổi được giới hạn cơ bản này.

```figure
fourier-synthesis
```

## Build It

### Step 1: DFT from scratch

DFT với độ phức tạp O(N^2) đi thẳng từ định nghĩa.

```python
import math

class Complex:
    ...

def dft(x):
    N = len(x)
    result = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            w = Complex(math.cos(angle), math.sin(angle))
            xn = x[n] if isinstance(x[n], Complex) else Complex(x[n])
            total = total + xn * w
        result.append(total)
    return result
```

### Step 2: Inverse DFT

Cùng cấu trúc, số mũ dương, chia cho N.

```python
def idft(X):
    N = len(X)
    result = []
    for n in range(N):
        total = Complex(0, 0)
        for k in range(N):
            angle = 2 * math.pi * k * n / N
            w = Complex(math.cos(angle), math.sin(angle))
            total = total + X[k] * w
        result.append(Complex(total.real / N, total.imag / N))
    return result
```

### Step 3: FFT (Cooley-Tukey)

FFT đệ quy yêu cầu độ dài là lũy thừa của 2. Chia thành chẵn và lẻ, đệ quy, rồi kết hợp lại bằng twiddle factor.

```python
def fft(x):
    N = len(x)
    if N <= 1:
        return [x[0] if isinstance(x[0], Complex) else Complex(x[0])]
    if N % 2 != 0:
        return dft(x)

    even = fft([x[i] for i in range(0, N, 2)])
    odd = fft([x[i] for i in range(1, N, 2)])

    result = [Complex(0)] * N
    for k in range(N // 2):
        angle = -2 * math.pi * k / N
        twiddle = Complex(math.cos(angle), math.sin(angle))
        t = twiddle * odd[k]
        result[k] = even[k] + t
        result[k + N // 2] = even[k] - t
    return result
```

### Step 4: Spectral analysis helpers

```python
def power_spectrum(X):
    return [xk.real ** 2 + xk.imag ** 2 for xk in X]

def convolve_fft(x, h):
    N = len(x) + len(h) - 1
    padded_N = 1
    while padded_N < N:
        padded_N *= 2

    x_padded = x + [0.0] * (padded_N - len(x))
    h_padded = h + [0.0] * (padded_N - len(h))

    X = fft(x_padded)
    H = fft(h_padded)

    Y = [xk * hk for xk, hk in zip(X, H)]

    y = idft(Y)
    return [y[n].real for n in range(N)]
```

## Use It

Đối với công việc thực tế, hãy dùng FFT của numpy, vốn được hậu thuẫn bởi các thư viện C được tối ưu hóa cao.

```python
import numpy as np

signal = np.sin(2 * np.pi * 5 * np.arange(256) / 256)
spectrum = np.fft.fft(signal)
freqs = np.fft.fftfreq(256, d=1/256)

power = np.abs(spectrum) ** 2

positive_freqs = freqs[:len(freqs)//2]
positive_power = power[:len(power)//2]
```

Để windowing và phân tích phổ nâng cao hơn:

```python
from scipy.signal import windows, stft

window = windows.hann(256)
windowed = signal * window
spectrum = np.fft.fft(windowed)
```

Để convolution:

```python
from scipy.signal import fftconvolve

result = fftconvolve(signal, kernel, mode='full')
```

Để tạo spectrogram:

```python
from scipy.signal import stft

frequencies, times, Zxx = stft(signal, fs=sample_rate, nperseg=256)
spectrogram = np.abs(Zxx) ** 2
```

Ma trận spectrogram có shape (n_frequencies, n_time_frames). Mỗi cột là power spectrum tại một window thời gian. Đây chính là thứ mà các mô hình ML về âm thanh dùng làm đầu vào.

## Ship It

Chạy `code/fourier.py` để sinh ra `outputs/prompt-spectral-analyzer.md`.

## Exercises

1. **Nhận diện pure tone.** Tạo một tín hiệu chỉ gồm một sóng sine ở tần số chưa biết (trong khoảng 1 đến 50 Hz), lấy mẫu ở 128 Hz trong 1 giây. Dùng DFT của bạn để xác định tần số. Kiểm chứng rằng kết quả khớp. Bây giờ thêm nhiễu Gaussian với độ lệch chuẩn 0.5 và lặp lại. Nhiễu ảnh hưởng thế nào tới spectrum?

2. **Kiểm chứng FFT so với DFT.** Sinh một tín hiệu ngẫu nhiên độ dài 64. Tính cả DFT (O(N^2)) và FFT. Kiểm chứng tất cả các hệ số khớp nhau trong khoảng sai số 1e-10. Đo thời gian chạy của cả hai hàm trên các tín hiệu độ dài 256, 512, 1024, và 2048. Vẽ đồ thị tỉ lệ thời gian DFT so với FFT.

3. **Chứng minh convolution theorem bằng ví dụ.** Tạo tín hiệu x = [1, 2, 3, 4, 0, 0, 0, 0] và filter h = [1, 1, 1, 0, 0, 0, 0, 0]. Tính circular convolution của chúng trực tiếp (vòng lặp lồng nhau). Sau đó tính nó qua FFT (biến đổi, nhân, biến đổi ngược). Kiểm chứng kết quả khớp nhau. Bây giờ thực hiện linear convolution bằng cách zero-pad phù hợp.

4. **Ảnh hưởng của windowing.** Tạo một tín hiệu là tổng của hai sóng sine ở 10 Hz và 12 Hz (rất gần nhau). Lấy mẫu ở 128 Hz trong 1 giây. Tính power spectrum không dùng window, dùng Hann window, và dùng Hamming window. Window nào giúp dễ phân biệt hai đỉnh (peak) nhất? Vì sao?

5. **Phân tích positional encoding.** Sinh sinusoidal positional encoding với d_model = 128 và max_pos = 512. Với mỗi cặp vị trí (p1, p2), tính dot product của encoding của chúng. Chứng minh rằng dot product chỉ phụ thuộc vào |p1 - p2|, chứ không phụ thuộc vào vị trí tuyệt đối. Điều gì xảy ra với dot product khi khoảng cách tăng lên?

## Key Terms

| Term | What it means |
|------|---------------|
| DFT (Discrete Fourier Transform) | Chuyển đổi N mẫu trong time domain thành N hệ số trong frequency domain. Mỗi hệ số là độ tương quan với một sinusoid phức ở tần số đó |
| FFT (Fast Fourier Transform) | Thuật toán O(N log N) để tính DFT. Thuật toán Cooley-Tukey chia các chỉ số chẵn/lẻ một cách đệ quy |
| Inverse DFT | Tái tạo tín hiệu trong time domain từ các hệ số tần số. Cùng công thức với DFT nhưng đảo dấu số mũ và có hệ số chuẩn hóa 1/N |
| Frequency bin | Mỗi chỉ số k trong đầu ra DFT biểu diễn tần số k*fs/N Hz. "Bin" là ô tần số rời rạc |
| DC component | X[0], hệ số ở tần số 0. Tỉ lệ thuận với giá trị trung bình của tín hiệu |
| Nyquist frequency | fs/2, tần số cao nhất có thể biểu diễn ở tần số lấy mẫu fs. Các tần số cao hơn sẽ bị alias |
| Power spectrum | \|X[k]\|^2, bình phương magnitude của mỗi hệ số tần số. Cho thấy sự phân bố năng lượng qua các tần số |
| Phase spectrum | angle(X[k]), độ lệch pha của mỗi thành phần tần số. Thường bị bỏ qua trong phân tích |
| Spectral leakage | Nội dung tần số giả tạo gây ra bởi việc coi một tín hiệu không tuần hoàn là tuần hoàn. Được giảm bớt bằng windowing |
| Window function | Một hàm làm thu nhỏ dần (Hann, Hamming, Blackman) áp dụng trước DFT để giảm spectral leakage |
| Twiddle factor | Số mũ phức e^(-2*pi*i*k/N) dùng để kết hợp các sub-DFT trong phép tính butterfly của FFT |
| Convolution theorem | Convolution trong time domain tương đương với phép nhân theo từng điểm trong frequency domain. Nền tảng của signal processing và CNN |
| Circular convolution | Convolution mà tín hiệu bị cuộn vòng. Đây là điều DFT tự nhiên tính ra |
| Linear convolution | Convolution tiêu chuẩn, không cuộn vòng. Đạt được bằng cách zero-pad trước khi DFT |
| Parseval's theorem | Tổng năng lượng được bảo toàn qua Fourier transform. sum \|x[n]\|^2 = (1/N) sum \|X[k]\|^2 |
| Aliasing | Khi các tần số trên Nyquist xuất hiện như các tần số thấp hơn do tần số lấy mẫu không đủ |

## Further Reading

- [Cooley & Tukey: An Algorithm for the Machine Calculation of Complex Fourier Series (1965)](https://www.ams.org/journals/mcom/1965-19-090/S0025-5718-1965-0178586-1/) - bài báo FFT gốc đã thay đổi cả ngành computing
- [3Blue1Brown: But what is the Fourier Transform?](https://www.youtube.com/watch?v=spUNpyF58BY) - phần giới thiệu trực quan hay nhất về Fourier transform
- [Lee-Thorp et al.: FNet: Mixing Tokens with Fourier Transforms (2021)](https://arxiv.org/abs/2105.03824) - thay thế self-attention bằng FFT trong transformer
- [Smith: The Scientist and Engineer's Guide to Digital Signal Processing](http://www.dspguide.com/) - sách giáo khoa miễn phí trực tuyến bàn sâu về FFT, windowing, và phân tích phổ
- [Vaswani et al.: Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) - sinusoidal positional encoding bắt nguồn từ phân rã tần số Fourier
- [Radford et al.: Whisper (2022)](https://arxiv.org/abs/2212.04356) - nhận dạng giọng nói dùng mel-spectrogram làm biểu diễn đầu vào
