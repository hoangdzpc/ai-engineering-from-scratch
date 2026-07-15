# Audio Fundamentals, Waveform, Sampling, Fourier Transform

> Waveform là tín hiệu thô. Spectrogram là biểu diễn (representation) của nó. Mel feature là dạng thân thiện với ML. Mọi pipeline ASR và TTS hiện đại đều đi qua bậc thang này, và nấc thang đầu tiên là hiểu về sampling và Fourier.

**Loại:** Learn
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 1 · 06 (Vectors & Matrices), Phase 1 · 14 (Probability Distributions)
**Thời lượng:** ~45 phút

## Vấn Đề

Một microphone tạo ra tín hiệu áp suất theo thời gian (pressure-vs-time). Neural net của bạn thì tiêu thụ tensor. Giữa hai thứ đó là một chồng quy ước (convention), và khi vi phạm chúng sẽ tạo ra những bug âm thầm: model vẫn train bình thường nhưng WER tăng gấp đôi, hoặc TTS xuất ra tiếng hiss, hoặc một hệ thống voice cloning học thuộc microphone thay vì học giọng người nói.

Mọi bug trong hệ thống speech đều quy về một trong ba câu hỏi sau:

1. Dữ liệu được ghi ở sample rate nào, và model kỳ vọng sample rate nào?
2. Tín hiệu có bị aliased hay không?
3. Bạn đang thao tác trên raw sample hay trên một biểu diễn tần số (frequency representation)?

Trả lời đúng ba câu này thì phần còn lại của Phase 6 sẽ dễ xử lý. Trả lời sai thì kể cả Whisper-Large-v4 cũng cho ra kết quả rác.

## Khái Niệm

![Waveform, sampling, DFT, và các frequency bin được minh họa](../assets/audio-fundamentals.svg)

**Waveform.** Một mảng số thực một chiều nằm trong `[-1.0, 1.0]`. Được đánh chỉ số theo số thứ tự sample. Để chuyển sang giây, chia cho sample rate: `t = n / sr`. Một clip 10 giây ở 16 kHz là một mảng gồm 160.000 số thực.

**Sampling rate (sr).** Số sample trên mỗi giây. Các mức phổ biến năm 2026:

| Rate | Ứng dụng |
|------|-----|
| 8 kHz | Telephony, VOIP đời cũ. Nyquist ở 4 kHz làm mất phụ âm. Tránh dùng cho ASR. |
| 16 kHz | Chuẩn của ASR. Whisper, Parakeet, SeamlessM4T v2 đều nhận đầu vào 16 kHz. |
| 22.05 kHz | Huấn luyện TTS vocoder cho các model đời cũ. |
| 24 kHz | TTS hiện đại (Kokoro, F5-TTS, xTTS v2). |
| 44.1 kHz | Audio CD, nhạc. |
| 48 kHz | Phim, audio chuyên nghiệp, TTS chất lượng cao (VALL-E 2, NaturalSpeech 3). |

**Nyquist-Shannon.** Một sample rate `sr` chỉ có thể biểu diễn không mơ hồ các tần số lên đến `sr/2`. Ngưỡng `sr/2` này gọi là *tần số Nyquist*. Năng lượng vượt quá Nyquist sẽ bị *aliased*, tức bị gập ngược xuống các tần số thấp hơn, làm hỏng tín hiệu. Luôn low-pass filter trước khi downsample.

**Bit depth.** PCM 16-bit (int16 có dấu, tầm giá trị ±32.767) là định dạng trao đổi phổ biến nhất. 24-bit dùng cho nhạc, float32 dùng cho DSP nội bộ. Các thư viện như `soundfile` đọc int16 nhưng xuất ra mảng float32 trong khoảng `[-1, 1]`.

**Fourier Transform.** Bất kỳ tín hiệu hữu hạn nào cũng là tổng của các sóng sin (sinusoid) ở nhiều tần số khác nhau. Discrete Fourier Transform (DFT) tính, với `N` sample đầu vào, `N` hệ số phức, mỗi hệ số ứng với một frequency bin. `bin k` tương ứng với tần số `k · sr / N` Hz. Magnitude là biên độ tại tần số đó, angle là pha (phase).

**FFT.** Fast Fourier Transform: thuật toán `O(N log N)` để tính DFT khi `N` là lũy thừa của 2. Mọi thư viện audio đều dùng FFT bên dưới. Một FFT 1024 sample ở 16 kHz cho ra 512 frequency bin hữu ích, trải từ 0 đến 8 kHz với độ phân giải 15,6 Hz.

**Framing + window.** Chúng ta không FFT toàn bộ clip một lần. Ta cắt nó thành các *frame* chồng lấp nhau (thường 25 ms, hop 10 ms), nhân mỗi frame với một window function (Hann, Hamming) để triệt tiêu điểm gián đoạn ở biên, rồi FFT từng frame. Đây chính là Short-Time Fourier Transform (STFT). Lesson 02 sẽ tiếp tục từ đây.

```figure
mel-scale
```

## Xây Dựng

### Bước 1: đọc một clip và vẽ waveform

`code/main.py` chỉ dùng module `wave` của stdlib để demo không phụ thuộc thư viện ngoài. Cho production bạn sẽ dùng `soundfile` hoặc `torchaudio.load` (cả hai đều trả về tuple `(waveform, sr)`):

```python
import soundfile as sf
waveform, sr = sf.read("clip.wav", dtype="float32")  # shape (T,), sr=int
```

### Bước 2: tổng hợp một sóng sin từ nguyên lý cơ bản

```python
import math

def sine(freq_hz, sr, seconds, amp=0.5):
    n = int(sr * seconds)
    return [amp * math.sin(2 * math.pi * freq_hz * i / sr) for i in range(n)]
```

Một sóng sin 440 Hz (nốt A hòa nhạc) ở 16 kHz trong 1 giây là 16.000 số thực. Ghi ra file bằng `wave.open(..., "wb")` dùng mã hóa PCM 16-bit.

### Bước 3: tính DFT bằng tay

```python
def dft(x):
    N = len(x)
    out = []
    for k in range(N):
        re = sum(x[n] * math.cos(-2 * math.pi * k * n / N) for n in range(N))
        im = sum(x[n] * math.sin(-2 * math.pi * k * n / N) for n in range(N))
        out.append((re, im))
    return out
```

`O(N²)`, đủ dùng với `N=256` để xác nhận tính đúng đắn, nhưng vô dụng với audio thực tế. Code thực tế sẽ gọi `numpy.fft.rfft` hoặc `torch.fft.rfft`.

### Bước 4: tìm tần số trội (dominant frequency)

Chỉ số đỉnh magnitude `k_star` tương ứng với tần số `k_star * sr / N`. Chạy trên sóng sin 440 Hz phải cho ra một đỉnh tại bin `440 * N / sr`.

### Bước 5: minh họa aliasing

Sample một sóng sin 7 kHz ở tần số 10 kHz (Nyquist = 5 kHz). Tông 7 kHz vượt quá Nyquist nên bị gập xuống thành `10 − 7 = 3 kHz`. Đỉnh FFT sẽ xuất hiện ở 3 kHz. Đây là demo aliasing kinh điển, và cũng là lý do mọi DAC/ADC đều đi kèm một bộ lọc low-pass dạng brick-wall.

## Sử Dụng

Bộ công cụ bạn thực sự sẽ dùng trong sản xuất năm 2026:

| Tác vụ | Thư viện | Vì sao |
|------|---------|-----|
| Đọc/ghi WAV/FLAC/OGG | `soundfile` (wrapper của libsndfile) | Nhanh nhất, ổn định, trả về float32. |
| Resample | `torchaudio.transforms.Resample` hoặc `librosa.resample` | Đã tích hợp sẵn chống aliasing đúng cách. |
| STFT / Mel | `torchaudio` hoặc `librosa` | Thân thiện với GPU; thuộc hệ sinh thái PyTorch. |
| Streaming thời gian thực | `sounddevice` hoặc `pyaudio` | Binding PortAudio đa nền tảng. |
| Kiểm tra một file | `ffprobe` hoặc `soxi` | CLI, nhanh, báo cáo sr/số kênh/codec. |

Quy tắc quyết định: **khớp sample rate trước khi khớp bất cứ thứ gì khác**. Whisper kỳ vọng đầu vào 16 kHz, mono, float32. Đưa cho nó dữ liệu 44,1 kHz stereo và bạn sẽ nhận ra kết quả rác trông giống hệt một bug của model.

## Triển Khai

Lưu thành `outputs/skill-audio-loader.md`. Skill này giúp bạn kiểm tra xem audio đầu vào có khớp với kỳ vọng của model downstream hay không, và resample đúng cách khi nó không khớp.

## Bài Tập

1. **Dễ.** Tổng hợp một tín hiệu 1 giây trộn 220 Hz + 440 Hz + 880 Hz ở 16 kHz. Chạy DFT. Xác nhận có ba đỉnh tại các bin tương ứng.
2. **Trung bình.** Ghi một file WAV 3 giây giọng nói của bạn ở 48 kHz. Downsample xuống 16 kHz bằng `torchaudio.transforms.Resample` (có chống aliasing), sau đó downsample xuống 16 kHz bằng decimation ngây thơ (lấy mỗi sample thứ ba). FFT cả hai. Aliasing xuất hiện ở đâu?
3. **Khó.** Xây dựng STFT từ đầu chỉ dùng `math` và hàm DFT ở Bước 3. Frame size 400, hop 160, Hann window. Vẽ magnitude bằng `matplotlib.pyplot.imshow`. Đây chính là spectrogram của Lesson 02.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Sample rate | Số sample trên mỗi giây | Tần số (Hz) mà ADC dùng để đo tín hiệu. |
| Nyquist | Tần số tối đa bạn có thể biểu diễn | `sr/2`; năng lượng vượt quá ngưỡng này sẽ aliasing ngược xuống. |
| Bit depth | Độ phân giải của mỗi sample | `int16` = 65.536 mức; `float32` = độ chính xác tương đương 24-bit trong `[-1, 1]`. |
| DFT | Fourier transform cho chuỗi | `N` sample thành `N` hệ số tần số phức. |
| FFT | Phiên bản nhanh của DFT | Thuật toán `O(N log N)` yêu cầu `N` là lũy thừa của 2. |
| Bin | Cột tần số | `k · sr / N` Hz; độ phân giải bằng `sr / N`. |
| STFT | Bản chất bên dưới của spectrogram | FFT được framing và windowing theo thời gian. |
| Aliasing | Những "bóng ma" tần số kỳ lạ | Năng lượng vượt Nyquist bị phản chiếu ngược xuống các bin thấp hơn. |

## Đọc Thêm

- [Shannon (1949). Communication in the Presence of Noise](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), bài báo nền tảng cho sampling theorem.
- [Smith, The Scientist and Engineer's Guide to Digital Signal Processing](https://www.dspguide.com/ch8.htm), giáo trình DSP kinh điển, miễn phí.
- [librosa docs, audio primer](https://librosa.org/doc/latest/tutorial.html), hướng dẫn thực hành kèm code.
- [Heinrich Kuttruff, Room Acoustics (6th ed.)](https://www.routledge.com/Room-Acoustics/Kuttruff/p/book/9781482260434), tài liệu tham khảo lý giải vì sao audio ngoài đời thực không phải một sóng sin sạch sẽ.
- [Steve Eddins, FFT Interpretation notebook](https://blogs.mathworks.com/steve/2020/03/30/fft-spectrum-and-spectral-densities/), giúp hiểu trực quan về frequency bin chỉ trong 10 phút.
