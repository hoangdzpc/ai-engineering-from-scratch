# Spectrograms, Mel Scale & Audio Features

> Neural network không tiêu hóa tốt raw waveform. Chúng tiêu hóa spectrogram. Và tiêu hóa mel spectrogram còn tốt hơn nữa. Mọi hệ thống ASR, TTS, và audio classifier năm 2026 sống chết nhờ vào lựa chọn tiền xử lý (preprocessing) duy nhất này.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 6 · 01 (Audio Fundamentals)
**Thời gian:** ~45 phút

## The Problem

Lấy một đoạn clip 10 giây, 16 kHz. Đó là 160.000 số thực, đều nằm trong `[-1, 1]`, gần như không hề tương quan với nhãn "dog barking" hay "the word cat". Raw waveform chứa thông tin đó, nhưng ở một dạng mà model không dễ trích xuất ra được. Hai phoneme giống hệt nhau được phát âm cách nhau 100 ms sẽ có các mẫu (samples) thô hoàn toàn khác nhau.

Spectrogram giải quyết vấn đề này. Nó thu gọn phần chi tiết theo thời gian mà nhận thức của con người bỏ qua (những rung động ở cấp micro giây), đồng thời giữ lại cấu trúc mà nhận thức chú ý đến (tần số nào đang mang năng lượng, xét trên các cửa sổ thời gian khoảng 10-25 ms).

Mel spectrogram còn đi xa hơn. Con người cảm nhận cao độ (pitch) theo thang logarit: 100 Hz so với 200 Hz nghe "cách nhau một khoảng giống hệt" như 1000 Hz so với 2000 Hz. Mel scale làm cong trục tần số để khớp với điều này. Spectrogram theo thang mel là feature quan trọng nhất trong speech ML suốt từ năm 2010 đến 2026.

## The Concept

![Waveform to STFT to mel spectrogram to MFCC ladder](../assets/mel-features.svg)

**STFT (Short-Time Fourier Transform).** Cắt waveform thành các frame chồng lấn nhau (điển hình: window 25 ms, hop 10 ms, tức 400 mẫu / 160 mẫu ở 16 kHz). Nhân từng frame với một window function (Hann là mặc định; Hamming có tradeoff hơi khác một chút). FFT từng frame. Xếp chồng các magnitude spectra lại thành một ma trận có shape `(n_frames, n_freq_bins)`. Đó chính là spectrogram của bạn.

**Log-magnitude.** Magnitude thô trải rộng trên 5-6 bậc độ lớn (order of magnitude). Lấy `log(|X| + 1e-6)` hoặc `20 * log10(|X|)` để nén dynamic range lại. Mọi production pipeline đều dùng log-magnitude, chứ không dùng raw magnitude.

**Mel scale.** Tần số `f` tính bằng Hz được ánh xạ sang mel `m` theo công thức `m = 2595 * log10(1 + f / 700)`. Ánh xạ này gần như tuyến tính ở dưới 1 kHz và gần như logarit ở trên đó. 80 mel bin bao phủ 0-8 kHz là input chuẩn cho ASR.

**Mel filterbank.** Một tập hợp các filter hình tam giác, đặt cách đều nhau trên thang mel. Mỗi filter là một tổng có trọng số của các FFT bin lân cận. Nhân magnitude của STFT với ma trận filterbank cho ra mel spectrogram chỉ trong một phép matmul.

**Log-mel spectrogram.** `log(mel_spec + 1e-10)`. Input của Whisper. Input của Parakeet. Input của SeamlessM4T. Frontend âm thanh phổ quát của năm 2026.

**MFCCs.** Lấy log-mel spectrogram, áp dụng DCT (type II), giữ lại 13 hệ số đầu tiên. Việc này giúp decorrelate các feature và nén thêm nữa. Đây từng là feature thống trị cho đến khoảng năm 2015, khi CNN/Transformer chạy trực tiếp trên raw log-mel bắt kịp. Vẫn còn được dùng trong speaker recognition (x-vectors, ECAPA).

**Đánh đổi về độ phân giải.** FFT càng lớn thì độ phân giải tần số càng tốt nhưng độ phân giải thời gian càng kém. 25 ms / 10 ms là mặc định cho audio ML; 50 ms / 12.5 ms cho âm nhạc; 5 ms / 2 ms cho việc phát hiện các hiện tượng nhất thời (transient, ví dụ tiếng trống, âm bật hơi plosive).

```figure
spectrogram-window
```

## Build It

### Step 1: frame the waveform

```python
def frame(signal, frame_len, hop):
    n = 1 + (len(signal) - frame_len) // hop
    return [signal[i * hop : i * hop + frame_len] for i in range(n)]
```

Một clip 10 giây, 16 kHz với `frame_len=400, hop=160` cho ra 998 frame.

### Step 2: Hann window

```python
import math

def hann(N):
    return [0.5 * (1 - math.cos(2 * math.pi * n / (N - 1))) for n in range(N)]
```

Nhân theo từng phần tử (element-wise) trước khi FFT. Việc này loại bỏ hiện tượng rò rỉ phổ (spectral leakage) gây ra bởi việc cắt frame tại các điểm đầu/cuối khác không.

### Step 3: STFT magnitude

```python
def stft_magnitude(signal, frame_len=400, hop=160):
    win = hann(frame_len)
    frames = frame(signal, frame_len, hop)
    return [magnitudes(dft([w * s for w, s in zip(win, f)])) for f in frames]
```

Trong production người ta dùng `torch.stft` hoặc `librosa.stft` (dựa trên FFT, đã vector hóa). Vòng lặp ở đây chỉ mang tính minh họa; nó chạy trên các clip ngắn trong `code/main.py`.

### Step 4: mel filterbank

```python
def hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)

def mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1)

def mel_filterbank(n_mels, n_fft, sr, fmin=0, fmax=None):
    fmax = fmax or sr / 2
    mels = [hz_to_mel(fmin) + (hz_to_mel(fmax) - hz_to_mel(fmin)) * i / (n_mels + 1)
            for i in range(n_mels + 2)]
    hzs = [mel_to_hz(m) for m in mels]
    bins = [int(h * n_fft / sr) for h in hzs]
    fb = [[0.0] * (n_fft // 2 + 1) for _ in range(n_mels)]
    for m in range(n_mels):
        for k in range(bins[m], bins[m + 1]):
            fb[m][k] = (k - bins[m]) / max(1, bins[m + 1] - bins[m])
        for k in range(bins[m + 1], bins[m + 2]):
            fb[m][k] = (bins[m + 2] - k) / max(1, bins[m + 2] - bins[m + 1])
    return fb
```

80 mel bao phủ 0-8 kHz với `n_fft=400` cho ra một ma trận `(80, 201)`. Nhân magnitude STFT có shape `(n_frames, 201)` với ma trận chuyển vị của filterbank để có được mel spectrogram shape `(n_frames, 80)`.

### Step 5: log-mel

```python
def log_mel(mel_spec, eps=1e-10):
    return [[math.log(max(v, eps)) for v in frame] for frame in mel_spec]
```

Các phương án thay thế phổ biến: `librosa.power_to_db` (đơn vị dB, chuẩn hóa theo reference), `10 * log10(power + eps)`. Whisper dùng một quy trình clip + normalize phức tạp hơn (xem hàm `log_mel_spectrogram` của Whisper).

### Step 6: MFCCs

```python
def dct_ii(x, n_coeffs):
    N = len(x)
    return [
        sum(x[n] * math.cos(math.pi * k * (2 * n + 1) / (2 * N)) for n in range(N))
        for k in range(n_coeffs)
    ]
```

Áp dụng DCT lên từng frame log-mel, giữ lại 13 hệ số đầu tiên. Đó chính là ma trận MFCC của bạn. Hệ số đầu tiên thường bị loại bỏ (nó mã hóa năng lượng tổng thể).

## Use It

Stack năm 2026:

| Task | Features |
|------|----------|
| ASR (Whisper, Parakeet, SeamlessM4T) | 80 log-mel, hop 10 ms, window 25 ms |
| TTS acoustic model (VITS, F5-TTS, Kokoro) | 80 mel, hop 5-12 ms để kiểm soát thời gian tinh vi hơn |
| Audio classification (AST, PANNs, BEATs) | 128 log-mel, hop 10 ms |
| Speaker embedding (ECAPA-TDNN, WavLM) | 80 log-mel hoặc raw-waveform SSL |
| Music (MusicGen, Stable Audio 2) | EnCodec discrete tokens (không dùng mel) |
| Keyword spotting | 40 MFCC cho thiết bị nhỏ (tiny devices) |

Quy tắc chung: **nếu bạn không làm việc với âm nhạc, hãy bắt đầu với 80 log-mel.** Gánh nặng chứng minh (burden of proof) thuộc về bất kỳ ai muốn đi chệch khỏi lựa chọn này.

## Pitfalls that still ship in 2026

- **Mel count mismatch (lệch số lượng mel).** Train với 80 mel, inference với 128 mel. Đây là một lỗi thầm lặng. Hãy log lại shape của feature ở cả hai đầu.
- **Sample-rate mismatch ở upstream.** Mel tính ở 22.05 kHz trông khác hẳn mel tính ở 16 kHz. Hãy sửa sample rate *trước khi* trích xuất feature.
- **dB vs log.** Whisper cần log-mel, không phải dB-mel. Một số HF pipeline có thể tự động phát hiện; nhưng code tự viết của bạn thì không.
- **Trôi dạt chuẩn hóa (normalization drift).** Chuẩn hóa theo từng utterance lúc training, chuẩn hóa toàn cục lúc inference. Đây là một bug production có thể khiến WER tăng gấp đôi.
- **Rò rỉ do padding.** Việc zero-padding ở cuối một clip tạo ra phổ phẳng (flat spectrum) ở các frame cuối. Hãy pad đối xứng hoặc replicate.

## Ship It

Lưu lại thành `outputs/skill-feature-extractor.md`. Skill này sẽ chọn loại feature, số lượng mel, frame/hop, và cách chuẩn hóa cho một model target cho trước.

## Exercises

1. **Dễ.** Chạy `code/main.py`. Nó tổng hợp một chirp (tần số quét từ 200 → 4000 Hz) và in ra mel bin có argmax cho mỗi frame. Vẽ đồ thị (tùy chọn) và xác nhận nó khớp với dải quét (sweep).
2. **Trung bình.** Chạy lại với `n_mels` trong tập `{40, 80, 128}` và `frame_len` trong tập `{200, 400, 800}`. Đo băng thông của đỉnh sắc nét (sharp-peak bandwidth) theo trục thời gian. Tổ hợp nào phân giải chirp tốt nhất?
3. **Khó.** Hiện thực `power_to_db` và so sánh độ chính xác ASR của một CNN classifier nhỏ trên AudioMNIST bằng (a) raw log-mel, (b) dB-mel với `ref=max`, (c) MFCC-13 + delta + delta-delta. Báo cáo độ chính xác top-1.

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| Frame | Một lát cắt | Đoạn waveform 25 ms được đưa vào một FFT. |
| Hop | Bước nhảy (stride) | Số mẫu giữa các frame liên tiếp; 10 ms là mặc định cho ASR. |
| Window | Kiểu Hann/Hamming | Hệ số nhân theo điểm, làm giảm dần biên độ ở hai đầu frame về 0. |
| STFT | Bộ tạo spectrogram | FFT được framing + windowing; cho ra ma trận thời gian × tần số. |
| Mel | Tần số bị bóp méo | Thang cảm nhận theo log; `m = 2595·log10(1 + f/700)`. |
| Filterbank | Ma trận đó | Các filter hình tam giác chiếu STFT lên các mel bin. |
| Log-mel | Input của Whisper | `log(mel_spec + eps)`; đã trở thành chuẩn vào năm 2026. |
| MFCC | Feature kiểu cũ | DCT của log-mel; 13 hệ số, đã decorrelate. |

## Further Reading

- [Davis, Mermelstein (1980). Comparison of parametric representations for monosyllabic word recognition](https://ieeexplore.ieee.org/document/1163420) - bài báo gốc về MFCC.
- [Stevens, Volkmann, Newman (1937). A Scale for the Measurement of the Psychological Magnitude Pitch](https://pubs.aip.org/asa/jasa/article-abstract/8/3/185/735757/) - bài báo gốc về mel scale.
- [OpenAI — Whisper source, log_mel_spectrogram](https://github.com/openai/whisper/blob/main/whisper/audio.py) - đọc bản hiện thực tham chiếu.
- [librosa feature extraction docs](https://librosa.org/doc/main/feature.html) - tài liệu tham khảo cho `mfcc`, `melspectrogram`, và hop/window.
- [NVIDIA NeMo — audio preprocessing](https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/main/asr/asr_all.html#featurizers) - pipeline quy mô production cho các model Parakeet + Canary.
