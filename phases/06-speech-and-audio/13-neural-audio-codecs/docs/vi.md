# Neural Audio Codecs, EnCodec, SNAC, Mimi, DAC và sự phân tách Semantic-Acoustic

> Năm 2026, audio generation gần như hoàn toàn dựa trên tokens. EnCodec, SNAC, Mimi và DAC biến các waveform liên tục thành các chuỗi rời rạc mà một transformer có thể dự đoán. Việc tách token thành semantic và acoustic, codebook đầu tiên là semantic, các codebook còn lại là acoustic, là bước chuyển dịch kiến trúc quan trọng nhất kể từ khi Transformer xuất hiện cho audio.

**Loại:** Học
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 6 · 02 (Spectrograms), Phase 10 · 11 (Quantization), Phase 5 · 19 (Subword Tokenization)
**Thời gian:** ~60 phút

## Vấn Đề

Language model chỉ làm việc trên token rời rạc. Trong khi đó, audio lại là tín hiệu liên tục. Nếu bạn muốn xây một model kiểu LLM cho speech / music, chẳng hạn MusicGen, Moshi, Sesame CSM, VibeVoice, Orpheus, trước tiên bạn cần một **neural audio codec**: một encoder đã học để rời rạc hoá audio thành một vocabulary nhỏ gồm các token, cùng một decoder tương ứng để tái tạo lại waveform.

Hai họ codec đã xuất hiện:

1. **Reconstruction-first codecs**, EnCodec, DAC. Tối ưu chất lượng cảm nhận (perceptual quality) của audio. Token ở đây là "acoustic", nghĩa là chúng nắm bắt mọi thứ, bao gồm cả danh tính người nói, âm sắc (timbre), lẫn tiếng ồn nền.
2. **Semantic-first codecs**, Mimi (Kyutai), SpeechTokenizer. Buộc codebook đầu tiên phải mã hoá nội dung ngôn ngữ / ngữ âm (thường bằng cách distill từ WavLM). Các codebook tiếp theo đảm nhiệm phần chi tiết acoustic.

Nhận thức quan trọng của giai đoạn 2024-2026: **một codec chỉ tối ưu reconstruction sẽ cho ra speech mờ nhoè khi bạn thử generate từ text.** LLM chạy trên codec token phải học đồng thời cả cấu trúc ngôn ngữ LẪN cấu trúc acoustic trong cùng một codebook, điều này không scale được. Việc tách riêng hai phần, semantic ở codebook 0, acoustic ở các codebook 1 đến N, chính là điều giúp Moshi và Sesame CSM hoạt động.

## Khái Niệm

![Bốn codec landscape: EnCodec, DAC, SNAC (multi-scale), Mimi (semantic+acoustic)](../assets/codec-comparison.svg)

### Mấu chốt cốt lõi: Residual Vector Quantization (RVQ)

Thay vì dùng một codebook khổng lồ duy nhất (sẽ cần đến hàng triệu code mới đạt chất lượng tốt), mọi audio codec hiện đại đều dùng **RVQ**: một chuỗi các codebook nhỏ nối tiếp nhau. Codebook đầu tiên quantize output của encoder; codebook thứ hai quantize phần residual (phần dư) còn lại; cứ thế tiếp tục. Mỗi codebook có 1024 code. 8 codebook cho ra vocabulary hiệu dụng là 1024^8 = 10^24.

Ở thời điểm inference, decoder sẽ cộng dồn tất cả các code được chọn cho mỗi frame để tái tạo lại audio.

### Bốn codec quan trọng nhất năm 2026

**EnCodec (Meta, 2022).** Codec nền tảng (baseline). Kiến trúc encoder-decoder trên waveform, có bottleneck RVQ. 24 kHz, có thể lên tới 32 codebook, mặc định 4 codebook @ 1.5 kbps. Dùng kiến trúc `1D conv + transformer + 1D conv`. Được MusicGen sử dụng.

**DAC (Descript, 2023).** RVQ với codebook được L2-normalize, dùng periodic activation function, cùng các hàm loss cải tiến. Độ trung thực reconstruction cao nhất trong số các codec mã nguồn mở, đôi lúc không thể phân biệt được với speech gốc khi dùng 12 codebook. 44.1 kHz, full-band.

**SNAC (Hubert Siuzdak, 2024).** Multi-scale RVQ, các codebook thô (coarse) hoạt động ở frame rate thấp hơn các codebook mịn (fine). Về bản chất, nó mô hình hoá audio theo kiểu phân cấp (hierarchical): một bản "phác thảo" thô ở khoảng ~12 Hz cộng với chi tiết ở 50 Hz. Được Orpheus-3B sử dụng vì cấu trúc phân cấp này khớp rất tốt với generation dựa trên LM.

**Mimi (Kyutai, 2024).** Bước ngoặt của năm 2026. Frame rate 12.5 Hz (cực thấp), 8 codebook @ 4.4 kbps. Codebook 0 được **distill từ WavLM**, được huấn luyện để dự đoán các đặc trưng nội dung speech (speech-content features) của WavLM. Các codebook 1-7 là phần residual acoustic. Sự phân tách này chính là nền tảng vận hành của Moshi (Bài 15) và Sesame CSM.

### Frame rate quan trọng đối với language modeling

Frame rate càng thấp thì chuỗi càng ngắn, LM chạy càng nhanh.

| Codec | Frame rate | 1 s = N frames | Phù hợp cho |
|-------|-----------|----------------|---------|
| EnCodec-24k | 75 Hz | 75 | music, audio nói chung |
| DAC-44.1k | 86 Hz | 86 | music chất lượng cao |
| SNAC-24k (coarse) | ~12 Hz | 12 | AR-LM hiệu quả |
| Mimi | 12.5 Hz | 12.5 | streaming speech |

Ở 12.5 Hz, một đoạn nói dài 10 giây chỉ có 125 codec frame, một transformer có thể dễ dàng dự đoán được số lượng này.

### Semantic token và acoustic token

```
frame_t → [semantic_token_t, acoustic_token_0_t, acoustic_token_1_t, ..., acoustic_token_6_t]
```

- **Semantic token (codebook 0 trong Mimi).** Mã hoá nội dung đã nói, gồm phoneme, từ ngữ, ý nghĩa. Được distill từ WavLM thông qua một auxiliary prediction loss.
- **Acoustic token (codebook 1-7).** Mã hoá timbre, danh tính người nói, prosody, tiếng ồn nền, và các chi tiết tinh vi khác.

Một AR LM sẽ dự đoán semantic token trước tiên (dựa trên điều kiện là text), sau đó dự đoán các acoustic token (dựa trên điều kiện là semantic token cộng với speaker reference). Chính cách phân tách này giải thích vì sao TTS hiện đại có thể zero-shot clone giọng nói: semantic model xử lý phần nội dung; acoustic model xử lý phần timbre.

### Chất lượng reconstruction năm 2026 (bit trên giây, bitrate càng thấp càng tốt)

| Codec | Bitrate | PESQ | ViSQOL |
|-------|---------|------|--------|
| Opus-20kbps | 20 kbps | 4.0 | 4.3 |
| EnCodec-6kbps | 6 kbps | 3.2 | 3.8 |
| DAC-6kbps | 6 kbps | 3.5 | 4.0 |
| SNAC-3kbps | 3 kbps | 3.3 | 3.8 |
| Mimi-4.4kbps | 4.4 kbps | 3.1 | 3.7 |

Các codec truyền thống như Opus vẫn thắng xét theo chất lượng cảm nhận trên mỗi bit. Neural codec lại thắng ở khoản **discrete token** (mà Opus không tạo ra được) và **chất lượng khi dùng làm generative model** (những gì LM có thể làm được với các token đó).

## Thực Hành

### Bước 1: encode bằng EnCodec

```python
from encodec import EncodecModel
import torch

model = EncodecModel.encodec_model_24khz()
model.set_target_bandwidth(6.0)  # kbps

wav = torch.randn(1, 1, 24000)
with torch.no_grad():
    encoded = model.encode(wav)
codes, scale = encoded[0]
# codes: (1, n_codebooks, n_frames), dtype=int64
```

`n_codebooks=8` ở mức 6 kbps. Mỗi code nằm trong khoảng 0-1023 (10-bit).

### Bước 2: decode và đo lường reconstruction

```python
with torch.no_grad():
    wav_recon = model.decode([(codes, scale)])

from torchaudio.functional import compute_deltas
import torch.nn.functional as F

mse = F.mse_loss(wav_recon[:, :, :wav.shape[-1]], wav).item()
```

### Bước 3: phân tách semantic-acoustic (kiểu Mimi)

```python
from moshi.models import loaders
mimi = loaders.get_mimi()

with torch.no_grad():
    codes = mimi.encode(wav)  # shape (1, 8, frames@12.5Hz)

semantic = codes[:, 0]
acoustic = codes[:, 1:]
```

Codebook semantic 0 được align với WavLM. Bạn có thể huấn luyện một transformer text-to-semantic, có vocabulary nhỏ hơn nhiều so với việc đi thẳng từ text sang audio. Sau đó, một decoder acoustic-to-waveform riêng biệt sẽ điều kiện hoá theo một speaker reference.

### Bước 4: vì sao AR LM chạy trên codec token lại hiệu quả

Với một đoạn speech dài 10 giây ở frame rate 12.5 Hz của Mimi, dùng 8 codebook:

```
N_tokens = 10 * 12.5 * 8 = 1000 tokens
```

1000 token là một context rất nhỏ đối với một transformer. Một transformer 256M tham số có thể generate 10 giây speech chỉ trong vài mili giây trên một GPU hiện đại.

## Ứng Dụng

Ánh xạ bài toán sang codec phù hợp:

| Bài toán | Codec |
|------|-------|
| Generate music tổng quát | EnCodec-24k |
| Reconstruction chất lượng cao nhất | DAC-44.1k |
| AR LM chạy trên speech (TTS) | SNAC hoặc Mimi |
| Streaming speech full-duplex | Mimi (12.5 Hz) |
| Thư viện sound-effect có điều kiện text | EnCodec + T5 condition |
| Chỉnh sửa audio chi tiết (fine-grained) | DAC + inpainting |

Quy tắc chung: **nếu bạn đang xây generative model, hãy bắt đầu với Mimi hoặc SNAC. Nếu bạn đang xây compression pipeline, hãy dùng Opus.**

## Cạm Bẫy

- **Dùng quá nhiều codebook.** Thêm codebook giúp tăng fidelity tuyến tính, nhưng cũng làm tăng sequence length của LM tuyến tính theo. Nên dừng ở khoảng 8-12 codebook.
- **Frame-rate không khớp nhau.** Huấn luyện LM trên Mimi 12.5 Hz rồi fine-tune trên EnCodec 50 Hz sẽ thất bại một cách âm thầm (không báo lỗi rõ ràng).
- **Giả định mọi codebook đều ngang hàng nhau.** Trong Mimi, codebook 0 mang nội dung; mất nó sẽ phá huỷ độ dễ hiểu (intelligibility) của speech. Trong khi mất codebook 7 thì gần như không đáng chú ý.
- **Chỉ dùng chất lượng reconstruction làm chỉ số duy nhất.** Một codec có thể có reconstruction tốt nhưng lại vô dụng cho generation dựa trên LM nếu cấu trúc semantic của nó kém.

## Đóng Gói

Lưu lại thành `outputs/skill-codec-picker.md`. Chọn ra một codec phù hợp cho một bài toán generative hoặc compression cụ thể.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. File này cài đặt một scalar quantizer cộng residual quantizer đơn giản (toy) và đo lỗi reconstruction khi bạn tăng dần số codebook.
2. **Trung bình.** Cài đặt `encodec` và so sánh 1, 4, 8, 32 codebook trên một đoạn speech giữ lại để test (held-out). Vẽ biểu đồ PESQ hoặc MSE theo bitrate.
3. **Khó.** Load Mimi. Encode một đoạn clip. Thay codebook 0 bằng các số nguyên ngẫu nhiên; rồi decode. Sau đó làm tương tự với codebook 7. So sánh hai kiểu làm hỏng (corruption) này, việc làm hỏng codebook 0 sẽ phá huỷ độ dễ hiểu của speech; còn làm hỏng codebook 7 gần như không thay đổi gì đáng kể.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| RVQ | Residual quantization | Chuỗi các codebook nhỏ nối tiếp nhau; mỗi codebook quantize phần residual của codebook trước. |
| Frame rate | Tốc độ của codec | Số token-frame trên mỗi giây. Càng thấp thì LM càng chạy nhanh. |
| Semantic codebook | Codebook 0 (Mimi) | Codebook được distill từ đặc trưng SSL; mã hoá nội dung. |
| Acoustic codebooks | Tất cả các codebook còn lại | Timbre, prosody, tiếng ồn, chi tiết tinh vi. |
| PESQ / ViSQOL | Chất lượng cảm nhận | Các metric khách quan tương quan với MOS. |
| EnCodec | Codec của Meta | Codec RVQ nền tảng; được MusicGen sử dụng. |
| Mimi | Codec của Kyutai | Frame rate 12.5 Hz; có phân tách semantic-acoustic; là nền tảng của Moshi. |

## Đọc Thêm

- [Défossez et al. (2023). EnCodec](https://arxiv.org/abs/2210.13438), codec RVQ nền tảng.
- [Kumar et al. (2023). Descript Audio Codec (DAC)](https://arxiv.org/abs/2306.06546), độ trung thực cao nhất trong các codec mã nguồn mở.
- [Siuzdak (2024). SNAC](https://arxiv.org/abs/2410.14411), RVQ multi-scale.
- [Kyutai (2024). Mimi codec](https://kyutai.org/codec-explainer), phân tách semantic-acoustic, distillation từ WavLM.
- [Borsos et al. (2023). AudioLM](https://arxiv.org/abs/2209.03143), mô hình hai giai đoạn semantic/acoustic.
- [Zeghidour et al. (2021). SoundStream](https://arxiv.org/abs/2107.03312), codec RVQ streamable nguyên bản đầu tiên.
