# Music Generation (Tạo nhạc) - MusicGen, Stable Audio, Suno, và cơn địa chấn về bản quyền

> Bức tranh music generation năm 2026: Suno v5 và Udio v4 thống trị mảng thương mại; MusicGen, Stable Audio Open, và ACE-Step dẫn đầu mảng open-source. Bài toán kỹ thuật gần như đã được giải quyết. Bài toán pháp lý (Warner Music dàn xếp 500 triệu USD, UMG cũng dàn xếp) đã định hình lại toàn bộ lĩnh vực này trong giai đoạn 2025-2026.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 6 · 02 (Spectrograms), Phase 4 · 10 (Diffusion Models)
**Thời gian:** ~75 phút

## Bài toán

Chuyển văn bản thành một đoạn nhạc dài từ 30 giây đến 4 phút, có lời, có giọng hát, và có cấu trúc. Bài toán này chia làm ba bài toán con:

1. **Sinh nhạc không lời (instrumental generation).** Văn bản kiểu "lo-fi hip-hop drums with warm keys" (nhịp trống lo-fi hip-hop với tiếng keyboard ấm áp) được chuyển thành audio. Các model tiêu biểu: MusicGen, Stable Audio, AudioLDM.
2. **Sinh bài hát hoàn chỉnh (có giọng hát + lời).** Ví dụ "Country song about rainy Texas nights" (bài hát nhạc đồng quê về những đêm mưa ở Texas) được chuyển thành một bài hát đầy đủ. Các model tiêu biểu: Suno, Udio, YuE, ACE-Step.
3. **Có điều kiện / có thể điều khiển (conditional / controllable).** Kéo dài một đoạn nhạc có sẵn, sinh lại một đoạn cầu nối (bridge), đổi thể loại, tách stem, hoặc inpaint. Tính năng inpainting kết hợp tách stem của Udio chính là tính năng đáng chú ý nhất của năm 2026.

## Khái niệm cốt lõi

![Music generation: token-LM vs diffusion, bản đồ model năm 2026](../assets/music-generation.svg)

### Token LM trên các token neural-codec

**MusicGen** của Meta (2023, giấy phép MIT) và nhiều biến thể phái sinh: điều kiện hóa (condition) trên embedding của văn bản/giai điệu, dự đoán các token EnCodec theo kiểu autoregressive (32 kHz, 4 codebook), rồi decode bằng EnCodec. Số tham số từ 300 triệu đến 3.3 tỷ. Đây là baseline mạnh, nhưng gặp khó khăn khi vượt quá 30 giây.

**ACE-Step** (open-source, bản 4B XL phát hành tháng 4 năm 2026) mở rộng hướng tiếp cận này để sinh cả bài hát đầy đủ có điều kiện hóa theo lời (lyric-conditioned). Đây là thứ gần nhất mà cộng đồng open-source có được so với Suno.

### Diffusion trên mel-spectrogram hoặc latent

**Stable Audio (2023)** và **Stable Audio Open (2024)**: latent diffusion trên audio đã được nén. Model này làm rất tốt với các đoạn loop, thiết kế âm thanh (sound design), và các texture ambient. Nhưng không tốt lắm với các bài hát có cấu trúc đầy đủ.

**AudioLDM / AudioLDM2**: chuyển văn bản thành audio theo kiểu latent diffusion tương tự text-to-image (T2I), được tổng quát hóa cho cả nhạc, hiệu ứng âm thanh, và giọng nói.

### Hybrid (dùng trong sản phẩm thương mại) - Suno, Udio, Lyria

Trọng số mô hình đóng (closed weights). Nhiều khả năng là kết hợp AR codec LM với vocoder dựa trên diffusion, cùng các "head" chuyên biệt cho giọng hát / trống / giai điệu. Suno v5 (2026) là model dẫn đầu về chất lượng với điểm ELO 1293. Udio v4 bổ sung tính năng inpainting và tách stem (tải riêng bass, trống, giọng hát).

### Đánh giá (Evaluation)

- **FAD (Fréchet Audio Distance).** Khoảng cách ở mức embedding giữa phân phối audio sinh ra và audio thật, dùng đặc trưng (feature) từ VGGish hoặc PANNs. Càng thấp càng tốt. MusicGen small đạt 4.5 FAD trên MusicCaps; SOTA khoảng 3.0.
- **Tính nhạc tính (musicality, mang tính chủ quan).** Đánh giá dựa trên sở thích của con người. Suno v5 dẫn đầu với ELO 1293.
- **Độ khớp giữa văn bản và audio (text-audio alignment).** Đo bằng điểm CLAP giữa prompt và output.
- **Các lỗi về nhạc tính.** Chuyển đoạn lệch nhịp (off-beat), giai điệu vocal bị trôi (drift), mất cấu trúc khi vượt quá 30 giây.

## Bản đồ model năm 2026

| Model | Số tham số | Độ dài | Giọng hát | Giấy phép |
|-------|--------|--------|--------|---------|
| MusicGen-large | 3.3B | 30 s | không | MIT |
| Stable Audio Open | 1.2B | 47 s | không | Stability non-commercial |
| ACE-Step XL (tháng 4/2026) | 4B | &gt; 2 phút | có | Apache-2.0 |
| YuE | 7B | &gt; 2 phút | có, đa ngôn ngữ | Apache-2.0 |
| Suno v5 (closed) | ? | 4 phút | có, ELO 1293 | thương mại |
| Udio v4 (closed) | ? | 4 phút | có + stems | thương mại |
| Google Lyria 3 (closed) | ? | thời gian thực | có | thương mại |
| MiniMax Music 2.5 | ? | 4 phút | có | commercial API |

## Bối cảnh pháp lý (2025-2026)

- **Vụ dàn xếp Warner Music và Suno.** 500 triệu USD. WMG hiện có quyền giám sát về AI-likeness (khả năng bắt chước giọng/phong cách nghệ sĩ bằng AI), quyền âm nhạc, và các bản nhạc do người dùng tạo trên Suno. Có vụ dàn xếp tương tự giữa UMG và Udio.
- **EU AI Act** và **California SB 942**: nhạc do AI sinh ra bắt buộc phải được công bố rõ ràng (disclosed).
- **Riffusion / MusicGen** dùng giấy phép MIT nên không vướng gánh nặng tuân thủ pháp lý, nhưng cũng không có giọng hát dùng cho mục đích thương mại.

Các mẫu hình (pattern) an toàn để triển khai:

1. Chỉ sinh nhạc không lời (instrumental) bằng MusicGen, Stable Audio Open, các output theo giấy phép MIT/CC0.
2. Dùng các API thương mại (Suno, Udio, ElevenLabs Music) với giấy phép cho từng lần sinh (per-generation license).
3. Huấn luyện trên kho nhạc do mình sở hữu hoặc đã được cấp phép (hầu hết doanh nghiệp cuối cùng đều chọn hướng này).
4. Gắn watermark và metadata cho các bản nhạc được sinh ra.

## Thực hành xây dựng

### Bước 1: sinh nhạc bằng MusicGen

```python
from audiocraft.models import MusicGen
import torchaudio

model = MusicGen.get_pretrained("facebook/musicgen-small")
model.set_generation_params(duration=10)
wav = model.generate(["upbeat synthwave with driving drums, 128 BPM"])
torchaudio.save("out.wav", wav[0].cpu(), 32000)
```

Có ba kích cỡ: `small` (300 triệu tham số, nhanh), `medium` (1.5 tỷ), `large` (3.3 tỷ). `small` là đủ để kiểm tra xem "ý tưởng có ổn hay không".

### Bước 2: điều kiện hóa theo giai điệu (melody conditioning)

```python
melody, sr = torchaudio.load("humming.wav")
wav = model.generate_with_chroma(
    ["jazz piano cover"],
    melody.squeeze(),
    sr,
)
```

MusicGen-melody nhận đầu vào là một chromagram và giữ nguyên giai điệu trong khi đổi âm sắc (timbre). Hữu ích cho các yêu cầu kiểu "cho tôi giai điệu này dưới dạng một string quartet (tứ tấu đàn dây)".

### Bước 3: đánh giá bằng FAD

```python
from frechet_audio_distance import FrechetAudioDistance
fad = FrechetAudioDistance()

fad.get_fad_score("generated_folder/", "reference_folder/")
```

Tính khoảng cách dựa trên embedding VGGish. Hữu ích cho các bài kiểm tra hồi quy (regression test) ở mức thể loại; không thể thay thế được việc con người trực tiếp nghe.

### Bước 4: bổ sung vào quy trình LLM-music

Kết hợp với các ý tưởng từ Bài 7-8:

```python
prompt = "Write a 30-second jazz loop. Describe the drums, bass, and piano voicing."
description = llm.complete(prompt)
music = musicgen.generate([description], duration=30)
```

## Ứng dụng thực tế

| Mục tiêu | Stack công nghệ |
|------|-------|
| Thiết kế âm thanh không lời | Stable Audio Open |
| Nhạc game / nhạc thích ứng (adaptive) | Google Lyria RealTime (closed) |
| Bài hát đầy đủ có giọng hát (thương mại) | Suno v5 hoặc Udio v4 với giấy phép rõ ràng |
| Bài hát đầy đủ có giọng hát (open-source) | ACE-Step XL hoặc YuE |
| Nhạc hiệu quảng cáo ngắn | MusicGen điều kiện hóa theo giai điệu từ một đoạn hát nhép (hum) tham chiếu |
| Nhạc nền cho video âm nhạc | MusicGen kết hợp Stable Video Diffusion |

## Những cạm bẫy vẫn còn tồn tại trong năm 2026

- **Prompt "rửa" bản quyền (copyright-laundering).** Ví dụ "Song in the style of Taylor Swift" (bài hát theo phong cách Taylor Swift), các model thương mại Suno/Udio hiện đã lọc được các prompt kiểu này, nhưng các model open-source thì chưa. Hãy tự xây danh sách lọc riêng.
- **Lặp lại / trôi (drift) khi vượt quá 30 giây.** Các model AR có xu hướng bị lặp vòng. Hãy crossfade (chuyển tiếp mượt) nhiều lần sinh với nhau, hoặc dùng ACE-Step để có tính mạch lạc về cấu trúc tốt hơn.
- **Trôi nhịp độ (tempo drift).** Các model có xu hướng lệch khỏi BPM đã cho. Hãy gắn tag BPM trong prompt và lọc hậu kỳ (post-filter) bằng hàm `beat_track` của librosa.
- **Độ rõ ràng của giọng hát (vocal intelligibility).** Suno làm rất tốt; các model open-source thường bị nhòe lời (mushy). Nếu lời bài hát quan trọng, hãy dùng API thương mại hoặc fine-tune riêng.
- **Output mono.** Các model open-source thường sinh ra âm thanh mono hoặc "giả stereo" (fake-stereo). Hãy nâng cấp bằng một kỹ thuật tái tạo stereo đúng nghĩa (ezst, stereo diffusion của Cartesia).

## Triển khai (Ship It)

Lưu lại dưới dạng `outputs/skill-music-designer.md`. Chọn model, chiến lược cấp phép, kế hoạch về độ dài / cấu trúc, và metadata công bố (disclosure metadata) cho một hệ thống music-gen được triển khai thực tế.

## Bài tập

1. **Dễ.** Chạy `code/main.py`. Chương trình này sinh ra một tiến trình hợp âm (chord progression) "mang tính sinh tạo" cùng một mẫu trống (drum pattern) dưới dạng ký tự ASCII, giống như một phiên bản hoạt hình đơn giản của music-gen. Nếu muốn, bạn có thể phát lại nó bằng bất kỳ bộ render MIDI nào.
2. **Trung bình.** Cài `audiocraft`, sinh các đoạn nhạc 10 giây trên 4 prompt thể loại khác nhau bằng MusicGen-small, đo FAD so với một bộ tham chiếu theo thể loại tương ứng.
3. **Khó.** Dùng ACE-Step (hoặc MusicGen-melody), sinh ba biến thể của cùng một giai điệu với các prompt âm sắc (timbre) khác nhau. Tính độ tương đồng CLAP với prompt để kiểm chứng độ khớp (alignment).

## Thuật ngữ chính

| Thuật ngữ | Mọi người hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| FAD | Audio FID | Khoảng cách Fréchet giữa các phân phối embedding của audio thật và audio được sinh ra. |
| Chromagram | Giai điệu biểu diễn dưới dạng cao độ | Vector 12 chiều cho mỗi frame; là đầu vào cho melody conditioning. |
| Stems | Các track nhạc cụ riêng | Bass / trống / giọng hát / giai điệu đã được tách riêng dưới dạng file WAV. |
| Inpainting | Sinh lại một đoạn | Che (mask) một khoảng thời gian; model chỉ sinh lại đúng đoạn đó. |
| CLAP | CLIP cho audio-text | Embedding đối lập (contrastive) giữa audio và văn bản; dùng để đánh giá độ khớp text-audio. |
| EnCodec | Codec cho nhạc | Neural codec của Meta được MusicGen sử dụng; 32 kHz, 4 codebook. |

## Đọc thêm

- [Copet et al. (2023). MusicGen](https://arxiv.org/abs/2306.05284) - benchmark autoregressive mở (open).
- [Evans et al. (2024). Stable Audio Open](https://arxiv.org/abs/2407.14358) - lựa chọn mặc định cho sound design.
- [ACE-Step](https://github.com/ace-step/ACE-Step) - model sinh bài hát đầy đủ open-source 4B, tháng 4/2026.
- [Tài liệu nền tảng Suno v5](https://suno.com) - model thương mại dẫn đầu về chất lượng.
- [AudioLDM2](https://arxiv.org/abs/2308.05734) - latent diffusion cho nhạc và hiệu ứng âm thanh.
- [Bài đưa tin về vụ dàn xếp WMG-Suno](https://www.musicbusinessworldwide.com/suno-warner-music-settlement/) - tiền lệ pháp lý tháng 11/2025.
