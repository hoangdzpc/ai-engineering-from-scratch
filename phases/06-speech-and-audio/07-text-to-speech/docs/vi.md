# Text-to-Speech (TTS), Từ Tacotron đến F5 và Kokoro

> ASR biến speech thành text; TTS biến text thành speech. Stack năm 2026 gồm ba phần: text → tokens, tokens → mel, mel → waveform. Mỗi phần đều có một model mặc định chạy được trên laptop.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 6 · 02 (Spectrograms & Mel), Phase 5 · 09 (Seq2Seq), Phase 7 · 05 (Full Transformer)
**Thời gian:** ~75 phút

## Vấn Đề

Bạn có một chuỗi text: "Please remind me to water the plants at 6 pm." (Nhắc tôi tưới cây lúc 6 giờ chiều.) Bạn cần tạo ra một đoạn audio dài 3 giây nghe tự nhiên, có prosody đúng (ngắt nghỉ, nhấn âm), phát âm từ "plants" với nguyên âm chuẩn, và chạy dưới 300 ms trên CPU để phục vụ một trợ lý giọng nói (voice assistant) thời gian thực. Bạn còn cần đổi giọng nói được, xử lý input code-switch (chuyển đổi qua lại giữa nhiều ngôn ngữ, ví dụ "remind me at 6 pm, daijoubu?"), và không được đọc sai tên riêng.

Các pipeline TTS hiện đại thường có dạng sau:

1. **Text frontend.** Chuẩn hóa text (ngày tháng, số, email), chuyển sang phonemes hoặc subword tokens, dự đoán các đặc trưng prosody.
2. **Acoustic model.** Text → mel spectrogram. Tacotron 2 (2017), FastSpeech 2 (2020), VITS (2021), F5-TTS (2024), Kokoro (2024).
3. **Vocoder.** Mel → waveform. WaveNet (2016), WaveRNN, HiFi-GAN (2020), BigVGAN (2022), neural codec vocoder từ 2024 trở đi.

Đến năm 2026, ranh giới giữa acoustic model và vocoder đã bị làm mờ bởi các model end-to-end dùng diffusion và flow-matching. Nhưng mental model gồm ba phần này vẫn còn hữu ích khi debug.

## Khái Niệm

![Tacotron, FastSpeech, VITS, F5/Kokoro đặt cạnh nhau](../assets/tts.svg)

**Tacotron 2 (2017).** Seq2seq: char-embedding → BiLSTM encoder → location-sensitive attention → autoregressive LSTM decoder sinh ra các mel frame. Chậm (vì autoregressive), giọng đọc bị "rung" khi text dài. Vẫn được trích dẫn như một baseline.

**FastSpeech 2 (2020).** Non-autoregressive. Một duration predictor dự đoán mỗi phoneme chiếm bao nhiêu mel frame. Sinh trong 1 pass, nhanh hơn Tacotron 10 lần. Mất một chút tự nhiên (do alignment đơn điệu, monotonic) nhưng được dùng rộng rãi trong production.

**VITS (2021).** Huấn luyện đồng thời encoder + duration dựa trên flow + vocoder HiFi-GAN theo kiểu end-to-end, dùng variational inference. Chất lượng cao, chỉ một model duy nhất. Là TTS open-source thống trị giai đoạn 2022 đến 2024. Các biến thể: YourTTS (multi-speaker zero-shot), XTTS v2 (2024, Coqui).

**F5-TTS (2024).** Diffusion transformer dựa trên flow matching. Prosody tự nhiên, nhân bản giọng nói (voice cloning) zero-shot chỉ với 5 giây audio tham chiếu. Đứng đầu các bảng xếp hạng TTS open-source năm 2026. 335M tham số.

**Kokoro (2024).** Nhỏ (82M tham số), chạy được trên CPU, là TTS tiếng Anh tốt nhất trong nhóm dùng cho real-time. Chỉ hỗ trợ tiếng Anh với closed-vocabulary, giấy phép Apache-2.0.

**OpenAI TTS-1-HD, ElevenLabs v2.5, Google Chirp-3.** Các sản phẩm thương mại đầu ngành. ElevenLabs v2.5 với emotion tag ("[whispered]", "[laughing]") và character voices đang thống trị mảng sản xuất audiobook năm 2026.

### Sự Tiến Hóa Của Vocoder

| Giai đoạn | Vocoder | Độ trễ (Latency) | Chất lượng |
|-----|---------|---------|---------|
| 2016 | WaveNet | chỉ chạy offline | SOTA tại thời điểm ra mắt |
| 2018 | WaveRNN | ~realtime | tốt |
| 2020 | HiFi-GAN | nhanh gấp 100 lần realtime | gần với giọng người |
| 2022 | BigVGAN | nhanh gấp 50 lần realtime | tổng quát hóa tốt qua nhiều giọng nói/ngôn ngữ |
| 2024 | SNAC, DAC (neural codec) | tích hợp cùng các model AR | discrete token, tiết kiệm bit |

Đến năm 2026, phần lớn các model "TTS" đã chạy end-to-end từ text đến waveform; mel spectrogram chỉ còn là một representation nội bộ.

### Đánh Giá

- **MOS (Mean Opinion Score).** Thang điểm 1 đến 5, thu thập qua crowd-sourcing. Vẫn là tiêu chuẩn vàng; nhưng rất chậm.
- **CMOS (Comparative MOS).** So sánh A-với-B. Khoảng tin cậy chặt hơn trên mỗi lần đánh giá.
- **UTMOS, DNSMOS.** Các mô hình neural dự đoán MOS mà không cần reference. Dùng cho các bảng xếp hạng (leaderboard).
- **CER (Character Error Rate) qua ASR.** Đưa output của TTS qua Whisper, tính CER so với text gốc. Dùng làm proxy cho độ dễ hiểu (intelligibility).
- **SECS (Speaker Embedding Cosine Similarity).** Đo chất lượng voice-cloning.

Số liệu năm 2026 trên tập LibriTTS test-clean:

| Model | UTMOS | CER (qua Whisper) | Kích thước |
|-------|-------|-------------------|------|
| Ground truth | 4.08 | 1.2% | — |
| F5-TTS | 3.95 | 2.1% | 335M |
| XTTS v2 | 3.81 | 3.5% | 470M |
| VITS | 3.62 | 3.1% | 25M |
| Kokoro v0.19 | 3.87 | 1.8% | 82M |
| Parler-TTS Large | 3.76 | 2.8% | 2.3B |

## Thực Hành

### Bước 1: phonemize input

```python
from phonemizer import phonemize
ph = phonemize("Hello world", language="en-us", backend="espeak")
# 'həloʊ wɜːld'
```

Phonemes là cầu nối phổ quát. Tránh đưa raw text thẳng vào bất kỳ model nào có chất lượng thấp hơn VITS.

### Bước 2: chạy Kokoro (lựa chọn CPU mặc định năm 2026)

```python
from kokoro import KPipeline
tts = KPipeline(lang_code="a")  # "a" = tiếng Anh Mỹ
audio, sr = tts("Please remind me to water the plants at 6 pm.", voice="af_bella")
# audio: float32 tensor, sr=24000
```

Chạy offline, chỉ một file duy nhất, 82M tham số.

### Bước 3: chạy F5-TTS với voice cloning

```python
from f5_tts.api import F5TTS
tts = F5TTS()
wav = tts.infer(
    ref_file="my_voice_5s.wav",
    ref_text="The quick brown fox jumps over the lazy dog.",
    gen_text="Please remind me to water the plants.",
)
```

Đưa vào một clip tham chiếu dài 5 giây kèm transcript của nó; F5 sẽ nhân bản (clone) prosody và timbre (âm sắc).

### Bước 4: HiFi-GAN vocoder từ đầu

Quá lớn để đưa hết vào một tutorial script, nhưng hình dạng tổng thể như sau:

```python
class HiFiGAN(nn.Module):
    def __init__(self, mel_channels=80, upsample_rates=[8, 8, 2, 2]):
        super().__init__()
        # 4 khối upsample, tổng cộng 256 lần để đi từ mel-rate lên audio-rate
        ...
    def forward(self, mel):
        return self.blocks(mel)  # -> waveform
```

Huấn luyện: adversarial (discriminator trên các cửa sổ ngắn) + reconstruction loss dựa trên mel-spectrogram + feature-matching loss. Đã trở thành thứ có sẵn, dùng ngay pretrained checkpoint từ repo `hifi-gan` hoặc nvidia-NeMo.

### Bước 5: pipeline hoàn chỉnh (pseudocode)

```python
text = "Please remind me at 6 pm."
phones = phonemize(text)
mel = acoustic_model(phones, speaker=alice)      # [T, 80]
wav = vocoder(mel)                                # [T * 256]
soundfile.write("out.wav", wav, 24000)
```

## Ứng Dụng

Stack năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Trợ lý giọng nói tiếng Anh thời gian thực | Kokoro (CPU) hoặc XTTS v2 (GPU) |
| Voice cloning từ 5 giây tham chiếu | F5-TTS |
| Character voice thương mại | ElevenLabs v2.5 |
| Đọc audiobook | ElevenLabs v2.5 hoặc XTTS v2 kèm fine-tune |
| Ngôn ngữ ít tài nguyên (low-resource) | Huấn luyện VITS trên 5 đến 20 giờ dữ liệu ngôn ngữ đích |
| Cần biểu cảm / emotion tag | ElevenLabs v2.5 hoặc fine-tune StyleTTS 2 |

Dẫn đầu mảng open-source năm 2026: **F5-TTS về chất lượng, Kokoro về hiệu năng**. Đừng chọn Tacotron trừ khi bạn là nhà sử học công nghệ.

## Cạm Bẫy

- **Không có text normalizer.** "Dr. Smith" được đọc là "Doctor" hay "Drive"? "2026" đọc là "twenty twenty six" hay "two zero two six"? Phải chuẩn hóa TRƯỚC khi đưa vào phonemizer.
- **Danh từ riêng OOV (out-of-vocabulary).** "Ghumare" bị đọc thành "ghyu-mair"? Cần có một grapheme-to-phoneme model dự phòng cho các token chưa từng gặp.
- **Clipping.** Output của vocoder hiếm khi bị clip, nhưng lệch tỉ lệ (scaling mismatch) của mel lúc inference có thể vượt quá ±1.0. Luôn `np.clip(wav, -1, 1)`.
- **Lệch sample rate.** Kokoro xuất ra 24 kHz; nếu pipeline downstream của bạn cần 16 kHz thì phải resample, nếu không sẽ bị aliasing.

## Nộp Bài

Lưu thành `outputs/skill-tts-designer.md`. Thiết kế một pipeline TTS cho một giọng nói, độ trễ (latency), và ngôn ngữ mục tiêu cho trước.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Chương trình xây dựng một phoneme dictionary từ một vocab nhỏ, ước lượng duration cho mỗi phoneme, và in ra một "mel" schedule giả lập.
2. **Trung bình.** Cài Kokoro, tổng hợp cùng một câu bằng giọng `af_bella` và `am_adam`. So sánh độ dài audio và chất lượng cảm nhận chủ quan.
3. **Khó.** Ghi âm một clip tham chiếu dài 5 giây của chính bạn. Dùng F5-TTS để clone giọng. Báo cáo SECS giữa clip tham chiếu và output đã clone.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Phoneme | Đơn vị âm thanh | Lớp âm thanh trừu tượng; tiếng Anh có 39 phoneme (theo ARPABet). |
| Duration predictor | Mỗi phoneme kéo dài bao lâu | Output của một model non-AR; số frame nguyên cho mỗi phoneme. |
| Vocoder | Mel → waveform | Neural net ánh xạ mel-spec sang các mẫu (sample) âm thanh thô. |
| HiFi-GAN | Vocoder chuẩn | Dựa trên GAN; thống trị giai đoạn 2020 đến 2024. |
| MOS | Chất lượng chủ quan | Điểm đánh giá trung bình (1 đến 5) từ người chấm. |
| SECS | Chỉ số voice-clone | Cosine similarity giữa speaker embedding mục tiêu và output. |
| F5-TTS | SOTA open-source năm 2024 | Diffusion dựa trên flow-matching; cloning zero-shot. |
| Kokoro | Model tiếng Anh dẫn đầu trên CPU | Model 82M tham số, giấy phép Apache 2.0. |

## Đọc Thêm

- [Shen et al. (2017). Tacotron 2](https://arxiv.org/abs/1712.05884), baseline dạng seq2seq.
- [Kim, Kong, Son (2021). VITS](https://arxiv.org/abs/2106.06103), end-to-end dựa trên flow.
- [Chen et al. (2024). F5-TTS](https://arxiv.org/abs/2410.06885), SOTA open-source hiện tại.
- [Kong, Kim, Bae (2020). HiFi-GAN](https://arxiv.org/abs/2010.05646), vocoder vẫn còn được dùng trong production năm 2026.
- [Kokoro-82M trên HuggingFace](https://huggingface.co/hexgrad/Kokoro-82M), TTS tiếng Anh thân thiện với CPU ra mắt năm 2024.
