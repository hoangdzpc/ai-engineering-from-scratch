# Audio Transformers - Kiến trúc Whisper

> Audio là một bức ảnh của tần số theo thời gian. Whisper là một ViT ăn mel spectrogram và nói lại thành văn bản.

**Loại:** Learn
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 7 · 05 (Full Transformer), Phase 7 · 08 (Encoder-Decoder), Phase 7 · 09 (ViT)
**Thời gian:** ~45 phút

## Vấn Đề

Trước Whisper (OpenAI, Radford et al. 2022), state-of-the-art automatic speech recognition (ASR) đồng nghĩa với wav2vec 2.0 và HuBERT, các bộ trích xuất đặc trưng self-supervised cộng với một head được fine-tune. Chất lượng cao nhưng pipeline dữ liệu tốn kém, dễ vỡ khi đổi domain. Nhận diện giọng nói đa ngôn ngữ cần một mô hình riêng cho từng nhóm ngôn ngữ.

Whisper đặt cược vào ba điều:

1. **Train trên tất cả mọi thứ.** 680.000 giờ audio gán nhãn yếu, thu thập từ internet trên 97 ngôn ngữ. Không có corpus học thuật sạch. Không có nhãn phoneme.
2. **Một model đa nhiệm duy nhất.** Một decoder được train đồng thời cho transcription, translation, voice activity detection, language ID và timestamping thông qua task token.
3. **Transformer encoder-decoder chuẩn.** Encoder nhận log-mel spectrogram làm đầu vào. Decoder sinh ra text token theo kiểu autoregressive. Không vocoder, không CTC, không HMM.

Kết quả: Whisper large-v3 hoạt động ổn định qua nhiều accent, nhiễu và cả những ngôn ngữ hoàn toàn không có dữ liệu gán nhãn sạch. Đây là speech front-end mặc định cho mọi voice assistant mã nguồn mở và phần lớn sản phẩm thương mại năm 2026.

## Khái Niệm

![Whisper pipeline: audio → mel → encoder → decoder → text](../assets/whisper.svg)

### Bước 1 - resample + window

Audio ở 16 kHz. Clip/pad về 30 giây. Tính log-mel spectrogram: 80 mel bin, stride 10 ms → ~3.000 frame × 80 feature. Đây chính là "ảnh đầu vào" mà Whisper nhìn thấy.

### Bước 2 - convolutional stem

Hai lớp Conv1D với kernel 3 và stride 2 giảm 3.000 frame xuống còn 1.500. Giảm một nửa độ dài sequence mà không tốn thêm nhiều tham số.

### Bước 3 - encoder

Một transformer encoder 24 lớp (đối với bản large) trên 1.500 timestep. Positional encoding dạng sinusoidal, self-attention, GELU FFN. Cho ra hidden state kích thước 1.500 × 1.280.

### Bước 4 - decoder

Một transformer decoder 24 lớp. Nó sinh token theo kiểu autoregressive từ một bộ vocabulary BPE là tập mở rộng của GPT-2, kèm thêm vài token đặc biệt dành riêng cho audio.

### Bước 5 - task token

Prompt của decoder bắt đầu bằng các control token cho biết model cần làm gì:

```
<|startoftranscript|>  <|en|>  <|transcribe|>  <|0.00|>
```

hoặc

```
<|startoftranscript|>  <|fr|>  <|translate|>   <|0.00|>
```

Model được train theo đúng convention này. Bạn điều khiển task bằng prefix. Đây chính là phiên bản 2026 của instruction-tuning, nhưng áp dụng cho speech.

### Bước 6 - output

Beam search (width 5) kèm ngưỡng log-prob. Timestamp được dự đoán mỗi 0,02 giây audio khi token `<|notimestamps|>` không xuất hiện.

### Các kích cỡ Whisper

| Model | Params | Layers | d_model | Heads | VRAM (fp16) |
|-------|--------|--------|---------|-------|-------------|
| Tiny | 39M | 4 | 384 | 6 | ~1 GB |
| Base | 74M | 6 | 512 | 8 | ~1 GB |
| Small | 244M | 12 | 768 | 12 | ~2 GB |
| Medium | 769M | 24 | 1024 | 16 | ~5 GB |
| Large | 1550M | 32 | 1280 | 20 | ~10 GB |
| Large-v3 | 1550M | 32 | 1280 | 20 | ~10 GB |
| Large-v3-turbo | 809M | 32 | 1280 | 20 | ~6 GB (decoder 4 lớp) |

Large-v3-turbo (2024) cắt decoder từ 32 lớp xuống còn 4 lớp. Decode nhanh hơn 8 lần với mức tăng WER dưới 1 điểm. Chính bước đột phá về tốc độ decode này khiến Whisper-turbo trở thành lựa chọn mặc định cho các voice agent thời gian thực năm 2026.

### Những gì Whisper không làm

- Không có diarization (ai đang nói). Muốn có tính năng này thì kết hợp với pyannote.
- Không hỗ trợ real-time streaming một cách tự nhiên, cửa sổ 30 giây là cố định. Các wrapper hiện đại (`faster-whisper`, `WhisperX`) gắn thêm streaming thông qua VAD + overlap.
- Không có context dài hơn 30 giây nếu không chunk từ bên ngoài. Trong thực tế điều này vẫn hoạt động tốt vì speech của con người hiếm khi cần context tầm xa để transcribe.

### Bức tranh năm 2026

| Tác vụ | Model | Ghi chú |
|------|-------|-------|
| English ASR | Whisper-turbo, Moonshine | Moonshine nhanh hơn 4 lần trên edge |
| Multilingual ASR | Whisper-large-v3 | 97 ngôn ngữ |
| Streaming ASR | faster-whisper + VAD | Có thể đạt latency mục tiêu 150 ms |
| TTS | Piper, XTTS-v2, Kokoro | Pattern encoder-decoder, nhưng theo hình dạng Whisper |
| Audio + language | AudioLM, SeamlessM4T | Text token và audio token nằm chung trong một transformer |

## Tự Tay Xây Dựng

Xem `code/main.py`. Chúng ta không train Whisper, mà xây dựng pipeline log-mel spectrogram cùng bộ định dạng prompt task-token. Đây mới là những phần bạn thực sự đụng vào trong production.

### Bước 1: tổng hợp audio

Sinh một sóng sine 1 giây ở tần số 440 Hz, lấy mẫu ở 16 kHz. 16.000 sample.

### Bước 2: log-mel spectrogram (phiên bản đơn giản hóa)

Mel spectrogram đầy đủ cần FFT. Ở đây ta làm phiên bản đơn giản hóa gồm framing + tính energy theo từng frame, để thấy được pipeline mà không cần dùng `librosa`:

```python
def frame_signal(x, frame_size=400, hop=160):
    frames = []
    for start in range(0, len(x) - frame_size + 1, hop):
        frames.append(x[start:start + frame_size])
    return frames
```

Frame = 25 ms, hop = 10 ms. Khớp với windowing của Whisper. Energy trên từng frame được dùng thay cho mel bin, phục vụ mục đích minh họa.

### Bước 3: pad về 30 giây

Whisper luôn xử lý theo chunk 30 giây. Pad (hoặc clip) spectrogram về 3.000 frame.

### Bước 4: xây dựng prompt token

```python
def whisper_prompt(lang="en", task="transcribe", timestamps=True):
    tokens = ["<|startoftranscript|>", f"<|{lang}|>", f"<|{task}|>"]
    if not timestamps:
        tokens.append("<|notimestamps|>")
    return tokens
```

Đó là toàn bộ bề mặt điều khiển task. Một prefix chỉ gồm 4 token.

## Sử Dụng

```python
import whisper
model = whisper.load_model("large-v3-turbo")
result = model.transcribe("meeting.wav", language="en", task="transcribe")
print(result["text"])
print(result["segments"][0]["start"], result["segments"][0]["end"])
```

Nhanh hơn, tương thích với OpenAI:

```python
from faster_whisper import WhisperModel
model = WhisperModel("large-v3-turbo", compute_type="int8_float16")
segments, info = model.transcribe("meeting.wav", vad_filter=True)
for s in segments:
    print(f"{s.start:.2f} - {s.end:.2f}: {s.text}")
```

**Khi nào nên chọn Whisper năm 2026:**

- Multilingual ASR chỉ dùng một model.
- Transcribe audio nhiễu, đa dạng mà vẫn cần độ ổn định.
- Research / prototype ASR, điểm khởi đầu nhanh nhất.

**Khi nào nên chọn thứ khác:**

- Streaming độ trễ cực thấp trên edge, Moonshine vượt trội hơn Whisper khi so cùng chất lượng.
- Conversational AI thời gian thực cần độ trễ dưới 200 ms, nên dùng streaming ASR chuyên dụng.
- Speaker diarization, Whisper không làm việc này, phải gắn thêm pyannote.

## Đưa Vào Thực Tế

Xem `outputs/skill-asr-configurator.md`. Skill này chọn một ASR model, các tham số decoding và pipeline preprocessing cho một ứng dụng speech mới.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Xác nhận số frame cho một tín hiệu 1 giây ở 16 kHz với hop 10 ms là ~100 frame. Với 30 giây: ~3.000 frame.
2. **Trung bình.** Xây dựng log-mel spectrogram đầy đủ bằng `numpy.fft`. Kiểm chứng 80 mel bin khớp với `librosa.feature.melspectrogram(n_mels=80)` trong sai số cho phép.
3. **Khó.** Triển khai streaming inference: chia audio thành các cửa sổ 10 giây với overlap 2 giây, chạy Whisper trên từng chunk, gộp transcript lại. Đo word-error rate so với single-pass trên một mẫu podcast dài 5 phút.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Mel spectrogram | "Ảnh của audio" | Biểu diễn 2D: một trục là dải tần số, trục còn lại là frame thời gian; energy trên mỗi ô được log-scale. |
| Log-mel | "Cái mà Whisper nhìn thấy" | Mel spectrogram đi qua hàm log; xấp xỉ cách con người cảm nhận độ lớn âm thanh. |
| Frame | "Một lát cắt thời gian" | Một cửa sổ 25 ms của các sample; các cửa sổ chồng lên nhau với stride 10 ms. |
| Task token | "Prompt prefix cho speech" | Các token đặc biệt như `<\|transcribe\|>` / `<\|translate\|>` trong prompt của decoder. |
| Voice activity detection (VAD) | "Tìm ra chỗ có tiếng nói" | Bộ lọc loại bỏ khoảng lặng trước khi đưa vào ASR; giảm chi phí đáng kể. |
| CTC | "Connectionist Temporal Classification" | Loss ASR kinh điển cho việc train không cần alignment; Whisper KHÔNG dùng loss này. |
| Whisper-turbo | "Decoder nhỏ, encoder đầy đủ" | Encoder của large-v3 kết hợp decoder 4 lớp; decode nhanh hơn 8 lần. |
| Faster-whisper | "Bản wrapper dùng cho production" | Bản triển khai lại bằng CTranslate2; lượng tử hóa int8; nhanh hơn 4 lần so với bản tham chiếu của OpenAI. |

## Đọc Thêm

- [Radford et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) - bài báo Whisper.
- [OpenAI Whisper repo](https://github.com/openai/whisper) - code tham chiếu + trọng số model. Đọc `whisper/model.py` để thấy Conv1D stem + encoder + decoder từ đầu đến cuối chỉ trong khoảng 400 dòng.
- [OpenAI Whisper - `whisper/decoding.py`](https://github.com/openai/whisper/blob/main/whisper/decoding.py) - logic beam-search + task-token được mô tả ở Bước 5-6 nằm ở đây; 500 dòng, đọc hoàn toàn được.
- [Baevski et al. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477) - tiền thân của Whisper; vẫn là feature SOTA trong một số bối cảnh.
- [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) - wrapper dùng cho production, nhanh hơn 4 lần so với bản tham chiếu.
- [Jia et al. (2024). Moonshine: Speech Recognition for Live Transcription and Voice Commands](https://arxiv.org/abs/2410.15608) - ASR thân thiện với edge ra mắt năm 2024, có hình dạng giống Whisper nhưng nhỏ hơn.
- [HuggingFace blog - "Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers"](https://huggingface.co/blog/fine-tune-whisper) - công thức fine-tuning kinh điển, bao gồm cả bộ tiền xử lý mel spectrogram và xử lý token-timestamp.
- [HuggingFace `modeling_whisper.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/modeling_whisper.py) - bản triển khai đầy đủ (encoder, decoder, cross-attention, generation) phản ánh đúng sơ đồ kiến trúc của bài học này.
