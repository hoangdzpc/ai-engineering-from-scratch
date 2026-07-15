# Whisper - Kiến trúc & Fine-Tuning

> Whisper là một transformer encoder-decoder với cửa sổ 30 giây, được huấn luyện trên 680 nghìn giờ dữ liệu audio-text đa ngôn ngữ theo kiểu weakly-supervised. Một kiến trúc, nhiều tác vụ, hoạt động ổn định trên 99 ngôn ngữ. Đây là mô hình ASR tham chiếu của năm 2026.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 6 · 04 (ASR), Phase 5 · 10 (Attention), Phase 7 · 05 (Full Transformer)
**Thời gian:** ~75 phút

## Vấn Đề

Whisper, được OpenAI công bố vào tháng 9 năm 2022, là mô hình ASR đầu tiên được đóng gói như một sản phẩm thương mại hóa: đưa audio vào, nhận text ra, hỗ trợ 99 ngôn ngữ, chịu được nhiễu, chạy được trên laptop. Đến năm 2024 OpenAI đã ra mắt các biến thể Large-v3 và Turbo; đến năm 2026, Whisper là baseline mặc định cho mọi thứ, từ phiên âm podcast, trợ lý giọng nói, đến phụ đề YouTube.

Nhưng Whisper không phải là một pipeline mà bạn có thể xem như hộp đen mãi mãi. Domain shift sẽ làm nó thất bại, cụ thể là các thuật ngữ chuyên ngành, giọng vùng miền, danh từ riêng, đoạn clip ngắn, khoảng lặng. Bạn cần biết:

1. Bên trong nó thực sự là gì.
2. Cách đưa audio dạng chunked, streaming, hoặc long-form vào cho đúng.
3. Khi nào cần fine-tune và fine-tune như thế nào.

## Khái Niệm

![Whisper encoder-decoder, tasks, chunked inference, fine-tune](../assets/whisper.svg)

**Kiến trúc.** Đây là một transformer encoder-decoder tiêu chuẩn.

- Đầu vào: log-mel spectrogram 30 giây, 80 mel, hop 10 ms → 3000 frame. Clip ngắn hơn sẽ được zero-pad, clip dài hơn sẽ được chia chunk.
- Encoder: conv-downsample (stride 2) + `N` khối transformer. Với Large-v3: 32 layer, chiều 1280, 20 head.
- Decoder: `N` khối transformer với causal self-attention và cross-attention vào đầu ra của encoder. Cùng kích thước với encoder.
- Đầu ra: token BPE trên bộ từ vựng 51.865 token.

Large-v3 có 1,55 tỷ tham số. Turbo dùng decoder 4 layer (thay vì 32), giảm độ trễ 8 lần với mức tăng WER dưới 1%.

**Định dạng prompt.** Whisper là một mô hình multitask được điều khiển bằng các token đặc biệt trong prompt của decoder:

```
<|startoftranscript|><|en|><|transcribe|><|notimestamps|> Hello world.<|endoftext|>
```

- `<|en|>`, tag ngôn ngữ, quyết định hành vi dịch hay phiên âm.
- `<|transcribe|>` hoặc `<|translate|>`, dịch đầu ra tiếng Anh từ input bất kỳ ngôn ngữ nào, hoặc phiên âm nguyên văn.
- `<|notimestamps|>`, bỏ qua timestamp ở cấp độ từ (nhanh hơn).

Chính prompt này là thứ cho phép một mô hình duy nhất làm được nhiều tác vụ. Đổi `<|en|>` thành `<|fr|>` là nó sẽ phiên âm tiếng Pháp.

**Cửa sổ 30 giây.** Mọi thứ đều bị gắn cố định vào con số 30 giây. Clip dài hơn cần được chia chunk; clip ngắn hơn sẽ được pad. Cửa sổ này vốn không hỗ trợ streaming, đó là lý do vì sao WhisperX, Whisper-Streaming, và faster-whisper ra đời.

**Chuẩn hóa log-mel.** `(log_mel - mean) / std`, trong đó các thống kê (mean, std) đến từ chính tập dữ liệu huấn luyện của Whisper. Bạn *bắt buộc* phải dùng bước tiền xử lý của Whisper (`whisper.audio.log_mel_spectrogram`), không được dùng `librosa.feature.melspectrogram`.

### Các biến thể năm 2026

| Biến thể | Tham số | Độ trễ (A100) | WER (LibriSpeech-clean) |
|---------|--------|----------------|------------------------|
| Tiny | 39M | 1× realtime | 5.4% |
| Base | 74M | 1× | 4.1% |
| Small | 244M | 1× | 3.0% |
| Medium | 769M | 1× | 2.7% |
| Large-v3 | 1.55B | 2× | 1.8% |
| Large-v3-turbo | 809M | 8× | 1.58% |
| Whisper-Streaming (2024) | 1.55B | streaming | 2.0% |

### Fine-Tuning

Quy trình chuẩn năm 2026:

1. Thu thập 10 đến 100 giờ audio thuộc domain mục tiêu, kèm transcript đã được căn chỉnh (aligned).
2. Chạy `transformers.Seq2SeqTrainer` với callback `generate_with_loss`.
3. Parameter-efficient: LoRA trên `q_proj`, `k_proj`, `v_proj` của các attention layer giúp giảm 4 lần bộ nhớ GPU, chỉ tốn thêm dưới 0.3 điểm WER.
4. Đóng băng (freeze) encoder nếu bạn có dưới 10 giờ dữ liệu. Chỉ tune decoder.
5. Dùng đúng tokenizer và định dạng prompt của Whisper; không bao giờ đổi sang tokenizer khác.

Kết quả từ cộng đồng: fine-tune Medium trên 20 giờ ghi âm y tế (medical dictation) giúp WER giảm từ 12% xuống 4.5% với từ vựng y khoa. Fine-tune Turbo trên 4 giờ tiếng Iceland giúp WER giảm từ 18% xuống 6%.

## Thực Hành

### Bước 1: chạy Whisper ngay ra khỏi hộp

```python
import whisper
model = whisper.load_model("large-v3-turbo")
result = model.transcribe(
    "clip.wav",
    language="en",
    task="transcribe",
    temperature=0.0,
    condition_on_previous_text=False,  # prevents runaway repetition
)
print(result["text"])
for seg in result["segments"]:
    print(f"[{seg['start']:.2f}–{seg['end']:.2f}] {seg['text']}")
```

Các giá trị mặc định mà bạn nên luôn ghi đè: `temperature=0.0` (mặc định là chuỗi fallback lấy mẫu 0.0 → 0.2 → 0.4 …), `condition_on_previous_text=False` (ngăn hiện tượng ảo giác lan truyền theo tầng), và `no_speech_threshold=0.6` (phát hiện khoảng lặng).

### Bước 2: xử lý long-form theo chunk

```python
# whisperx is the 2026 reference for long-form with word-level timestamps
import whisperx
model = whisperx.load_model("large-v3-turbo", device="cuda", compute_type="float16")
segments = model.transcribe("1hour.mp3", batch_size=16, chunk_size=30)
```

WhisperX bổ sung thêm (1) cổng lọc bằng Silero VAD, (2) căn chỉnh theo từng từ (word-level alignment) qua wav2vec 2.0, (3) diarization qua `pyannote.audio`. Đây là công cụ chủ lực của năm 2026 cho phiên âm trong môi trường production.

### Bước 3: fine-tune với LoRA

```python
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import LoraConfig, get_peft_model

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo")
lora = LoraConfig(
    r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1, bias="none", task_type="SEQ_2_SEQ_LM",
)
model = get_peft_model(model, lora)
# model.print_trainable_parameters()  -> ~3M trainable / 809M total
```

Sau đó dùng vòng lặp Trainer tiêu chuẩn. Checkpoint sau mỗi 1000 bước. Đánh giá bằng WER trên tập held-out.

### Bước 4: kiểm tra xem từng layer học được gì

```python
# Grab cross-attention weights during decode to see what the decoder attends to.
with torch.inference_mode():
    out = model.generate(
        input_features=features,
        return_dict_in_generate=True,
        output_attentions=True,
    )
# out.cross_attentions: layer × head × step × src_len
```

Trực quan hóa bằng heatmap, bạn sẽ thấy sự sắp hàng theo đường chéo (diagonal alignment) khi các bước decode quét qua các frame của encoder. Đường chéo đó chính là cách Whisper "hiểu" timestamp của từng từ.

## Ứng Dụng Thực Tế

Bộ công cụ năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Tiếng Anh phổ thông, offline | Large-v3-turbo qua `whisperx` |
| Mobile / edge | Whisper-Tiny lượng tử hóa (int8) hoặc Moonshine |
| Long-form đa ngôn ngữ | Large-v3 qua `whisperx` kèm diarization |
| Ngôn ngữ ít tài nguyên (low-resource) | Fine-tune Medium hoặc Turbo với LoRA |
| Streaming (độ trễ 2 giây) | Whisper-Streaming hoặc Parakeet-TDT |
| Timestamp cấp độ từ | WhisperX (forced alignment qua wav2vec 2.0) |

`faster-whisper` (nền tảng CTranslate2) là runtime inference nhanh nhất trên cả CPU lẫn GPU của năm 2026, nhanh gấp 4 lần bản gốc mà đầu ra vẫn giống hệt.

## Những Cạm Bẫy Vẫn Còn Tồn Tại Năm 2026

- **Ảo giác văn bản (hallucinated text) trên khoảng lặng.** Whisper được huấn luyện trên caption nên đôi khi tự sinh ra "Thanks for watching!", "Subscribe!", lời bài hát. Luôn dùng VAD để lọc trước khi gọi model.
- **Hiệu ứng dây chuyền của `condition_on_previous_text`.** Một lần ảo giác sẽ làm ô nhiễm các cửa sổ tiếp theo. Đặt `False` trừ khi bạn cần độ trôi chảy xuyên suốt các chunk.
- **Pad clip ngắn.** Một clip 2 giây được pad lên 30 giây có thể sinh ảo giác trong phần khoảng lặng phía sau. Dùng `pad=False` hoặc lọc bằng VAD.
- **Sai thống kê mel.** Dùng mel của librosa thay vì của Whisper sẽ cho ra kết quả gần như ngẫu nhiên. Hãy dùng `whisper.audio.log_mel_spectrogram`.

## Sản Phẩm Đầu Ra

Lưu thành `outputs/skill-whisper-tuner.md`. Thiết kế một pipeline fine-tune hoặc inference Whisper cho một domain cụ thể.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Nó sẽ tokenize một prompt kiểu Whisper, tính toán ngân sách kích thước sau khi decode, và in ra lịch trình chia chunk cho một clip 10 phút.
2. **Trung bình.** Cài `faster-whisper`, phiên âm một podcast 10 phút, so sánh WER với bản transcript do người viết. Thử `language="auto"` so với ép cứng `language="en"`.
3. **Khó.** Dùng `datasets` của HF, chọn một ngôn ngữ mà Whisper xử lý kém (ví dụ tiếng Urdu), fine-tune Medium với LoRA trong 2 epoch trên 2 giờ dữ liệu, và báo cáo mức chênh lệch WER.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Cửa sổ 30 giây | Giới hạn của Whisper | Trần cứng của input; audio dài hơn phải chia chunk. |
| SOT | Start-of-transcript | `<\|startoftranscript\|>` mở đầu prompt của decoder. |
| Token timestamp | Căn chỉnh theo thời gian | Mỗi mốc 0.02 giây là một token đặc biệt trong bộ từ vựng 51 nghìn token. |
| Turbo | Biến thể nhanh | Decoder 4 layer, nhanh hơn 8 lần, WER giảm chưa tới 1%. |
| WhisperX | Wrapper cho long-form | VAD + Whisper + căn chỉnh wav2vec + diarization. |
| Fine-tune LoRA | Tinh chỉnh hiệu quả | Thêm các adapter hạng thấp (low-rank) vào attention; chỉ huấn luyện khoảng 0.3% tham số. |
| Hallucination | Lỗi âm thầm | Whisper tạo ra tiếng Anh trôi chảy từ nhiễu hoặc khoảng lặng. |

## Đọc Thêm

- [Radford et al. (2022). Whisper paper](https://arxiv.org/abs/2212.04356), kiến trúc gốc và công thức huấn luyện.
- [OpenAI (2024). Whisper Large-v3-turbo release](https://github.com/openai/whisper/discussions/2363), decoder 4 layer, tăng tốc 8 lần.
- [Bain et al. (2023). WhisperX](https://arxiv.org/abs/2303.00747), long-form, căn chỉnh theo từ, có diarization.
- [Systran - faster-whisper repo](https://github.com/SYSTRAN/faster-whisper), chạy trên nền CTranslate2, nhanh hơn 4 lần.
- [HuggingFace - Whisper fine-tune tutorial](https://huggingface.co/blog/fine-tune-whisper), hướng dẫn chuẩn cho LoRA / full fine-tuning.
