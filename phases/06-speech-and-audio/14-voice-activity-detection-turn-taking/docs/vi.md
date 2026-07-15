# Voice Activity Detection & Turn-Taking - Silero, Cobra, và mẹo Flush

> Mọi voice agent đều sống chết nhờ hai quyết định: người dùng có đang nói không, và họ đã nói xong chưa. VAD trả lời câu hỏi đầu tiên. Turn-detection (VAD + silence-hangover + semantic endpoint model) trả lời câu hỏi thứ hai. Sai một trong hai, trợ lý của bạn sẽ hoặc cắt ngang người dùng, hoặc không bao giờ chịu ngừng nói.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 6 · 11 (Real-Time Audio), Phase 6 · 12 (Voice Assistant)
**Thời gian:** ~45 phút

## Vấn Đề

Có ba quyết định riêng biệt mà một voice agent phải đưa ra trên mỗi chunk 20 ms:

1. **Frame này có phải là speech không?** - VAD. Nhị phân, tính theo từng frame.
2. **Người dùng đã bắt đầu một utterance mới chưa?** - onset detection.
3. **Người dùng đã nói xong chưa?** - end-pointing (turn-end).

Câu trả lời đơn giản (energy threshold) sẽ thất bại trước bất kỳ tiếng ồn nào, xe cộ, tiếng gõ bàn phím, tiếng đám đông ồn ào. Câu trả lời của năm 2026: Silero VAD (mã nguồn mở, deep-learned) + một turn-detection model (semantic endpointing) + một silence hangover được calibrate theo VAD.

## Khái Niệm

![VAD cascade: energy → Silero → turn-detector → flush trick](../assets/vad-turn-taking.svg)

### Cascade VAD ba tầng

**Tầng 1: energy gate.** Rẻ nhất. Ngưỡng RMS ở -40 dBFS. Lọc được im lặng rõ ràng nhưng vẫn kích hoạt trước bất kỳ tiếng ồn nào vượt ngưỡng.

**Tầng 2: Silero VAD** (2020-2026, MIT). 1 triệu tham số. Được train trên hơn 6000 ngôn ngữ. Chạy trong khoảng 1 ms cho mỗi chunk 30 ms trên một CPU thread duy nhất. 87.7% TPR ở mức 5% FPR. Là lựa chọn mặc định mã nguồn mở.

**Tầng 3: semantic turn detector.** Turn-detection model của LiveKit (2024-2026) hoặc classifier nhỏ tự xây. Phân biệt được "ngừng giữa câu" với "đã nói xong". Sử dụng ngữ cảnh ngôn ngữ (ngữ điệu + các từ gần nhất), chứ không chỉ dựa vào sự im lặng.

### Các tham số chính và giá trị mặc định

- **Threshold.** Silero xuất ra một xác suất; phân loại là speech khi &gt; 0.5 (mặc định) hoặc &gt; 0.3 (nhạy hơn). Threshold thấp hơn = ít bị clip mất từ đầu tiên hơn, nhưng nhiều false positive hơn.
- **Thời lượng speech tối thiểu.** Loại bỏ các đoạn speech ngắn hơn 250 ms, thường là tiếng ho hoặc tiếng ghế cọ.
- **Silence hangover (end-pointing).** Sau khi VAD trở về 0, chờ 500-800 ms trước khi tuyên bố kết thúc lượt nói (end-of-turn). Quá ngắn thì sẽ ngắt lời người dùng. Quá dài thì sẽ cảm giác chậm chạp.
- **Pre-roll buffer.** Giữ lại 300-500 ms audio trước khi VAD kích hoạt. Giúp tránh việc từ "hey" bị cắt mất.

### Mẹo flush (Kyutai 2025)

Các streaming STT model có độ trễ look-ahead (500 ms cho Kyutai STT-1B, 2.5 s cho STT-2.6B). Thông thường bạn phải chờ khoảng thời gian đó sau khi kết thúc speech để có transcript. Mẹo flush: khi VAD báo hiệu kết thúc speech, **gửi một tín hiệu flush đến STT** để buộc nó xuất kết quả ngay lập tức. STT xử lý ở tốc độ khoảng 4 lần realtime, nên buffer 500 ms sẽ hoàn tất trong khoảng 125 ms.

Đầu cuối đến đầu cuối (end-to-end): 125 ms VAD + flush STT = độ trễ tương đương hội thoại tự nhiên.

### So sánh các VAD năm 2026

| VAD | TPR @ 5% FPR | Độ trễ | License |
|-----|--------------|---------|---------|
| WebRTC VAD (Google, 2013) | 50.0% | 30 ms | BSD |
| Silero VAD (2020-2026) | 87.7% | ~1 ms | MIT |
| Cobra VAD (Picovoice) | 98.9% | ~1 ms | commercial |
| pyannote segmentation | 95% | ~10 ms | MIT-ish |

Silero là lựa chọn mặc định phù hợp. Cobra là bản nâng cấp cho độ chính xác / compliance. VAD chỉ dựa vào energy không còn chỗ đứng trong production năm 2026.

## Xây Dựng

### Bước 1: energy gate

```python
def energy_vad(chunk, threshold_dbfs=-40.0):
    rms = (sum(x * x for x in chunk) / len(chunk)) ** 0.5
    dbfs = 20.0 * math.log10(max(rms, 1e-10))
    return dbfs > threshold_dbfs
```

### Bước 2: Silero VAD trong Python

```python
from silero_vad import load_silero_vad, get_speech_timestamps

vad = load_silero_vad()
audio = torch.tensor(waveform_16k, dtype=torch.float32)
segments = get_speech_timestamps(
    audio, vad, sampling_rate=16000,
    threshold=0.5,
    min_speech_duration_ms=250,
    min_silence_duration_ms=500,
    speech_pad_ms=300,
)
for s in segments:
    print(f"{s['start']/16000:.2f}s - {s['end']/16000:.2f}s")
```

### Bước 3: state machine cho turn-end

```python
class TurnDetector:
    def __init__(self, silence_hangover_ms=500, min_speech_ms=250):
        self.state = "idle"
        self.speech_ms = 0
        self.silence_ms = 0
        self.silence_hangover_ms = silence_hangover_ms
        self.min_speech_ms = min_speech_ms

    def update(self, is_speech, chunk_ms=20):
        if is_speech:
            self.speech_ms += chunk_ms
            self.silence_ms = 0
            if self.state == "idle" and self.speech_ms >= self.min_speech_ms:
                self.state = "speaking"
                return "START"
        else:
            self.silence_ms += chunk_ms
            if self.state == "speaking" and self.silence_ms >= self.silence_hangover_ms:
                self.state = "idle"
                self.speech_ms = 0
                return "END"
        return None
```

### Bước 4: khung sườn của mẹo flush

```python
def flush_on_end(stt_client, audio_buffer):
    stt_client.send_audio(audio_buffer)
    stt_client.send_flush()
    return stt_client.recv_transcript(timeout_ms=150)
```

STT (Kyutai, Deepgram, AssemblyAI) phải hỗ trợ flush thì cách này mới hoạt động. Whisper streaming thì không, vì nó xử lý theo block và luôn chờ đủ chunk.

## Áp Dụng

| Tình huống | Lựa chọn VAD |
|-----------|-----------|
| Mã nguồn mở, nhanh, tổng quát | Silero VAD |
| Trung tâm cuộc gọi thương mại | Cobra VAD |
| On-device (điện thoại) | Silero VAD ONNX |
| Nghiên cứu / diarization | pyannote segmentation |
| Phương án dự phòng không phụ thuộc | WebRTC VAD (legacy) |
| Cần chất lượng nhận diện kết thúc lượt nói tốt | Silero + LiveKit turn-detector kết hợp theo lớp |

Quy tắc chung: đừng bao giờ triển khai VAD chỉ dựa vào energy trừ khi thực sự không còn lựa chọn nào khác.

## Cạm Bẫy

- **Threshold cố định.** Hoạt động tốt trong môi trường yên tĩnh, thất bại khi ồn ào. Hoặc calibrate trực tiếp trên thiết bị, hoặc chuyển sang Silero.
- **Silence hangover quá ngắn.** Agent ngắt lời giữa câu. 500-800 ms là điểm cân bằng tốt cho hội thoại tự nhiên.
- **Hangover quá dài.** Tạo cảm giác chậm chạp. Hãy A/B test với người dùng mục tiêu.
- **Không có pre-roll buffer.** 200-300 ms đầu tiên của audio người dùng bị mất. Luôn giữ một pre-roll dạng rolling.
- **Bỏ qua semantic endpointing.** Câu như "Hmm, để tôi nghĩ đã..." chứa những khoảng ngừng dài. Người dùng ghét bị cắt ngang giữa dòng suy nghĩ. Hãy dùng turn-detector của LiveKit hoặc tương đương.

## Triển Khai

Lưu thành `outputs/skill-vad-tuner.md`. Chọn VAD model, threshold, hangover, pre-roll, và chiến lược turn-detection phù hợp cho một workload.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. File này mô phỏng chuỗi speech + silence + speech + tiếng ho, và kiểm thử ba tầng VAD.
2. **Trung bình.** Cài đặt `silero-vad`, xử lý một bản ghi 5 phút, tinh chỉnh threshold để giảm thiểu cả việc clip mất từ đầu tiên lẫn false trigger. Báo cáo precision/recall.
3. **Khó.** Xây dựng một mini turn-detector: Silero VAD + một MLP 3 lớp trên embedding của 10 từ cuối cùng (dùng sentence-transformers). Train trên một bộ dữ liệu turn-end được gán nhãn thủ công. Vượt qua Silero-only ít nhất 10% F1.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| VAD | Bộ phát hiện giọng nói | Nhị phân theo từng frame: đây có phải speech không? |
| Turn detection | End-pointing | VAD + silence-hangover + semantic endpoint. |
| Silence hangover | Chờ sau khi nói | Thời gian chờ trước khi tuyên bố kết thúc lượt nói; 500-800 ms. |
| Pre-roll | Buffer trước speech | Giữ lại 300-500 ms audio trước khi VAD kích hoạt. |
| Flush trick | Mẹo của Kyutai | VAD → flush-STT → 125 ms thay vì 500 ms độ trễ. |
| Semantic endpoint | "Họ có định dừng lại không?" | Bộ phân loại ML nhìn vào các từ, chứ không chỉ dựa vào sự im lặng. |
| TPR @ FPR 5% | Điểm ROC | Benchmark VAD chuẩn; 87.7% cho Silero, 50% cho WebRTC. |

## Đọc Thêm

- [Silero VAD](https://github.com/snakers4/silero-vad) - VAD mã nguồn mở tham chiếu.
- [Picovoice Cobra VAD](https://picovoice.ai/products/cobra/) - Người dẫn đầu về độ chính xác thương mại.
- [Kyutai - Unmute + flush trick](https://kyutai.org/stt) - mẹo kỹ thuật giúp đạt độ trễ dưới 200 ms.
- [LiveKit - turn detection](https://docs.livekit.io/agents/logic/turns/) - semantic endpointing trong production.
- [WebRTC VAD](https://webrtc.googlesource.com/src/) - baseline cũ.
- [pyannote segmentation](https://github.com/pyannote/pyannote-audio) - segmentation cấp độ diarization.
