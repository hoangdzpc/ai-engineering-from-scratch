# Xử Lý Audio Thời Gian Thực (Real-Time Audio Processing)

> Các pipeline batch xử lý một file. Các pipeline real-time phải xử lý xong 20 milliseconds tiếp theo trước khi 20 ms kế đến ập tới. Mọi conversational AI, phòng thu broadcast, và bot điện thoại đều sống chết nhờ ngân sách độ trễ (latency budget) này.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 6 · 02 (Spectrograms), Phase 6 · 04 (ASR), Phase 6 · 07 (TTS)
**Thời gian:** ~75 phút

## Vấn Đề

Bạn muốn một trợ lý giọng nói (voice assistant) cảm giác như đang "sống". Độ trễ lượt nói (turn-taking latency) tự nhiên của con người là ~230 ms (từ lúc im lặng đến lúc đáp lời). Bất cứ điều gì trên 500 ms sẽ cảm giác máy móc; trên 1500 ms sẽ cảm giác hỏng. Ngân sách cho toàn bộ vòng lặp **nghe → hiểu → phản hồi → nói** vào năm 2026 là:

| Giai đoạn | Ngân sách |
|-------|--------|
| Mic → buffer | 20 ms |
| VAD | 10 ms |
| ASR (streaming) | 150 ms |
| LLM (token đầu tiên) | 100 ms |
| TTS (chunk đầu tiên) | 100 ms |
| Render → loa | 20 ms |
| **Tổng** | **~400 ms** |

Moshi (Kyutai, 2024) đạt 200 ms full-duplex. GPT-4o-realtime (2024) đạt ~320 ms. Các pipeline cascaded (nối tiếp qua nhiều bước) năm 2022 ở mức 2500 ms. Cải thiện gấp 10 lần này đến từ ba kỹ thuật: (1) streaming ở mọi nơi, (2) pipelining bất đồng bộ với kết quả từng phần (partial results), (3) generation có thể ngắt (interruptible).

## Khái Niệm

![Pipeline audio streaming với ring buffer, cổng VAD, khả năng ngắt](../assets/real-time.svg)

**Frame / chunk / window.** Audio real-time chảy dưới dạng các khối kích thước cố định. Lựa chọn phổ biến: 20 ms (320 samples ở 16 kHz). Mọi thứ ở phía sau phải theo kịp nhịp độ này.

**Ring buffer.** Buffer vòng tròn kích thước cố định. Producer thread ghi frame mới, consumer thread đọc. Tránh việc cấp phát bộ nhớ (allocation) trên hot path. Kích thước ≈ độ trễ tối đa × sample rate; ring 2 giây ở 16 kHz = 32.000 samples.

**VAD (Voice Activity Detection, phát hiện hoạt động giọng nói).** Chặn (gate) công việc phía sau khi không có ai nói. Silero VAD 4.0 (2024) chạy <1 ms cho mỗi frame 30 ms trên CPU. `webrtcvad` là lựa chọn cũ hơn.

**Streaming ASR.** Các model phát ra bản chép lời từng phần (partial transcript) ngay khi audio đến. Parakeet-CTC-0.6B ở chế độ streaming (NeMo, 2024) đạt WER 2-5% với độ trễ 320 ms. Whisper-Streaming (Macháček et al., 2023) chia nhỏ (chunk) Whisper để đạt gần-streaming với độ trễ ~2 giây.

**Interruption (ngắt lời).** Khi người dùng nói trong lúc trợ lý đang nói, bạn phải (a) phát hiện việc chen ngang (barge-in), (b) dừng TTS, (c) hủy phần output còn lại của LLM. Tất cả trong vòng 100 ms, nếu không người dùng sẽ cảm thấy trợ lý "điếc".

**WebRTC Opus transport.** Frame 20 ms, 48 kHz, bitrate thích ứng 8-128 kbps. Chuẩn cho trình duyệt và mobile. LiveKit, Daily.co, Pion là các stack năm 2026 để xây dựng ứng dụng voice.

**Jitter buffer.** Các gói tin mạng đến không đúng thứ tự / bị trễ. Jitter buffer sắp xếp lại và làm mượt; quá nhỏ → có khoảng lặng nghe được (audible gaps), quá lớn → tăng độ trễ. Thông thường 60-80 ms.

### Những cạm bẫy thường gặp

- **Tranh chấp thread (thread contention).** GIL của Python cộng với các model nặng có thể làm đói (starve) audio thread. Hãy dùng thư viện audio có C-callback (sounddevice, PortAudio) và giữ Python tránh xa hot path.
- **Độ trễ do chuyển đổi sample-rate.** Resample bên trong pipeline sẽ cộng thêm 5-20 ms. Hoặc resample từ trước, hoặc dùng resampler độ trễ bằng không (PolyPhase, `soxr_hq`).
- **TTS priming (khởi động TTS).** Ngay cả TTS nhanh như Kokoro cũng có 100-200 ms warm-up ở request đầu tiên. Hãy cache model và làm nóng nó bằng một lần chạy giả (dummy run) trước lượt nói thật đầu tiên.
- **Echo cancellation (khử tiếng vọng).** Nếu không có AEC, output của TTS sẽ lọt lại vào mic và khiến ASR nhận nhầm chính giọng của bot. WebRTC AEC3 là lựa chọn mã nguồn mở mặc định.

```figure
nyquist-aliasing
```

## Thực Hành

### Bước 1: ring buffer

```python
import collections

class RingBuffer:
    def __init__(self, capacity):
        self.buf = collections.deque(maxlen=capacity)
    def write(self, frame):
        self.buf.extend(frame)
    def read(self, n):
        return [self.buf.popleft() for _ in range(min(n, len(self.buf)))]
    def level(self):
        return len(self.buf)
```

Capacity quyết định độ trễ buffer tối đa. 32.000 samples ở 16 kHz = 2 giây.

### Bước 2: cổng VAD

```python
def simple_energy_vad(frame, threshold=0.01):
    return sum(x * x for x in frame) / len(frame) > threshold ** 2
```

Thay bằng Silero VAD trong production:

```python
import torch
vad, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
is_speech = vad(torch.tensor(frame), 16000).item() > 0.5
```

### Bước 3: streaming ASR

```python
# Parakeet-CTC-0.6B streaming qua NeMo
from nemo.collections.asr.models import EncDecCTCModelBPE
asr = EncDecCTCModelBPE.from_pretrained("nvidia/parakeet-ctc-0.6b")
# chunk_ms=320 ms, look_ahead_ms=80 ms
for chunk in audio_stream():
    partial_text = asr.transcribe_streaming(chunk)
    print(partial_text, end="\r")
```

### Bước 4: trình xử lý ngắt lời (interruption handler)

```python
class Dialog:
    def __init__(self):
        self.tts_task = None

    def on_user_speech(self, frame):
        if self.tts_task and not self.tts_task.done():
            self.tts_task.cancel()   # barge-in
        # sau đó đưa vào streaming ASR

    def on_final_user_utterance(self, text):
        self.tts_task = asyncio.create_task(self.reply(text))

    async def reply(self, text):
        async for tts_chunk in llm_then_tts(text):
            speaker.write(tts_chunk)
```

Then chốt ở async I/O và streaming TTS có thể hủy được (cancellable). WebRTC `peerconnection.stop()` trên audio track là cách chuẩn để làm việc này.

## Ứng Dụng Thực Tế

Stack năm 2026:

| Tầng | Lựa chọn |
|-------|------|
| Transport | LiveKit (WebRTC) hoặc Pion (Go) |
| VAD | Silero VAD 4.0 |
| Streaming ASR | Parakeet-CTC-0.6B hoặc Whisper-Streaming |
| Token đầu tiên của LLM | Groq, Cerebras, vLLM-streaming |
| Streaming TTS | Kokoro hoặc ElevenLabs Turbo v2.5 |
| Khử tiếng vọng | WebRTC AEC3 |
| End-to-end thuần (native) | OpenAI Realtime API hoặc Moshi |

## Cạm Bẫy

- **Buffer 500 ms để "an toàn".** Buffer *chính là* sàn độ trễ (latency floor) của bạn. Hãy thu nhỏ nó lại.
- **Không pin thread.** Audio callback chạy trên thread có độ ưu tiên thấp hơn UI = giật, lag khi tải cao.
- **Chunk TTS quá nhỏ.** Chunk dưới 200 ms khiến artifact của vocoder nghe rõ được. Chunk 320 ms là điểm ngọt (sweet spot).
- **Không có jitter buffer.** Mạng thực tế luôn có jitter; không làm mượt thì sẽ bị "pop" (tiếng lụp bụp).
- **Xử lý lỗi kiểu single-shot.** Pipeline audio phải chống crash. Một exception là đủ giết chết cả session.

## Hoàn Thiện

Lưu thành `outputs/skill-realtime-designer.md`. Thiết kế một pipeline audio real-time với ngân sách độ trễ cụ thể cho từng giai đoạn.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Mô phỏng ring buffer + energy VAD; in ra độ trễ của từng giai đoạn cho một stream giả lập 10 giây.
2. **Trung bình.** Dùng `sounddevice`, xây một vòng lặp passthrough xử lý mic của bạn theo frame 20 ms và in ra trạng thái VAD ở mỗi frame.
3. **Khó.** Xây một bài test echo full duplex bằng `aiortc`: browser → WebRTC → Python → WebRTC → browser. Đo độ trễ glass-to-glass bằng một xung 1 kHz.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Ring buffer | Hàng đợi vòng tròn | FIFO kích thước cố định, lock-free (hoặc SPSC có lock) cho các frame audio. |
| VAD | Cổng im lặng | Model hoặc heuristic đánh dấu giọng nói và không phải giọng nói. |
| Streaming ASR | STT thời gian thực | Phát ra text từng phần ngay khi audio đến; lookahead có giới hạn. |
| Jitter buffer | Bộ làm mượt mạng | Hàng đợi sắp xếp lại các gói tin đến sai thứ tự; thường 60-80 ms. |
| AEC | Khử tiếng vọng | Loại bỏ đường phản hồi (feedback) từ loa vào mic. |
| Barge-in | Người dùng ngắt lời | Hệ thống phát hiện người dùng nói giữa lúc TTS đang chạy; phải hủy phát lại. |
| Full duplex | Đồng thời cả hai chiều | Người dùng và bot có thể nói cùng lúc; Moshi là full duplex. |

## Đọc Thêm

- [Macháček et al. (2023). Whisper-Streaming](https://arxiv.org/abs/2307.14743) , Whisper chia nhỏ (chunked) để đạt gần-streaming.
- [Kyutai (2024). Moshi](https://kyutai.org/Moshi.pdf) , full-duplex với độ trễ 200 ms.
- [LiveKit Agents framework (2024)](https://docs.livekit.io/agents/) , điều phối audio agent trong production.
- [Silero VAD repo](https://github.com/snakers4/silero-vad) , VAD dưới 1 ms, giấy phép Apache 2.0.
- [WebRTC AEC3 paper](https://webrtc.googlesource.com/src/+/main/modules/audio_processing/aec3/) , khử tiếng vọng mã nguồn mở.
