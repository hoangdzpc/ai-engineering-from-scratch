# Xây Dựng Một Voice Assistant Pipeline, Bài Tập Lớn Của Phase 6

> Tổng hợp toàn bộ kiến thức từ lesson 01 đến 11. Xây dựng một trợ lý giọng nói (voice assistant) biết nghe, biết suy luận, và biết nói lại. Năm 2026, đây là một bài toán kỹ thuật đã có lời giải, không còn là bài toán nghiên cứu nữa, nhưng các chi tiết tích hợp (integration) mới là thứ quyết định sản phẩm có chạy được hay không.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Phase 6 · 04, 05, 06, 07, 11; Phase 11 · 09 (Function Calling); Phase 14 · 01 (Agent Loop)
**Thời gian:** ~120 phút

## Vấn Đề

Xây dựng một trợ lý giọng nói end-to-end:

1. Thu âm từ mic (16 kHz mono).
2. Phát hiện thời điểm bắt đầu/kết thúc giọng nói của người dùng.
3. Transcribe (chuyển giọng nói thành văn bản) theo kiểu streaming.
4. Đưa transcript cho một LLM có khả năng gọi tool (timer, thời tiết, lịch).
5. Stream văn bản từ LLM sang TTS.
6. Phát lại audio cho người dùng nghe.
7. Dừng lại nếu người dùng ngắt lời giữa chừng khi assistant đang trả lời.

Mục tiêu về độ trễ (latency): byte audio TTS đầu tiên phải xuất hiện trong vòng 800 ms kể từ khi người dùng nói xong, chạy trên CPU laptop. Mục tiêu về chất lượng: không bỏ sót từ nào, không sinh ra phụ đề ảo giác (hallucinated subtitles) khi im lặng, không để lộ giọng nói bị nhân bản trái phép (voice cloning leakage), và không để prompt injection thành công.

## Khái Niệm

![Voice assistant pipeline: mic → VAD → STT → LLM+tools → TTS → speaker](../assets/voice-assistant.svg)

### Bảy thành phần

1. **Thu âm (audio capture).** Mic → 16 kHz mono → các chunk 20 ms. Thường dùng `sounddevice` trong Python, hoặc AudioUnit/ALSA/WASAPI native khi lên production.
2. **VAD (Lesson 11).** Silero VAD với ngưỡng 0.5, thời lượng nói tối thiểu 250 ms, khoảng trễ giữ im lặng (silence hang-over) 500 ms. Báo hiệu "bắt đầu" và "kết thúc".
3. **Streaming STT (Lesson 4-5).** Whisper-streaming, Parakeet-TDT, hoặc Deepgram Nova-3 (API). Cho ra transcript tạm thời (partial) và transcript cuối cùng (final).
4. **LLM có khả năng gọi tool.** GPT-4o / Claude 3.5 / Gemini 2.5 Flash. Dùng JSON schema để định nghĩa tool. Stream từng token.
5. **Streaming TTS (Lesson 7).** Kokoro-82M (mô hình mở nhanh nhất) hoặc Cartesia Sonic (thương mại). Bắt đầu chạy TTS sau khi nhận được 20 token từ LLM.
6. **Phát lại (playback).** Phát ra loa; mã hóa opus cho các mạng băng thông thấp.
7. **Bộ xử lý ngắt lời (interruption handler).** Nếu VAD phát hiện tiếng nói trong lúc TTS đang phát, thì dừng phát, hủy LLM, và khởi động lại STT.

### Ba failure mode bạn chắc chắn sẽ gặp

1. **Mất chữ đầu tiên (first-word clip).** VAD kích hoạt trễ một nhịp. Từ "hey" của người dùng bị mất. Hãy hạ ngưỡng kích hoạt xuống 0.3 thay vì 0.5.
2. **Nhầm lẫn khi bị ngắt lời giữa chừng.** LLM vẫn tiếp tục sinh văn bản sau khi người dùng đã ngắt lời; assistant nói đè lên người dùng. Cần nối VAD → hủy LLM (cancel-LLM).
3. **Ảo giác khi im lặng (silence hallucination).** Whisper xuất ra câu "Thanks for watching" trên các frame khởi động im lặng (silent warm-up frames). Luôn phải gate qua VAD trước khi đưa vào STT.

### Các stack tham chiếu cho production năm 2026

| Stack | Độ trễ | Giấy phép | Ghi chú |
|-------|---------|---------|-------|
| LiveKit + Deepgram + GPT-4o + Cartesia | 350-500 ms | API thương mại | Lựa chọn mặc định của ngành năm 2026 |
| Pipecat + Whisper-streaming + GPT-4o + Kokoro | 500-800 ms | Chủ yếu mã nguồn mở | Thân thiện với DIY |
| Moshi (full-duplex) | 200-300 ms | CC-BY 4.0 | Single-model; kiến trúc khác biệt, xem lesson 15 |
| Vapi / Retell (managed) | 300-500 ms | Thương mại | Ra mắt nhanh nhất; khả năng tùy biến hạn chế |
| Whisper.cpp + llama.cpp + Kokoro-ONNX | offline | Mã nguồn mở | Phù hợp cho privacy / edge |

## Xây Dựng

### Bước 1: thu âm từ mic theo chunk (pseudocode)

```python
import sounddevice as sd

def mic_stream(chunk_ms=20, sr=16000):
    q = queue.Queue()
    def cb(indata, frames, time, status):
        q.put(indata.copy().flatten())
    with sd.InputStream(channels=1, samplerate=sr, blocksize=int(sr * chunk_ms/1000), callback=cb):
        while True:
            yield q.get()
```

### Bước 2: bắt trọn một lượt nói (turn) được gate bởi VAD

```python
def capture_turn(stream, vad, pre_roll_ms=300, silence_ms=500):
    buf, pre, triggered = [], collections.deque(maxlen=pre_roll_ms // 20), False
    silent = 0
    for chunk in stream:
        pre.append(chunk)
        if vad(chunk):
            if not triggered:
                buf = list(pre)
                triggered = True
            buf.append(chunk)
            silent = 0
        elif triggered:
            silent += 20
            buf.append(chunk)
            if silent >= silence_ms:
                return b"".join(buf)
```

### Bước 3: streaming STT → LLM → TTS

```python
async def turn(audio_bytes):
    transcript = await stt.transcribe(audio_bytes)
    async for token in llm.stream(transcript):
        async for audio in tts.stream(token):
            await speaker.play(audio)
```

### Bước 4: gọi tool bên trong vòng lặp LLM

```python
tools = [
    {"name": "get_weather", "parameters": {"location": "string"}},
    {"name": "set_timer", "parameters": {"seconds": "int"}},
]

async for chunk in llm.stream(user_text, tools=tools):
    if chunk.type == "tool_call":
        result = dispatch(chunk.name, chunk.args)
        continue_streaming(result)
    if chunk.type == "text":
        await tts.stream(chunk.text)
```

### Bước 5: xử lý ngắt lời

```python
tts_task = asyncio.create_task(tts_loop())
while True:
    chunk = await mic.get()
    if vad(chunk):
        tts_task.cancel()
        await speaker.stop()
        await new_turn()
        break
```

## Sử Dụng

Xem `code/main.py` để có một bản mô phỏng chạy được, nối cả bảy thành phần lại với các model giả lập (stub), giúp bạn hình dung được hình dạng của pipeline ngay cả khi không có phần cứng thật. Để triển khai thực tế, hãy thay các stub bằng:

- `silero-vad` (`pip install silero-vad`)
- `deepgram-sdk` hoặc `openai-whisper`
- `openai` (`gpt-4o`) hoặc `anthropic`
- `kokoro` hoặc `cartesia`
- `sounddevice` cho I/O

## Cạm Bẫy

- **Lưu log PII vĩnh viễn.** Audio của toàn bộ lượt nói là PII (thông tin định danh cá nhân) ở hầu hết các khu vực pháp lý. Chỉ giữ lại 30 ngày, mã hóa khi lưu trữ.
- **Không có barge-in.** Người dùng sẽ ngắt lời. Assistant của bạn phải dừng nói lại được.
- **TTS chặn luồng (blocking).** TTS chạy đồng bộ sẽ chặn event loop. Hãy dùng async hoặc chạy trên một thread riêng.
- **Không xử lý lỗi khi gọi tool.** Tool có thể lỗi. LLM phải nhận lại được thông báo lỗi, thử lại một lần, rồi giảm cấp một cách nhẹ nhàng (gracefully degrade) nếu vẫn thất bại.
- **Bộ lọc ảo giác quá tay.** Lọc quá tay thì assistant sẽ liên tục lặp lại "I can't help with that." Lọc quá lỏng thì nó sẽ nói bất cứ điều gì. Hãy hiệu chỉnh (calibrate) trên một tập dữ liệu giữ lại (held-out set).
- **Không có tùy chọn wake-word.** Luôn luôn lắng nghe (always-listening) là một rủi ro về quyền riêng tư. Hãy thêm một lớp gate bằng wake-word (Porcupine hoặc openWakeWord).

## Nộp Bài

Lưu thành `outputs/skill-voice-assistant-architect.md`. Với các ràng buộc về ngân sách, quy mô, ngôn ngữ, và tuân thủ (compliance), tạo ra một bản đặc tả stack đầy đủ.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Nó mô phỏng trọn một lượt nói end-to-end với các module giả lập và in ra độ trễ của từng giai đoạn.
2. **Trung bình.** Thay stub STT bằng một model Whisper thật trên một file `.wav` đã ghi âm sẵn. Đo WER và độ trễ end-to-end.
3. **Khó.** Thêm khả năng gọi tool: triển khai `get_weather` (dùng API bất kỳ) và `set_timer`. Cho LLM đi qua các tool này và kiểm tra rằng khi người dùng nói "set a 5 minute timer" thì đúng hàm sẽ được gọi và câu trả lời bằng giọng nói xác nhận đúng điều đó.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Turn (lượt nói) | Một vòng qua lại giữa người dùng và assistant | Một lượt nói của người dùng được VAD giới hạn, cộng với một phản hồi LLM-TTS. |
| Barge-in | Ngắt lời | Người dùng nói trong khi assistant đang nói; assistant phải dừng lại. |
| Wake word | "Hey assistant" | Bộ phát hiện từ khóa ngắn; Porcupine, Snowboy, openWakeWord. |
| End-pointing | Kết thúc lượt nói | Quyết định dựa trên VAD kết hợp thời gian im lặng tối thiểu rằng người dùng đã nói xong. |
| Pre-roll | Bộ đệm trước khi nói | Giữ lại 200-400 ms audio trước khi VAD kích hoạt, để tránh mất chữ đầu tiên. |
| Tool call | Lệnh gọi hàm | LLM phát ra JSON; runtime dispatch lệnh gọi này; kết quả được đưa trở lại vòng lặp. |

## Đọc Thêm

- [LiveKit, hướng dẫn nhanh về voice agent](https://docs.livekit.io/agents/), tài liệu tham chiếu chuẩn production.
- [Pipecat, các ví dụ về voice agent](https://github.com/pipecat-ai/pipecat), framework thân thiện với DIY.
- [OpenAI Realtime API](https://platform.openai.com/docs/guides/realtime), hướng đi managed thuần giọng nói.
- [Kyutai Moshi](https://github.com/kyutai-labs/moshi), tài liệu tham chiếu về full-duplex (Lesson 15).
- [Porcupine wake-word](https://picovoice.ai/products/porcupine/), gate bằng wake-word.
- [Anthropic, hướng dẫn tool use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use), gọi hàm từ LLM.
