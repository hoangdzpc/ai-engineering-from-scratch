# Voice Agents: Pipecat và LiveKit

> Voice agents là một hạng mục production hàng đầu vào năm 2026. Pipecat cung cấp một pipeline dạng frame-based bằng Python (VAD → STT → LLM → TTS → transport). LiveKit Agents kết nối các model AI với người dùng qua WebRTC. Mục tiêu latency cho production rơi vào khoảng 450-600ms end-to-end đối với các stack cao cấp.

**Loại:** Học
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần có trước:** Phase 14 · 01 (Agent Loop), Phase 14 · 12 (Workflow Patterns)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Mô tả pipeline dạng frame-based của Pipecat: DOWNSTREAM (source→sink) và UPSTREAM (control).
- Nêu tên các giai đoạn chuẩn của voice pipeline và những transport nào Pipecat hỗ trợ.
- Giải thích hai class voice agent của LiveKit Agents (MultimodalAgent, VoicePipelineAgent) và khi nào nên dùng cái nào.
- Tóm tắt kỳ vọng về latency trong production năm 2026 và cách chúng định hình các lựa chọn kiến trúc.

## Vấn đề

Voice agents không phải là một text loop gắn thêm TTS vào. Ngân sách latency cực kỳ khắt khe (~600ms), audio dạng partial là chuyện thường ngày, turn detection bản thân nó là một model, và transport trải dài từ telephony SIP đến WebRTC. Bạn hoặc phải tự xây một pipeline dạng frame-based (Pipecat), hoặc dựa vào một platform có sẵn (LiveKit).

## Khái niệm

### Pipecat (pipecat-ai/pipecat)

- Framework pipeline dạng frame-based viết bằng Python.
- Chuỗi `Frame` → `FrameProcessor`.
- Hai hướng luồng dữ liệu:
  - **DOWNSTREAM** — source → sink (audio vào, TTS ra).
  - **UPSTREAM** — feedback và control (cancellation, metrics, barge-in).
- `PipelineTask` quản lý vòng đời với các event (`on_pipeline_started`, `on_pipeline_finished`, `on_idle_timeout`) và các observer cho metrics/tracing/RTVI.

Pipeline điển hình:

```
VAD (Silero) → STT → LLM (context xen kẽ user/assistant) → TTS → transport
```

Transport: Daily, LiveKit, SmallWebRTCTransport, FastAPI WebSocket, WhatsApp.

Pipecat Flows bổ sung các cuộc hội thoại có cấu trúc (state machine). Pipecat Cloud là managed runtime.

### LiveKit Agents (livekit/agents)

- Kết nối các model AI với người dùng qua WebRTC.
- Khái niệm chính: `Agent`, `AgentSession`, `entrypoint`, `AgentServer`.
- Hai class voice agent:
  - **MultimodalAgent** — audio trực tiếp qua OpenAI Realtime hoặc tương đương.
  - **VoicePipelineAgent** — chuỗi cascade STT → LLM → TTS; cho phép kiểm soát ở cấp độ văn bản (text-level control).
- Semantic turn detection thông qua một transformer model.
- Tích hợp MCP native.
- Telephony qua SIP.
- 50+ model không cần API key nhờ LiveKit Inference; 200+ model khác qua plugin.

### Các platform thương mại

Vapi (~450-600ms trên một stack cao cấp đã tối ưu) và Retell (~600ms end-to-end trên 180 cuộc test call) được xây dựng dựa trên nền tảng này. Hãy chọn một platform khi bạn muốn có sẵn một voice stack được quản lý mà không cần một đội ngũ chuyên về WebRTC.

### Những chỗ pattern này thường bị làm sai

- **Không xử lý barge-in.** Người dùng ngắt lời; agent vẫn tiếp tục nói. Cần có các UPSTREAM cancel frame trong Pipecat, hoặc cơ chế tương đương trong LiveKit.
- **Bỏ qua độ tin cậy (confidence) của STT.** Transcript có độ tin cậy thấp vẫn được đưa vào LLM như thể là sự thật tuyệt đối. Hãy đặt ngưỡng gate theo confidence hoặc yêu cầu xác nhận lại.
- **TTS bị cắt giữa câu.** Khi pipeline hủy giữa chừng một lượt nói, TTS cần được thông báo hoặc phải cắt audio.
- **Bỏ qua ngân sách latency.** Mỗi thành phần cộng thêm 50-200ms. Hãy cộng tổng cả chuỗi trước khi triển khai.

### Latency điển hình năm 2026

- VAD: 20-60ms
- STT partial: 100-250ms
- LLM token đầu tiên: 150-400ms
- TTS audio đầu tiên: 100-200ms
- Transport RTT: 30-80ms

End-to-end 450-600ms là mức cao cấp. 800-1200ms là mức phổ biến. Bất cứ thứ gì > 1500ms sẽ cảm thấy như bị lỗi.

## Thực hành xây dựng

`code/main.py` là một pipeline mẫu (toy) dạng frame-based với:

- Các loại `Frame` (audio, transcript, text, tts_audio, control).
- Interface `Processor` với `process(frame)`.
- Một pipeline năm giai đoạn (VAD → STT → LLM → TTS → transport) được viết dưới dạng các processor kịch bản sẵn (scripted).
- Một UPSTREAM cancel frame để minh họa barge-in.

Chạy nó:

```
python3 code/main.py
```

Trace sẽ cho thấy luồng chạy bình thường và một lần barge-in cancel làm dừng TTS giữa lượt nói.

## Áp dụng

- **Pipecat** khi cần toàn quyền kiểm soát, custom processor, ưu tiên Python, có thể cắm nhiều provider khác nhau.
- **LiveKit Agents** cho các triển khai ưu tiên WebRTC và telephony.
- **Vapi / Retell** cho voice agent được host sẵn khi không có đội ngũ WebRTC.
- **OpenAI Realtime / Gemini Live** cho audio-in/audio-out trực tiếp (MultimodalAgent).

## Triển khai

`outputs/skill-voice-pipeline.md` phác thảo một voice pipeline theo kiểu Pipecat gồm VAD + STT + LLM + TTS + transport cùng với xử lý barge-in.

## Bài tập

1. Thêm một metrics observer vào pipeline mẫu của bạn: đếm số frame ở mỗi giai đoạn mỗi giây. Latency tích lũy nhiều nhất ở đâu?
2. Triển khai STT có gate theo confidence: dưới ngưỡng thì yêu cầu "bạn có thể nhắc lại được không?"
3. Thêm semantic turn detection: quy tắc đơn giản, nếu transcript kết thúc bằng "?" thì coi như hết lượt nói.
4. Đọc tài liệu về transport của Pipecat. Thay transport stdlib bằng cấu hình SmallWebRTCTransport (dạng stub).
5. Đo latency của OpenAI Realtime so với chuỗi cascade STT+LLM+TTS trên cùng một câu hỏi. Việc kiểm soát ở cấp độ văn bản (text-level control) phải trả giá bao nhiêu về latency?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Frame | "Event" | Đơn vị dữ liệu có kiểu (typed) trong pipeline (audio, transcript, text, control) |
| Processor | "Giai đoạn của pipeline" | Handler với process(frame) |
| DOWNSTREAM | "Luồng đi tới" | Từ source đến sink: audio vào, speech ra |
| UPSTREAM | "Luồng phản hồi" | Control: cancel, metrics, barge-in |
| VAD | "Voice activity detection" | Phát hiện khi nào người dùng đang nói |
| Semantic turn detection | "Nhận biết hết lượt nói thông minh" | Quyết định dựa trên model rằng người dùng đã nói xong |
| MultimodalAgent | "Agent audio trực tiếp" | Audio vào, audio ra; không có văn bản ở giữa |
| VoicePipelineAgent | "Agent dạng cascade" | STT + LLM + TTS; kiểm soát ở cấp độ văn bản |

## Đọc thêm

- [Pipecat docs](https://docs.pipecat.ai/getting-started/introduction) — pipeline dạng frame-based, processor, transport
- [LiveKit Agents docs](https://docs.livekit.io/agents/) — các thành phần nền tảng WebRTC + voice
- [Vapi](https://vapi.ai/) — platform voice được quản lý sẵn (managed)
- [Retell AI](https://www.retellai.com/) — voice được quản lý sẵn, có benchmark về latency
