# Streaming Speech-to-Speech - Moshi, Hibiki, và Full-Duplex Dialogue

> Giai đoạn 2024-2026 đã định nghĩa lại voice AI. Moshi cung cấp một model duy nhất vừa nghe vừa nói cùng lúc với latency 200 ms. Hibiki thực hiện speech-to-speech translation theo từng chunk. Cả hai đều từ bỏ pipeline ASR → LLM → TTS truyền thống để chuyển sang kiến trúc full-duplex hợp nhất, vận hành trên các Mimi codec token. Đây chính là reference design mới của lĩnh vực này.

**Loại:** Learn
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 6 · 13 (Neural Audio Codecs), Phase 6 · 11 (Real-Time Audio), Phase 7 · 05 (Full Transformer)
**Thời gian:** ~75 phút

## Vấn Đề

Mọi voice agent được xây dựng từ Lesson 11 + 12 đều có một latency floor cơ bản khoảng 300-500 ms: VAD kích hoạt, STT xử lý, LLM suy luận, TTS tạo âm thanh. Mỗi giai đoạn có latency tối thiểu riêng của nó. Bạn có thể tinh chỉnh và song song hóa, nhưng hình dạng pipeline vẫn giới hạn bạn ở mức trần đó.

Moshi (Kyutai, 2024-2026) đặt ra một câu hỏi khác hẳn: nếu không có pipeline thì sao? Nếu một model duy nhất nhận audio đầu vào và phát audio đầu ra trực tiếp, liên tục, với text chỉ đóng vai trò như một "inner monologue" trung gian thay vì một giai đoạn bắt buộc thì sao?

Câu trả lời là **full-duplex speech-to-speech**. Latency lý thuyết là 160 ms (80 ms Mimi frame + 80 ms acoustic delay). Latency thực tế là 200 ms trên một GPU L4 duy nhất. Con số này chỉ bằng một nửa so với voice agent dạng pipeline tốt nhất hiện có.

## Khái Niệm

![Kiến trúc Moshi: hai luồng Mimi song song + text inner-monologue](../assets/moshi-hibiki.svg)

### Kiến trúc Moshi

**Đầu vào.** Hai luồng Mimi codec, cả hai đều ở tần số 12.5 Hz × 8 codebook:

- Luồng 1: audio của người dùng (được Mimi-encode, liên tục đổ về)
- Luồng 2: audio của chính Moshi (do Moshi tạo ra)

**Transformer.** Một Temporal Transformer 7B tham số xử lý cả hai luồng audio và một luồng text "inner monologue". Ở mỗi bước 80 ms, nó:

1. Tiêu thụ các Mimi token mới nhất của người dùng (8 codebook).
2. Tiêu thụ các Mimi token gần nhất của Moshi (8 codebook, theo thứ tự đã được tạo ra).
3. Sinh ra text token tiếp theo của Moshi (inner monologue).
4. Sinh ra các Mimi token tiếp theo của Moshi (8 codebook, thông qua một Depth Transformer nhỏ).

Cả ba luồng, gồm audio người dùng, audio Moshi, và text Moshi, đều chạy song song. Moshi có thể nghe người dùng trong khi đang nói; có thể tự ngắt lời mình khi người dùng chen ngang; có thể back-channel (kiểu "ừm") mà không làm gián đoạn câu nói chính của nó.

**Depth transformer.** Trong một frame, 8 codebook không được dự đoán song song, vì chúng có các phụ thuộc liên-codebook (inter-codebook dependencies). Một "depth transformer" nhỏ 2 lớp sẽ dự đoán chúng tuần tự trong vòng 80 ms. Đây là cách phân rã (factorization) tiêu chuẩn cho các AR codec LM (cũng được VALL-E, VibeVoice sử dụng).

### Vì sao inner-monologue text lại hữu ích

Nếu không có text tường minh, model buộc phải ngầm học ngôn ngữ thông qua luồng âm học của nó. Điểm hay của Moshi nằm ở chỗ: buộc model phải sinh ra các text token song song với audio. Luồng text về cơ bản chính là bản transcript của những gì Moshi đang nói. Điều này giúp cải thiện tính mạch lạc về ngữ nghĩa (semantic coherence), giúp việc thay thế language model head dễ dàng hơn, và cho bạn transcript miễn phí.

### Hibiki: streaming speech-to-speech translation

Cùng một kiến trúc, nhưng được huấn luyện trên các cặp dữ liệu dịch (translation pairs). Audio nguồn đi vào, audio ngôn ngữ đích đi ra, liên tục. Hibiki-Zero (tháng 2/2026) loại bỏ nhu cầu về dữ liệu huấn luyện căn chỉnh (aligned) ở cấp độ từ, thay vào đó dùng dữ liệu cấp câu (sentence-level) kết hợp với GRPO reinforcement learning để tối ưu latency.

Ban đầu hỗ trợ bốn cặp ngôn ngữ; có thể thích ứng thêm ngôn ngữ mới chỉ với khoảng 1000 giờ dữ liệu.

### Hệ sinh thái Kyutai rộng hơn (2026)

- **Moshi** - dialogue full-duplex (tiếng Pháp là ngôn ngữ chính, tiếng Anh được hỗ trợ tốt)
- **Hibiki / Hibiki-Zero** - dịch giọng nói đồng thời (simultaneous speech translation)
- **Kyutai STT** - ASR dạng streaming (look-ahead 500 ms hoặc 2.5 s)
- **Kyutai Pocket TTS** - TTS 100 triệu tham số chạy được trên CPU (tháng 1/2026)
- **Unmute** - pipeline đầy đủ kết hợp các thành phần trên, chạy trên server công khai

Throughput trên một GPU L40S: 64 phiên đồng thời với tốc độ 3× real-time.

### Sesame CSM, người anh em họ

Sesame CSM (2025) dùng một ý tưởng tương tự, gồm một backbone Llama-3 gắn với một Mimi codec head. Nhưng CSM chỉ theo một chiều (single-directional): nhận context + text, tạo ra speech, chứ không phải full-duplex. Đây là TTS có "voice presence" tốt nhất thị trường hiện nay; tuy nhiên nó không tương đương với khả năng full-duplex của Moshi.

### Các con số hiệu năng năm 2026

| Model | Latency | Use case | License |
|-------|---------|----------|---------|
| Moshi | 200 ms (L4) | dialogue full-duplex tiếng Anh / Pháp | CC-BY 4.0 |
| Hibiki | tần số khung 12.5 Hz | dịch streaming Pháp ↔ Anh | CC-BY 4.0 |
| Hibiki-Zero | tương tự | 5 cặp ngôn ngữ, không cần dữ liệu aligned | CC-BY 4.0 |
| Sesame CSM-1B | 200 ms TTFA | TTS có điều kiện theo context | Apache-2.0 |
| GPT-4o Realtime | ~300 ms | closed, OpenAI API | commercial |
| Gemini 2.5 Live | ~350 ms | closed, Google API | commercial |

## Xây Dựng

### Bước 1: interface

Moshi cung cấp một WebSocket server, nhận vào các chunk 80 ms audio đã được Mimi-encode và trả về các chunk 80 ms audio đã được Mimi-encode. Cả hai chiều. Liên tục.

```python
import asyncio
import websockets
from moshi.client_utils import encode_audio_mimi, decode_audio_mimi

async def moshi_chat():
    async with websockets.connect("ws://localhost:8998/api/chat") as ws:
        mic_task = asyncio.create_task(stream_mic_to(ws))
        spk_task = asyncio.create_task(stream_from_to_speaker(ws))
        await asyncio.gather(mic_task, spk_task)
```

### Bước 2: vòng lặp full-duplex

```python
async def stream_mic_to(ws):
    async for chunk_80ms in mic_stream_at_12_5_hz():
        mimi_tokens = encode_audio_mimi(chunk_80ms)
        await ws.send(serialize(mimi_tokens))

async def stream_from_to_speaker(ws):
    async for msg in ws:
        mimi_tokens, text_token = deserialize(msg)
        audio = decode_audio_mimi(mimi_tokens)
        await play(audio)
```

Cả hai chiều chạy đồng thời. Python asyncio hoặc Rust futures là lớp vận chuyển (transport) tiêu chuẩn.

### Bước 3: training objective (khái niệm)

Với mỗi frame 80 ms `t`:

- Đầu vào: `user_mimi[0..t]`, `moshi_mimi[0..t-1]`, `moshi_text[0..t-1]`
- Dự đoán: `moshi_text[t]`, sau đó là `moshi_mimi[t, codebook_0..7]`

Text được dự đoán trước audio (inner monologue); audio được dự đoán tuần tự theo từng codebook bên trong depth transformer.

### Bước 4: Moshi thắng ở đâu và không thắng ở đâu

Moshi thắng ở:

- Latency dưới 250 ms end-to-end trên phần cứng giá rẻ.
- Back-channel và interruption tự nhiên.
- Không cần code glue nối các thành phần pipeline lại với nhau.

Moshi không thắng ở:

- Tool calling (không được huấn luyện cho việc này; bạn cần một nhánh LLM riêng).
- Reasoning dài (Moshi là một dialogue model cỡ 8B, không phải Claude/GPT-4).
- Độ chính xác thông tin (factual accuracy) với các chủ đề chuyên biệt.
- Phần lớn các use case enterprise production (năm 2026 vẫn dùng pipeline).

## Ứng Dụng

| Tình huống | Lựa chọn |
|-----------|------|
| Voice companion latency thấp nhất | Moshi |
| Cuộc gọi dịch trực tiếp | Hibiki |
| Voice demo / research | Moshi, CSM |
| Enterprise agent có tool | Pipeline (Lesson 12), không phải Moshi |
| TTS custom-voice theo context | Sesame CSM |
| Speech-to-speech, đa ngôn ngữ bất kỳ | GPT-4o Realtime hoặc Gemini 2.5 Live (commercial) |

## Cạm Bẫy

- **Tool calling hạn chế.** Moshi là một dialogue model, không phải một agent framework. Kết hợp với pipeline khi cần tool.
- **Điều kiện hóa giọng cụ thể (specific-voice conditioning).** Moshi dùng một persona đã được huấn luyện sẵn duy nhất; cloning giọng là một lần huấn luyện riêng.
- **Độ phủ ngôn ngữ.** Pháp + Anh rất tốt; các ngôn ngữ khác còn hạn chế. Hibiki-Zero giúp cải thiện điều này, nhưng bạn vẫn cần dữ liệu huấn luyện.
- **Chi phí tài nguyên.** Một phiên Moshi đầy đủ chiếm giữ một GPU slot; không phải là pattern deploy dạng shared-tenant giá rẻ.

## Sản Phẩm Bàn Giao

Lưu thành `outputs/skill-duplex-pipeline.md`. Chọn kiến trúc pipeline hay full-duplex cho một khối lượng công việc voice-agent, kèm lý do.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Nó mô phỏng kiến trúc hai luồng + inner-monologue một cách tượng trưng.
2. **Trung bình.** Tải Moshi từ HuggingFace, chạy server, thử nghiệm một cuộc hội thoại. Đo latency thực tế (wall-clock) từ lúc người dùng dứt lời đến lúc Moshi bắt đầu phản hồi.
3. **Khó.** Lấy pipeline agent ở Lesson 12 của bạn và so sánh P50 latency với Moshi trên 20 câu test đã được ghép cặp. Viết nhận xét về khi nào pipeline vẫn thắng về mặt kiến trúc.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Full-duplex | Nghe và nói cùng lúc | Hai luồng audio hoạt động đồng thời trên cùng một model. |
| Inner monologue | Luồng text của model | Moshi sinh ra text token song song với đầu ra audio của nó. |
| Depth transformer | Bộ dự đoán liên-codebook | Transformer nhỏ dự đoán 8 codebook trong một frame 80 ms. |
| Mimi | Codec của Kyutai | 12.5 Hz × 8 codebook; kết hợp semantic + acoustic; là nền tảng của Moshi. |
| Streaming S2S | Audio → audio trực tiếp | Dịch/hội thoại theo từng chunk, không qua các giai đoạn pipeline. |
| Back-channeling | Phản ứng kiểu "ừm" | Moshi có thể phát ra các phản hồi nhỏ mà không làm gián đoạn lượt nói của nó. |

## Đọc Thêm

- [Défossez et al. (2024). Moshi - speech-text foundation model](https://arxiv.org/html/2410.00037v2) - bài báo gốc.
- [Kyutai Labs (2026). Hibiki-Zero](https://arxiv.org/abs/2602.12345) - dịch streaming không cần dữ liệu aligned.
- [Sesame (2025). Crossing the uncanny valley of voice](https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice) - tài liệu kỹ thuật của CSM.
- [Kyutai - Moshi repo](https://github.com/kyutai-labs/moshi) - cài đặt + server.
- [OpenAI - Realtime API](https://platform.openai.com/docs/guides/realtime) - đối thủ commercial dạng closed.
- [Kyutai - Delayed Streams Modeling](https://github.com/kyutai-labs/delayed-streams-modeling) - framework STT/TTS bên dưới.
