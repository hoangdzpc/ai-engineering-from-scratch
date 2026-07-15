# Production Runtime: Queue, Event, Cron

> Các agent chạy production dựa trên sáu dạng runtime: request-response, streaming, durable execution, queue-based background, event-driven, và scheduled. Hãy chọn dạng runtime trước khi chọn framework. Observability là yếu tố mang tính sống còn (load-bearing) ở mọi dạng runtime.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn)
**Kiến thức cần có trước:** Phase 14 · 13 (LangGraph), Phase 14 · 22 (Voice)
**Thời gian:** ~60 phút

## Mục Tiêu Học Tập

- Nêu tên sáu dạng production runtime và gắn mỗi dạng với một framework / mẫu sản phẩm tương ứng.
- Giải thích vì sao durable execution (LangGraph) quan trọng đối với các tác vụ dài hơi (long-horizon).
- Mô tả runtime dạng event-driven và khi nào Claude Managed Agents phù hợp.
- Giải thích luận điểm "observability mang tính load-bearing" đối với các agent nhiều bước.

## Vấn Đề

Các agent chạy production thất bại theo những cách mà một Jupyter notebook không bao giờ lộ ra: timeout mạng ở bước 37, người dùng cúp máy giữa cuộc gọi voice, cron job chết khi máy khởi động lại, background worker cạn bộ nhớ. Dạng runtime quyết định loại lỗi nào có thể "sống sót" được.

## Khái Niệm

### Request-response

- HTTP đồng bộ. Người dùng chờ cho tới khi hoàn tất.
- Chỉ khả thi cho các tác vụ ngắn (<30 giây).
- Các stack: Agno (Python + FastAPI), Mastra (TypeScript + Express/Hono/Fastify/Koa).
- Observability: access log HTTP tiêu chuẩn kết hợp OTel span.

### Streaming

- SSE hoặc WebSocket cho output trả dần (progressive).
- LiveKit mở rộng mô hình này sang WebRTC cho voice/video (Bài 22).
- Các stack: bất kỳ framework nào hỗ trợ streaming kết hợp frontend xử lý được SSE/WS.
- Observability: thời gian xử lý theo từng chunk, độ trễ token đầu tiên (first-token latency), độ trễ đuôi (tail latency).

### Durable execution

- State được checkpoint sau mỗi bước; tự động resume khi gặp lỗi.
- Mô hình actor của AutoGen v0.4 cô lập lỗi vào đúng một agent (Bài 14).
- Đây là điểm khác biệt cốt lõi của LangGraph (Bài 13).
- Thiết yếu khi số bước không xác định trước và chi phí phục hồi (recovery cost) cao.

### Queue-based / background

- Job vào hàng đợi (queue), worker lấy ra xử lý, kết quả trả về qua webhook hoặc pub/sub.
- Thiết yếu đối với các agent long-horizon (hàng chục tới hàng trăm bước mỗi tác vụ, theo thông báo computer use của Anthropic).
- Các stack: Celery (Python), BullMQ (Node), SQS + Lambda (AWS), hoặc tự xây dựng.
- Observability: độ sâu queue, phân bố độ trễ theo từng job, kích thước DLQ.

### Event-driven

- Agent đăng ký (subscribe) các trigger: email mới, PR được mở, cron chạy.
- Claude Managed Agents hỗ trợ sẵn dạng này (Bài 17).
- CrewAI Flows (Bài 15) cấu trúc hóa các workflow event-driven mang tính xác định (deterministic).
- Observability: nguồn trigger, độ trễ từ event tới lúc bắt đầu, độ trễ của agent.

### Scheduled

- Agent dạng cron, chạy định kỳ.
- Kết hợp với durable execution để một lần chạy đêm (nightly run) bị lỗi sẽ resume ở lượt kế tiếp.
- Các stack: Kubernetes CronJob kết hợp một framework durable; dạng hosted (Render cron, Vercel cron).

### Các mẫu triển khai năm 2026

- **CrewAI Flows** cho production dạng event-driven.
- **Agno** stateless FastAPI cho microservice Python.
- **Mastra** server adapter (Express, Hono, Fastify, Koa) để nhúng vào hệ thống khác.
- **Pipecat Cloud / LiveKit Cloud** cho voice được quản lý (managed) (Bài 22).
- **Claude Managed Agents** cho long-running async được hosted.

### Observability mang tính load-bearing

Nếu không có OTel GenAI span (Bài 23) kết hợp backend Langfuse/Phoenix/Opik (Bài 24), bạn không thể debug một agent nhiều bước bị lỗi ở bước 40. Đây không phải điều tùy chọn đối với production. Đó là khác biệt giữa "chúng ta debug nhanh" và "chúng ta phải chạy lại từ đầu với nhiều log hơn".

### Production runtime thường thất bại ở đâu

- **Chọn sai dạng runtime.** Dùng request-response cho một tác vụ mất 5 phút. Người dùng cúp máy; worker chồng chất; các lần retry cộng dồn.
- **Không có DLQ.** Queue worker không có dead-letter. Job lỗi biến mất không dấu vết.
- **Background work mờ đục (opaque).** Background agent chạy mà không export trace. Lỗi vô hình cho tới khi người dùng báo lại.
- **Bỏ qua durable state.** Bất kỳ lần chạy nào dài hơn 30 giây mà bạn không chấp nhận được việc phải restart lại từ đầu, đều cần durable execution.

## Xây Dựng

`code/main.py` là một demo đa dạng runtime (multi-shape) dùng thư viện chuẩn:

- Endpoint request-response (hàm thuần).
- Handler streaming (generator).
- Worker dạng queue-based có DLQ.
- Registry cho event trigger.
- Scheduler dạng cron.

Chạy nó:

```bash
python3 code/main.py
```

Output: năm trace thể hiện hành vi của từng dạng runtime trên cùng một tác vụ. Cùng logic agent, chỉ khác lớp vỏ bên ngoài. Durable execution (dạng thứ sáu) cố tình được để dành cho Bài 13 với LangGraph checkpointing.

## Áp Dụng

- **Request-response** cho UX kiểu chat.
- **Streaming** cho phản hồi trả dần.
- **Durable** cho các tác vụ long-horizon.
- **Queue** cho batch / async / chạy lâu.
- **Event** cho khả năng phản ứng (reactivity) của agent.
- **Cron** cho các việc dọn dẹp định kỳ (housekeeping: hợp nhất bộ nhớ, eval, báo cáo chi phí).

## Triển Khai

`outputs/skill-runtime-shape.md` chọn một dạng runtime cho một tác vụ và gắn kèm các yêu cầu observability tương ứng.

## Bài Tập

1. Chuyển ReAct loop ở Bài 01 của bạn sang cả sáu dạng runtime trong stack bạn đang dùng. Dạng nào phù hợp với bề mặt sản phẩm (product surface) nào?
2. Thêm DLQ vào demo dạng queue-based. Mô phỏng 10% job thất bại; hiển thị kích thước DLQ.
3. Viết một agent eval được kích hoạt bởi cron, chạy mỗi đêm trên 20 trace hàng đầu trong ngày.
4. Cài đặt streaming có backpressure: nếu client chậm, tạm dừng agent. Điều này tương tác thế nào với turn budget?
5. Đọc tài liệu Claude Managed Agents. Khi nào bạn nên chuyển một agent long-horizon tự host sang dạng managed?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Request-response | "Đồng bộ (Synchronous)" | Người dùng chờ; chỉ dành cho tác vụ ngắn |
| Streaming | "SSE / WS" | Output trả dần; UX tốt hơn; độ trễ quan sát được theo từng chunk |
| Durable execution | "Resume từ chỗ lỗi" | State được checkpoint; restart lại từ bước cuối cùng |
| Queue-based | "Job chạy nền (background)" | Producer / worker pool / DLQ |
| Event-driven | "Dựa trên trigger" | Agent phản ứng lại các sự kiện bên ngoài |
| DLQ | "Dead-letter queue" | Bãi đỗ (parking lot) cho các job thất bại |
| Claude Managed Agents | "Harness được hosted" | Long-running async được Anthropic host, kèm caching + compaction |

## Đọc Thêm

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview), chi tiết về durable execution
- [Claude Managed Agents overview](https://platform.claude.com/docs/en/managed-agents/overview), long-running async dạng hosted
- [Anthropic, Introducing computer use](https://www.anthropic.com/news/3-5-models-and-computer-use), "hàng chục tới hàng trăm bước mỗi tác vụ"
- [AutoGen v0.4 (Microsoft Research)](https://www.microsoft.com/en-us/research/articles/autogen-v0-4-reimagining-the-foundation-of-agentic-ai-for-scale-extensibility-and-robustness/), cô lập lỗi theo mô hình actor
