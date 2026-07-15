# OpenTelemetry GenAI, Trace Tool Calls xuyên suốt từ đầu đến cuối

> Một agent gọi năm tool, ba MCP server, và hai sub-agent. Bạn cần một trace duy nhất bao trùm toàn bộ. OpenTelemetry GenAI semantic conventions (các attribute ổn định từ v1.37 trở lên) là chuẩn của năm 2026, được Datadog, Langfuse, Arize Phoenix, OpenLLMetry, và AgentOps hỗ trợ native. Bài học này liệt kê các attribute bắt buộc, đi qua span hierarchy (agent → LLM → tool), và cung cấp một stdlib span emitter mà bạn có thể cắm vào bất kỳ OTel exporter nào.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, OTel span emitter)
**Kiến thức cần có trước:** Phase 13 · 07 (MCP server), Phase 13 · 08 (MCP client)
**Thời gian:** ~75 phút

## Mục Tiêu Học Tập

- Nêu tên các attribute OTel GenAI bắt buộc cho một LLM span và một tool-execution span.
- Xây dựng một trace hierarchy bao phủ agent loop, LLM call, tool call, và MCP client dispatch.
- Quyết định nội dung nào nên capture (opt-in) và nội dung nào nên redact (mặc định).
- Emit span đến một local collector (Jaeger, Langfuse) mà không cần viết lại tool code.

## Vấn Đề

Một buổi debug hồi tháng 2 năm 2026: user báo cáo "agent của tôi đôi khi mất 30 giây để phản hồi, đôi khi chỉ 3 giây." Không có trace nào. Log chỉ cho thấy LLM call, không thấy tool dispatch, không thấy MCP server round-trip, không thấy sub-agent. Bạn phải đoán. Cuối cùng cũng tìm ra: một MCP server thỉnh thoảng bị treo do cold-start.

Không có tracing từ đầu đến cuối, bạn không thể tìm ra điều này. OTel GenAI giải quyết vấn đề đó.

Các convention này được chốt trong giai đoạn 2025-2026 bởi nhóm OpenTelemetry semantic-conventions. Chúng định nghĩa tên attribute ổn định để Datadog, Langfuse, Phoenix, OpenLLMetry, và AgentOps đều parse cùng một loại span. Instrument một lần, ship đến bất kỳ backend nào.

## Khái Niệm

### Span hierarchy

```
agent.invoke_agent  (top, INTERNAL span)
 ├── llm.chat       (CLIENT span)
 ├── tool.execute   (INTERNAL)
 │    └── mcp.call  (CLIENT span)
 ├── llm.chat       (CLIENT span)
 └── subagent.invoke (INTERNAL)
```

Toàn bộ được nest dưới một trace id duy nhất. Span id liên kết các mối quan hệ parent-child.

### Các attribute bắt buộc

Theo semconv 2025-2026:

- `gen_ai.operation.name`, `"chat"`, `"text_completion"`, `"embeddings"`, `"execute_tool"`, `"invoke_agent"`.
- `gen_ai.provider.name`, `"openai"`, `"anthropic"`, `"google"`, `"azure_openai"`.
- `gen_ai.request.model`, chuỗi model được yêu cầu (ví dụ `"gpt-4o-2024-08-06"`).
- `gen_ai.response.model`, model thực sự được dùng để phục vụ.
- `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens`.
- `gen_ai.response.id`, response id của provider dùng để đối chiếu (correlation).

Đối với tool span:

- `gen_ai.tool.name`, định danh tool.
- `gen_ai.tool.call.id`, id của lần gọi cụ thể.
- `gen_ai.tool.description`, mô tả tool (tùy chọn).

Đối với agent span:

- `gen_ai.agent.name` / `gen_ai.agent.id` / `gen_ai.agent.description`.

### Span kind

- `SpanKind.CLIENT` cho các lệnh gọi vượt qua ranh giới process (LLM provider, MCP server).
- `SpanKind.INTERNAL` cho các bước trong vòng lặp riêng của agent và cho việc thực thi tool.

### Opt-in content capture

Mặc định, span chỉ mang metric và timing, không mang prompt hay completion. Payload lớn và PII bị tắt mặc định. Đặt `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` cùng các biến môi trường content-capture cụ thể để bao gồm nội dung. Cân nhắc kỹ trước khi bật trong môi trường production.

### Event trên span

Các event ở cấp token có thể được thêm dưới dạng span event:

- `gen_ai.content.prompt`, các message đầu vào.
- `gen_ai.content.completion`, các message đầu ra.
- `gen_ai.content.tool_call`, tool call được ghi lại.

Các event được sắp theo thứ tự thời gian trong một span để phục vụ replay chi tiết.

### Exporter

Span của OTel export đến:

- **Jaeger / Tempo.** OSS, tự triển khai on-prem.
- **Langfuse.** Chuyên biệt cho LLM observability, trực quan hóa mức sử dụng token.
- **Arize Phoenix.** Kết hợp cả eval và tracing.
- **Datadog.** Thương mại, parse native các attribute `gen_ai.*`.
- **Honeycomb.** Column-oriented, thuận tiện cho việc query.

Tất cả đều nói OTLP, wire format chung. Code của bạn không cần quan tâm exporter nào được dùng.

### Propagation qua MCP

Khi một MCP client gọi một server, hãy inject header W3C traceparent vào request. Streamable HTTP hỗ trợ header chuẩn. Stdio không mang header HTTP native; roadmap 2026 của spec đang bàn về việc thêm một field `_meta.traceparent` vào các lệnh gọi JSON-RPC.

Cho đến khi tính năng đó được ship: hãy đưa traceparent vào `_meta` của mỗi request theo cách thủ công. Server sẽ log lại trace id.

### Metrics

Bên cạnh span, GenAI semconv còn định nghĩa các metric:

- `gen_ai.client.token.usage`, histogram.
- `gen_ai.client.operation.duration`, histogram.
- `gen_ai.tool.execution.duration`, histogram.

Dùng các metric này cho dashboard không cần chi tiết theo từng lệnh gọi.

### Lớp AgentOps

AgentOps (thành lập năm 2024) chuyên về GenAI observability. Nó wrap các framework phổ biến (LangGraph, Pydantic AI, CrewAI) để tự động emit OTel span. Hữu ích nếu stack của bạn dùng một framework được hỗ trợ; nếu không thì dùng instrumentation thủ công.

## Thực Hành

`code/main.py` emit các span có định dạng OTel ra stdout (theo kiểu OTLP-JSON) cho một agent gọi một LLM, dispatch hai tool, và thực hiện một MCP round-trip. Không có exporter thật, bài học này tập trung vào hình dạng span và tập attribute. Dán output vào một viewer tương thích OTLP hoặc đơn giản là đọc trực tiếp.

Những điều cần chú ý:

- Trace id được chia sẻ trên tất cả các span.
- Các liên kết parent-child được mã hóa qua `parentSpanId`.
- Các attribute `gen_ai.*` bắt buộc đều được điền đầy đủ.
- Content capture mặc định tắt; một kịch bản bật nó lên qua biến môi trường.

## Sản Phẩm Bàn Giao

Bài học này tạo ra `outputs/skill-otel-genai-instrumentation.md`. Với một codebase agent cho trước, skill này tạo ra một kế hoạch instrumentation, gồm: nơi cần thêm span, những attribute nào cần điền, và exporter nào cần nhắm tới.

## Bài Tập

1. Chạy `code/main.py`. Đếm số span và xác định span nào là CLIENT, span nào là INTERNAL.

2. Bật content capture (qua biến môi trường) và xác nhận các event `gen_ai.content.prompt` và `gen_ai.content.completion` xuất hiện. Ghi chú lại các hệ lụy liên quan đến PII.

3. Thêm metric tool-execution `gen_ai.tool.execution.duration` và emit nó dưới dạng một histogram sample cho mỗi lần gọi.

4. Truyền một traceparent từ một parent agent span vào field `_meta.traceparent` của một MCP request. Xác minh rằng MCP server sẽ thấy cùng một trace id.

5. Đọc spec OTel GenAI semconv. Xác định một attribute được liệt kê trong semconv mà code của bài học này KHÔNG emit. Thêm attribute đó vào.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| OTel | "OpenTelemetry" | Chuẩn mở cho trace, metric, log |
| GenAI semconv | "GenAI semantic conventions" | Tên attribute ổn định cho span LLM / tool / agent |
| `gen_ai.*` | "Namespace của attribute" | Tất cả attribute GenAI đều dùng chung tiền tố này |
| Span | "Timed operation" | Một đơn vị công việc có thời điểm bắt đầu, kết thúc, và các attribute |
| Trace | "Cross-span ancestry" | Cây các span cùng chung một trace id |
| SpanKind | "CLIENT / SERVER / INTERNAL" | Gợi ý về hướng của span |
| OTLP | "OpenTelemetry Line Protocol" | Wire format dành cho exporter |
| Opt-in content | "Prompt / completion capture" | Mặc định tắt; dùng biến môi trường để bật |
| traceparent | "W3C header" | Truyền trace context qua các service |
| Exporter | "Backend-specific shipper" | Component gửi span đến Jaeger / Datadog / v.v. |

## Đọc Thêm

- [OpenTelemetry, GenAI semconv](https://opentelemetry.io/docs/specs/semconv/gen-ai/), các convention chuẩn cho span, metric, và event của GenAI
- [OpenTelemetry, GenAI spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/), danh sách attribute của span LLM và tool-execution
- [OpenTelemetry, GenAI agent spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/), span `invoke_agent` ở cấp agent
- [open-telemetry/semantic-conventions, GenAI spans](https://github.com/open-telemetry/semantic-conventions/blob/main/docs/gen-ai/gen-ai-spans.md), nguồn gốc chính thức trên GitHub
- [Datadog, LLM OTel semantic convention](https://www.datadoghq.com/blog/llm-otel-semantic-convention/), hướng dẫn tích hợp thực tế trong production
