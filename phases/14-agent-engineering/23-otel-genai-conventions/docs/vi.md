# OpenTelemetry GenAI Semantic Conventions

> GenAI SIG của OpenTelemetry (ra mắt tháng 4/2024) định nghĩa schema chuẩn cho telemetry của agent. Tên span, attribute, và quy tắc content-capture hội tụ giữa các vendor, nhờ đó agent trace mang cùng một ý nghĩa dù ở Datadog, Grafana, Jaeger, hay Honeycomb.

**Loại:** Learn + Build
**Ngôn ngữ:** Python (stdlib)
**Kiến thức nền:** Phase 14 · 13 (LangGraph), Phase 14 · 24 (Observability Platforms)
**Thời lượng:** ~60 phút

## Mục tiêu học tập

- Gọi tên được các nhóm span của GenAI: model/client, agent, tool.
- Phân biệt được span `invoke_agent` loại CLIENT với INTERNAL, và khi nào dùng loại nào.
- Liệt kê được các attribute cấp cao nhất của GenAI: tên provider, model được request, ID của data source.
- Giải thích được hợp đồng content-capture: opt-in, `OTEL_SEMCONV_STABILITY_OPT_IN`, khuyến nghị dùng external reference.

## Vấn đề

Mỗi vendor lại tự bịa ra tên span của riêng mình. Đội ops rốt cuộc phải dựng dashboard riêng cho từng framework. GenAI SIG của OpenTelemetry giải quyết vấn đề này bằng cách định nghĩa một chuẩn duy nhất để toàn bộ hệ sinh thái hướng tới.

## Khái niệm

### Các nhóm span

1. **Span model / client.** Bao phủ các lệnh gọi LLM thô. Được phát ra bởi SDK của provider (Anthropic, OpenAI, Bedrock) và bởi các model adapter của framework.
2. **Span agent.** `create_agent` (khi agent được khởi tạo) và `invoke_agent` (khi agent chạy).
3. **Span tool.** Mỗi lần tool được gọi sẽ có một span; span này được nối với span agent qua quan hệ parent-child.

### Cách đặt tên span agent

- Tên span: `invoke_agent {gen_ai.agent.name}` nếu agent có tên; nếu không thì mặc định là `invoke_agent`.
- Loại span (span kind):
  - **CLIENT**, dùng cho các agent service từ xa (OpenAI Assistants API, Bedrock Agents).
  - **INTERNAL**, dùng cho các agent framework chạy in-process (LangChain, CrewAI, ReAct cục bộ).

### Các attribute chính

- `gen_ai.provider.name`, giá trị như `anthropic`, `openai`, `aws.bedrock`, `google.vertex`.
- `gen_ai.request.model`, ID của model được request.
- `gen_ai.response.model`, model thực sự được dùng (có thể khác model được request do routing).
- `gen_ai.agent.name`, định danh của agent.
- `gen_ai.operation.name`, giá trị như `chat`, `completion`, `invoke_agent`, `tool_call`.
- `gen_ai.data_source.id`, dùng cho RAG: cho biết corpus hoặc store nào đã được truy vấn.

Ngoài ra còn có các convention riêng cho từng công nghệ cụ thể như Anthropic, Azure AI Inference, AWS Bedrock, OpenAI.

### Content capture

Quy tắc mặc định: các instrumentation KHÔNG NÊN capture input/output theo mặc định. Việc capture chỉ diễn ra khi opt-in qua:

- `gen_ai.system_instructions`
- `gen_ai.input.messages`
- `gen_ai.output.messages`

Mẫu hình khuyến nghị cho production: lưu nội dung ở bên ngoài (S3, log store của bạn), và chỉ ghi lại reference trên span (là các pointer ID, không phải văn bản gốc). Đây chính là cơ chế phòng thủ chống content-poisoning ở Lesson 27, được tích hợp thẳng vào observability.

### Tính ổn định (Stability)

Tính đến tháng 3/2026, phần lớn các convention vẫn ở dạng experimental. Để opt-in vào bản preview ổn định hơn, dùng:

```
OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental
```

Datadog từ v1.37 trở lên map các attribute của GenAI trực tiếp vào schema LLM Observability của họ. Các backend khác (Grafana, Honeycomb, Jaeger) hỗ trợ dùng thẳng các attribute thô.

### Những chỗ pattern này hay bị làm sai

- **Capture toàn bộ prompt vào span.** PII, secret, dữ liệu khách hàng lọt vào trace mà đội ops có thể đọc được. Hãy lưu bên ngoài.
- **Thiếu `gen_ai.provider.name`.** Dashboard đa provider sẽ hỏng khi thiếu thông tin attribution.
- **Span không có liên kết parent.** Span tool bị mồ côi. Luôn phải propagate context.
- **Không set stability opt-in.** Attribute của bạn có thể bị đổi tên khi backend nâng cấp.

## Thực hành xây dựng

`code/main.py` cài đặt một span emitter bằng stdlib, tuân theo đúng convention của GenAI:

- `Span` với schema attribute chuẩn GenAI.
- `Tracer` với `start_span`, hỗ trợ context lồng nhau.
- Một kịch bản chạy agent phát ra: `create_agent`, `invoke_agent` (INTERNAL), span riêng cho từng tool, span `chat` cho các lệnh gọi LLM.
- Một chế độ content-capture lưu prompt ra bên ngoài và ghi lại ID trên span.

Chạy thử:

```
python3 code/main.py
```

Kết quả: một cây span đầy đủ các attribute GenAI bắt buộc, cùng một "external store" thể hiện các content reference đã opt-in.

## Ứng dụng thực tế

- **Datadog LLM Observability** (v1.37+) map attribute trực tiếp.
- **Langfuse / Phoenix / Opik** (Lesson 24), tự động instrument cả hệ sinh thái.
- **Jaeger / Honeycomb / Grafana Tempo**, dùng OTel trace thô; tự dựng dashboard từ attribute của GenAI.
- **Self-hosted**, chạy OTel Collector với một processor cho GenAI.

## Triển khai

`outputs/skill-otel-genai.md` gắn các span OTel GenAI vào một agent đã có sẵn, kèm mặc định content-capture và lưu trữ external-reference.

## Bài tập

1. Instrument vòng lặp ReAct ở Lesson 01 của bạn với `invoke_agent` (INTERNAL) cộng span cho từng tool. Gửi dữ liệu đến một instance Jaeger.
2. Thêm content capture ở chế độ "chỉ dùng reference": prompt lưu vào SQLite, attribute trên span chỉ mang theo row ID.
3. Đọc spec của `gen_ai.data_source.id`. Tích hợp nó vào phần tìm kiếm Mem0 ở Lesson 09 của bạn.
4. Set `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` và kiểm tra xem attribute của bạn có bị collector đổi tên hay không.
5. Dựng một dashboard: "lỗi của tool nào tương quan với model nào" chỉ dựa trên attribute của GenAI.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| GenAI SIG | "Nhóm GenAI của OpenTelemetry" | Working group của OTel định nghĩa schema |
| invoke_agent | "Span của agent" | Tên của span đại diện cho một lần chạy agent |
| CLIENT span | "Lệnh gọi từ xa" | Span cho một lệnh gọi đến agent service từ xa |
| INTERNAL span | "Chạy in-process" | Span cho một lần chạy agent in-process |
| gen_ai.provider.name | "Provider" | anthropic / openai / aws.bedrock / google.vertex |
| gen_ai.data_source.id | "Nguồn RAG" | Corpus/store nào có kết quả truy vấn khớp |
| Content capture | "Log prompt" | Capture message theo dạng opt-in; lưu bên ngoài khi ở production |
| Stability opt-in | "Chế độ preview" | Biến môi trường để pin các convention experimental |

## Đọc thêm

- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), bản spec gốc
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/), có sẵn span GenAI theo mặc định
- [AutoGen v0.4 (Microsoft Research)](https://www.microsoft.com/en-us/research/articles/autogen-v0-4-reimagining-the-foundation-of-agentic-ai-for-scale-extensibility-and-robustness/), đã tích hợp sẵn span OTel
- [Claude Agent SDK](https://platform.claude.com/docs/en/agent-sdk/overview), propagate trace context theo chuẩn W3C
