# OpenAI Agents SDK: Handoffs, Guardrails, Tracing

> OpenAI Agents SDK là framework multi-agent nhẹ được xây dựng trên Responses API. Có năm primitive: Agent, Handoff, Guardrail, Session, Tracing. Handoffs là các tool được đặt tên `transfer_to_<agent>`. Guardrails kích hoạt (trip) trên input hoặc output. Tracing được bật mặc định.

**Type:** Learn + Build
**Languages:** Python (stdlib)
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 06 (Tool Use)
**Time:** ~75 phút

## Learning Objectives

- Nêu tên năm primitive của OpenAI Agents SDK.
- Giải thích handoffs: tại sao chúng được mô hình hóa như tool, tên gọi mà model nhìn thấy có dạng gì, và context được chuyển giao như thế nào.
- Phân biệt input guardrails, output guardrails, và tool guardrails; giải thích `run_in_parallel` so với chế độ blocking.
- Triển khai một runtime bằng stdlib với handoffs + guardrails + tracing kiểu span.

## The Problem

Các agent không thể ủy quyền (delegate) một cách rành mạch sẽ kết thúc bằng việc nhồi nhét mọi thứ vào một prompt duy nhất. Các agent không có guardrail có thể để lọt PII, output vi phạm chính sách, hoặc lặp vô hạn. SDK của OpenAI hệ thống hóa ba primitive giúp việc xây dựng multi-agent trở nên khả thi.

## The Concept

### Năm primitive

1. **Agent.** LLM + instructions + tools + handoffs.
2. **Handoff.** Việc ủy quyền (delegation) cho một agent khác. Được biểu diễn với model dưới dạng một tool tên `transfer_to_<agent_name>`.
3. **Guardrail.** Việc kiểm tra (validation) trên input (chỉ agent đầu tiên), output (chỉ agent cuối cùng), hoặc lời gọi tool (theo từng function tool).
4. **Session.** Lịch sử hội thoại được tự động lưu giữ qua các lượt (turn).
5. **Tracing.** Các span có sẵn cho LLM generation, tool call, handoff, guardrail.

### Handoffs như các tool

Model nhìn thấy `transfer_to_billing_agent` trong danh sách tool của nó. Việc gọi tool này báo hiệu cho runtime:

1. Sao chép context hội thoại (hoặc gộp lại (collapse) thông qua beta `nest_handoff_history`).
2. Khởi tạo agent đích với các instructions của nó.
3. Tiếp tục chạy (run) với agent đích.

Đây chính là supervisor pattern (Lesson 13 / Lesson 28) được đóng gói thành sản phẩm.

### Guardrails

Có ba loại:

- **Input guardrails.** Chạy trên input của agent đầu tiên. Từ chối các yêu cầu không an toàn hoặc nằm ngoài phạm vi trước khi có bất kỳ lời gọi LLM nào.
- **Output guardrails.** Chạy trên output của agent cuối cùng. Bắt các trường hợp rò rỉ PII, vi phạm chính sách, response bị lỗi định dạng.
- **Tool guardrails.** Chạy theo từng function tool. Kiểm tra tham số (argument), kiểm tra quyền, ghi log kiểm toán (audit) việc thực thi.

Chế độ (mode):

- **Parallel** (mặc định). LLM của guardrail chạy song song với LLM chính. Độ trễ đuôi (tail latency) thấp hơn. Nếu bị kích hoạt (trip), phần việc của LLM chính bị bỏ đi (lãng phí token).
- **Blocking** (`run_in_parallel=False`). LLM của guardrail chạy trước. Nếu bị kích hoạt, không lãng phí token nào cho lời gọi chính.

Tripwire ném ra `InputGuardrailTripwireTriggered` / `OutputGuardrailTripwireTriggered`.

### Tracing

Được bật mặc định. Mỗi lần LLM generation, tool call, handoff, và guardrail đều phát ra một span. `OPENAI_AGENTS_DISABLE_TRACING=1` để tắt tính năng này. `add_trace_processor(processor)` chuyển tiếp (fan) các span sang backend riêng của bạn song song với backend của OpenAI.

### Sessions

`Session` lưu trữ lịch sử hội thoại trong một backend (SQLite, Redis, tùy chỉnh). `Runner.run(agent, input, session=session)` tự động tải và nối thêm (append).

### Những điểm pattern này dễ sai

- **Handoff drift.** Agent A chuyển giao cho Agent B, rồi Agent B lại chuyển ngược về Agent A. Hãy thêm bộ đếm số bước chuyển (hop counter).
- **Guardrail bị lách qua (bypass).** Tool guardrails chỉ kích hoạt trên các function tool; các tool có sẵn (built-in) (đọc file, web fetch) cần chính sách riêng.
- **Over-tracing.** Nội dung nhạy cảm nằm trong span. Nên kết hợp với các quy tắc capture nội dung của OTel GenAI (Lesson 23), lưu trữ nội dung bên ngoài và chỉ tham chiếu bằng ID.

## Build It

`code/main.py` triển khai hình dạng (shape) của SDK bằng stdlib:

- `Agent`, `FunctionTool`, `Handoff` (dưới dạng một function tool mang ngữ nghĩa chuyển giao).
- `Runner` với input/output/tool guardrails, cơ chế điều phối (dispatch) handoff, và hop counter.
- Một bộ phát span đơn giản để minh họa hình dạng của trace.
- Một triage agent chuyển giao cho billing hoặc support tùy theo truy vấn của người dùng; guardrail kích hoạt trên một input.

Chạy nó:

```
python3 code/main.py
```

Trace cho thấy hai lần handoff thành công, một lần input guardrail bị kích hoạt, và một cây span mô phỏng lại đúng những gì SDK thật phát ra.

## Use It

- **OpenAI Agents SDK** cho các sản phẩm ưu tiên OpenAI (OpenAI-first).
- **Claude Agent SDK** (Lesson 17) cho các sản phẩm ưu tiên Claude (Claude-first).
- **LangGraph** (Lesson 13) khi bạn muốn state tường minh và khả năng resume bền vững (durable).
- **Custom** khi bạn cần kiểm soát chính xác (voice, đa nhà cung cấp, triển khai liên kết/federated).

## Ship It

`outputs/skill-agents-sdk-scaffold.md` dựng khung (scaffold) cho một ứng dụng Agents SDK với một triage agent, các handoff, input/output/tool guardrails, kho lưu session, và một trace processor.

## Exercises

1. Thêm một hop counter cho handoff: từ chối sau N lần chuyển giao. Trace lại hành vi này.
2. Triển khai `nest_handoff_history` như một tùy chọn, gộp các message trước đó thành một bản tóm tắt trước khi chuyển giao.
3. Viết một blocking output guardrail. So sánh độ trễ trên các prompt sẽ kích hoạt guardrail so với các prompt vượt qua được.
4. Kết nối `add_trace_processor` với một JSON logger. Nó phát ra hình dạng dữ liệu nào cho mỗi span?
5. Đọc tài liệu của SDK. Chuyển (port) bản mẫu (toy) bằng stdlib của bạn sang `openai-agents-python`. Bạn đã mô hình hóa sai điều gì?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|------------------------|
| Agent | "LLM + instructions" | Loại agent trong SDK; sở hữu các tool và handoff |
| Handoff | "Transfer" | Tool mà model gọi để ủy quyền cho một agent khác |
| Guardrail | "Policy check" | Việc kiểm tra trên input / output / lời gọi tool |
| Tripwire | "Guardrail trip" | Exception được ném ra khi guardrail từ chối |
| Session | "History store" | Bộ nhớ hội thoại được lưu giữ giữa các lần chạy |
| Tracing | "Spans" | Khả năng quan sát (observability) có sẵn trên LLM + tool + handoff + guardrail |
| Blocking guardrail | "Sequential check" | Guardrail chạy trước; không lãng phí token khi bị kích hoạt |
| Parallel guardrail | "Concurrent check" | Guardrail chạy song song; độ trễ thấp hơn, lãng phí token khi bị kích hoạt |

## Further Reading

- [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/), các primitive, handoffs, guardrails, tracing
- [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview), phiên bản tương ứng dành cho Claude
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents), khi nào nên cân nhắc dùng handoff
- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), chuẩn mà các span của Agents SDK ánh xạ tới
