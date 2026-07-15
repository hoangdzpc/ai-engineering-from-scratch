# A2A, Agent-to-Agent Protocol

> MCP là agent-to-tool. A2A (Agent2Agent) là agent-to-agent, một protocol mở cho phép các agent opaque (không lộ nội tại) được xây trên các framework khác nhau hợp tác với nhau. Được Google phát hành vào tháng 4/2025, chuyển giao cho Linux Foundation vào tháng 6/2025, đạt v1.0 vào tháng 4/2026 với hơn 150 tổ chức hỗ trợ bao gồm AWS, Cisco, Microsoft, Salesforce, SAP, và ServiceNow. Nó đã hấp thụ ACP của IBM và bổ sung thêm extension thanh toán AP2. Bài học này đi qua Agent Card, Task lifecycle, và hai transport binding.

**Type:** Build
**Languages:** Python (stdlib, Agent Card + Task harness)
**Prerequisites:** Phase 13 · 06 (MCP fundamentals), Phase 13 · 08 (MCP client)
**Time:** ~75 phút

## Mục Tiêu Học Tập

- Phân biệt use case agent-to-tool (MCP) với agent-to-agent (A2A).
- Publish một Agent Card tại `/.well-known/agent.json` gồm skills và metadata endpoint.
- Đi qua Task lifecycle (submitted → working → input-required → completed / failed / canceled / rejected).
- Sử dụng Message có Parts (text, file, data) và Artifact làm output.

## Vấn Đề

Một agent customer-service cần ủy quyền (delegate) việc viết report cho một agent writer chuyên biệt. Các lựa chọn trước khi có A2A:

- Custom REST API. Hoạt động được, nhưng mỗi cặp kết nối đều là giải pháp riêng lẻ (one-off).
- Shared codebase. Đòi hỏi cả hai agent phải chạy cùng một framework.
- MCP. Không phù hợp: MCP dùng để gọi tool, không phải để hai agent hợp tác với nhau trong khi vẫn giữ được tính opaque (không lộ) của reasoning nội tại mỗi agent.

A2A lấp đầy khoảng trống này. Nó mô hình hóa tương tác dưới dạng một agent gửi một Task cho agent khác, có lifecycle, message, và artifact. Trạng thái nội tại của agent được gọi vẫn giữ tính opaque, caller chỉ thấy được các state transition của task và output cuối cùng.

A2A là protocol kiểu "để các agent thuộc nhiều framework khác nhau nói chuyện được với nhau". Nó không thay thế MCP; cả hai bổ trợ cho nhau.

## Khái Niệm

### Agent Card

Mọi agent tuân thủ A2A đều publish một card tại `/.well-known/agent.json`:

```json
{
  "schemaVersion": "1.0",
  "name": "research-agent",
  "description": "Summarizes academic papers and drafts citations.",
  "url": "https://research.example.com/a2a",
  "version": "1.2.0",
  "skills": [
    {
      "id": "summarize_paper",
      "name": "Summarize a paper",
      "description": "Read a paper PDF and produce a 3-paragraph summary.",
      "inputModes": ["text", "file"],
      "outputModes": ["text", "artifact"]
    }
  ],
  "capabilities": {"streaming": true, "pushNotifications": true}
}
```

Discovery dựa trên URL: fetch card, biết được URL của endpoint A2A, liệt kê (enumerate) các skill.

### Signed Agent Cards (AP2)

Extension AP2 (tháng 9/2025) bổ sung chữ ký mã hóa (cryptographic signature) cho Agent Card. Publisher tự ký card của mình bằng JWT; consumer verify lại. Việc này ngăn chặn impersonation (giả mạo).

### Task lifecycle

```
submitted -> working -> completed | failed | canceled | rejected
             -> input_required -> working (loop via message)
```

Client khởi tạo bằng `tasks/send`. Agent được gọi sẽ chuyển qua các state; client subscribe để nhận state update qua SSE hoặc poll.

### Messages và Parts

Một message mang theo một hoặc nhiều Part:

- `text`, nội dung dạng plain text.
- `file`, blob base64 kèm mimeType.
- `data`, payload JSON có kiểu (typed), input có cấu trúc cho agent được gọi.

Ví dụ:

```json
{
  "role": "user",
  "parts": [
    {"type": "text", "text": "Summarize this paper."},
    {"type": "file", "file": {"name": "paper.pdf", "mimeType": "application/pdf", "bytes": "..."}},
    {"type": "data", "data": {"targetLength": "3 paragraphs"}}
  ]
}
```

### Artifacts

Output là các Artifact, không phải raw string. Một Artifact là một output có tên và có kiểu (named, typed):

```json
{
  "name": "summary",
  "parts": [{"type": "text", "text": "..."}],
  "mimeType": "text/markdown"
}
```

Artifact có thể được stream theo từng chunk. Caller sẽ tích lũy (accumulate) lại.

### Hai transport binding

1. **JSON-RPC qua HTTP.** Endpoint `/a2a`, POST cho request, SSE tùy chọn cho streaming. Binding mặc định.
2. **gRPC.** Dành cho môi trường doanh nghiệp nơi gRPC vốn đã native.

Cả hai binding đều mang cùng một logical message shape.

### Bảo toàn tính Opacity

Một nguyên tắc thiết kế then chốt: trạng thái nội tại của agent được gọi là opaque. Caller chỉ thấy được task state và artifact. Chain-of-thought của agent được gọi, các tool call của nó, việc nó delegate cho sub-agent, tất cả đều vô hình. Điều này khác với MCP, nơi tool call là transparent (minh bạch).

Lý do: A2A cho phép các đối thủ cạnh tranh hợp tác với nhau mà không phải để lộ nội tại. A2A có thể đơn giản là "gọi agent customer-service này" mà caller không cần biết agent đó implement service ra sao.

### Dòng thời gian

- **2025-04-09.** Google công bố A2A.
- **2025-06-23.** Chuyển giao cho Linux Foundation.
- **2025-08.** Hấp thụ ACP của IBM.
- **2025-09.** Extension AP2 (Agent Payments) ra mắt.
- **2026-04.** v1.0 phát hành với hơn 150 tổ chức hỗ trợ.

### Mối quan hệ với MCP

| Khía cạnh | MCP | A2A |
|-----------|-----|-----|
| Use case | Agent-to-tool | Agent-to-agent |
| Opacity | Tool call minh bạch (transparent) | Reasoning nội tại opaque |
| Caller điển hình | Agent runtime | Agent khác |
| State | Kết quả tool-call | Task có lifecycle |
| Authorization | OAuth 2.1 (Phase 13 · 16) | Agent Card ký bằng JWT (AP2) |
| Transport | Stdio / Streamable HTTP | JSON-RPC qua HTTP / gRPC |

Dùng MCP khi bạn muốn invoke một tool cụ thể. Dùng A2A khi bạn muốn delegate toàn bộ một task cho agent khác. Nhiều hệ thống production dùng cả hai: một agent dùng MCP cho tool layer và A2A cho collaboration layer.

## Thực Hành

`code/main.py` triển khai một harness A2A tối giản: một research agent publish card của nó, một writer agent nhận một `tasks/send` với các part gồm một PDF và một instruction dạng text, chuyển qua working → input_required → working → completed, rồi trả về một text artifact. Toàn bộ dùng stdlib; dùng in-memory transport để tập trung vào message shape.

Những điểm cần chú ý:

- Shape JSON của Agent Card.
- Việc gán task id và các state transition.
- Message có part thuộc nhiều kiểu khác nhau (mixed-type).
- Nhánh input-required xảy ra giữa chừng task.
- Việc trả về artifact khi hoàn tất (completion).

## Đóng Gói (Ship It)

Bài học này tạo ra `outputs/skill-a2a-agent-spec.md`. Với một agent mới cần có thể được gọi bởi agent khác làm input, skill này sẽ tạo ra JSON của Agent Card, schema của skill, và blueprint endpoint.

## Bài Tập

1. Chạy `code/main.py`. Trace toàn bộ Task lifecycle, bao gồm cả điểm dừng input-required, nơi agent được gọi yêu cầu làm rõ (clarification).

2. Thêm một Agent Card đã ký. Ký bằng HMAC trên JSON canonical của card. Viết một verifier và xác nhận nó fail khi card bị mutate.

3. Triển khai task streaming: writer agent phát ra ba artifact chunk tăng dần qua SSE và caller tích lũy (accumulate) lại chúng.

4. Thiết kế một A2A agent bọc (wrap) một MCP server. Map mỗi MCP tool sang một A2A skill. Ghi chú lại trade-off, phần opacity nào đã bị mất?

5. Đọc thông báo A2A v1.0 và xác định một tính năng chưa được framework nào implement tính đến tháng 4/2026. (Gợi ý: nó liên quan đến multi-hop task delegation.)

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| A2A | "Agent-to-Agent protocol" | Protocol mở cho việc hợp tác agent theo kiểu opaque |
| Agent Card | "`.well-known/agent.json`" | Metadata đã publish, mô tả skill và endpoint của một agent |
| Skill | "Một unit có thể gọi được" | Một operation có tên mà agent hỗ trợ (tương tự MCP tool) |
| Task | "Đơn vị delegation" | Một work item có lifecycle và artifact cuối cùng |
| Message | "Input của task" | Mang theo các Part (text, file, data) |
| Part | "Chunk có kiểu" | Phần tử `text` / `file` / `data` của một message |
| Artifact | "Output của task" | Output có tên, có kiểu, được trả về khi hoàn tất |
| AP2 | "Agent Payments Protocol" | Extension ký Agent Card phục vụ trust và thanh toán |
| Opacity | "Hợp tác kiểu black-box" | Nội tại của agent được gọi bị ẩn khỏi caller |
| Input-required | "Task tạm dừng" | State trong lifecycle khi agent cần thêm thông tin |

## Đọc Thêm

- [a2a-protocol.org](https://a2a-protocol.org/latest/), spec A2A chuẩn (canonical)
- [a2aproject/A2A, GitHub](https://github.com/a2aproject/A2A), implementation tham chiếu và SDK
- [Linux Foundation, thông cáo báo chí ra mắt A2A](https://www.linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents), chuyển giao quản trị tháng 6/2025
- [Google Cloud, nâng cấp protocol A2A](https://cloud.google.com/blog/products/ai-machine-learning/agent2agent-protocol-is-getting-an-upgrade), roadmap và đà phát triển từ đối tác
- [Google Dev, mốc A2A 1.0](https://discuss.google.dev/t/the-a2a-1-0-milestone-ensuring-and-testing-backward-compatibility/352258), release note v1.0 và hướng dẫn backward-compat
