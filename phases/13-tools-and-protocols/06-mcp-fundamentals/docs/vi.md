# MCP Fundamentals, Primitives, Lifecycle, JSON-RPC Base

> Trước khi có MCP, mọi tích hợp đều là hàng làm riêng lẻ. Model Context Protocol, được Anthropic ra mắt lần đầu vào tháng 11/2024 và nay do Linux Foundation's Agentic AI Foundation quản lý, chuẩn hóa việc discovery và invocation để bất kỳ client nào cũng có thể giao tiếp với bất kỳ server nào. Spec 2025-11-25 định nghĩa sáu primitives (ba cho server, ba cho client), một lifecycle ba giai đoạn, và một wire format JSON-RPC 2.0. Nắm được các khái niệm này thì phần còn lại của chương MCP trong phase này chỉ còn là đọc hiểu.

**Type:** Learn
**Languages:** Python (stdlib, JSON-RPC parser)
**Prerequisites:** Phase 13 · 01 through 05 (the tool interface and function calling)
**Time:** ~45 minutes

## Learning Objectives

- Gọi tên được cả sáu MCP primitives (tools, resources, prompts thuộc server; roots, sampling, elicitation thuộc client) và nêu một use case cho mỗi cái.
- Đi qua lifecycle ba giai đoạn (initialize, operation, shutdown) và nói rõ bên nào gửi message nào ở mỗi giai đoạn.
- Parse và emit các envelope JSON-RPC 2.0 request, response, và notification.
- Giải thích capability negotiation tại `initialize` là gì và điều gì sẽ hỏng nếu thiếu nó.

## The Problem

Trước MCP, mỗi agent dùng tool đều có protocol riêng. Cursor có một hệ thống tool có hình dạng giống MCP nhưng không tương thích. Claude Desktop dùng một hệ thống khác. Extension Copilot của VS Code lại là hệ thống thứ ba. Một team xây tool "Postgres query" phải viết cùng một tool đến ba lần, mỗi lần cho API của một host khác nhau. Muốn tái sử dụng thì phải copy code.

Kết quả là một cuộc bùng nổ Cambrian của các tích hợp làm riêng lẻ, và một trần giới hạn cho tốc độ phát triển của cả hệ sinh thái.

MCP giải quyết vấn đề này bằng cách chuẩn hóa wire format. Một MCP server duy nhất chạy được trên mọi MCP client: Claude Desktop, ChatGPT, Cursor, VS Code, Gemini, Goose, Zed, Windsurf, hơn 300 client tính đến tháng 4/2026. 110 triệu lượt tải SDK mỗi tháng. Hơn 10.000 server công khai. Linux Foundation tiếp quản việc quản lý vào tháng 12/2025 dưới Agentic AI Foundation mới.

Phiên bản spec dùng trong phase này là **2025-11-25**. Nó bổ sung async Tasks (SEP-1686), URL-mode elicitation (SEP-1036), sampling with tools (SEP-1577), incremental scope consent (SEP-835), và OAuth 2.1 resource-indicator semantics. Phase 13 · 09 through 16 sẽ nói về các phần mở rộng đó. Bài học này chỉ dừng ở phần base.

## The Concept

### Three server primitives

1. **Tools.** Các action có thể gọi được. Cùng vòng lặp bốn bước từ Phase 13 · 01.
2. **Resources.** Dữ liệu được expose. Nội dung chỉ đọc, được đánh địa chỉ bằng URI: `file:///path`, `db://query/...`, các custom scheme khác.
3. **Prompts.** Các template có thể tái sử dụng. Là slash-command trong UI của host; server cung cấp template, client điền argument.

### Three client primitives

4. **Roots.** Tập hợp các URI mà server được phép chạm vào. Client khai báo chúng; server phải tôn trọng.
5. **Sampling.** Server yêu cầu model của client thực hiện một completion. Cho phép server chạy agent loop mà không cần API key phía server.
6. **Elicitation.** Server hỏi người dùng của client để lấy structured input giữa chừng luồng xử lý. Có thể qua form hoặc URL (SEP-1036).

Mọi capability trong MCP đều thuộc đúng một trong sáu primitive này. Phase 13 · 10 through 14 sẽ đi sâu vào từng cái.

### Wire format: JSON-RPC 2.0

Mọi message đều là một JSON object với các field sau:

- Requests: `{jsonrpc: "2.0", id, method, params}`.
- Responses: `{jsonrpc: "2.0", id, result | error}`.
- Notifications: `{jsonrpc: "2.0", method, params}`, không có `id`, không cần response.

Base spec có khoảng 15 method, được nhóm theo primitive. Những cái quan trọng:

- `initialize` / `initialized` (handshake)
- `tools/list`, `tools/call`
- `resources/list`, `resources/read`, `resources/subscribe`
- `prompts/list`, `prompts/get`
- `sampling/createMessage` (server gửi cho client)
- `notifications/tools/list_changed`, `notifications/resources/updated`, `notifications/progress`

### Three-phase lifecycle

**Phase 1: initialize.**

Client gửi `initialize` kèm `capabilities` và `clientInfo` của mình. Server trả lời với `capabilities`, `serverInfo` của riêng nó, và phiên bản spec mà nó nói. Client gửi `notifications/initialized` khi đã tiếp nhận xong response. Từ đây trở đi, bên nào cũng có thể gửi request theo đúng các capability đã thỏa thuận.

**Phase 2: operation.**

Hai chiều. Client gọi `tools/list` để discovery, rồi `tools/call` để invoke. Server có thể gửi `sampling/createMessage` nếu đã khai báo capability đó. Server có thể gửi `notifications/tools/list_changed` khi tập tool của nó thay đổi. Client có thể gửi `notifications/roots/list_changed` khi người dùng thay đổi phạm vi root.

**Phase 3: shutdown.**

Một trong hai bên đóng transport. MCP không có một method shutdown có cấu trúc riêng; transport (stdio hoặc Streamable HTTP, Phase 13 · 09) mang tín hiệu kết thúc kết nối.

### Capability negotiation

`capabilities` trong handshake `initialize` chính là bản hợp đồng. Ví dụ từ một server:

```json
{
  "tools": {"listChanged": true},
  "resources": {"subscribe": true, "listChanged": true},
  "prompts": {"listChanged": true}
}
```

Server khai báo rằng nó có thể emit notification `tools/list_changed` và hỗ trợ `resources/subscribe`. Client đồng ý bằng cách khai báo capability của chính mình:

```json
{
  "roots": {"listChanged": true},
  "sampling": {},
  "elicitation": {}
}
```

Nếu client không khai báo `sampling`, server không được phép gọi `sampling/createMessage`. Đối xứng: nếu server không khai báo `resources.subscribe`, client không được phép subscribe.

Đây chính là thứ ngăn hệ sinh thái trôi dạt (drift). Một client không hỗ trợ sampling vẫn là một MCP client hợp lệ; một server không gọi `sampling` vẫn là một MCP server hợp lệ. Họ chỉ đơn giản là không dùng chung tính năng đó với nhau.

### Structured content and error shapes

`tools/call` trả về một mảng `content` gồm các block có kiểu (typed): `text`, `image`, `resource`. Phase 13 · 14 bổ sung thêm MCP Apps (`ui://` interactive UI) vào danh sách này.

Lỗi dùng mã lỗi JSON-RPC. Các bổ sung riêng của spec: `-32002` "Resource not found", `-32603` "Internal error", cộng thêm dữ liệu lỗi đặc thù của MCP nằm trong `error.data`.

### Client capabilities vs tool call details

Một nhầm lẫn thường gặp: `capabilities.tools` chỉ nói lên việc client có hỗ trợ notification tool-list-changed hay không. Còn việc client CÓ gọi một tool cụ thể hay không lại là một quyết định runtime, do model của nó đưa ra, không phải là một capability flag. Capability flag là hợp đồng ở mức spec. Lựa chọn của model là chuyện độc lập, không liên quan.

### Why JSON-RPC and not REST?

JSON-RPC 2.0 (2010) là một protocol hai chiều, nhẹ. REST thì do client khởi xướng. MCP cần các message do server khởi xướng (sampling, notification), nên JSON-RPC với cấu trúc request/response đối xứng của nó là một lựa chọn tự nhiên. JSON-RPC cũng ghép nối gọn gàng trên cả stdio lẫn WebSocket/Streamable HTTP mà không phải phát minh lại cấu trúc request của HTTP.

```figure
mcp-tool-call
```

## Use It

`code/main.py` cung cấp một parser và emitter JSON-RPC 2.0 tối giản, sau đó đi qua bằng tay chuỗi `initialize` → `tools/list` → `tools/call` → `shutdown`, in ra từng message. Không có transport thật, chỉ là hình dạng của các message. Đối chiếu với spec ở phần Further Reading để kiểm tra từng envelope.

Những gì cần chú ý:

- `initialize` khai báo capabilities theo cả hai chiều; response có `serverInfo` và `protocolVersion: "2025-11-25"`.
- `tools/list` trả về một mảng `tools`; mỗi entry có `name`, `description`, `inputSchema`.
- `tools/call` dùng `params.name` và `params.arguments`.
- `content` trong response là một mảng các block `{type, text}`.

## Ship It

Bài học này tạo ra `outputs/skill-mcp-handshake-tracer.md`. Cho một transcript kiểu pcap của một tương tác MCP client-server, skill sẽ chú thích từng message với primitive nào, giai đoạn lifecycle nào, và phụ thuộc vào capability nào.

## Exercises

1. Chạy `code/main.py`. Xác định dòng nào là nơi diễn ra capability negotiation và mô tả điều gì sẽ thay đổi nếu server không khai báo `tools.listChanged`.

2. Mở rộng parser để xử lý `notifications/progress`. Hình dạng message: `{method: "notifications/progress", params: {progressToken, progress, total}}`. Emit nó trong lúc một `tools/call` chạy lâu đang diễn ra, và xác nhận rằng handler phía client sẽ hiển thị một progress bar.

3. Đọc trọn spec MCP 2025-11-25 từ đầu đến cuối, cả tài liệu dài khoảng 80 trang. Xác định một capability flag mà đa số server KHÔNG cần dùng đến. Gợi ý: nó liên quan tới resource subscription.

4. Phác thảo trên giấy xem một tính năng "cron job" giả định sẽ thuộc về primitive nào. (Gợi ý: server muốn client invoke nó tại một thời điểm đã lên lịch. Không primitive nào trong sáu cái hiện tại phù hợp.) Roadmap 2026 của MCP có một draft SEP cho việc này.

5. Parse một session log từ một MCP server công khai trên GitHub. Đếm số message request, response, và notification. Tính xem bao nhiêu phần trăm traffic thuộc về lifecycle so với operation.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|------------------------|
| MCP | "Model Context Protocol" | Protocol mở cho việc discovery và invocation giữa model và tool |
| Server primitive | "Cái mà server expose ra" | tools (action), resources (dữ liệu), prompts (template) |
| Client primitive | "Cái mà client cho phép server dùng" | roots (phạm vi), sampling (gọi ngược lại LLM), elicitation (input từ người dùng) |
| JSON-RPC 2.0 | "Wire format" | Các envelope request/response/notification đối xứng |
| `initialize` handshake | "Capability negotiation" | Cặp message đầu tiên; server và client khai báo tính năng mà mình hỗ trợ |
| `tools/list` | "Discovery" | Client hỏi server về tập tool hiện tại của nó |
| `tools/call` | "Invocation" | Client yêu cầu server thực thi một tool kèm argument |
| `notifications/*_changed` | "Sự kiện thay đổi" | Server báo cho client biết danh sách primitive của nó đã thay đổi |
| Content block | "Kết quả có kiểu" | `{type: "text" \| "image" \| "resource" \| "ui_resource"}` trong kết quả tool |
| SEP | "Spec Evolution Proposal" | Đề xuất draft có tên gọi (ví dụ SEP-1686 cho async Tasks) |

## Further Reading

- [Model Context Protocol — Specification 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25), tài liệu spec chính thức
- [Model Context Protocol — Architecture concepts](https://modelcontextprotocol.io/docs/concepts/architecture), mô hình tư duy sáu primitive
- [Anthropic — Introducing the Model Context Protocol](https://www.anthropic.com/news/model-context-protocol), bài giới thiệu ra mắt tháng 11/2024
- [MCP blog — First MCP anniversary](https://blog.modelcontextprotocol.io/posts/2025-11-25-first-mcp-anniversary/), bài nhìn lại một năm và các thay đổi trong spec 2025-11-25
- [WorkOS — MCP 2025-11-25 spec update](https://workos.com/blog/mcp-2025-11-25-spec-update), tóm tắt SEP-1686, 1036, 1577, 835, và 1724
</content>
</invoke>
