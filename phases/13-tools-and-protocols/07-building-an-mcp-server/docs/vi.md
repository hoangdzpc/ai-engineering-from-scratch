# Xây Dựng MCP Server - Python + TypeScript SDKs

> Hầu hết các tutorial về MCP chỉ trình bày ví dụ hello-world qua stdio. Một server thực sự cần expose cả tools, resources lẫn prompts, xử lý capability negotiation, phát ra structured error, và hoạt động nhất quán trên các SDK khác nhau. Bài học này xây dựng một notes server hoàn chỉnh từ đầu đến cuối: stdio transport dùng stdlib, dispatch JSON-RPC, ba primitive của server, và phong cách pure-function có thể chuyển thẳng sang FastMCP của Python SDK hoặc TypeScript SDK khi bạn nâng cấp.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, MCP server qua stdio)
**Yêu cầu trước:** Phase 13 · 06 (MCP fundamentals)
**Thời gian:** ~75 phút

## Mục Tiêu Học Tập

- Triển khai các method `initialize`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, `prompts/list`, và `prompts/get`.
- Viết một dispatch loop đọc các message JSON-RPC từ stdin và ghi response ra stdout.
- Phát ra structured error response theo đúng spec JSON-RPC 2.0 và các mã lỗi bổ sung của MCP.
- Nâng cấp một implementation dùng stdlib lên FastMCP (Python SDK) hoặc TypeScript SDK mà không cần viết lại logic của tool.

## Vấn Đề

Trước khi dùng đến remote transport (Phase 13 · 09) hay auth layer (Phase 13 · 16), bạn cần một server local sạch sẽ. Local ở đây nghĩa là stdio: server được client spawn ra như một child process, các message truyền qua lại qua stdin/stdout theo dạng newline-delimited.

Spec 2025-11-25 quy định rằng các message stdio được encode dưới dạng JSON object với dấu phân cách `\n` tường minh. Không có SSE ở đây; SSE là chế độ remote cũ và đang bị loại bỏ vào giữa năm 2026 (Rovo MCP server của Atlassian đã deprecate nó vào ngày 30/6/2026; Keboola vào ngày 1/4/2026). Với stdio, mỗi dòng một JSON object là toàn bộ định dạng trên wire.

Một notes server là hình mẫu tốt vì nó vận dụng đủ cả ba primitive của server. Tools thực hiện các thao tác thay đổi dữ liệu (`notes_create`). Resources expose dữ liệu (`notes://{id}`). Prompts cung cấp các template (`review_note`). Cấu trúc của bài học này tổng quát hóa được cho bất kỳ domain nào khác.

## Khái Niệm

### Dispatch loop

```
loop:
  line = stdin.readline()
  msg = json.loads(line)
  if has id:
    handle request -> write response
  else:
    handle notification -> no response
```

Ba nguyên tắc:

- Không in bất cứ thứ gì ra stdout mà không phải là một JSON-RPC envelope. Debug log phải đi ra stderr.
- Mọi request PHẢI được đáp lại bằng một response mang cùng `id`.
- Notification KHÔNG ĐƯỢC phản hồi.

### Triển khai `initialize`

```python
def initialize(params):
    return {
        "protocolVersion": "2025-11-25",
        "capabilities": {
            "tools": {"listChanged": True},
            "resources": {"listChanged": True, "subscribe": False},
            "prompts": {"listChanged": False},
        },
        "serverInfo": {"name": "notes", "version": "1.0.0"},
    }
```

Chỉ khai báo những gì bạn thực sự hỗ trợ. Client dựa vào tập capability này để quyết định bật/tắt các tính năng.

### Triển khai `tools/list` và `tools/call`

`tools/list` trả về `{tools: [...]}`, trong đó mỗi entry có `name`, `description`, `inputSchema`. `tools/call` nhận `{name, arguments}` và trả về `{content: [blocks], isError: bool}`.

Content block có kiểu (typed). Các loại phổ biến nhất:

```json
{"type": "text", "text": "Found 2 notes"}
{"type": "resource", "resource": {"uri": "notes://14", "text": "..."}}
{"type": "image", "data": "<base64>", "mimeType": "image/png"}
```

Lỗi của tool có hai dạng. Lỗi ở tầng protocol (method không tồn tại, params sai) là JSON-RPC error. Lỗi ở tầng tool (call hợp lệ nhưng tool thực thi thất bại) được trả về dưới dạng `{content: [...], isError: true}`. Nhờ đó model có thể "nhìn thấy" thất bại này ngay trong context của nó.

### Triển khai resources

Resources được thiết kế chỉ đọc (read-only). `resources/list` trả về một manifest; `resources/read` trả về nội dung. URI có thể là `file://...`, `http://...`, hoặc một scheme tùy chỉnh như `notes://`.

Khi bạn expose dữ liệu dưới dạng resource thay vì tool:

- Model không "gọi" nó; client có thể inject nó vào context theo yêu cầu của user.
- Subscription cho phép server chủ động push update khi resource thay đổi (Phase 13 · 10).
- Phase 13 · 14 mở rộng thêm với `ui://` cho các resource tương tác (interactive).

### Triển khai prompts

Prompts là các template có named argument. Host hiển thị chúng dưới dạng slash-command. Một prompt `review_note` có thể nhận argument `note_id` và tạo ra một prompt template nhiều message mà client đưa cho model của nó.

### Những điểm tinh tế của stdio transport

- JSON theo dạng newline-delimited. Không có length-prefixed framing.
- Không buffer. Gọi `sys.stdout.flush()` sau mỗi lần ghi.
- Client kiểm soát vòng đời của server. Khi stdin đóng (EOF), thoát một cách sạch sẽ.
- Không được âm thầm xử lý SIGPIPE; phải log lại và thoát.

### Annotations

Mỗi tool có thể mang `annotations` mô tả các thuộc tính an toàn:

- `readOnlyHint: true` - chỉ đọc thuần túy, an toàn khi retry.
- `destructiveHint: true` - side effect không thể hoàn tác; client nên xác nhận trước khi thực thi.
- `idempotentHint: true` - cùng input cho ra cùng output.
- `openWorldHint: true` - tương tác với hệ thống bên ngoài.

Client dùng các annotation này để quyết định UX (hộp thoại xác nhận, chỉ báo trạng thái) và routing (Phase 13 · 17).

### Lộ trình nâng cấp

Server dùng stdlib trong `code/main.py` chỉ khoảng 180 dòng. FastMCP (Python) rút gọn cùng logic đó thành phong cách decorator:

```python
from fastmcp import FastMCP
app = FastMCP("notes")

@app.tool()
def notes_search(query: str, limit: int = 10) -> list[dict]:
    ...
```

TypeScript SDK cũng có cấu trúc tương đương. Lộ trình nâng cấp này có thể áp dụng ngay khi bạn sẵn sàng; các khái niệm cốt lõi (capabilities, dispatch, content blocks) vẫn giữ nguyên.

## Thực Hành

`code/main.py` là một MCP server quản lý notes hoàn chỉnh chạy qua stdio, chỉ dùng stdlib. Nó xử lý `initialize`, `tools/list`, `tools/call` cho ba tool (`notes_list`, `notes_search`, `notes_create`), `resources/list` và `resources/read` cho từng note, cùng một prompt `review_note`. Bạn có thể điều khiển nó bằng cách pipe các message JSON-RPC vào:

```
echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' | python main.py
```

Những điểm cần chú ý:

- Dispatcher là một `dict[str, Callable]` được đánh index theo tên method.
- Mọi tool executor đều trả về một danh sách content block, không phải một chuỗi string trần.
- `isError: true` được set khi executor raise exception.

## Sản Phẩm Đầu Ra

Bài học này tạo ra `outputs/skill-mcp-server-scaffolder.md`. Với một domain cho trước (notes, tickets, files, database), skill này sẽ scaffold một MCP server với cách phân chia tools / resources / prompts phù hợp cùng lộ trình nâng cấp SDK tương ứng.

## Bài Tập

1. Chạy `code/main.py` và điều khiển nó bằng các message JSON-RPC tự viết tay. Thử `notes_create`, sau đó `resources/read` để lấy lại note vừa tạo.

2. Thêm một tool `notes_delete` với `annotations: {destructiveHint: true}`. Xác minh rằng client sẽ hiển thị hộp thoại xác nhận (cần một host thật để kiểm tra; Claude Desktop dùng được).

3. Triển khai `resources/subscribe` để server chủ động push `notifications/resources/updated` mỗi khi một note bị chỉnh sửa. Thêm một keepalive task.

4. Chuyển server sang FastMCP. File Python nên rút gọn xuống dưới 80 dòng. Hành vi trên wire phải giữ nguyên như cũ; xác minh bằng cùng bộ test harness JSON-RPC.

5. Đọc phần `server/tools` trong spec và tìm ra một field trong định nghĩa tool chưa được triển khai trong server của bài học này. (Gợi ý: có vài field như vậy; chọn một cái và bổ sung nó.)

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| MCP server | "Cái expose ra các tool" | Process nói chuyện bằng MCP JSON-RPC qua stdio hoặc HTTP |
| stdio transport | "Mô hình child process" | Server được client spawn ra; giao tiếp qua stdin/stdout |
| Dispatcher | "Bộ router theo method" | Bảng ánh xạ tên method JSON-RPC tới hàm xử lý |
| Content block | "Mảnh kết quả của tool" | Phần tử có kiểu (typed) trong mảng `content` của tool response |
| `isError` | "Lỗi ở tầng tool" | Báo hiệu tool thất bại; phân biệt với JSON-RPC error |
| Annotations | "Gợi ý an toàn" | Các cờ readOnly / destructive / idempotent / openWorld |
| FastMCP | "Python SDK" | Framework mức cao hơn dựa trên decorator, xây trên nền MCP protocol |
| Resource URI | "Dữ liệu có thể định vị" | `file://`, `db://`, hoặc scheme tùy chỉnh xác định một resource |
| Prompt template | "Bản brief cho slash-command" | Template do server cung cấp với các chỗ trống argument cho host UI |
| Capability declaration | "Công tắc bật/tắt tính năng" | Các cờ theo từng primitive được khai báo trong `initialize` |

## Đọc Thêm

- [Model Context Protocol - Python SDK](https://github.com/modelcontextprotocol/python-sdk) - implementation tham chiếu bằng Python
- [Model Context Protocol - TypeScript SDK](https://github.com/modelcontextprotocol/typescript-sdk) - implementation tương đương bằng TS
- [FastMCP - server framework](https://gofastmcp.com/) - API Python theo phong cách decorator cho MCP server
- [MCP - Quickstart server guide](https://modelcontextprotocol.io/quickstart/server) - tutorial đầy đủ dùng một trong hai SDK
- [MCP - Server tools spec](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) - tài liệu tham chiếu đầy đủ cho các message tools/*
