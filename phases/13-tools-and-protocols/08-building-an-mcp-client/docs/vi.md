# Xây Dựng MCP Client, Discovery, Invocation, Session Management

> Phần lớn nội dung về MCP chỉ tập trung viết tutorial cho server và lướt qua phần client cho có. Nhưng chính code của client mới là nơi chứa đựng phần orchestration khó nhằn nhất: spawn process, negotiation capability, gộp tool list từ nhiều server, sampling callback, reconnection, và xử lý xung đột namespace. Bài học này xây dựng một multi-server client, gộp ba MCP server khác nhau vào một tool namespace phẳng duy nhất cho model.

**Loại bài:** Build
**Ngôn ngữ:** Python (stdlib, multi-server MCP client)
**Kiến thức cần trước:** Phase 13 · 07 (xây dựng MCP server)
**Thời lượng:** ~75 phút

## Mục Tiêu Học Tập

- Spawn một MCP server như một tiến trình con (child process), hoàn tất `initialize`, và gửi `notifications/initialized`.
- Duy trì trạng thái session cho từng server (capabilities, tool list, id của notification đã thấy gần nhất).
- Gộp tool list từ nhiều server vào một namespace duy nhất, có xử lý xung đột (collision).
- Định tuyến một tool call đến đúng server sở hữu nó và ghép lại response.

## Vấn Đề

Một agent host thực tế (Claude Desktop, Cursor, Goose, Gemini CLI) tải nhiều MCP server cùng lúc. Một user có thể chạy đồng thời một filesystem server, một Postgres server, và một GitHub server. Nhiệm vụ của client là:

1. Spawn từng server.
2. Handshake độc lập với từng server.
3. Gọi `tools/list` trên mỗi server và làm phẳng (flatten) kết quả.
4. Khi model emit `notes_search`, tra cứu nó trong namespace đã gộp và định tuyến đến đúng server.
5. Xử lý notification từ bất kỳ server nào (`tools/list_changed`) mà không bị block.
6. Reconnect khi transport bị lỗi.

Tự tay code hết những việc này chính là ranh giới phân biệt giữa một bản "đồ chơi" và một bản "dùng được thật sự". Các SDK chính thức đã wrap sẵn phần này, nhưng mental model thì phải là của chính bạn.

## Khái Niệm

### Spawn tiến trình con (child-process)

`subprocess.Popen` với `stdin=PIPE, stdout=PIPE, stderr=PIPE`. Đặt `bufsize=1` và dùng text mode để đọc từng dòng một. Mỗi server là một process; client giữ một `Popen` handle cho mỗi server.

### Trạng thái session cho từng server

Một object `Session` cho mỗi server chứa:

- `process`, Popen handle.
- `capabilities`, những gì server đã khai báo lúc `initialize`.
- `tools`, kết quả `tools/list` gần nhất.
- `pending`, map từ request id đến một promise/future đang chờ response.

Request về bản chất là bất đồng bộ (async); một `tools/call` gửi đến server A trong khi server B đang mid-call thì không được phép block. Hoặc dùng thread kèm queue, hoặc dùng asyncio.

### Namespace đã gộp

Khi client nhìn thấy tool list tổng hợp, tên tool có thể trùng nhau. Hai server có thể cùng expose một tool tên `search`. Client có ba lựa chọn:

1. **Thêm tiền tố theo tên server (prefix by server name).** `notes/search`, `files/search`. Rõ ràng nhưng hơi xấu.
2. **First-come âm thầm (silent first-come).** `search` của server đến sau sẽ ghi đè server đến trước. Rủi ro; che giấu xung đột.
3. **Từ chối khi xung đột (collision rejection).** Từ chối load server thứ hai; báo cho user biết. An toàn nhất cho các host nhạy cảm về bảo mật.

Claude Desktop dùng prefix-by-server. Cursor dùng collision rejection kèm error rõ ràng. VS Code MCP cũng dùng prefix-by-server.

### Định tuyến (Routing)

Sau khi gộp, một dispatch table map `tool_name -> session`. Model emit một call theo tên; client tìm session tương ứng và ghi message `tools/call` vào stdin của server đó, rồi chờ response.

### Sampling callback

Nếu server đã khai báo capability `sampling` lúc `initialize`, nó có thể gửi `sampling/createMessage` để yêu cầu client chạy LLM của mình. Client phải:

1. Block các request tiếp theo đến server đó cho đến khi sample được resolve, hoặc pipeline nếu implementation hỗ trợ concurrency.
2. Gọi LLM provider của mình.
3. Gửi response trở lại cho server.

Bài 11 sẽ nói kỹ về sampling từ đầu đến cuối. Bài này chỉ stub nó để cho đủ hình dung.

### Xử lý notification

`notifications/tools/list_changed` nghĩa là phải gọi lại `tools/list`. `notifications/resources/updated` nghĩa là phải đọc lại resource nếu nó đang được dùng. Notification không được sinh ra response, đừng cố gắng ack chúng.

Một lỗi phổ biến ở client: read loop bị block trên `tools/call` trong khi một notification đang nằm chờ trong stream. Hãy dùng một background reader thread đẩy mọi message vào một queue; main thread sẽ dequeue và dispatch.

### Reconnection

Transport có thể lỗi: server crash, OS kill process, stdio pipe bị đứt. Client phát hiện EOF trên stdout và coi session đó đã chết. Có các lựa chọn:

- Âm thầm restart server và handshake lại. Ổn với các server chỉ đọc (read-only) thuần túy.
- Báo lỗi cho user biết. Ổn với các server có state, có session hiển thị cho user thấy.

Phase 13 · 09 sẽ nói về semantics reconnection của Streamable HTTP; stdio đơn giản hơn nhiều.

### Keepalive và session id

Streamable HTTP dùng header `Mcp-Session-Id`. Stdio không có session id, danh tính của process CHÍNH LÀ session. Keepalive ping là tùy chọn; stdio pipe không bị đứt khi không hoạt động (inactivity).

## Thực Hành

`code/main.py` spawn ba MCP server giả lập dưới dạng subprocess, handshake với từng cái, gộp tool list của chúng, và định tuyến tool call đến đúng server. Các "server" này thực chất là các Python process khác chạy toy responder (không có LLM thật). Chạy nó để thấy:

- Ba lần initialization, mỗi lần với bộ capability riêng.
- Ba kết quả `tools/list` được gộp thành một namespace 7 tool.
- Một quyết định định tuyến dựa trên tên tool.
- Một xung đột được ngăn chặn nhờ prefix namespace.

Những điểm cần chú ý:

- Dataclass `Session` giữ trạng thái từng server một cách gọn gàng.
- Background reader thread dequeue từng dòng trên stdout mà không block main thread.
- Dispatch table chỉ đơn giản là một `dict[str, Session]`.
- Xử lý xung đột (collision) được làm rõ ràng: khi hai server khai báo cùng tên, server đến sau sẽ được đổi tên kèm prefix.

## Sản Phẩm

Bài học này tạo ra `outputs/skill-mcp-client-harness.md`. Cho một danh sách khai báo các MCP server (tên, command, args), skill này tạo ra một harness spawn chúng, gộp tool list, và cung cấp một hàm routing kèm khả năng xử lý xung đột.

## Bài Tập

1. Chạy `code/main.py` và quan sát log spawn server. Kill một trong các server giả lập bằng SIGTERM và quan sát cách client phát hiện EOF và đánh dấu session đó là đã chết.

2. Cài đặt namespace prefixing. Khi hai server cùng expose `search`, đổi tên server thứ hai thành `<server>/search`. Cập nhật dispatch table và kiểm tra tool call được định tuyến đúng.

3. Thêm cơ chế backoff kiểu connection-pool cho việc restart server: exponential backoff khi lỗi liên tiếp, giới hạn tối đa 30 giây, gửi notification cho user sau ba lần lỗi.

4. Phác thảo một client hỗ trợ 100 MCP server chạy đồng thời. Cấu trúc dữ liệu nào sẽ thay thế dispatch dict đơn giản? (Gợi ý: trie cho việc đặt prefix namespace, kèm một metric đếm số tool trên mỗi server.)

5. Port client này sang MCP Python SDK chính thức. SDK wrap sẵn `stdio_client` và `ClientSession`. Code sẽ giảm từ khoảng 200 dòng xuống còn khoảng 40 dòng mà vẫn giữ được khả năng định tuyến multi-server.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| MCP client | "Agent host" | Process spawn server và điều phối tool call |
| Session | "Trạng thái từng server" | Capabilities, tool list, và sổ sách theo dõi pending-request |
| Merged namespace (namespace đã gộp) | "Một tool list duy nhất" | Tập hợp phẳng các tool name từ tất cả server đang hoạt động |
| Namespace collision (xung đột namespace) | "Hai server cùng một tool" | Client phải prefix, từ chối, hoặc lấy first-come |
| Routing (định tuyến) | "Ai xử lý call này?" | Dispatch từ tool name đến server sở hữu nó |
| Background reader | "stdout không block" | Thread hoặc task rút dữ liệu từ stdout của server vào một queue |
| Sampling callback | "LLM-as-a-service" | Handler của client cho `sampling/createMessage` từ server |
| `notifications/*_changed` | "Primitive đã thay đổi" | Tín hiệu báo client phải discover lại hoặc đọc lại |
| Reconnection policy | "Khi server chết" | Semantics restart khi transport lỗi |
| Stdio session | "Process = session" | Không có session id; vòng đời của child process chính là session |

## Đọc Thêm

- [Model Context Protocol, Client spec](https://modelcontextprotocol.io/specification/2025-11-25/client), hành vi chuẩn của client
- [MCP, Quickstart client guide](https://modelcontextprotocol.io/quickstart/client), tutorial client hello-world với Python SDK
- [MCP Python SDK, client module](https://github.com/modelcontextprotocol/python-sdk), tham chiếu `ClientSession` và `stdio_client`
- [MCP TypeScript SDK, Client](https://github.com/modelcontextprotocol/typescript-sdk), phiên bản song song bằng TS
- [VS Code, MCP in extensions](https://code.visualstudio.com/api/extension-guides/ai/mcp), cách VS Code multiplex nhiều MCP server trong một editor host
