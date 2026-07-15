# MCP Transports, stdio so với Streamable HTTP và di trú khỏi SSE

> stdio chỉ hoạt động tốt ở local, ra khỏi máy là bó tay. Streamable HTTP (2025-03-26) là chuẩn transport cho remote. Transport HTTP+SSE cũ đã bị deprecated và sẽ bị gỡ bỏ vào giữa năm 2026. Chọn sai transport sẽ khiến bạn tốn công di trú sau này, còn chọn đúng ngay từ đầu sẽ cho bạn một MCP server có thể host từ xa, giữ được session liên tục và chống được tấn công DNS-rebinding.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, skeleton của endpoint Streamable HTTP)
**Yêu cầu trước:** Phase 13 · 07, 08 (MCP server và client)
**Thời gian:** ~45 phút

## Mục tiêu học

- Biết chọn giữa stdio và Streamable HTTP dựa trên hình thái triển khai (local hay remote, một process đơn hay cả một fleet).
- Cài đặt pattern single-endpoint của Streamable HTTP: POST cho request, GET cho session stream.
- Áp dụng việc kiểm tra `Origin` và ngữ nghĩa session-id để chống DNS-rebinding.
- Di trú một server HTTP+SSE cũ sang Streamable HTTP trước các mốc deadline gỡ bỏ giữa năm 2026.

## Vấn đề

Transport remote đầu tiên của MCP (2024-11) là HTTP+SSE: hai endpoint, một cho các POST của client và một kênh Server-Sent-Events riêng cho luồng server gửi về client. Nó hoạt động được, nhưng khá cồng kềnh: mỗi session cần hai endpoint, cache bị hỏng khi đi qua một số CDN, và phụ thuộc cứng vào các kết nối SSE tồn tại lâu, thứ mà một số WAF sẵn sàng ngắt bất cứ lúc nào.

Spec ngày 2025-03-26 đã thay thế nó bằng Streamable HTTP: chỉ một endpoint, POST cho request từ client, GET để thiết lập session stream, cả hai cùng chia sẻ một header `Mcp-Session-Id`. Mọi server được xây mới hoặc di trú từ thời điểm đó đều dùng Streamable HTTP. Chế độ SSE cũ đang bị loại bỏ dần, Atlassian Rovo đã gỡ nó vào ngày 30 tháng 6 năm 2026, Keboola gỡ vào ngày 1 tháng 4 năm 2026, và phần lớn các server enterprise còn lại sẽ gỡ trước cuối năm 2026.

Và stdio vẫn còn quan trọng cho server chạy local. Claude Desktop, VS Code, và mọi client kiểu IDE đều khởi chạy server qua stdio. Mô hình tư duy đúng ở đây là: stdio dành cho "máy này", Streamable HTTP dành cho "qua mạng". Không có chuyện lẫn lộn giữa hai bên.

## Khái niệm

### stdio

- Đây là transport dạng child-process. Client sinh ra (spawn) server, giao tiếp qua stdin/stdout.
- Mỗi dòng là một JSON object. Phân tách bằng ký tự xuống dòng (newline-delimited).
- Không có session id, danh tính của session chính là danh tính của process.
- Không cần auth (process con thừa hưởng trust boundary của process cha).
- Không bao giờ dùng cho server ở xa, nếu cần thì bạn sẽ phải tunnel qua SSH hoặc socat, và lúc đó tốt hơn hết là dùng Streamable HTTP.

### Streamable HTTP

Một endpoint duy nhất `/mcp` (hoặc bất kỳ path nào). Hỗ trợ ba HTTP method:

- **POST /mcp.** Client gửi một message JSON-RPC. Server phản hồi bằng một JSON response đơn, hoặc một luồng SSE gồm một hoặc nhiều response (hữu ích cho các response theo batch và các notification liên quan đến request đó).
- **GET /mcp.** Client mở một kênh SSE tồn tại lâu dài. Server dùng kênh này cho các request theo chiều server tới client (sampling, notification, elicitation).
- **DELETE /mcp.** Client chủ động kết thúc session.

Session được nhận diện qua header `Mcp-Session-Id`, được server thiết lập ở response đầu tiên và client lặp lại (echo) ở mọi request sau đó. Session id BẮT BUỘC phải là chuỗi ngẫu nhiên mang tính mật mã học (từ 128 bit trở lên), id do client tự chọn sẽ bị từ chối vì lý do an toàn.

### Single endpoint so với hai endpoint

Chế độ hai endpoint của spec cũ vẫn có thể gọi được vào năm 2026, spec gọi đó là "tương thích ngược" (legacy compatible). Nhưng mọi server mới đều nên dùng single-endpoint. Các SDK chính thức đều phát ra theo kiểu single-endpoint, chỉ dùng chế độ legacy khi phải nói chuyện với một remote chưa được di trú.

### Kiểm tra `Origin` và tấn công DNS-rebinding

Trình duyệt hiện tại chưa phải là MCP client, nhưng kẻ tấn công có thể tạo một trang web khiến trình duyệt gửi POST tới `localhost:1234/mcp`, nơi MCP server local của người dùng đang lắng nghe. Nếu server không kiểm tra `Origin`, chính sách same-origin của trình duyệt cũng không cứu được nó, vì `Origin: http://evil.com` vẫn là một cross-origin hợp lệ.

Spec ngày 2025-11-25 yêu cầu server phải từ chối các request có `Origin` không nằm trong allowlist. Allowlist thường bao gồm host của MCP client (`https://claude.ai`, `vscode-webview://*`) và các biến thể localhost dành cho UI chạy tại chỗ.

### Vòng đời của session id

1. Client gửi request đầu tiên mà không kèm `Mcp-Session-Id`.
2. Server cấp một id ngẫu nhiên, đặt vào header `Mcp-Session-Id` của response.
3. Client lặp lại header đó ở mọi request sau, kể cả `GET /mcp` để mở stream.
4. Server có thể thu hồi session bất cứ lúc nào, client sẽ nhận mã 404 ở request kế tiếp và phải khởi tạo lại (re-initialize).
5. Client có thể chủ động DELETE session để đóng phiên một cách sạch sẽ.

### Keepalive và reconnect

Kết nối SSE có thể bị rớt. Client thiết lập lại bằng cách GET lại với cùng `Mcp-Session-Id`. Server BẮT BUỘC phải xếp hàng đợi (queue) các event bị bỏ lỡ trong lúc gián đoạn (trong một khoảng thời gian hợp lý) và phát lại thông qua header `last-event-id` mà client gửi kèm.

Phase 13 · 13 nói về Tasks, cơ chế cho phép công việc chạy dài sống sót ngay cả khi phải reconnect toàn bộ session.

### Cơ chế dò tương thích ngược

Với một client muốn hỗ trợ cả server cũ lẫn mới:

1. POST tới `/mcp`.
2. Nếu response là `200 OK` kèm JSON hoặc SSE, đây là Streamable HTTP.
3. Nếu response là `200 OK` với `Content-Type: text/event-stream` VÀ có header `Location` trỏ tới một endpoint phụ, đây là HTTP+SSE kiểu cũ, hãy đi theo `Location` đó.

### Cloudflare, ngrok, và việc host

Các MCP server remote chạy production năm 2026 thường nằm trên Cloudflare Workers (dùng MCP Agents SDK của họ), Vercel Functions, hoặc container Node/Python. Điểm mấu chốt là hạ tầng host của bạn phải hỗ trợ kết nối HTTP tồn tại lâu dài cho GET SSE. Gói miễn phí của Vercel giới hạn ở 10 giây nên không phù hợp. Cloudflare Workers hỗ trợ stream không giới hạn thời gian.

### Kết hợp qua gateway

Khi bạn đặt một gateway phía trước nhiều MCP server (Phase 13 · 17), gateway đó chính là một endpoint Streamable HTTP duy nhất, làm nhiệm vụ viết lại session id và ghép kênh (multiplex) tới các upstream. Các tool được gộp lại ở tầng gateway, còn client chỉ nhìn thấy một server logic duy nhất.

### Các kiểu lỗi transport

- **stdio SIGPIPE.** Process con chết giữa chừng khi đang ghi sẽ phát sinh SIGPIPE, server nên thoát một cách sạch sẽ. Client nên phát hiện EOF và đánh dấu session đã chết.
- **HTTP 502 / 504.** Cloudflare, nginx, và các proxy khác phát ra các mã này khi upstream gặp lỗi. Client dùng Streamable HTTP nên thử lại một lần sau một khoảng chờ ngắn (backoff).
- **Kết nối SSE bị rớt.** TCP RST, proxy timeout, hoặc client đổi mạng có thể làm đóng stream. Client kết nối lại bằng `Mcp-Session-Id` và tùy chọn thêm `last-event-id` để tiếp tục từ chỗ dang dở.
- **Session bị thu hồi.** Server làm mất hiệu lực một session id, client sẽ thấy mã 404 ở request kế tiếp. Client phải bắt tay lại (re-handshake) từ đầu.
- **Lệch đồng hồ (clock skew).** Việc tính TTL cho resource ở phía client bị lệch so với server. Client nên coi timestamp của server là nguồn đáng tin cậy nhất.

### Khi nào nên bỏ qua Streamable HTTP

Một số doanh nghiệp triển khai MCP server đằng sau transport gRPC hoặc message-queue trong nội bộ mạng của họ. Đây là cách làm không theo chuẩn, spec của MCP không định nghĩa chính thức các trường hợp này. Gateway có thể phơi ra một bề mặt Streamable HTTP cho MCP client trong khi bên trong vẫn dùng gRPC. Hãy giữ bề mặt bên ngoài tuân thủ spec, còn việc chuyển đổi (translation) là việc của gateway.

## Thực hành

`code/main.py` cài đặt một endpoint Streamable HTTP tối giản dùng `http.server` (thư viện chuẩn). Nó xử lý POST, GET, và DELETE trên `/mcp`, đặt `Mcp-Session-Id` ở response đầu tiên, kiểm tra `Origin`, và từ chối các request đến từ origin không nằm trong allowlist. Handler này tái sử dụng logic dispatch từ notes server ở Lesson 07.

Những điểm cần chú ý:

- Handler POST đọc phần thân JSON-RPC, dispatch nó, rồi ghi ra một JSON response (biến thể single-response; biến thể SSE có cấu trúc tương tự).
- Việc kiểm tra `Origin` sẽ từ chối probe mặc định `http://evil.example` nhưng chấp nhận `http://localhost`.
- Session id là chuỗi hex ngẫu nhiên 128 bit; server giữ state của từng session trong bộ nhớ (memory).

## Sản phẩm bàn giao

Bài học này tạo ra `outputs/skill-mcp-transport-migrator.md`. Với đầu vào là một MCP server HTTP+SSE (kiểu cũ), skill này sẽ tạo ra một kế hoạch di trú sang Streamable HTTP, có tính liên tục của session id, kiểm tra Origin, và hỗ trợ cơ chế dò tương thích ngược.

## Bài tập

1. Chạy `code/main.py`. POST một request `initialize` từ `curl` và quan sát header response `Mcp-Session-Id`. POST một request thứ hai kèm theo header đó và xác nhận session vẫn liên tục.

2. Thêm một handler GET để mở một luồng SSE. Gửi một event `notifications/progress` mỗi năm giây. Kết nối lại bằng cách GET lại với cùng session id và xác nhận server chấp nhận nó.

3. Cài đặt logic phát lại (replay) dùng `last-event-id`. Khi reconnect, phát lại mọi event đã được sinh ra kể từ id đó.

4. Mở rộng việc kiểm tra `Origin` để hỗ trợ pattern wildcard (`https://*.example.com`) và xác nhận nó chấp nhận `https://app.example.com` nhưng từ chối `https://evil.example.com.attacker.net`.

5. Lấy một server HTTP+SSE kiểu cũ từ registry chính thức (có vài server như vậy) và phác thảo kế hoạch di trú: những gì thay đổi trong cách xử lý endpoint, cách sinh session id, và ngữ nghĩa của header.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| stdio transport | "Process con chạy local" | JSON-RPC qua stdin/stdout, phân tách bằng newline |
| Streamable HTTP | "Transport dành cho remote" | Single-endpoint gồm POST + GET + SSE tùy chọn, theo spec 2025-03-26 |
| HTTP+SSE | "Kiểu cũ" | Mô hình hai endpoint đang bị gỡ bỏ vào giữa năm 2026 |
| `Mcp-Session-Id` | "Header session" | Id ngẫu nhiên do server cấp, được lặp lại ở mọi request sau |
| `Origin` allowlist | "Cơ chế chống DNS-rebinding" | Từ chối các request có Origin chưa được phê duyệt |
| Single endpoint | "Một URL duy nhất" | `/mcp` xử lý POST / GET / DELETE cho mọi thao tác của session |
| `last-event-id` | "Phát lại SSE" | Header dùng để tiếp tục một stream bị rớt mà không bỏ sót event nào |
| Cơ chế dò tương thích ngược | "Phát hiện cũ và mới" | Client kiểm tra hình dạng của response để tự chọn transport |
| Long-lived HTTP | "Streaming qua SSE" | Server đẩy event trong nhiều phút hoặc nhiều giờ trên một kết nối TCP |
| Session revocation | "Buộc khởi tạo lại" | Server làm mất hiệu lực một session id, client phải bắt tay lại từ đầu |

## Đọc thêm

- [MCP — Basic transports spec 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports), tài liệu tham chiếu chuẩn cho stdio và Streamable HTTP
- [MCP — Basic transports spec 2025-03-26](https://modelcontextprotocol.io/specification/2025-03-26/basic/transports), phiên bản đã giới thiệu Streamable HTTP
- [Cloudflare — MCP transport](https://developers.cloudflare.com/agents/model-context-protocol/transport/), các pattern Streamable HTTP host trên Workers
- [AWS — MCP transport mechanisms](https://builder.aws.com/content/35A0IphCeLvYzly9Sw40G1dVNzc/mcp-transport-mechanisms-stdio-vs-streamable-http), so sánh giữa các hình thái triển khai
- [Atlassian — HTTP+SSE deprecation notice](https://community.atlassian.com/forums/Atlassian-Remote-MCP-Server/HTTP-SSE-Deprecation-Notice/ba-p/3205484), một ví dụ cụ thể về mốc deadline di trú
