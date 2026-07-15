# MCP Apps , Tài nguyên UI tương tác qua `ui://`

> Output dạng text-only của tool giới hạn những gì agent có thể hiển thị. MCP Apps (SEP-1724, chính thức ra mắt ngày 26 tháng 1 năm 2026) cho phép một tool trả về HTML tương tác được sandbox và render inline ngay trong Claude Desktop, ChatGPT, Cursor, Goose, và VS Code. Dashboard, form, bản đồ, cảnh 3D, tất cả đều thông qua một extension duy nhất. Bài học này đi qua resource scheme `ui://`, MIME `text/html;profile=mcp-app`, giao thức postMessage trong iframe-sandbox, và bề mặt bảo mật đi kèm khi để một server render HTML.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, bộ phát UI resource), HTML (app mẫu)
**Điều kiện tiên quyết:** Phase 13 · 07 (MCP server), Phase 13 · 10 (resources)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Trả về một resource `ui://` từ một tool call và thiết lập đúng MIME cùng metadata.
- Khai báo UI liên kết với một tool bằng `_meta.ui.resourceUri`, `_meta.ui.csp`, và `_meta.ui.permissions`.
- Triển khai postMessage JSON-RPC trong iframe sandbox để giao tiếp UI-to-host.
- Áp dụng các mặc định CSP và permissions-policy để phòng thủ trước các cuộc tấn công bắt nguồn từ UI.

## Vấn đề

Một tool `visualize_timeline` kiểu 2025 có thể trả về "Đây là 14 ghi chú được sắp xếp theo thời gian: ...". Đó chỉ là một đoạn văn. Người dùng thực sự muốn một timeline tương tác. Trước MCP Apps, các lựa chọn là: widget API riêng của từng client (Claude artifacts, OpenAI Custom GPT HTML), hoặc không có UI nào cả.

MCP Apps (SEP-1724, ra mắt ngày 26 tháng 1 năm 2026) chuẩn hóa hợp đồng này. Kết quả trả về của một tool chứa một `resource` có URI là `ui://...` và MIME là `text/html;profile=mcp-app`. Host render nó trong một iframe được sandbox với CSP giới hạn và không có quyền truy cập mạng trừ khi được cấp phép rõ ràng. UI bên trong iframe gửi message đến host thông qua một phương ngữ postMessage JSON-RPC nhỏ gọn.

Mỗi client tương thích (Claude Desktop, ChatGPT, Goose, VS Code) đều render cùng một resource `ui://` theo cùng một cách. Một server, một gói HTML, một UI phổ quát.

## Khái niệm

### Resource scheme `ui://`

Một tool trả về:

```json
{
  "content": [
    {"type": "text", "text": "Here is your notes timeline:"},
    {"type": "ui_resource", "uri": "ui://notes/timeline"}
  ],
  "_meta": {
    "ui": {
      "resourceUri": "ui://notes/timeline",
      "csp": {
        "defaultSrc": "'self'",
        "scriptSrc": "'self' 'unsafe-inline'",
        "connectSrc": "'self'"
      },
      "permissions": []
    }
  }
}
```

Host sau đó gọi `resources/read` trên URI `ui://notes/timeline` và nhận lại:

```json
{
  "contents": [{
    "uri": "ui://notes/timeline",
    "mimeType": "text/html;profile=mcp-app",
    "text": "<!doctype html>..."
  }]
}
```

### Iframe sandbox

Host render HTML bên trong một `<iframe>` được sandbox với:

- `sandbox="allow-scripts allow-same-origin"` (hoặc nghiêm ngặt hơn tùy khai báo của server)
- CSP do server khai báo được áp dụng thông qua response header.
- Không cookie, không localStorage từ origin của host.
- Quyền truy cập mạng bị giới hạn theo `connectSrc` trong CSP.

### Giao thức postMessage

Iframe giao tiếp với host qua `window.postMessage`. Một phương ngữ JSON-RPC 2.0 rất nhỏ gọn:

Luôn ghim `targetOrigin` về đúng origin của bên nhận, và ở phía nhận phải kiểm tra `event.origin` so với một allowlist trước khi xử lý bất kỳ payload nào. Không bao giờ dùng `"*"` cho bất kỳ bên nào của kênh này, vì phần body mang theo cả tool call lẫn resource read.

```js
// iframe gửi tới host (ghim về origin của host)
window.parent.postMessage({
  jsonrpc: "2.0",
  id: 1,
  method: "host.callTool",
  params: { name: "notes_update", arguments: { id: "note-14", title: "..." } }
}, "https://host.example.com");

// host gửi tới iframe (ghim về origin của iframe)
iframe.contentWindow.postMessage({
  jsonrpc: "2.0",
  id: 1,
  result: { content: [...] }
}, "https://iframe.example.com");

// bên nhận, ở cả hai phía
window.addEventListener("message", (event) => {
  if (event.origin !== "https://expected-peer.example.com") return;
  // an toàn để xử lý event.data
});
```

Các method phía host mà UI có thể gọi:

- `host.callTool(name, arguments)` , gọi một tool của server.
- `host.readResource(uri)` , đọc một MCP resource.
- `host.getPrompt(name, arguments)` , lấy một prompt template.
- `host.close()` , đóng UI lại.

Mọi lời gọi đều vẫn đi qua giao thức MCP và thừa hưởng quyền hạn (permissions) của server.

### Permissions

Danh sách `_meta.ui.permissions` yêu cầu thêm các năng lực (capability):

- `camera` , truy cập camera của người dùng (dùng cho các UI kiểu scan tài liệu).
- `microphone` , nhập liệu bằng giọng nói.
- `geolocation` , vị trí địa lý.
- `network:*` , quyền truy cập mạng rộng hơn so với chỉ dùng `connectSrc`.

Mỗi permission là một lời nhắc (prompt) mà người dùng sẽ thấy trước khi UI được render.

### Rủi ro bảo mật

HTML trong iframe vẫn là HTML. Bề mặt tấn công mới bao gồm:

- **Prompt-injection qua UI.** Một UI server độc hại có thể hiển thị đoạn text trông giống system message để đánh lừa người dùng. Việc render của host cần phân biệt rõ ràng UI của server với UI của host.
- **Rò rỉ dữ liệu (exfiltration) qua `connectSrc`.** Nếu CSP cho phép `connect-src: *`, UI có thể gửi dữ liệu đi bất cứ đâu. Mặc định nên được thiết lập nghiêm ngặt.
- **Clickjacking.** UI chồng lên phần chrome của host. Host phải ngăn việc thao túng z-index và áp dụng quy tắc opacity.
- **Đánh cắp focus.** UI chiếm focus bàn phím và bắt lấy message tiếp theo. Host phải chặn hành vi này.

Phase 13 · 15 sẽ đi sâu vào các vấn đề này như một phần của bảo mật MCP; bài học này chỉ giới thiệu sơ lược.

### Bắt tay `ui/initialize`

Sau khi iframe tải xong, nó gửi `ui/initialize` qua postMessage:

```json
{"jsonrpc": "2.0", "id": 0, "method": "ui/initialize",
 "params": {"theme": "dark", "locale": "en-US", "sessionId": "..."}}
```

Host phản hồi với các capability và một session token. UI dùng session token này cho mọi lời gọi host tiếp theo.

### Các thành phần SDK AppRenderer / AppFrame

SDK ext-apps cung cấp hai thành phần tiện lợi:

- `AppRenderer` (phía server) , bọc một component React / Vue / Solid và phát ra một resource `ui://` với đúng MIME và metadata.
- `AppFrame` (phía client) , nhận resource, mount iframe, và làm trung gian cho postMessage.

Bạn có thể dùng các thành phần này hoặc tự viết tay HTML và JSON-RPC.

### Tình trạng hệ sinh thái

MCP Apps ra mắt ngày 26 tháng 1 năm 2026. Mức hỗ trợ của các client tính đến tháng 4 năm 2026:

- **Claude Desktop.** Hỗ trợ đầy đủ kể từ tháng 1 năm 2026.
- **ChatGPT.** Hỗ trợ đầy đủ qua Apps SDK (cùng dựa trên giao thức MCP Apps).
- **Cursor.** Bản beta; bật qua settings.
- **VS Code.** Chỉ có trong Insider builds.
- **Goose.** Hỗ trợ đầy đủ.
- **Zed, Windsurf.** Đang nằm trong roadmap.

Các server đã dùng trong thực tế: dashboard, trực quan hóa bản đồ, bảng dữ liệu, công cụ tạo biểu đồ, bản xem trước sandbox IDE.

## Thực hành

`code/main.py` mở rộng notes server với một tool `visualize_timeline` trả về resource `ui://notes/timeline`, cùng một handler cho `resources/read` trên URI đó, trả về một gói HTML nhỏ nhưng đầy đủ với một timeline dạng SVG. HTML được templated bằng stdlib, không cần build system. postMessage chỉ được phác thảo trong comment JS vì stdlib không thể điều khiển trình duyệt.

Những điểm cần chú ý:

- `_meta.ui` trên response của tool mang theo resourceUri, CSP, permissions.
- HTML render mà không cần truy cập mạng; toàn bộ dữ liệu đều được inline.
- JS gọi `host.callTool` thông qua `window.parent.postMessage` (được tài liệu hóa nhưng không hoạt động thực sự trong bản demo stdlib này).

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-mcp-apps-spec.md`. Với một tool có thể hưởng lợi từ một UI tương tác, skill này tạo ra toàn bộ hợp đồng MCP Apps: URI `ui://`, CSP, permissions, các entrypoint postMessage, và một checklist bảo mật.

## Bài tập

1. Chạy `code/main.py` và kiểm tra HTML được phát ra. Mở HTML trực tiếp trong trình duyệt; xác nhận SVG render đúng. Sau đó phác thảo hợp đồng postMessage mà UI sẽ dùng để gọi `host.callTool("notes_update", ...)`.

2. Siết chặt CSP: bỏ `'unsafe-inline'` và dùng chính sách script dựa trên nonce. Điều gì thay đổi trong code sinh HTML?

3. Thêm một resource UI thứ hai `ui://notes/editor` với một form để chỉnh sửa một ghi chú tại chỗ. Khi người dùng submit, iframe gọi `host.callTool("notes_update", ...)`.

4. Rà soát bề mặt tấn công của UI. Server độc hại có thể chèn nội dung ở đâu? Iframe sandbox phòng thủ được điều gì và không phòng thủ được điều gì?

5. Đọc spec SEP-1724 và xác định một capability trong MCP Apps SDK mà bản triển khai đơn giản (toy implementation) này chưa dùng đến. (Gợi ý: đồng bộ state ở cấp component.)

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| MCP Apps | "Tài nguyên UI tương tác" | Extension SEP-1724 ra mắt ngày 2026-01-26 |
| `ui://` | "Scheme URI của app" | Resource scheme cho các gói UI |
| `text/html;profile=mcp-app` | "Cái MIME đó" | Content-type cho HTML của MCP App |
| Iframe sandbox | "Container render" | Cơ chế sandbox của trình duyệt cho UI kèm CSP và permissions |
| postMessage JSON-RPC | "Đường dây UI-to-host" | Phương ngữ JSON-RPC-over-postMessage nhỏ gọn cho các lời gọi host |
| `_meta.ui` | "Liên kết tool-UI" | Metadata liên kết kết quả tool với một resource UI |
| CSP | "Content-Security-Policy" | Khai báo các nguồn được phép cho script, mạng, style |
| AppRenderer | "Thành phần SDK phía server" | Chuyển một component framework thành một resource `ui://` |
| AppFrame | "Thành phần SDK phía client" | Trợ giúp mount iframe, làm trung gian cho postMessage |
| `ui/initialize` | "Bắt tay" | postMessage đầu tiên từ UI gửi tới host |

## Đọc thêm

- [MCP ext-apps , GitHub](https://github.com/modelcontextprotocol/ext-apps) , triển khai tham chiếu và SDK
- [MCP Apps specification 2026-01-26](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx) , tài liệu spec chính thức
- [MCP , Apps extension overview](https://modelcontextprotocol.io/extensions/apps/overview) , tài liệu tổng quan cấp cao
- [MCP blog , MCP Apps launch](https://blog.modelcontextprotocol.io/posts/2026-01-26-mcp-apps/) , bài đăng ra mắt tháng 1 năm 2026
- [MCP Apps API reference](https://apps.extensions.modelcontextprotocol.io/api/) , tài liệu tham chiếu SDK dạng JSDoc
