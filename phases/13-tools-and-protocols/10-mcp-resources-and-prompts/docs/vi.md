# MCP Resources and Prompts, Phơi bày Context Vượt ra Ngoài Tools

> Tools chiếm đến 90 phần trăm sự chú ý dành cho MCP. Hai primitive còn lại của server giải quyết những vấn đề khác. Resources phơi bày dữ liệu để đọc; prompts phơi bày các template có thể tái sử dụng dưới dạng slash-command. Nhiều server nên dùng resources thay vì bọc các thao tác đọc trong tools, và dùng prompts thay vì hard-code workflow trong client prompt. Bài học này chỉ ra quy tắc quyết định và đi qua các message `resources/*` và `prompts/*`.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, resource + prompt handler)
**Kiến thức cần trước:** Phase 13 · 07 (MCP server)
**Thời gian:** ~45 phút

## Mục tiêu Học tập

- Quyết định giữa việc phơi bày một capability như tool, resource, hay prompt cho một domain cụ thể.
- Triển khai `resources/list`, `resources/read`, `resources/subscribe` và xử lý `notifications/resources/updated`.
- Triển khai `prompts/list` và `prompts/get` với argument template.
- Nhận biết khi nào host hiển thị prompts dưới dạng slash-command so với tự động chèn vào context.

## Vấn đề

Một MCP server sơ khai cho ứng dụng ghi chú phơi bày mọi thứ dưới dạng tools: `notes_read`, `notes_list`, `notes_search`. Cách này bọc mọi thao tác truy cập dữ liệu trong một tool call do model điều khiển. Hệ quả:

- Model phải tự quyết định có nên gọi `notes_read` cho mỗi truy vấn có thể hưởng lợi từ context hay không.
- Nội dung chỉ đọc (read-only) không thể được subscribe hay stream sang side panel của host.
- Client UI (panel đính kèm resource của Claude Desktop, bộ chọn "Include file" của Cursor) không thể hiển thị dữ liệu này.

Cách phân chia đúng: phơi bày dữ liệu dưới dạng resource, phơi bày các hành động thay đổi trạng thái (mutating) hoặc được tính toán dưới dạng tool, phơi bày các workflow nhiều bước có thể tái sử dụng dưới dạng prompt. Mỗi primitive có affordance UX riêng và pattern truy cập riêng.

## Khái niệm

### Tools và resources và prompts, quy tắc quyết định

| Capability | Primitive |
|------------|-----------|
| User muốn tìm kiếm, lọc, hoặc biến đổi dữ liệu | tool |
| User muốn host đưa dữ liệu này vào làm context | resource |
| User muốn một workflow theo template có thể chạy lại | prompt |

Nguyên tắc chung: nếu model sẽ hưởng lợi khi gọi nó ở mỗi truy vấn liên quan, đó là tool. Nếu user sẽ hưởng lợi khi đính kèm nó vào một cuộc hội thoại, đó là resource. Nếu cả một workflow nhiều bước là đơn vị mà user muốn tái sử dụng, đó là prompt.

### Resources

`resources/list` trả về `{resources: [{uri, name, mimeType, description?}]}`. `resources/read` nhận `{uri}` và trả về `{contents: [{uri, mimeType, text | blob}]}`.

URI có thể là bất kỳ thứ gì có thể định vị (addressable):

- `file:///Users/alice/notes/mcp.md`
- `postgres://my-db/query/SELECT ...`
- `notes://note-14` (scheme tùy chỉnh)
- `memory://session-2026-04-22/recent` (đặc thù theo server)

`contents[]` hỗ trợ cả text và binary. Binary dùng `blob` là một chuỗi mã hóa base64 kèm `mimeType`.

### Resource subscriptions

Khai báo `{resources: {subscribe: true}}` trong capabilities. Client gọi `resources/subscribe {uri}`. Server gửi `notifications/resources/updated {uri}` khi resource thay đổi. Client đọc lại.

Use case: một notes server có resource là các file trên đĩa; một file watcher kích hoạt update notification; Claude Desktop kéo lại file vào context khi nó được chỉnh sửa từ bên ngoài host.

### Resource templates (bổ sung 2025-11-25)

`resourceTemplates` cho phép bạn phơi bày một pattern URI có tham số hóa: `notes://{id}` với `id` là một completion target. Client có thể autocomplete các id trong resource picker.

### Prompts

`prompts/list` trả về `{prompts: [{name, description, arguments?}]}`. `prompts/get` nhận `{name, arguments}` và trả về `{description, messages: [{role, content}]}`.

Một prompt là một template được điền vào để tạo ra một danh sách message mà host đưa cho model của nó. Ví dụ, một prompt `code_review` nhận một argument `file_path` và trả về một chuỗi ba message: một system message, một user message chứa nội dung file, và một assistant kickoff với một reasoning template.

### Hosts và prompts

Claude Desktop, VS Code, và Cursor phơi bày prompts dưới dạng slash-command trong chat UI. User gõ `/code_review` và chọn argument từ một form. Prompt của server chính là hợp đồng (contract) giữa "user shortcut" và "prompt đầy đủ được gửi cho model".

Không phải client nào cũng đã hỗ trợ prompts, hãy kiểm tra capability negotiation. Một server khai báo prompt capability nhưng client không hỗ trợ prompt sẽ đơn giản là không thấy được slash command nào.

### Thông báo "list changed"

Cả resources và prompts đều phát ra `notifications/list_changed` khi tập hợp thay đổi. Một notes server vừa import 20 note mới sẽ phát `notifications/resources/list_changed`; client gọi lại `resources/list` để nhận các bổ sung mới.

### Quy ước content type

Với text: `mimeType: "text/plain"`, `text/markdown`, `application/json`.
Với binary: `image/png`, `application/pdf`, cộng với field `blob`.
Với MCP Apps (Lesson 14): `text/html;profile=mcp-app` trong một URI `ui://`.

### Dynamic resources

Một resource URI không nhất thiết phải tương ứng với một file tĩnh. `notes://recent` có thể trả về năm note mới nhất ở mỗi lần đọc. `db://query/users/active` có thể thực thi một parameterized query. Server được tự do tính toán nội dung một cách động (dynamically).

Quy tắc: nếu client có thể cache theo URI, URI phải ổn định (stable). Nếu việc tính toán chỉ diễn ra một lần (one-shot), URI nên chứa một timestamp hoặc nonce để cache của client không bị lỗi thời (stale).

### Subscriptions so với polling

Các client hỗ trợ subscription nhận server push qua `notifications/resources/updated`. Các client chưa hỗ trợ subscription hoặc host không hỗ trợ điều này sẽ polling bằng cách đọc lại. Cả hai cách đều tuân thủ spec (spec-compliant). Khai báo capability của server cho client biết nó hỗ trợ cách nào.

Chi phí của subscriptions: trạng thái theo từng session trên server (ai đang subscribe cái gì). Giữ cho tập hợp subscribed có giới hạn; các client bị ngắt kết nối nên bị timeout.

### Prompts so với system prompts

Prompts trong MCP không phải là system prompts. System prompt của host (các chỉ dẫn vận hành riêng của nó) và MCP prompts (template do server cung cấp, được user gọi) tồn tại song song với nhau. Một client hoạt động đúng cách không bao giờ để một server prompt ghi đè lên system prompt của chính nó; nó xếp lớp (layer) chúng lại với nhau.

## Thực hành

`code/main.py` mở rộng notes server từ Lesson 07 với:

- Resource cho từng note (`notes://note-1`, v.v.) có hỗ trợ `resources/subscribe`.
- Một prompt `review_note` render ra một template ba message.
- Một mô phỏng file-watcher phát ra `notifications/resources/updated` khi một note bị chỉnh sửa.
- Một dynamic resource `notes://recent` luôn trả về năm note mới nhất.

Chạy demo để thấy toàn bộ luồng hoạt động.

## Sản phẩm Bàn giao

Bài học này tạo ra `outputs/skill-primitive-splitter.md`. Với một MCP server được đề xuất, skill này phân loại từng capability thành tool / resource / prompt kèm lý do.

## Bài tập

1. Chạy `code/main.py`. Quan sát danh sách resource ban đầu, sau đó kích hoạt việc chỉnh sửa một note và xác nhận sự kiện `notifications/resources/updated` được phát ra.

2. Thêm một bộ phát `resources/list_changed`: khi một note mới được tạo, gửi notification để các client khám phá lại (re-discover).

3. Thiết kế ba prompt cho một MCP server GitHub: `summarize_pr`, `triage_issue`, `release_notes`. Mỗi prompt kèm argument schema. Nội dung prompt phải chạy được mà không cần chỉnh sửa thêm.

4. Lấy một tool đã tồn tại trong server Lesson 07 và phân loại xem nó nên vẫn là một tool hay nên được tách thành một cặp resource cộng tool. Giải thích trong một câu.

5. Đọc các phần `server/resources` và `server/prompts` trong spec. Xác định một field trong `resources/read` hiếm khi được điền giá trị nhưng vẫn được spec hỗ trợ. Gợi ý: xem `_meta` trên resource content.

## Thuật ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Resource | "Dữ liệu được phơi bày" | Nội dung có thể định vị bằng URI mà host có thể đọc |
| Resource URI | "Con trỏ đến dữ liệu" | Định danh có tiền tố scheme (`file://`, `notes://`, v.v.) |
| `resources/subscribe` | "Theo dõi thay đổi" | Client tự nguyện tham gia (opt-in) nhận cập nhật do server đẩy đến cho một URI cụ thể |
| `notifications/resources/updated` | "Resource đã thay đổi" | Tín hiệu báo cho client rằng một resource đã subscribe có nội dung mới |
| Resource template | "URI có tham số hóa" | Pattern URI kèm gợi ý completion cho bộ chọn của host |
| Prompt | "Template cho slash-command" | Template nhiều message có tên, kèm các slot argument |
| Prompt arguments | "Đầu vào của template" | Tham số có kiểu mà host thu thập trước khi render |
| `prompts/get` | "Render template" | Server trả về danh sách message đã được điền đầy đủ |
| Content block | "Đoạn có kiểu (typed chunk)" | `{type: text \| image \| resource \| ui_resource}` |
| Slash-command UX | "Lối tắt cho user" | Host hiển thị prompts dưới dạng lệnh bắt đầu bằng `/` |

## Đọc thêm

- [MCP, Concepts: Resources](https://modelcontextprotocol.io/docs/concepts/resources), resource URI, subscriptions, và templates
- [MCP, Concepts: Prompts](https://modelcontextprotocol.io/docs/concepts/prompts), prompt template và tích hợp slash-command
- [MCP, Server resources spec 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/server/resources), tài liệu tham chiếu đầy đủ về message `resources/*`
- [MCP, Server prompts spec 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/server/prompts), tài liệu tham chiếu đầy đủ về message `prompts/*`
- [MCP, Protocol info site: resources](https://modelcontextprotocol.info/docs/concepts/resources/), hướng dẫn cộng đồng mở rộng thêm từ tài liệu chính thức
