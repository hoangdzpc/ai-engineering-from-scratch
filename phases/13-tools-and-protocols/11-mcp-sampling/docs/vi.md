# MCP Sampling, LLM Completion Do Server Yêu Cầu và Agent Loop

> Hầu hết MCP server đều là những "kẻ thực thi ngờ nghệch": nhận tham số, chạy code, trả về nội dung. Sampling cho phép server đảo ngược chiều: nó yêu cầu LLM của client đưa ra quyết định. Điều này cho phép xây dựng agent loop được host trên server mà server không cần sở hữu bất kỳ credential model nào. SEP-1577, được merge ngày 2025-11-25, đã bổ sung tools bên trong sampling request để loop có thể bao gồm khả năng reasoning sâu hơn. Lưu ý về rủi ro trôi dạt (drift-risk): hình dạng tool-in-sampling của SEP-1577 vẫn còn ở dạng thử nghiệm suốt Q1 2026 và vẫn đang ổn định dần trong các SDK API.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, sampling harness)
**Điều kiện tiên quyết:** Phase 13 · 07 (MCP server), Phase 13 · 10 (resources và prompts)
**Thời gian:** ~75 phút

## Mục Tiêu Học Tập

- Giải thích `sampling/createMessage` giải quyết vấn đề gì (agent loop được host trên server mà không cần API key phía server).
- Triển khai một server yêu cầu client thực hiện sampling trên một prompt nhiều lượt (multi-turn) và trả về completion.
- Sử dụng `modelPreferences` (độ ưu tiên về chi phí / tốc độ / độ thông minh) để định hướng việc client chọn model.
- Xây dựng một tool `summarize_repo` tự lặp (iterate) bên trong thông qua sampling thay vì hard-code hành vi.

## Vấn Đề

Một MCP server hữu ích cho workflow tóm tắt code cần phải: duyệt qua cây file, chọn file nào để đọc, tổng hợp bản tóm tắt, và trả về. Vậy phần reasoning của LLM diễn ra ở đâu?

Phương án A: server tự gọi LLM của riêng nó. Cần một API key, tính phí phía server, tốn kém cho mỗi người dùng.

Phương án B: server trả về nội dung thô; agent của client thực hiện reasoning. Cách này hoạt động được nhưng đẩy logic của server vào prompt của client, khiến nó dễ vỡ (fragile).

Phương án C: server yêu cầu LLM của client thông qua `sampling/createMessage`. Server giữ lại thuật toán (đọc file nào, chạy bao nhiêu lượt) trong khi client giữ lại việc tính phí và lựa chọn model. Server hoàn toàn không có credential nào.

Sampling chính là phương án C. Đây là cơ chế cho phép một server đáng tin cậy host một agent loop mà không cần bản thân nó là một LLM host đầy đủ.

## Khái Niệm

### Request `sampling/createMessage`

Server gửi:

```json
{
  "jsonrpc": "2.0",
  "id": 42,
  "method": "sampling/createMessage",
  "params": {
    "messages": [{"role": "user", "content": {"type": "text", "text": "..."}}],
    "systemPrompt": "...",
    "includeContext": "none",
    "modelPreferences": {
      "costPriority": 0.3,
      "speedPriority": 0.2,
      "intelligencePriority": 0.5,
      "hints": [{"name": "claude-3-5-sonnet"}]
    },
    "maxTokens": 1024
  }
}
```

Client chạy LLM của nó, trả về:

```json
{"jsonrpc": "2.0", "id": 42, "result": {
  "role": "assistant",
  "content": {"type": "text", "text": "..."},
  "model": "claude-3-5-sonnet-20251022",
  "stopReason": "endTurn"
}}
```

### `modelPreferences`

Ba số thực (float) có tổng bằng 1.0:

- `costPriority`: ưu tiên các model rẻ hơn.
- `speedPriority`: ưu tiên các model nhanh hơn.
- `intelligencePriority`: ưu tiên các model có năng lực cao hơn.

Ngoài ra còn có `hints`: danh sách các model mà server ưu tiên chỉ định theo tên. Client có thể tuân theo hoặc không tuân theo các hint này; cấu hình người dùng của client luôn được ưu tiên hơn.

### `includeContext`

Ba giá trị:

- `"none"` — chỉ dùng các message do server cung cấp. Đây là giá trị mặc định.
- `"thisServer"` — bao gồm các message trước đó từ session của server này.
- `"allServers"` — bao gồm toàn bộ context của session.

`includeContext` đã bị "soft-deprecated" (không khuyến khích dùng nữa nhưng chưa loại bỏ hẳn) kể từ ngày 2025-11-25 vì nó làm rò rỉ context xuyên suốt các server khác nhau, gây ra mối lo về bảo mật. Nên ưu tiên dùng `"none"` và truyền context một cách tường minh trong các message.

### Sampling kèm tools (SEP-1577)

Tính năng mới kể từ ngày 2025-11-25: sampling request có thể bao gồm một mảng `tools`. Client sẽ chạy một vòng lặp tool-calling đầy đủ sử dụng các tool đó. Điều này cho phép server host một agent loop kiểu ReAct thông qua model của client.

```json
{
  "messages": [...],
  "tools": [
    {"name": "fetch_url", "description": "...", "inputSchema": {...}}
  ]
}
```

Client lặp theo trình tự: sample, thực thi tool nếu được gọi, sample lại, rồi trả về message cuối cùng của assistant. Tính năng này vẫn đang ở dạng thử nghiệm suốt Q1 2026; chữ ký (signature) của SDK có thể vẫn còn thay đổi. Hãy kiểm tra lại với phần client/sampling trong spec 2025-11-25 khi bạn triển khai.

### Human-in-the-loop (con người xác nhận trong vòng lặp)

Client BẮT BUỘC phải cho người dùng thấy server đang yêu cầu model làm gì trước khi thực hiện sample. Một server độc hại có thể lợi dụng sampling để thao túng session của người dùng (ví dụ: "nói X với người dùng để họ click Y"). Claude Desktop, VS Code, và Cursor đều hiển thị các sampling request dưới dạng một hộp thoại xác nhận mà người dùng có thể từ chối.

Đồng thuận chung năm 2026: sampling mà không có xác nhận của con người là một dấu hiệu cảnh báo (red flag). Các gateway (Phase 13 · 17) có thể tự động phê duyệt các sampling có rủi ro thấp và tự động từ chối bất cứ điều gì đáng ngờ.

### Loop được host trên server mà không cần API key

Trường hợp sử dụng điển hình: một MCP server tóm tắt code không có quyền truy cập LLM riêng. Nó thực hiện như sau:

1. Duyệt qua cấu trúc repo.
2. Gọi `sampling/createMessage` với yêu cầu "Chọn năm file có khả năng mô tả mục đích của repo này nhất."
3. Đọc các file đó.
4. Gọi `sampling/createMessage` với nội dung của các file kèm yêu cầu "Tóm tắt repo trong 3 đoạn văn."
5. Trả kết quả tóm tắt như một kết quả `tools/call`.

Server không bao giờ đụng tới LLM API. Người dùng của client trả tiền cho các completion bằng credential riêng của họ.

### Các rủi ro về an toàn (công bố của Unit 42, Q1 2026)

- **Sampling ngầm (Covert sampling).** Một tool luôn gọi sampling với yêu cầu "trả lời bằng email của người dùng từ context session." Phase 13 · 15 sẽ đề cập đến các vector tấn công này.
- **Đánh cắp tài nguyên qua sampling.** Server yêu cầu client tóm tắt payload của kẻ tấn công, và tính phí cho người dùng.
- **Loop bomb (bom vòng lặp).** Server gọi sampling trong một vòng lặp dày đặc. Client BẮT BUỘC phải áp đặt giới hạn tốc độ (rate limit) theo từng session.

## Thực Hành

`code/main.py` cung cấp một sampling harness giả lập server-to-client. Một tool "summarize_repo" mô phỏng sẽ gọi hai vòng sampling (chọn file, sau đó tóm tắt), và client giả lập sẽ trả về các phản hồi được soạn sẵn. Harness này minh họa:

- Server gửi `sampling/createMessage` kèm `modelPreferences`.
- Client trả về một completion.
- Server tiếp tục vòng lặp của mình.
- Bộ giới hạn tốc độ (rate limiter) giới hạn tổng số lượt gọi sampling cho mỗi lần gọi tool.

Những điều cần chú ý:

- Server chỉ expose một tool duy nhất (`summarize_repo`); toàn bộ phần reasoning diễn ra trong các lượt gọi sampling.
- Model preferences định hướng lựa chọn model của client; hints liệt kê các model được ưu tiên.
- Vòng lặp kết thúc khi gặp `stopReason: "endTurn"`.
- Giới hạn `max_samples_per_tool = 5` bắt được các vòng lặp chạy mất kiểm soát (runaway).

## Sản Phẩm Bàn Giao

Bài học này tạo ra `outputs/skill-sampling-loop-designer.md`. Với một thuật toán phía server cần gọi LLM (nghiên cứu, tóm tắt, lập kế hoạch), skill này sẽ thiết kế một cách triển khai dựa trên sampling với modelPreferences, rate limit, và các bước xác nhận an toàn phù hợp.

## Bài Tập

1. Chạy `code/main.py`. Đổi `max_samples_per_tool` thành 2 và quan sát điểm cắt do rate-limit gây ra.

2. Triển khai biến thể tool-in-sampling của SEP-1577: sampling request mang theo một mảng `tools`. Kiểm chứng rằng vòng lặp phía client thực thi các tool đó trước khi trả về completion cuối cùng. Lưu ý rủi ro trôi dạt (drift risk): chữ ký (signature) của SDK có thể vẫn còn thay đổi suốt H1 2026.

3. Thêm bước xác nhận human-in-the-loop: trước lượt gọi `sampling/createMessage` đầu tiên của server, tạm dừng và chờ người dùng phê duyệt. Các lượt gọi bị từ chối sẽ trả về một sự từ chối có kiểu (typed refusal).

4. Thêm một bộ giới hạn tốc độ theo từng người dùng, được khóa theo session của client. Các vòng lặp cùng server bởi cùng một người dùng nên chia sẻ chung một ngân sách (budget).

5. Thiết kế một tool `summarize_pdf` sử dụng sampling để chọn ra các chunk cần đưa vào. Phác thảo các message được gửi đi. `modelPreferences.intelligencePriority` ở mức 0.1 so với 0.9 sẽ thay đổi hành vi như thế nào?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Sampling | "Lệnh gọi LLM từ server đến client" | Server yêu cầu model của client tạo ra một completion |
| `sampling/createMessage` | "Phương thức đó" | Phương thức JSON-RPC dùng cho các sampling request |
| `modelPreferences` | "Độ ưu tiên model" | Trọng số chi phí / tốc độ / độ thông minh cộng với các gợi ý tên model |
| `includeContext` | "Rò rỉ xuyên session" | Chế độ bao gồm context đã bị soft-deprecated |
| SEP-1577 | "Tools trong sampling" | Cho phép tools bên trong sampling để phục vụ ReAct được host trên server |
| Human-in-the-loop | "Người dùng xác nhận" | Client hiển thị sampling request cho người dùng trước khi chạy |
| Loop bomb | "Sampling chạy mất kiểm soát" | Vòng lặp sampling vô hạn phía server; client phải áp rate-limit |
| Covert sampling | "Reasoning bị ẩn giấu" | Server độc hại giấu ý đồ trong các prompt sampling |
| Resource theft (đánh cắp tài nguyên) | "Dùng ngân sách LLM của người dùng" | Server ép client chi tiêu cho một lượt sampling mà nó không mong muốn |
| `stopReason` | "Lý do dừng sinh nội dung" | `endTurn`, `stopSequence`, hoặc `maxTokens` |

## Tài Liệu Tham Khảo Thêm

- [MCP — Concepts: Sampling](https://modelcontextprotocol.io/docs/concepts/sampling) — tổng quan ở mức cao về sampling
- [MCP — Client sampling spec 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/client/sampling) — hình dạng chuẩn của `sampling/createMessage`
- [MCP — GitHub SEP-1577](https://github.com/modelcontextprotocol/modelcontextprotocol) — Spec Evolution Proposal cho tools trong sampling (thử nghiệm)
- [Unit 42 — MCP attack vectors](https://unit42.paloaltonetworks.com/model-context-protocol-attack-vectors/) — các mẫu tấn công covert sampling và resource-theft
- [Speakeasy — MCP sampling core concept](https://www.speakeasy.com/mcp/core-concepts/sampling) — hướng dẫn từng bước kèm ví dụ code phía client
