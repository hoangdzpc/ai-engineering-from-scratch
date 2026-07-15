# Roots và Elicitation, Giới hạn Phạm vi và Nhận Input từ User giữa Chừng

> Đường dẫn hard-code sẽ hỏng ngay khi user mở một project khác. Tool argument điền sẵn sẽ hỏng khi user cung cấp thông tin không đầy đủ. Roots giới hạn phạm vi của server vào một tập URI do user kiểm soát; elicitation tạm dừng giữa lúc gọi tool để hỏi user nhập thông tin có cấu trúc qua form hoặc URL. Hai client primitive, hai cách khắc phục hai lỗi phổ biến của MCP. SEP-1036 (elicitation chế độ URL, 2025-11-25) vẫn đang ở giai đoạn thử nghiệm đến hết nửa đầu 2026, hãy kiểm tra phiên bản SDK trước khi phụ thuộc vào nó.

**Loại:** Build
**Ngôn ngữ:** Python (thư viện chuẩn, demo roots + elicitation)
**Yêu cầu trước:** Phase 13 · 07 (MCP server)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Khai báo `roots` và phản hồi `notifications/roots/list_changed`.
- Giới hạn các thao tác file của server chỉ trong các URI nằm trong tập root đã khai báo.
- Dùng `elicitation/create` để hỏi user xác nhận hoặc nhập thông tin có cấu trúc ngay giữa lúc gọi tool.
- Chọn giữa elicitation chế độ form và chế độ URL (chế độ URL vẫn đang thử nghiệm, có rủi ro thay đổi API).

## Vấn đề

Có hai lỗi cụ thể mà một MCP server ghi chú (notes server) gặp phải khi chạy thực tế.

**Giả định đường dẫn sai.** Server được viết cho `~/notes`. Một user trên máy khác lại lưu ghi chú ở `~/Documents/Notes`, khiến tool call thất bại âm thầm (không tìm thấy file) hoặc tệ hơn, ghi nhầm vào chỗ khác.

**Thiếu argument mà lẽ ra user biết.** User yêu cầu "xóa ghi chú báo cáo TPS cũ". Model gọi `notes_delete(title: "TPS report")` nhưng có tới ba ghi chú trùng khớp từ năm 2023, 2024 và 2025. Tool không thể tự đoán. Trả lỗi "mơ hồ, không rõ ràng" thì gây khó chịu; chạy trên cả ba thì thảm họa.

Roots khắc phục vấn đề đầu tiên: client khai báo ngay lúc `initialize` tập hợp các URI mà server được phép chạm tới. Elicitation khắc phục vấn đề thứ hai: server tạm dừng tool call và gửi `elicitation/create` để hỏi user chọn ghi chú nào.

## Khái niệm

### Roots

Client khai báo danh sách root ngay lúc `initialize`:

```json
{
  "capabilities": {"roots": {"listChanged": true}}
}
```

Server sau đó có thể gọi `roots/list`:

```json
{"roots": [{"uri": "file:///Users/alice/Documents/Notes", "name": "Notes"}]}
```

Server BẮT BUỘC phải coi roots là ranh giới: bất kỳ thao tác đọc hoặc ghi file nào nằm ngoài tập root đều bị từ chối. Điều này không được client ép buộc thi hành (server vẫn là code mà user đã tin tưởng), nhưng các server tuân thủ spec sẽ tôn trọng quy tắc này.

Khi user thêm hoặc xóa một root, client gửi `notifications/roots/list_changed`. Server gọi lại `roots/list` và cập nhật ranh giới của mình.

### Vì sao roots là một client primitive

Roots do client khai báo vì chúng thể hiện mô hình đồng thuận (consent model) của user. User đã bảo Claude Desktop rằng "cho server notes này quyền truy cập vào hai thư mục này". Server không thể tự mở rộng phạm vi đó.

### Elicitation: chế độ form mặc định

`elicitation/create` nhận một schema form cùng một prompt bằng ngôn ngữ tự nhiên:

```json
{
  "method": "elicitation/create",
  "params": {
    "message": "Delete 'TPS report'? Multiple notes match; pick one.",
    "requestedSchema": {
      "type": "object",
      "properties": {
        "note_id": {
          "type": "string",
          "enum": ["note-3", "note-7", "note-14"]
        },
        "confirm": {"type": "boolean"}
      },
      "required": ["note_id", "confirm"]
    }
  }
}
```

Client render một form, thu thập câu trả lời của user, rồi trả về:

```json
{
  "action": "accept",
  "content": {"note_id": "note-14", "confirm": true}
}
```

Có ba khả năng cho action: `accept` (user đã điền form), `decline` (user đóng form lại), `cancel` (user hủy toàn bộ tool call).

Schema của form là dạng phẳng, object lồng nhau (nested object) không được hỗ trợ ở v1. Các SDK thường sẽ từ chối bất kỳ schema nào phức tạp hơn một tầng.

### Elicitation: chế độ URL (SEP-1036, thử nghiệm)

Tính năng mới ra mắt 2025-11-25. Thay vì gửi schema, server gửi một URL:

```json
{
  "method": "elicitation/create",
  "params": {
    "message": "Sign in to GitHub",
    "url": "https://github.com/login/oauth/authorize?client_id=..."
  }
}
```

Client mở URL đó trong trình duyệt, chờ hoàn tất, rồi trả kết quả về khi user quay lại. Hữu ích cho các luồng OAuth, xác thực thanh toán, ký tài liệu, những trường hợp mà một form đơn giản không đủ.

Lưu ý về rủi ro thay đổi API: cấu trúc response của SEP-1036 vẫn chưa ổn định hoàn toàn; một số SDK trả về callback URL, số khác trả về completion token. Hãy đọc release note của SDK trước khi dùng chế độ URL trong production.

### Khi nào elicitation là công cụ phù hợp

- Xác nhận từ user trước các hành động có tính phá hủy (destructive hint kết hợp elicitation).
- Yêu cầu làm rõ khi mơ hồ (chọn một trong N kết quả trùng khớp).
- Thiết lập lần đầu chạy (API key, thư mục, tùy chọn cấu hình).
- Các luồng kiểu OAuth (chế độ URL).

### Khi nào elicitation là lựa chọn sai

- Điền các argument bắt buộc của tool mà model đáng lẽ có thể hỏi lại bằng văn bản thông thường. Hãy dùng cách hỏi lại (re-prompt) bình thường, không cần hộp thoại elicitation.
- Các lệnh gọi tần suất cao. Elicitation làm gián đoạn cuộc hội thoại; đừng kích hoạt nó bên trong một vòng lặp.
- Bất cứ điều gì server có thể kiểm tra (validate) sau khi thực hiện. Cứ validate, trả lỗi, và để model hỏi lại user bằng văn bản.

### Cầu nối human-in-the-loop

Elicitation kết hợp với sampling tạo nên mô hình "human-in-the-loop" (con người tham gia vào vòng lặp) của MCP. Vòng lặp agent của một server có thể tạm dừng để chờ hoặc input từ user (elicitation) hoặc suy luận từ model (sampling). Phase 13 · 11 đã nói về sampling; bài học này nói về elicitation. Kết hợp cả hai để có toàn quyền kiểm soát giữa vòng lặp.

## Thực hành

`code/main.py` mở rộng server notes với:

- Phản hồi `roots/list` mà server truy vấn lại sau mỗi thông báo root-list-changed.
- Một tool `notes_delete` dùng `elicitation/create` để làm rõ khi có nhiều ghi chú trùng khớp.
- Một tool `notes_setup` dùng elicitation chế độ URL để mở trang cấu hình lần đầu chạy (mô phỏng).
- Một bước kiểm tra ranh giới, từ chối các thao tác trên URI nằm ngoài tập root đã khai báo.

Demo chạy ba kịch bản: happy path (một kết quả khớp), làm rõ khi mơ hồ (ba kết quả khớp, elicitation được kích hoạt), ghi ngoài root (bị từ chối).

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-elicitation-form-designer.md`. Với một tool có thể cần xác nhận hoặc làm rõ từ user, skill này thiết kế schema form elicitation và mẫu message (message template).

## Bài tập

1. Chạy `code/main.py`. Kích hoạt đường dẫn làm rõ (disambiguation); xác nhận câu trả lời mô phỏng của user được định tuyến trở lại đúng tool.

2. Thêm một tool mới `notes_archive` yêu cầu xác nhận elicitation mỗi lần gọi (destructive hint). Kiểm tra trải nghiệm người dùng (UX): so với việc model hỏi lại bằng văn bản thì thế nào?

3. Triển khai elicitation chế độ URL cho một luồng OAuth lần đầu chạy. Ghi chú rủi ro thay đổi API và thêm một bước kiểm tra phiên bản SDK (guard).

4. Mở rộng cách xử lý `roots/list`: khi có thông báo đến, server nên đọc lại và quét lại một cách atomic các file handle đang mở mà có thể giờ đã nằm ngoài phạm vi.

5. Đọc thread thảo luận issue SEP-1036 trên GitHub. Tìm một câu hỏi còn bỏ ngỏ ảnh hưởng đến cách server nên xử lý các callback ở chế độ URL.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Root | "Ranh giới đồng thuận" | URI mà client đã cho phép server chạm tới |
| `roots/list` | "Server hỏi xin phạm vi" | Client trả về tập root hiện tại |
| `notifications/roots/list_changed` | "User đã thay đổi phạm vi" | Client báo hiệu tập root đã thay đổi |
| Elicitation | "Hỏi user giữa lúc gọi" | Yêu cầu do server khởi tạo để nhận input có cấu trúc từ user |
| `elicitation/create` | "Cái method đó" | JSON-RPC method dùng cho các yêu cầu elicitation |
| Form mode | "Form dựa trên schema" | JSON Schema dạng phẳng được render thành form trong giao diện client |
| URL mode | "Chuyển hướng trình duyệt" | Thử nghiệm theo SEP-1036; mở một URL và chờ |
| `accept` / `decline` / `cancel` | "Các kết quả phản hồi của user" | Ba nhánh mà server xử lý |
| Disambiguation | "Chọn một" | Trường hợp dùng elicitation phổ biến khi tool có N kết quả ứng viên |
| Flat form | "Chỉ có property ở tầng ngoài cùng" | Schema elicitation không thể lồng nhau |

## Đọc thêm

- [MCP — Client roots spec](https://modelcontextprotocol.io/specification/draft/client/roots), tài liệu tham chiếu chuẩn về roots
- [MCP — Client elicitation spec](https://modelcontextprotocol.io/specification/draft/client/elicitation), tài liệu tham chiếu chuẩn về elicitation
- [Cisco — What's new in MCP elicitation, structured content, OAuth enhancements](https://blogs.cisco.com/developer/whats-new-in-mcp-elicitation-structured-content-and-oauth-enhancements), tổng quan các bổ sung ngày 2025-11-25
- [MCP — GitHub SEP-1036](https://github.com/modelcontextprotocol/modelcontextprotocol), đề xuất elicitation chế độ URL (thử nghiệm, có rủi ro thay đổi API)
- [The New Stack — How elicitation brings human-in-the-loop to AI tools](https://thenewstack.io/how-elicitation-in-mcp-brings-human-in-the-loop-to-ai-tools/), bài viết trải nghiệm UX
