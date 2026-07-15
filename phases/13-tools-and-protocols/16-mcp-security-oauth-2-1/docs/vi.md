# MCP Security II, OAuth 2.1, Resource Indicators, Incremental Scopes

> Remote MCP server cần authorization (cấp quyền), không chỉ authentication (xác thực). Spec ngày 2025-11-25 gắn liền với OAuth 2.1 + PKCE + resource indicators (RFC 8707) + protected-resource metadata (RFC 9728). SEP-835 bổ sung incremental scope consent (đồng ý scope tăng dần) với step-up authorization khi gặp 403 WWW-Authenticate. Bài học này triển khai luồng step-up như một state machine để bạn thấy rõ từng bước nhảy (hop).

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, mô phỏng OAuth state machine)
**Kiến thức nền:** Phase 13 · 09 (transports), Phase 13 · 15 (security I)
**Thời gian:** ~75 phút

## Mục Tiêu Học Tập

- Phân biệt trách nhiệm của resource server và authorization server.
- Đi qua luồng authorization code flow của OAuth 2.1 được bảo vệ bằng PKCE.
- Dùng `resource` (RFC 8707) và protected-resource metadata (RFC 9728) để ngăn chặn tấn công confused-deputy.
- Triển khai step-up authorization: server trả về 403 kèm WWW-Authenticate yêu cầu scope cao hơn; client hỏi lại người dùng để xin đồng ý rồi thử lại.

## Vấn Đề

MCP thời kỳ đầu (trước 2025) đưa ra các remote server với API key tạm bợ, thậm chí không có auth. Spec ngày 2025-11-25 lấp khoảng trống đó bằng một profile OAuth 2.1 đầy đủ.

Ba nhu cầu thực tế:

- **Remote server thông thường.** Người dùng cài một remote MCP server truy cập Notion / GitHub / Gmail của họ. OAuth 2.1 với PKCE là hình thái phù hợp.
- **Leo thang scope (scope escalation).** Một notes server được cấp `notes:read` sau đó có thể cần `notes:write` cho một hành động cụ thể. Thay vì làm lại toàn bộ luồng, step-up (SEP-835) chỉ xin thêm scope cần thiết.
- **Ngăn chặn confused deputy.** Client giữ một token bị giới hạn audience cho Server A. Server A là kẻ độc hại và cố gắng đưa token đó cho Server B. Resource indicators (RFC 8707) ghim (pin) token vào đúng audience dự định.

OAuth 2.1 không phải điều mới. Điều mới là profile của MCP: các luồng bắt buộc cụ thể (chỉ authorization code + PKCE; không có implicit, không có client credentials theo mặc định), resource indicators bắt buộc trên mọi token request, và protected-resource metadata được công bố để client biết phải tìm ở đâu.

## Khái Niệm

### Các vai trò

- **Client.** MCP client (Claude Desktop, Cursor, v.v.).
- **Resource server.** MCP server (notes, GitHub, Postgres, bất cứ thứ gì).
- **Authorization server.** Cấp token. Có thể là cùng một service với resource server hoặc một IdP riêng biệt (Auth0, Keycloak, Cognito).

Trong profile của MCP, resource server và authorization server CÓ THỂ là cùng một host nhưng NÊN được phân biệt bằng URL.

### Authorization code + PKCE

Luồng đi:

1. Client sinh `code_verifier` (ngẫu nhiên) và `code_challenge` (SHA256).
2. Client chuyển hướng người dùng tới `/authorize?response_type=code&client_id=...&redirect_uri=...&scope=notes:read&code_challenge=...&resource=https://notes.example.com`.
3. Người dùng đồng ý (consent). Authorization server chuyển hướng về `redirect_uri?code=...`.
4. Client POST tới `/token?grant_type=authorization_code&code=...&code_verifier=...&resource=...`.
5. Authorization server xác thực hash của verifier khớp với challenge đã lưu, rồi cấp access token.
6. Client dùng token: `Authorization: Bearer ...` trên mọi request tới resource server.

PKCE ngăn chặn tấn công đánh cắp authorization code (authorization-code interception). Resource indicators ngăn token có hiệu lực ở nơi khác.

### Protected-resource metadata (RFC 9728)

Resource server công bố một document tại `.well-known/oauth-protected-resource`:

```json
{
  "resource": "https://notes.example.com",
  "authorization_servers": ["https://auth.example.com"],
  "scopes_supported": ["notes:read", "notes:write", "notes:delete"]
}
```

Client khám phá (discover) authorization server thông qua resource server. Điều này giảm bớt cấu hình, client chỉ cần biết resource URL.

### Resource indicators (RFC 8707)

Tham số `resource` trong token request ghim audience dự định của token. Token được cấp chứa `aud: "https://notes.example.com"`. Một MCP server khác nhận được token này sẽ kiểm tra `aud` và từ chối nó.

### Mô hình scope

Scope là các chuỗi cách nhau bằng khoảng trắng. Các quy ước phổ biến của MCP:

- `notes:read`, `notes:write`, `notes:delete`
- `admin:*` cho các năng lực quản trị (dùng hạn chế)
- `profile:read` cho danh tính (identity)

Việc chọn scope nên theo nguyên tắc least-privilege (đặc quyền tối thiểu): xin những gì cần ngay bây giờ, step up khi cần thêm.

### Step-up authorization (SEP-835)

Người dùng cấp `notes:read`. Sau đó họ yêu cầu agent xóa một note. Server phản hồi:

```
HTTP/1.1 403 Forbidden
WWW-Authenticate: Bearer error="insufficient_scope",
    scope="notes:delete", resource="https://notes.example.com"
```

Client thấy lỗi insufficient_scope, hiện hộp thoại xin người dùng đồng ý cho scope bổ sung, thực hiện một mini OAuth flow cho scope đó, rồi thử lại request với token mới.

### Xác thực audience của token

Mỗi request: server kiểm tra `token.aud == self.resource_url`. Không khớp thì trả 401. Điều này chặn việc tái sử dụng token giữa các server (cross-server token reuse).

### Token ngắn hạn và xoay vòng (rotation)

Access token NÊN có tuổi thọ ngắn (mặc định 1 giờ). Refresh token xoay vòng ở mỗi lần refresh. Client xử lý việc refresh âm thầm (silent refresh) ở nền.

### Không truyền token xuyên qua (no token passthrough)

Sampling server (Phase 13 · 11) KHÔNG ĐƯỢC truyền token của client cho các service khác. Sampling request chính là ranh giới (boundary).

### Ngăn chặn confused deputy

Token gắn với `aud`. Client gắn với `client_id`. Mỗi request được xác thực dựa trên cả hai. Spec cấm rõ ràng mẫu hình "pass-the-token" cũ từng phổ biến trong các hệ sinh thái remote tool trước MCP.

### Khám phá client ID (client ID discovery)

Mỗi MCP client công bố metadata của mình tại một URL cố định. Authorization server có thể fetch document metadata của client để khám phá redirect URI và thông tin liên hệ. Điều này loại bỏ việc đăng ký client thủ công.

### Gateway và OAuth

Phase 13 · 17 cho thấy một enterprise gateway xử lý OAuth như thế nào: gateway giữ credentials cho các upstream server, token đưa cho client là do gateway cấp, và token upstream không bao giờ rời khỏi gateway. Điều này đảo ngược mô hình tin cậy (trust model), người dùng xác thực với gateway một lần; gateway xử lý N lượt authorization cho các server.

## Thực Hành

`code/main.py` mô phỏng toàn bộ luồng OAuth 2.1 step-up như một state machine. Nó triển khai:

- Sinh PKCE code-verifier / challenge.
- Authorization code flow kèm resource indicator.
- Endpoint protected-resource metadata.
- Xác thực token kèm kiểm tra audience.
- Step-up khi gặp `insufficient_scope`.

Bài học này không dùng HTTP server, state machine chạy trong bộ nhớ để bạn có thể trace từng bước nhảy. Bài học về gateway ở Phase 13 · 17 sẽ nối nó vào một transport thực sự.

## Đóng Gói

Bài học này tạo ra `outputs/skill-oauth-scope-planner.md`. Cho một remote MCP server kèm các tool, skill này thiết kế bộ scope, quy tắc pinning (ghim), và chính sách step-up.

## Bài Tập

1. Chạy `code/main.py`. Trace luồng step-up hai scope. Ghi chú xem những bước nhảy nào lặp lại khi step-up.

2. Thêm cơ chế xoay vòng refresh token: mỗi lần refresh cấp một refresh token mới và vô hiệu hóa token cũ. Mô phỏng việc một refresh token bị đánh cắp được dùng sau khi đã xoay vòng, xác nhận nó thất bại.

3. Triển khai endpoint protected-resource metadata thành một HTTP response thực sự bằng stdlib http.server. Phản chiếu endpoint /mcp từ Lesson 09.

4. Thiết kế một scope hierarchy (phân cấp scope) cho một GitHub MCP server: read repo, write PR, approve PR, merge PR, admin. Dùng step-up giữa mỗi cấp.

5. Đọc RFC 8707 và RFC 9728. Xác định trường (field) duy nhất trong RFC 9728 mà MCP dùng khác so với ví dụ của RFC. (Gợi ý: liên quan tới `scopes_supported`.)

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| OAuth 2.1 | "OAuth hiện đại" | RFC hợp nhất bắt buộc PKCE và cấm implicit flow |
| PKCE | "Proof-of-possession" | Code verifier + challenge để chặn tấn công đánh cắp authorization code |
| Resource indicator | "Token audience" | Tham số `resource` của RFC 8707 ghim token vào một server |
| Protected-resource metadata | "Discovery doc" | `.well-known/oauth-protected-resource` của RFC 9728 |
| Step-up authorization | "Incremental consent" | Luồng SEP-835 để thêm scope theo yêu cầu |
| `insufficient_scope` | "403 kèm WWW-Authenticate" | Tín hiệu server yêu cầu đồng ý lại cho scope lớn hơn |
| Confused deputy | "Tái sử dụng token giữa các service" | Tấn công khi bên nắm giữ token đáng tin chuyển tiếp nó không đúng chỗ |
| Short-lived token | "TTL của access token" | Bearer hết hạn nhanh; refresh token dùng để gia hạn |
| Scope hierarchy | "Chồng least-privilege" | Bộ scope phân cấp với step-up giữa các cấp |
| Client ID metadata | "Tài liệu discovery của client" | URL nơi client công bố metadata OAuth của chính nó |

## Đọc Thêm

- [MCP, Authorization spec](https://modelcontextprotocol.io/specification/draft/basic/authorization), profile OAuth chính thức của MCP
- [den.dev, MCP November authorization spec](https://den.dev/blog/mcp-november-authorization-spec/), phân tích các thay đổi của spec ngày 2025-11-25
- [RFC 8707, Resource indicators for OAuth 2.0](https://datatracker.ietf.org/doc/html/rfc8707), RFC về việc ghim audience
- [RFC 9728, OAuth 2.0 protected resource metadata](https://datatracker.ietf.org/doc/html/rfc9728), RFC về discovery document
- [Aembit, MCP OAuth 2.1, PKCE and the future of AI authorization](https://aembit.io/blog/mcp-oauth-2-1-pkce-and-the-future-of-ai-authorization/), phân tích thực tế về luồng step-up
