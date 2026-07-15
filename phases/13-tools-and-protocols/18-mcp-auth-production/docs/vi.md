# MCP Auth trong Production: Enrollment, JWKS Refresh, Audience-Pinned Tokens

> Lesson 16 đã dựng lên state machine của OAuth 2.1 chạy trong bộ nhớ (in memory). Đến năm 2026, mọi MCP server bạn triển khai cho một tổ chức thực sự đều nằm sau một lớp production auth: enrollment cho client có khả năng mở rộng tới một tập client không giới hạn (Client ID Metadata Documents là lựa chọn ưu tiên, dynamic client registration là phương án dự phòng tương thích ngược), authorization-server metadata discovery (RFC 8414 *hoặc* OpenID Connect Discovery), JWKS cache refresh không được phép làm sập việc validate token lúc 3 giờ sáng, và audience-pinned tokens từ chối mọi hành vi replay xuyên resource. Lesson này mô hình hóa toàn bộ bề mặt này với ba vai trò, một authorization server, một resource server (chính là MCP server), và một client, để bạn có thể lần theo từng bước từ discovery đến một tool call đã được validate.
>
> **Ghi chú về spec (2025-11-25):** spec authorization của MCP tháng 11 năm 2025 đã hạ cấp Dynamic Client Registration từ `SHOULD` xuống `MAY`, và đưa **Client ID Metadata Documents (CIMD)** thành cơ chế enrollment mặc định được khuyến nghị. Lesson này dạy cả hai, theo đúng thứ tự ưu tiên của spec, còn code thì vẫn dùng DCR cho phần walk-through vì nó tự chứa hoàn toàn (self-contained) trong một tiến trình duy nhất.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 13 · 16 (OAuth 2.1 state machine), Phase 13 · 17 (gateways)
**Thời lượng:** ~90 phút

## Mục tiêu học tập

- Khám phá (discover) một authorization server thông qua RFC 8414 metadata và kiểm chứng hợp đồng (contract) của nó.
- Triển khai RFC 7591 dynamic client registration để các MCP client có thể enroll mà không cần admin can thiệp.
- Cache và refresh khóa JWKS theo lịch trình để việc verify signature vẫn sống sót qua các đợt xoay khóa (key roll-over).
- Pin token vào đúng một MCP resource bằng RFC 8707 resource indicators, và từ chối hành vi tái sử dụng kiểu confused-deputy.
- Tách bạch rõ ràng ba vai trò, authorization server, resource server, client, sao cho mỗi bên chỉ thực thi những kiểm tra thuộc về phần việc của mình.
- Đọc một ma trận năng lực (capability matrix) của IdP và biết từ chối triển khai khi IdP đó không đáp ứng được auth profile của MCP.

## Vấn đề

Bộ mô phỏng ở Lesson 16 chạy OAuth 2.1 hoàn toàn trong bộ nhớ. Production có ba khoảng trống vận hành (operational gap) mà một bộ mô phỏng chỉ chạy trong bộ nhớ không thể thấy được.

Khoảng trống đầu tiên là enrollment. Một tổ chức thực sự vận hành hàng trăm MCP server và hàng nghìn MCP client. Người vận hành không thể ngồi đăng ký thủ công từng người dùng Cursor như một OAuth client. Spec 2025-11-25 đưa ra cho client một thứ tự ưu tiên để giải quyết vấn đề này: dùng `client_id` đã được đăng ký trước nếu có, nếu không thì dùng **Client ID Metadata Document** (client tự nhận diện bằng một HTTPS URL do chính nó kiểm soát, và authorization server sẽ *pull* metadata về), nếu vẫn không được thì fall back về **RFC 7591 dynamic client registration** (client *push* một `POST /register` và nhận `client_id` ngay tại chỗ), và cuối cùng mới là hỏi người dùng. CIMD là lựa chọn mặc định được khuyến nghị vì nó loại bỏ hoàn toàn việc đăng ký theo từng server trong khi vẫn giữ được mô hình tin cậy gốc rễ từ DNS (DNS-rooted trust model); DCR được giữ lại chỉ để tương thích ngược. Cả hai đều discover điểm vào (entry point) của mình từ metadata của authorization server: `client_id_metadata_document_supported` cho CIMD, `registration_endpoint` cho DCR.

Khoảng trống thứ hai là xoay khóa (key rotation). Việc validate JWT phụ thuộc vào các signing key của authorization server, được công bố dưới dạng một JSON Web Key Set (JWKS). Authorization server xoay các khóa này theo lịch trình (thường là mỗi giờ, đôi khi nhanh hơn khi có sự cố cần ứng phó). Một MCP server chỉ fetch JWKS một lần lúc khởi động sẽ validate ổn cho đến khi đúng cửa sổ xoay khóa, rồi sau đó mọi request đều thất bại cho đến khi restart. Ở production, JWKS được nối dây (wire) như một giá trị được cache kèm một job refresh ghi đè cache trước khi các khóa cũ hết hạn, cộng thêm một lượt fetch dự phòng (fall-back) khi cache miss, cho trường hợp một token được ký bằng khóa mới hơn cache lại xuất hiện.

Khoảng trống thứ ba là ràng buộc audience (audience binding). Lesson 16 đã giới thiệu RFC 8707 resource indicators. Ở production, indicator đó trở thành một phép kiểm tra claim cứng (hard claim check) trên mọi request. MCP server so sánh `token.aud` với URL resource chính tắc (canonical) của chính mình và từ chối mọi sai khớp bằng HTTP 401. Đây là tuyến phòng thủ duy nhất chống lại việc một MCP server thượng nguồn (hoặc một client độc hại đang giữ token dành cho server này) đem replay token đó sang một server khác trong cùng lưới tin cậy (trust mesh).

Lesson này ánh xạ từng khoảng trống vào một phần cụ thể của bề mặt hệ thống. Metadata document là một HTTP endpoint. JWKS cache refresh là một scheduled job cộng với một key-value cache. Việc validate JWT là một routine mà resource server chạy trước khi dispatch bất kỳ tool nào. Hãy giữ ba vai trò tách biệt và mỗi bên chỉ thực thi những kiểm tra thuộc về mình: authorization server phát hành và xoay khóa, resource server cache và validate, client discover và enroll.

## Khái niệm

### RFC 8414, OAuth Authorization Server Metadata

Một document tại `/.well-known/oauth-authorization-server` mô tả mọi thứ mà một client cần:

```json
{
  "issuer": "https://auth.example.com",
  "authorization_endpoint": "https://auth.example.com/authorize",
  "token_endpoint": "https://auth.example.com/token",
  "jwks_uri": "https://auth.example.com/.well-known/jwks.json",
  "registration_endpoint": "https://auth.example.com/register",
  "response_types_supported": ["code"],
  "grant_types_supported": ["authorization_code", "refresh_token"],
  "code_challenge_methods_supported": ["S256"],
  "scopes_supported": ["mcp:tools.read", "mcp:tools.invoke"],
  "token_endpoint_auth_methods_supported": ["none", "private_key_jwt"]
}
```

Một client được cấp một MCP resource URL sẽ chuỗi hóa (chain) việc discovery: `oauth-protected-resource` theo RFC 9728 (document của resource server) sẽ nêu tên issuer, sau đó `oauth-authorization-server` (RFC này) sẽ nêu tên mọi endpoint. Client không bao giờ hard-code sẵn một authorization URL.

Hợp đồng (contract) bạn cần kiểm chứng trước khi tin tưởng một IdP cho MCP:

- `code_challenge_methods_supported` phải bao gồm `S256` (PKCE theo RFC 7636). Spec nói rất rõ: nếu trường này **không có mặt**, nghĩa là authorization server không hỗ trợ PKCE, và client **BẮT BUỘC** phải từ chối tiếp tục.
- `grant_types_supported` phải bao gồm `authorization_code` và từ chối `password` cùng `implicit`.
- Ít nhất một đường enrollment phải được công bố: `client_id_metadata_document_supported: true` (CIMD, ưu tiên) **hoặc** `registration_endpoint` (RFC 7591 DCR, dự phòng). Chỉ cần một trong hai là thỏa mãn hợp đồng; bạn không còn phải bắt buộc có DCR.
- `response_types_supported` phải đúng bằng `["code"]` cho OAuth 2.1.

Nếu thiếu `S256`, MCP server từ chối triển khai với IdP này, không có chế độ suy giảm (degraded mode) nào cho PKCE cả. Nếu *không* có bất kỳ đường enrollment nào được công bố mà bạn cũng không có sẵn `client_id` đã đăng ký trước, thì bạn cũng không thể enroll được; lúc đó bug nằm ở deployment manifest, không phải ở code.

### RFC 9728 (nhắc lại), Protected Resource Metadata

Lesson 16 đã trình bày RFC 9728. Điểm khác biệt ở production: document này là nơi duy nhất một client tìm đến để biết những authorization server nào được *MCP server này* tin tưởng. Một MCP server đơn lẻ có thể chấp nhận token từ nhiều IdP khác nhau (một cho nhân viên, một cho đối tác). RFC 9728 công bố tập hợp đó; RFC 8414 mô tả từng IdP hỗ trợ những gì.

```json
{
  "resource": "https://notes.example.com",
  "authorization_servers": ["https://auth.example.com", "https://partners.example.com"],
  "scopes_supported": ["mcp:tools.invoke"],
  "bearer_methods_supported": ["header"],
  "resource_documentation": "https://notes.example.com/docs"
}
```

### Client ID Metadata Documents (lựa chọn mặc định được khuyến nghị)

CIMD đảo ngược chiều của việc đăng ký, từ *push* thành *pull*. Thay vì yêu cầu authorization server cấp một `client_id`, client dùng một HTTPS URL mà nó kiểm soát **chính là** `client_id` của mình. URL đó resolve ra một JSON metadata document; authorization server sẽ fetch document này theo yêu cầu trong lúc chạy luồng OAuth. Tin cậy ở đây được gốc rễ hóa (rooted) trong DNS: nếu server operator tin tưởng `app.example.com`, thì họ tin tưởng client được phục vụ từ `https://app.example.com/client.json`. Không có vòng đăng ký khứ hồi, không có namespace `client_id` nào có thể bị cạn kiệt, không có state theo từng server cần giữ đồng bộ.

Metadata document mà client host:

```json
{
  "client_id": "https://app.example.com/oauth/client.json",
  "client_name": "Example MCP Client",
  "client_uri": "https://app.example.com",
  "redirect_uris": ["http://127.0.0.1:7333/callback", "http://localhost:7333/callback"],
  "grant_types": ["authorization_code", "refresh_token"],
  "response_types": ["code"],
  "token_endpoint_auth_method": "none"
}
```

Giá trị `client_id` trong document này **BẮT BUỘC** phải bằng đúng URL mà nó được phục vụ từ đó (authorization server sẽ kiểm chứng điều này; nếu sai khớp sẽ bị từ chối). Authorization server công bố việc hỗ trợ bằng `client_id_metadata_document_supported: true` trong RFC 8414 metadata của mình.

Có hai sự thật về bảo mật mà spec nói thẳng ra:

- **SSRF.** Authorization server đi fetch một URL do kẻ tấn công cung cấp. Nó phải phòng thủ trước server-side request forgery (không được fetch tới các endpoint nội bộ/admin).
- **Giả mạo localhost.** Riêng CIMD không thể ngăn một kẻ tấn công cục bộ (local attacker) chiếm đoạt metadata URL của một client hợp pháp rồi gắn (bind) nó vào bất kỳ redirect `localhost` nào. Authorization server **BẮT BUỘC** phải hiển thị rõ ràng hostname của redirect URI trong lúc xin consent, và **NÊN** cảnh báo khi redirect chỉ trỏ về `localhost`.

Vì CIMD không cần state phía server, nên không có registrar nào cần dựng lên như DCR yêu cầu. Phía client là chỉ đọc (read-only): chỉ cần phục vụ metadata document của bạn từ một endpoint HTTPS tĩnh và để authorization server tự pull.

### RFC 7591, Dynamic Client Registration (dự phòng / tương thích ngược)

DCR giờ chỉ là `MAY`, được giữ lại để tương thích ngược với các deployment và IdP từ trước 2025-11-25 chưa hỗ trợ CIMD. Nếu không có nó (và cũng không có CIMD hay pre-registration), thì mọi MCP client (Cursor, Claude Desktop, một agent tự viết) đều cần một cuộc trao đổi ngoài luồng (out-of-band) với admin của IdP. Với DCR, client post lên như sau:

```json
POST /register
Content-Type: application/json

{
  "redirect_uris": ["http://127.0.0.1:7333/callback"],
  "grant_types": ["authorization_code", "refresh_token"],
  "response_types": ["code"],
  "token_endpoint_auth_method": "none",
  "scope": "mcp:tools.invoke",
  "client_name": "Cursor",
  "software_id": "com.cursor.cursor",
  "software_version": "0.42.0"
}
```

Server trả lời với `client_id` và một `registration_access_token` dùng cho các lần cập nhật sau này:

```json
{
  "client_id": "c_3e7f1a",
  "client_id_issued_at": 1769472000,
  "redirect_uris": ["http://127.0.0.1:7333/callback"],
  "grant_types": ["authorization_code", "refresh_token"],
  "registration_access_token": "regt_b2...",
  "registration_client_uri": "https://auth.example.com/register/c_3e7f1a"
}
```

`token_endpoint_auth_method: none` là giá trị mặc định đúng đắn cho các MCP client chạy trên thiết bị của người dùng. Chúng chỉ nhận về một `client_id`, không có `client_secret` nào để bị đánh cắp. PKCE cung cấp bằng chứng sở hữu (proof-of-possession) mà các public client cần.

Ba cạm bẫy ở production:

- Registration endpoint phải rate-limit theo IP nguồn. Không có nó, một kẻ xấu có thể viết script để đăng ký giả hàng triệu lần và làm cạn kiệt namespace `client_id`. Hãy chạy một bước kiểm tra rate-limit trước khi registrar xử lý request.
- `software_statement` (một JWT đã ký, chứng thực cho client) là bắt buộc ở một số IdP doanh nghiệp. Bản mock của lesson này bỏ qua nó; ở production cần nối dây thêm một bước verification từ chối mọi đăng ký chưa ký, ngoại trừ các redirect URI trỏ về localhost.
- `registration_access_token` phải được lưu dưới dạng hash, không phải plaintext. Nếu token này bị đánh cắp, kẻ tấn công có thể viết lại redirect URI của client.

### RFC 8707 (nhắc lại), Resource Indicators

Lesson 16 đã thiết lập hình dạng của chuẩn này. Quy tắc ở production: mọi token request đều bao gồm `resource=<canonical-mcp-url>`, và MCP server verify `token.aud` khớp với URL resource của chính mình trên mọi lệnh gọi. URI chính tắc (canonical) là định danh *cụ thể nhất* cho server: dùng scheme và host viết thường, không có fragment, và theo quy ước thì không có dấu gạch chéo cuối. Phần path **không** bị lược bỏ theo quy tắc, spec vẫn giữ nó khi cần để định danh một MCP server cụ thể. `https://mcp.example.com`, `https://mcp.example.com/mcp`, `https://mcp.example.com:8443`, và `https://mcp.example.com/server/mcp` đều là các canonical URI hợp lệ. Hãy chọn một cho mỗi server và pin `aud` đúng vào giá trị đó. (Bản mock của lesson này dùng audience dạng bare-host như `https://notes.example.com` cho gọn; một deployment co-host nhiều MCP server dưới cùng một origin sẽ cần phân biệt chúng bằng path.)

### RFC 7636 (nhắc lại), PKCE

PKCE là bắt buộc trong OAuth 2.1. Luồng authorization-code của lesson này luôn mang theo `code_challenge` và `code_verifier`. Server từ chối bất kỳ token request nào thiếu verifier, hoặc có verifier mà khi hash ra không khớp với challenge đã lưu.

### Auth Profile của MCP Spec 2025-11-25

MCP spec (2025-11-25) quy định rất chính xác những gì lớp authorization của một MCP server phải làm:

- Triển khai RFC 9728 protected-resource metadata, và cung cấp vị trí của nó thông qua header `WWW-Authenticate: Bearer resource_metadata="..."` trên một phản hồi 401 **hoặc** qua well-known URI `/.well-known/oauth-protected-resource` (SEP-985 đã biến header này thành tùy chọn, với well-known làm phương án dự phòng). Trường `authorization_servers` trong metadata **BẮT BUỘC** phải nêu tên ít nhất một server.
- Chỉ chấp nhận token qua `Authorization: Bearer ...` trên **mọi** request, không bao giờ đặt trong query string, không bao giờ chỉ validate lúc bắt đầu session.
- Validate `aud`, `iss`, `exp`, và các scope cần thiết trên từng request. Server **BẮT BUỘC** phải validate rằng token được phát hành riêng cho chính nó (audience); một `aud` bị thiếu hoặc sai khớp phải bị từ chối, không bao giờ được xử lý như một ký tự đại diện (wildcard).
- Khi trả về 401/403, phải trả `WWW-Authenticate: Bearer` mang theo `error=...`, tham số `resource_metadata="<PRM-URL>"` (là URL của metadata document, *không phải* resource trần), và `scope="..."` khi lỗi là `insufficient_scope` (403). Lưu ý: tham số đúng là `resource_metadata`, một con trỏ discovery, không hề có tham số `resource` nào trong challenge.
- Việc discovery authorization server chấp nhận **hoặc** RFC 8414 OAuth metadata **hoặc** OpenID Connect Discovery 1.0; client phải thử cả hai hậu tố well-known theo đúng thứ tự ưu tiên.
- Client (không phải server) là bên phòng thủ trước **mix-up attack**: nó ghi lại `issuer` kỳ vọng trước khi redirect, và validate tham số `iss` trong authorization response (RFC 9207) trước khi đem code đi đổi lấy token. Riêng PKCE không ngăn được mix-up, vì client vẫn đưa `code_verifier` của mình cho bất kỳ token endpoint nào mà nó bị dẫn tới.

OAuth 2.1 draft là nền tảng (substrate); RFC 8414/7591/8707/9728/9207 cộng RFC 7636 và CIMD là bề mặt (surface); MCP spec là profile.

### Ma trận năng lực của IdP

Không phải IdP nào cũng hỗ trợ đầy đủ MCP profile. Ma trận dưới đây ghi lại các phát biểu năng lực thực tế tính đến spec 2025-11-25. Đây là một *cổng chặn triển khai* (deployment gate), không phải một khuyến nghị.

CIMD mới xuất hiện trong spec 2025-11-25 và OAuth draft nền tảng chỉ mới được chấp nhận (adopt) vào tháng 10 năm 2025, nên sự hỗ trợ từ các vendor vẫn đang dần xuất hiện, hãy coi cột "CIMD" bên dưới là "hiện trạng tại thời điểm này, cần tự kiểm chứng trong tenant của bạn", chứ không phải một phát biểu vĩnh viễn.

| Nhóm IdP | AS metadata (8414/OIDC) | CIMD | RFC 7591 DCR | RFC 8707 resource | RFC 7636 S256 PKCE | Ghi chú |
|---|---|---|---|---|---|---|
| Self-hosted (Keycloak) | có | đang xuất hiện | có | có (từ 24.x) | có | IdP tham chiếu cho MCP profile trong lesson này; đường DCR đầy đủ đầu cuối, CIMD đang bám sát spec mới. |
| Enterprise SSO (Microsoft Entra ID) | có | đang xuất hiện | có (các tier trả phí cao) | có | có | Khả năng dùng DCR khác nhau theo tier của tenant; cần kiểm chứng trong tenant mục tiêu trước khi triển khai. |
| Enterprise SSO (Okta) | có | đang xuất hiện | có (Okta CIC / Auth0) | có | có | DCR khả dụng trên Auth0 (nay là Okta CIC); các tổ chức Okta classic cần admin đăng ký trước. |
| Social login IdP (tổng quát) | tùy | không | hiếm khi | hiếm khi | có | Đa số social IdP coi client như đối tác tĩnh; không có tự đăng ký (self-service enrollment). Chỉ nên dùng làm nguồn định danh (identity source), rồi tự xây thêm một authorization server hiểu MCP ở phía trên. |
| Tự xây / homegrown | tùy | tùy | tùy | tùy | tùy | Nếu bạn tự xây, hãy triển khai đầy đủ profile và ưu tiên CIMD. Bỏ qua PKCE hay audience binding sẽ phá vỡ hợp đồng auth của MCP. |

Quy tắc từ chối cho deployment manifest: nếu IdP được chọn không liệt kê `S256` trong `code_challenge_methods_supported`, MCP server từ chối khởi động, PKCE không có chế độ suy giảm. Enrollment là một cổng chặn mềm hơn: bạn chỉ cần *một* đường hoạt động (một `client_id` đã đăng ký trước, `client_id_metadata_document_supported: true`, hoặc một `registration_endpoint`). Việc thiếu DCR một mình nó không còn là điều kiện kích hoạt từ chối nữa, vì CIMD hay pre-registration có thể bù đắp được.

### Mẫu hình JWKS refresh (rotate ở AS, refresh ở resource server)

Hãy giữ tách bạch hai động từ này, vì gộp chung chúng lại là một bug production thực sự:

- **Rotate** là việc *authorization server* làm: đúc (mint) một signing key mới, công bố nó trong JWKS, rồi về sau nghỉ hưu (retire) khóa cũ. Resource server không có phần nào trong việc này và cũng không thể làm được, vì nó không nắm giữ private key của IdP.
- **Refresh** là việc *resource server* làm: `GET` lại JWKS đã công bố vào cache của mình. Đó là hành động JWKS duy nhất mà một resource server từng thực hiện.

Kiểu thất bại ở production là một cache bị cũ (stale). Giải quyết bằng một scheduled refresh job cộng với một key-value cache. Resource server chạy một job (cron, timer, hay bất cứ thứ gì runtime của bạn cung cấp) mà theo một khoảng thời gian cố định sẽ fetch `<issuer>/.well-known/jwks.json` và ghi đè `cache[issuer] = {keys, fetched_at}`. Validator đọc từ cache đó. Một token có `kid` không có mặt trong cache sẽ kích hoạt **đúng một lần** refresh đồng bộ (synchronous) như phương án dự phòng, rồi kiểm tra lại. Cách này xử lý gọn cùng lúc hai tình huống: refresh theo lịch, và các cửa sổ chồng lấn khóa (key-overlap window) khi một token được ký bằng khóa hoàn toàn mới xuất hiện trước lần refresh theo lịch tiếp theo.

Bước dự phòng **phải là một lần re-fetch, không bao giờ được là rotate**. Nếu bạn nối dây đường cache-miss vào một hành động rotate-and-mint, hai điều sẽ hỏng: (1) đúc một khóa mới sẽ tạo ra một `kid` mà *vẫn* không khớp với token, nên việc tra cứu vẫn thất bại; và (2) một kẻ tấn công phun ra hàng loạt token với các giá trị `kid` ngẫu nhiên sẽ ép hệ thống tạo ra một chuỗi khóa mới vô hạn, tức là một cuộc DoS do chính mình gây ra. Một lần re-fetch là idempotent (bất biến khi lặp lại), nên một `kid` giả mạo cùng lắm chỉ tốn một lần fetch lãng phí.

Hình dạng của cache:

```json
{
  "https://auth.example.com": {
    "keys": [
      {"kid": "k_2026_03", "kty": "RSA", "n": "...", "e": "AQAB", "alg": "RS256", "use": "sig"},
      {"kid": "k_2026_04", "kty": "RSA", "n": "...", "e": "AQAB", "alg": "RS256", "use": "sig"}
    ],
    "fetched_at": 1772668800
  }
}
```

Có hai khóa cùng lúc là trạng thái ổn định (steady state). Authorization server xoay khóa bằng cách đưa vào khóa kế tiếp (`k_2026_04`) trước khi nghỉ hưu khóa trước đó (`k_2026_03`), nên các token được phát hành dưới khóa cũ vẫn hợp lệ cho đến khi chúng hết hạn. Cache giữ hợp tuyển (union) của cả hai; validator chọn dựa theo `kid`.

### Routine validation

MCP server chạy validation trước khi dispatch bất kỳ tool nào. Hình dạng mà `code/main.py` sử dụng:

```python
result = server.validate(bearer_token, required_scope="mcp:tools.invoke")
if not result["valid"]:
    return {"status": result["status"], "WWW-Authenticate": result["www_authenticate"]}
```

`validate` giải mã JWT, resolve signing key từ JWKS cache (refresh một lần nếu miss), verify signature, rồi kiểm tra `iss` theo allow-list, `aud` theo resource chính tắc của server này, `exp`, và scope cần thiết, và trả về một challenge `WWW-Authenticate` ngay khi gặp lỗi đầu tiên. Việc gom mọi thứ vào một routine duy nhất trên resource server nghĩa là mọi điểm vào (mọi tool call, mọi transport) đều đi qua cùng những kiểm tra đó; không có đường nào chạm được đến một tool mà chưa validate trước.

### Đi qua kịch bản audience-replay (access-token privilege restriction)

Server A (`notes.example.com`) và Server B (`tasks.example.com`) đều đăng ký với cùng một authorization server. Server A bị xâm nhập. Kẻ tấn công lấy token notes của một người dùng và đem replay nó sang Server B.

Validator của Server B:

1. Giải mã JWT, fetch JWKS theo `kid`, verify signature.
2. Kiểm tra `iss` theo `authorization_servers` trong protected-resource metadata của mình. (Đạt, cùng IdP.)
3. Kiểm tra `aud == "https://tasks.example.com"`. (Không đạt, `aud` của token là `https://notes.example.com`.)
4. Trả về 401 với `WWW-Authenticate: Bearer error="invalid_token", error_description="audience mismatch", resource_metadata="https://tasks.example.com/.well-known/oauth-protected-resource"`.

Claim audience là tuyến phòng thủ duy nhất chống lại kiểu tấn công này ở tầng giao thức. Bỏ qua nó vì lý do hiệu năng là sai lầm production phổ biến nhất; validator phải chạy trên từng request, không chỉ lúc bắt đầu session. Spec gọi đây là **access-token privilege restriction**: một MCP server `BẮT BUỘC` phải từ chối bất kỳ token nào không nêu tên mình trong audience.

> **Ghi chú về cách gọi tên.** Spec dành riêng thuật ngữ *confused deputy* cho một vấn đề liên quan nhưng khác biệt: một MCP server đóng vai trò một proxy OAuth tới một API bên thứ ba, dùng một client ID tĩnh, chuyển tiếp token mà không xin consent riêng cho từng client. Audience binding sửa lỗi replay ở trên; còn cách sửa confused-deputy là consent theo từng client **cộng với** việc không bao giờ truyền token đầu vào (inbound) thẳng lên các API thượng nguồn (MCP server `BẮT BUỘC` phải tự lấy một token thượng nguồn riêng của chính mình).

### Mix-up attack (một tuyến phòng thủ phía client mà server không thể cung cấp)

Một client trò chuyện với nhiều authorization server suốt vòng đời của nó. Một AS độc hại có thể tìm cách khiến client đem đổi authorization code của một AS hợp pháp tại token endpoint của kẻ tấn công. Audience binding không giúp được gì ở đây, cuộc tấn công xảy ra trước khi bất kỳ token nào tồn tại. Tuyến phòng thủ nằm ở phía client (RFC 9207):

1. Trước khi redirect, client ghi lại `issuer` kỳ vọng lấy từ AS metadata đã được validate.
2. Khi nhận authorization response, client so sánh tham số `iss` được trả về với issuer đã ghi lại đó (so sánh chuỗi đơn giản, không chuẩn hóa) trước khi gửi code đi bất cứ đâu.
3. Nếu sai khớp (hoặc `iss` bị thiếu trong khi AS đã công bố `authorization_response_iss_parameter_supported`), thì từ chối, và thậm chí không hiển thị các trường `error`.

Riêng PKCE không ngăn được mix-up, vì client vẫn đưa `code_verifier` của mình cho bất kỳ token endpoint nào mà nó bị dẫn tới. Đây là lý do vì sao spec yêu cầu ghi lại issuer theo từng request, song song với PKCE verifier và `state`.

### Các kiểu thất bại

- **JWKS cũ (stale).** Validator từ chối các token hợp lệ sau khi AS xoay một khóa. Cách sửa là mẫu hình cron-refresh cộng cache-miss-refetch ở trên. Không bao giờ cache JWKS mà thiếu một job refresh.
- **Dùng rotate làm fall-back.** Nối dây đường cache-miss vào một hành động rotate-and-mint thay vì re-fetch là một bug thực sự: nó không bao giờ tạo ra đúng `kid` đang thiếu, và biến các giá trị `kid` do kẻ tấn công kiểm soát thành một cuộc DoS bằng cách tạo khóa. Bước dự phòng phải là `refresh-jwks` mang tính idempotent.
- **Thiếu claim `aud`.** Một số IdP mặc định bỏ qua `aud` trừ khi `resource` có mặt trong token request. Validator phải từ chối các token thiếu `aud`, không được xử lý sự vắng mặt đó như một wildcard.
- **Mix-up do thiếu kiểm tra `iss`.** Một client không validate tham số `iss` trong authorization response theo RFC 9207 với issuer mà nó đã ghi lại trước khi redirect, có thể bị dẫn dắt đến việc đổi code của một AS hợp pháp tại token endpoint của kẻ tấn công. Đây là một lỗi phía client; resource server không thể bù đắp cho nó.
- **Race điều kiện khi nâng scope.** Hai luồng step-up đồng thời cho cùng một người dùng có thể cùng thành công và tạo ra hai access token với scope khác nhau. Validator phải dùng token được trình ra trong request, không được đi tra "scope hiện tại của người dùng", vì điều đó tạo ra một cửa sổ TOCTOU.
- **Đánh cắp registration token.** Một `registration_access_token` bị lộ cho phép kẻ tấn công viết lại redirect URI. Hãy hash các token này khi lưu trữ; yêu cầu client trình ra bản cleartext ở mỗi lần cập nhật; xoay khi có nghi vấn.
- **`iss` không được pin.** Một validator chấp nhận bất kỳ `iss` nào sẽ cho phép kẻ tấn công tự dựng authorization server của riêng mình, đăng ký một client cho đúng audience mục tiêu, rồi phát hành token. Danh sách `authorization_servers` trong protected-resource metadata chính là allow-list; hãy thực thi nó.

## Sử dụng nó

`code/main.py` đi qua toàn bộ luồng production bằng Python stdlib và ba vai trò, `AuthorizationServer`, `ResourceServer`, và `Client`. Luồng đó:

1. Authorization server công bố RFC 8414 metadata tại `/.well-known/oauth-authorization-server`.
2. MCP client gọi metadata endpoint và kiểm tra các tùy chọn enrollment của mình (`client_id_metadata_document_supported` cho CIMD, `registration_endpoint` cho DCR) cùng khả năng hỗ trợ PKCE `S256`.
3. Phần walk-through đi theo đường dự phòng DCR: client post tới `/register` (RFC 7591) và nhận về một `client_id`. (Một client dùng CIMD thay vào đó sẽ trình ra chính HTTPS `client_id` URL của mình và bỏ qua bước này.)
4. MCP client chạy luồng authorization code được bảo vệ bởi PKCE (RFC 7636) kèm resource indicator (RFC 8707).
5. MCP client gọi một tool trên MCP server với `Authorization: Bearer ...`.
6. MCP server chạy `validate`, resolve signing key từ JWKS cache.
7. IdP xoay một khóa; job refresh theo lịch pull lại JWKS vào cache.
8. Lệnh gọi tiếp theo validate thành công với các khóa đã refresh mà không cần restart, còn token trước đó vẫn validate được trong cửa sổ chồng lấn.
9. Một nỗ lực audience-replay nhắm vào một MCP resource khác nhận về 401 kèm `audience mismatch` và một con trỏ `resource_metadata`.

JWT ở đây dùng HS256 với một secret dùng chung (để lesson chạy được chỉ với stdlib). Ở production dùng RS256 hoặc EdDSA cùng mẫu hình JWKS ở trên; logic validation thì y hệt. Vì IdP và resource server sống chung trong một tiến trình, `refresh_jwks` đọc trực tiếp danh sách khóa của authorization server; qua mạng thật thì đây là một `GET` HTTP tới `jwks_uri`.

## Đóng gói

Lesson này tạo ra `outputs/skill-mcp-auth.md`. Với một config MCP server và một tập năng lực IdP cho trước, skill này sẽ phát ra bề mặt auth cần dựng lên, protected-resource metadata, đường enrollment nên dùng (CIMD, pre-registration, hay DCR dự phòng), lịch refresh JWKS, ánh xạ scope, và các quy tắc từ chối cần áp dụng khi IdP không hỗ trợ đầy đủ RFC profile.

## Bài tập

1. Chạy `code/main.py`. Lần theo luồng. Ghi lại cách IdP xoay một khóa ở bước 6, `refresh_jwks` theo lịch pull lại tập khóa đã công bố, và cả token cũ (trong cửa sổ chồng lấn) lẫn token mới đều validate được mà không cần restart.

2. Thêm một IdP mới vào danh sách `authorization_servers` trong protected-resource metadata. Phát hành một token được ký bởi IdP mới và xác nhận validator chấp nhận nó. Phát hành một token được ký bởi một IdP không nằm trong danh sách và xác nhận validator từ chối với `WWW-Authenticate: Bearer error="invalid_token", error_description="iss not allowed"`.

3. Thêm một bước kiểm tra rate-limit vào `register_client`, chạy trước khi registrar chấp nhận request. Dùng một token-bucket theo từng IP nguồn, lưu trong một dict nhỏ khóa theo IP.

4. Đọc RFC 7591 và xác định hai trường mà handler `/register` của lesson này không validate. Thêm phần validate đó. (Gợi ý: `software_statement` và scheme URI của `redirect_uris`.)

5. Thêm một đường Client ID Metadata Document. Phục vụ một `client.json` có `client_id` bằng đúng URL của chính nó, và cho authorization server fetch rồi verify nó (từ chối nếu `client_id` khác URL). Xác nhận một client dùng CIMD enroll được mà không cần gọi `register_client`.

6. Chứng minh bản sửa cho DoS. Gửi cho validator một token với `kid` ngẫu nhiên và xác nhận `refresh_jwks` chỉ chạy tối đa một lần và số lượng khóa của authorization server không tăng lên. Sau đó cố tình nối lại đường dự phòng thành rotate-and-mint và quan sát số lượng khóa tăng dần theo từng token giả mạo, rồi khôi phục lại re-fetch sau đó.

7. Triển khai phần kiểm tra `iss` theo RFC 9207 phía client trong mục mix-up: ghi lại issuer kỳ vọng trước khi gửi authorization request, rồi từ chối một authorization response có `iss` không khớp.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| ASM | "OAuth metadata document" | JSON tại RFC 8414 `/.well-known/oauth-authorization-server` |
| CIMD | "Client metadata URL" | Client ID Metadata Document, một HTTPS URL được dùng làm `client_id`; AS sẽ pull JSON đó về. Là mặc định được khuyến nghị kể từ 2025-11-25 |
| DCR | "Self-service client registration" | Luồng `POST /register` theo RFC 7591; bị hạ cấp thành dự phòng `MAY` trong bản 2025-11-25 |
| JWKS | "Public keys for JWT validation" | JSON Web Key Set, fetch từ `jwks_uri`, index theo `kid` |
| Rotate vs refresh | "Updating the keys" | *Rotate* là AS đúc/nghỉ hưu signing key; *refresh* là resource server fetch lại tập đã công bố. Resource server chỉ bao giờ refresh mà thôi |
| Resource indicator | "Audience parameter" | Tham số `resource` theo RFC 8707, pin token vào đúng một server |
| Claim `aud` | "Audience" | Claim JWT mà validator so sánh với canonical resource URL |
| Audience replay | "Token replay" | Token phát hành cho Server A bị trình ra ở Server B; được phòng thủ bằng validate audience (spec gọi là access-token privilege restriction) |
| Confused deputy | "Proxy token misuse" | Một MCP proxy dùng client ID tĩnh chuyển tiếp token mà không xin consent theo từng client; khác với audience replay |
| Mix-up attack | "Wrong token endpoint" | Client bị dẫn dắt đem đổi code của một AS hợp pháp tại endpoint của kẻ tấn công; phòng thủ ở phía client qua `iss` của RFC 9207 |
| `iss` allow-list | "Trusted authorization servers" | Tập hợp được nêu tên trong `authorization_servers` của protected-resource metadata |
| `resource_metadata` | "Where to find the PRM doc" | Tham số trong `WWW-Authenticate` nêu tên URL metadata theo RFC 9728 khi trả về 401/403 |
| Public client | "Native or browser client" | OAuth client không có `client_secret`; PKCE bù đắp cho việc đó |
| `WWW-Authenticate` | "401/403 response header" | Mang các chỉ thị `Bearer error=...` để dẫn dắt việc phục hồi phía client |

## Đọc thêm

- [MCP, Authorization spec (2025-11-25)](https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization), auth profile của MCP mà lesson này triển khai
- [MCP blog, One Year of MCP: November 2025 Spec Release](https://blog.modelcontextprotocol.io/posts/2025-11-25-first-mcp-anniversary/), những gì đã thay đổi trong bản 2025-11-25 (CIMD, XAA, hạ cấp DCR)
- [Aaron Parecki, Client Registration in the November 2025 MCP Authorization Spec](https://aaronparecki.com/2025/11/25/1/mcp-authorization-spec-update), lý do ưu tiên CIMD hơn DCR
- [OAuth Client ID Metadata Document (draft-ietf-oauth-client-id-metadata-document-00)](https://datatracker.ietf.org/doc/html/draft-ietf-oauth-client-id-metadata-document-00), CIMD
- [RFC 8414, OAuth 2.0 Authorization Server Metadata](https://datatracker.ietf.org/doc/html/rfc8414), hợp đồng discovery
- [RFC 7591, OAuth 2.0 Dynamic Client Registration Protocol](https://datatracker.ietf.org/doc/html/rfc7591), DCR (đường dự phòng)
- [RFC 7636, Proof Key for Code Exchange (PKCE)](https://datatracker.ietf.org/doc/html/rfc7636), bằng chứng sở hữu cho public client
- [RFC 8707, Resource Indicators for OAuth 2.0](https://datatracker.ietf.org/doc/html/rfc8707), pin audience
- [RFC 9728, OAuth 2.0 Protected Resource Metadata](https://datatracker.ietf.org/doc/html/rfc9728), discovery cho resource server
- [RFC 9207, OAuth 2.0 Authorization Server Issuer Identification](https://datatracker.ietf.org/doc/html/rfc9207), tham số `iss` phòng thủ trước mix-up attack
- [OAuth 2.1 draft](https://datatracker.ietf.org/doc/html/draft-ietf-oauth-v2-1), nền tảng OAuth đã hợp nhất
