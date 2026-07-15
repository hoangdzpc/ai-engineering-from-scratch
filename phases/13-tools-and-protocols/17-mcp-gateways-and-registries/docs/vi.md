# MCP Gateways and Registries, Control Plane cho Doanh Nghiệp

> Doanh nghiệp không thể để mỗi developer tự cài random MCP server. Một gateway sẽ tập trung hóa auth, RBAC, audit, rate limiting, caching, và phát hiện tool poisoning, sau đó expose bề mặt tool đã gộp thành một MCP endpoint duy nhất. Official MCP Registry (Anthropic + GitHub + PulseMCP + Microsoft, đã verify namespace) là upstream chuẩn (canonical). Bài học này chỉ ra gateway nằm ở đâu trong kiến trúc, đi qua một implementation tối giản, và khảo sát bức tranh vendor năm 2026.

**Type:** Learn
**Languages:** Python (stdlib, minimal gateway)
**Prerequisites:** Phase 13 · 15 (tool poisoning), Phase 13 · 16 (OAuth 2.1)
**Time:** ~45 phút

## Mục Tiêu Học Tập

- Giải thích vị trí của một MCP gateway (nằm giữa các MCP client và nhiều MCP server backend).
- Triển khai năm trách nhiệm của gateway: auth, RBAC, audit, rate limit, policy.
- Áp dụng một manifest pinned-tool-hash ở tầng gateway.
- Phân biệt Official MCP Registry với các metaregistry (Glama, MCPMarket, MCP.so, Smithery, LobeHub).

## Vấn Đề

Một công ty Fortune 500 có 30 MCP server được duyệt, 5000 developer, các yêu cầu compliance và audit, và một đội security muốn có policy tập trung. Để mỗi developer tự cài server tùy ý trong IDE của họ là điều không thể chấp nhận.

Pattern của gateway:

1. Gateway chạy như một Streamable HTTP endpoint duy nhất mà developer kết nối tới.
2. Gateway giữ credential cho từng MCP server backend.
3. Mọi request của developer đều được authenticate và scope thông qua OAuth riêng của gateway.
4. Gateway route call tới server backend, đồng thời áp dụng policy.
5. Mọi call đều được log lại để phục vụ audit.

Cloudflare MCP Portals, Kong AI Gateway, IBM ContextForge, MintMCP, TrueFoundry, Envoy AI Gateway, tất cả đều đã ra mắt gateway hoặc tính năng gateway trong giai đoạn 2025-2026.

Song song đó, Official MCP Registry ra mắt như là upstream chuẩn: được curate, đã verify namespace, đặt tên theo reverse-DNS, để gateway có thể pull từ đó. Các metaregistry (Glama, MCPMarket, MCP.so, Smithery, LobeHub) tổng hợp server từ nhiều nguồn khác nhau.

## Khái Niệm

### Năm trách nhiệm của gateway

1. **Auth.** Dùng OAuth 2.1 để xác định developer; map sang các role của user.
2. **RBAC.** Policy theo từng user: server nào, tool nào, scope nào được phép.
3. **Audit.** Mọi call đều được log lại: ai, làm gì, khi nào, kết quả ra sao.
4. **Rate limit.** Giới hạn theo per-user / per-tool / per-server để ngăn lạm dụng.
5. **Policy.** Từ chối các description bị poisoned, áp dụng Rule of Two, redact PII.

### Gateway như một endpoint duy nhất

Đối với developer, gateway trông giống như một MCP server. Nhưng bên trong nó route tới N backend. Session id (Phase 13 · 09) được rewrite ngay tại biên (boundary).

### Credential vaulting

Developer không bao giờ thấy token của backend. Gateway giữ chúng (hoặc proxy tới một identity provider giữ chúng thay). Một developer có `notes:read` trên gateway có thể truy cập gián tiếp (transitively) vào notes MCP server bằng backend credential của chính gateway, nhưng chỉ trong khuôn khổ policy ràng buộc việc truy cập gián tiếp đó.

### Tool-hash pinning ở gateway

Gateway giữ một manifest gồm các tool description đã được duyệt (hash SHA256). Tại thời điểm discovery, nó fetch `tools/list` của từng backend, so sánh hash với manifest, và loại bỏ bất kỳ tool nào có description đã bị mutate. Đây chính là cơ chế phòng vệ rug-pull từ Phase 13 · 15, được áp dụng tập trung.

### Policy-as-code

Các gateway nâng cao biểu diễn policy bằng OPA/Rego, Kyverno, hoặc Styra. Các rule dạng "user `alice` chỉ được gọi `github.open_pr` trên các repo thuộc org `acme`" được mã hóa một cách khai báo (declaratively). Các gateway đơn giản hơn dùng Python viết tay. Cả hai hình thức đều hợp lệ.

### Session-aware routing

Khi session của một user gồm nhiều server khác nhau, gateway thực hiện multiplex: session MCP duy nhất của developer giữ N session backend, mỗi session ứng với một server. Notification từ bất kỳ backend nào cũng được route qua gateway để tới session của developer.

### Namespace merging

Gateway gộp các namespace tool từ tất cả backend, thường theo cách thêm prefix khi có xung đột (collision). Ví dụ: `github.open_pr`, `notes.search`. Cách này giúp việc routing trở nên rõ ràng, không nhập nhằng.

### Registries

- **Official MCP Registry (`registry.modelcontextprotocol.io`).** Ra mắt dưới sự bảo trợ (stewardship) của Anthropic, GitHub, PulseMCP, Microsoft. Đã verify namespace (reverse-DNS: `io.github.user/server`). Đã được lọc sẵn ở mức chất lượng cơ bản.
- **Glama.** Metaregistry thiên về tìm kiếm, tổng hợp từ nhiều nguồn.
- **MCPMarket.** Directory thiên về thương mại, có các listing của vendor.
- **MCP.so.** Directory cộng đồng; cho phép submit tự do (open submissions).
- **Smithery.** Luồng cài đặt kiểu package manager.
- **LobeHub.** Registry tích hợp UI trong app LobeChat của họ.

Các gateway doanh nghiệp mặc định pull từ Official Registry, cho phép thêm các mục do admin tự curate từ metaregistry, và từ chối bất cứ thứ gì chưa được pin.

### Đặt tên theo reverse-DNS

Official Registry bắt buộc dùng tên theo reverse-DNS cho các server public: `io.github.alice/notes`. Namespace giúp ngăn chặn việc chiếm dụng tên (squatting) và làm rõ việc ủy quyền tin cậy (trust delegation).

### Khảo sát vendor, tháng 4/2026

| Vendor | Điểm mạnh |
|--------|----------|
| Cloudflare MCP Portals | Host tại edge; tích hợp OAuth; có free tier |
| Kong AI Gateway | Native trên K8s; policy chi tiết (fine-grained); log về OpenTelemetry |
| IBM ContextForge | IAM cho doanh nghiệp; compliance; export audit |
| TrueFoundry | Thiên về DevOps; ưu tiên metrics |
| MintMCP | Hướng tới nền tảng cho developer |
| Envoy AI Gateway | Mã nguồn mở; filter có thể tùy biến |

Phase 17 (production infrastructure) sẽ đi sâu hơn vào vận hành gateway.

## Thực Hành

`code/main.py` triển khai một gateway tối giản trong khoảng 150 dòng: authenticate user bằng một Bearer token giả, giữ policy RBAC theo từng user, route request tới hai MCP server backend, ghi mọi call vào audit log, áp dụng rate limit, và từ chối bất kỳ tool backend nào có hash description không khớp với manifest đã pin.

Những điểm cần chú ý:

- Dict `RBAC` được key theo `user_id`, chứa các entry `server_tool` được phép.
- `AUDIT_LOG` là một list append-only chứa các event.
- Rate limit dùng token bucket cho từng user.
- Manifest đã pin là một dict `server::tool -> hash`.

## Đóng Gói (Ship It)

Bài học này tạo ra `outputs/skill-gateway-bootstrap.md`. Với một kế hoạch MCP cho doanh nghiệp (user, backend, compliance) làm input, skill này sẽ tạo ra một spec cấu hình gateway.

## Bài Tập

1. Chạy `code/main.py`. Thực hiện một call với tư cách user được phép; sau đó với user không được phép; rồi với một burst request vượt rate limit. Kiểm chứng cả ba luồng.

2. Thêm một policy redact PII khỏi kết quả trước khi trả về client. Dùng một regex đơn giản cho các chuỗi có dạng SSN; ghi chú lại các lỗ hổng còn tồn tại (email, số điện thoại).

3. Mở rộng audit log để phát ra OpenTelemetry GenAI spans. Phase 13 · 20 nói chi tiết về các attribute cần dùng.

4. Thiết kế một RBAC policy cho team 50 developer với năm backend (notes, github, postgres, jira, slack). Ai được quyền read-only trên mỗi backend? Ai được quyền write?

5. Đọc từ đầu đến cuối bài post về enterprise MCP của Cloudflare. Xác định một tính năng mà Cloudflare có nhưng gateway stdlib này không có.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Gateway | "MCP proxy" | Server trung gian tập trung hóa, nằm giữa client và backend |
| Credential vaulting | "Backend token nằm ở phía server" | Developer không bao giờ thấy được token upstream |
| Session-aware routing | "Session đa backend" | Gateway multiplex N session backend cho mỗi session của developer |
| Tool-hash pinning | "Manifest đã duyệt" | SHA256 của mọi tool description đã duyệt; chặn rug-pull ở mức tập trung |
| RBAC | "Policy theo từng user" | Role-based access control cho tool và server |
| Policy-as-code | "Rule khai báo" | Policy OPA/Rego, Kyverno, Styra được áp dụng tại gateway |
| Audit log | "Ai, làm gì, khi nào" | Event log dạng append-only phục vụ compliance |
| Rate limit | "Token bucket theo user" | Giới hạn theo phút để ngăn lạm dụng |
| Official MCP Registry | "Upstream chuẩn" | `registry.modelcontextprotocol.io`, đã verify namespace |
| Reverse-DNS naming | "Namespace của registry" | Quy ước `io.github.user/server` |

## Đọc Thêm

- [Official MCP Registry](https://registry.modelcontextprotocol.io/), upstream chuẩn, đã verify namespace
- [Cloudflare, Enterprise MCP](https://blog.cloudflare.com/enterprise-mcp/), pattern gateway với OAuth và policy
- [agentic-community, MCP gateway registry](https://github.com/agentic-community/mcp-gateway-registry), gateway tham chiếu mã nguồn mở
- [TrueFoundry, What is an MCP gateway?](https://www.truefoundry.com/blog/what-is-mcp-gateway), bài so sánh tính năng
- [IBM, MCP context forge](https://github.com/IBM/mcp-context-forge), gateway doanh nghiệp từ IBM
