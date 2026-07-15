# Capstone, Xây dựng một Hệ sinh thái Tool hoàn chỉnh

> Phase 13 đã dạy từng mảnh ghép riêng lẻ. Bài capstone này ghép tất cả lại thành một hệ thống mang hình dáng production: một MCP server có tools + resources + prompts + tasks + UI, OAuth 2.1 ở tầng biên, một gateway RBAC, một client đa server, một lời gọi sub-agent qua A2A, tracing OTel đổ về collector, phát hiện tool-poisoning trong CI, và một bộ AGENTS.md + SKILL.md. Sau bài này bạn có thể bảo vệ được mọi lựa chọn kiến trúc đã đưa ra.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, harness hệ sinh thái đầu cuối)
**Yêu cầu trước:** Phase 13 · 01 đến 21
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Ghép một MCP server phơi ra tools, resources, prompts, và một task đi kèm một app `ui://`.
- Đặt trước server một gateway OAuth 2.1 thực thi RBAC và pinned hashes.
- Viết một client đa server trace bằng OTel GenAI attributes xuyên suốt đầu cuối.
- Ủy quyền một phần khối lượng công việc cho một A2A sub-agent; xác minh tính "opaque" (không lộ nội tình) được giữ nguyên.
- Đóng gói toàn bộ stack bằng AGENTS.md + SKILL.md để agent khác có thể vận hành nó.

## Bài toán

Ship hệ thống "research and report" (nghiên cứu và báo cáo):

- User hỏi: "tóm tắt ba paper arXiv về agent protocols năm 2026 được trích dẫn nhiều nhất."
- Hệ thống: tìm kiếm arXiv qua MCP; ủy quyền việc tóm tắt paper cho một writer agent chuyên biệt qua A2A; tổng hợp kết quả; render một báo cáo tương tác dưới dạng MCP Apps `ui://` resource; ghi log mọi bước vào OTel.

Tất cả các primitive từ Phase 13 đều xuất hiện ở đây. Đây không phải bài tập đồ chơi, các hệ thống research-assistant production được ship năm 2026 bởi Anthropic (sản phẩm Claude Research), OpenAI (GPTs với Apps SDK), và các bên thứ ba đều có đúng hình dáng này.

## Khái niệm

### Kiến trúc

```
[user] -> [client] -> [gateway (OAuth 2.1 + RBAC)] -> [research MCP server]
                                                      |
                                                      +- MCP tool: arxiv_search (pure)
                                                      +- MCP resource: notes://recent
                                                      +- MCP prompt: /research_topic
                                                      +- MCP task: generate_report (long)
                                                      +- MCP Apps UI: ui://report/current
                                                      +- A2A call: writer-agent (tasks/send)
                                                      |
                                                      +- OTel GenAI spans
```

### Hệ thống phân cấp trace

```
agent.invoke_agent
 ├── llm.chat (kick off)
 ├── mcp.call -> tools/call arxiv_search
 ├── mcp.call -> resources/read notes://recent
 ├── mcp.call -> prompts/get research_topic
 ├── a2a.tasks/send -> writer-agent
 │    └── task transitions (opaque internals)
 ├── mcp.call -> tools/call generate_report (task-augmented)
 │    └── tasks/status polling
 │    └── tasks/result (completed, returns ui:// resource)
 └── llm.chat (final synthesis)
```

Một trace id duy nhất. Mỗi span đều có đúng các attribute `gen_ai.*`.

### Tư thế bảo mật (security posture)

- OAuth 2.1 + PKCE với resource indicator pin audience về gateway.
- Gateway giữ credentials của upstream; user không bao giờ thấy chúng.
- RBAC: `alice` có `research:read`, `research:write`, được gọi mọi tool. `bob` có `research:read`, không được gọi `generate_report`.
- Manifest mô tả đã pin: loại bỏ bất kỳ server nào có hash của tool bị thay đổi.
- Audit theo Rule of Two: không có tool nào kết hợp cả input không đáng tin, dữ liệu nhạy cảm, và hành động có hệ quả.

### Render

Task `generate_report` cuối cùng trả về các content block cộng với một resource `ui://report/current`. Host của client (Claude Desktop, v.v.) sẽ render dashboard tương tác này trong một iframe sandbox. Dashboard chứa danh sách paper đã sắp xếp, số lượt trích dẫn, và một nút gọi `host.callTool('summarize_paper', {arxiv_id})` cho bất kỳ paper nào user click vào.

### Đóng gói

Toàn bộ hệ thống được ship như sau:

```
research-system/
  AGENTS.md                     # project conventions
  skills/
    run-research/
      SKILL.md                  # the top-level workflow
  servers/
    research-mcp/               # the MCP server
      pyproject.toml
      src/
  agents/
    writer/                     # the A2A agent
  gateway/
    config.yaml                 # RBAC + pinned manifest
```

Người dùng deploy bằng `docker compose up`. Người dùng Claude Code, Cursor, Codex, và opencode có thể vận hành hệ thống bằng cách gọi skill `run-research`.

### Mỗi bài học của Phase 13 đóng góp gì

| Bài học | Capstone dùng gì |
|--------|------------------------|
| 01-05 | Tool interface, provider-portability, gọi song song, schemas, linting |
| 06-10 | MCP primitives, server, client, transports, resources + prompts |
| 11-14 | Sampling, roots + elicitation, async tasks, `ui://` apps |
| 15-17 | Tool poisoning, OAuth 2.1, gateway + registry |
| 18 | Ủy quyền sub-agent qua A2A |
| 19 | OTel GenAI tracing |
| 20 | Routing gateway cho tầng LLM |
| 21 | Đóng gói SKILL.md + AGENTS.md |

## Dùng thử

`code/main.py` khâu các pattern của những bài học trước thành một demo chạy được. Toàn bộ dùng stdlib, chạy in-process nên bạn có thể đọc từ đầu đến cuối. Nó chạy toàn bộ luồng cho kịch bản research-and-report: bắt tay với gateway, OAuth 2.1 được mô phỏng, tools/list được gộp, generate_report chạy như một task, lời gọi A2A đến writer, resource ui:// được trả về, OTel spans được phát ra.

Những gì cần chú ý:

- Một trace id duy nhất xuyên suốt mọi hop.
- Chính sách gateway chặn user thứ hai không cho ghi (write).
- Vòng đời task đi từ working → completed và trả về cả text lẫn nội dung ui://.
- Trạng thái nội bộ của lời gọi A2A là opaque (không lộ) đối với orchestrator.
- AGENTS.md và SKILL.md là hai file duy nhất mà một agent khác cần để tái tạo lại toàn bộ workflow.

## Ship It

Bài học này tạo ra `outputs/skill-ecosystem-blueprint.md`. Với một nhu cầu sản phẩm cho trước (research, summarization, automation), skill này sinh ra toàn bộ kiến trúc: dùng những MCP primitive nào, những kiểm soát gateway nào, những lời gọi A2A nào, telemetry nào, đóng gói ra sao.

## Bài tập

1. Chạy `code/main.py`. Ghi chú lại trace id duy nhất và cách các span lồng nhau. Đếm xem demo chạm vào bao nhiêu primitive của Phase 13.

2. Mở rộng demo: thêm một backend MCP server thứ hai (ví dụ `bibliography`) và xác nhận gateway gộp các tool của nó vào cùng một namespace.

3. Thay writer agent A2A giả bằng một agent thật chạy trên subprocess. Dùng harness của Bài 19.

4. Thêm một bước redact PII trong routing gateway giữa orchestrator và LLM. Xác nhận các email trong query của user bị xóa sạch (scrub).

5. Viết một AGENTS.md cho đồng đội sẽ maintain hệ thống này. Nó phải đọc trong chưa đến năm phút và cung cấp đủ mọi thứ để họ vận hành được bài capstone này trong Cursor hoặc Codex.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Nó thực sự nghĩa là gì |
|------|----------------|------------------------|
| Capstone | "Demo tích hợp Phase-13" | Hệ thống đầu cuối dùng mọi primitive |
| Research and report | "Kịch bản" | Pattern tìm kiếm, tóm tắt, render |
| Ecosystem | "Tất cả các mảnh ghép cùng nhau" | Server + client + gateway + sub-agent + telemetry + package |
| Trace hierarchy | "Một trace id duy nhất" | Mỗi span của mỗi hop đều chia sẻ chung trace; quan hệ cha-con qua span id |
| Gateway-issued token | "Auth bắc cầu" | Client chỉ thấy token của gateway; gateway giữ credentials upstream |
| Merged namespace | "Tất cả tool trong một danh sách phẳng" | Gộp đa server tại gateway, thêm prefix khi trùng lặp |
| Opacity boundary | "Lời gọi A2A che giấu nội tình" | Lập luận của sub-agent không nhìn thấy được với orchestrator |
| Three-layer stack | "AGENTS.md + SKILL.md + MCP" | Ngữ cảnh dự án + workflow + tools |
| Defense-in-depth | "Nhiều lớp bảo mật" | Pinned hashes, OAuth, RBAC, Rule of Two, audit log |
| Spec compliance matrix | "Những gì ta ship mà spec yêu cầu" | Checklist ánh xạ deliverable với yêu cầu 2025-11-25 |

## Đọc thêm

- [MCP, Đặc tả 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25), tài liệu tham chiếu hợp nhất
- [MCP blog, lộ trình 2026](https://blog.modelcontextprotocol.io/posts/2026-mcp-roadmap/), giao thức đang hướng về đâu
- [a2a-protocol.org](https://a2a-protocol.org/latest/), tài liệu tham chiếu A2A v1.0
- [OpenTelemetry, GenAI semconv](https://opentelemetry.io/docs/specs/semconv/gen-ai/), các quy ước tracing chuẩn
- [Anthropic, tổng quan Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview), các pattern runtime agent production
