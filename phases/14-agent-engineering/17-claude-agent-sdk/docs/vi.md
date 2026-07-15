# Claude Agent SDK: Subagents và Session Store

> Claude Agent SDK là dạng thư viện (library) của Claude Code harness. Bao gồm built-in tools, subagents để tách biệt context (context isolation), hooks, W3C trace propagation, và session store tương đương giữa các ngôn ngữ. Claude Managed Agents là lựa chọn hosted thay thế cho các tác vụ async chạy dài.

**Loại:** Học + Thực hành
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần có trước:** Phase 14 · 01 (Agent Loop), Phase 14 · 10 (Skill Libraries)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Giải thích sự khác biệt giữa Anthropic Client SDK (raw API) và Claude Agent SDK (harness shape).
- Mô tả subagents, gồm khả năng chạy song song (parallelization) và tách biệt context (context isolation), cùng thời điểm nên dùng chúng.
- Nêu tên các bề mặt (surface) của session store trong Python SDK (`append`, `load`, `list_sessions`, `delete`, `list_subkeys`) và vai trò của `--session-mirror`.
- Triển khai một harness bằng stdlib với built-in tools, khả năng spawn subagent với context tách biệt, lifecycle hooks, và một session store.

## Vấn đề

Một raw LLM API chỉ cho bạn một lượt gọi qua lại (round-trip). Một agent chạy trong production cần thực thi tool, kết nối MCP server, lifecycle hooks, khả năng spawn subagent, lưu trữ (persist) session, và trace propagation. Claude Agent SDK đóng gói sẵn toàn bộ hình dạng (shape) này thành một thư viện, chính là harness mà Claude Code đang dùng, được expose ra để xây dựng các agent tùy chỉnh.

## Khái niệm

### Client SDK so với Agent SDK

- **Client SDK (`anthropic`).** Raw Messages API. Bạn tự quản lý toàn bộ loop, tools, và state.
- **Agent SDK (`claude-agent-sdk`).** Có sẵn cơ chế thực thi tool, kết nối MCP, hooks, spawn subagent, session store. Đây chính là Claude Code loop, đóng gói dưới dạng thư viện.

### Built-in tools

SDK đi kèm sẵn hơn 10 tools: đọc/ghi file, shell, grep, glob, web fetch, và nhiều tool khác. Custom tools được đăng ký (register) thông qua interface tool-schema chuẩn.

### Subagents

Có hai mục đích chính được Anthropic ghi nhận:

1. **Chạy song song (Parallelization).** Chạy các công việc độc lập cùng lúc. Ví dụ, "Tìm test file cho từng module trong 20 module này" chính là 20 subagent task chạy song song.
2. **Tách biệt context (Context isolation).** Mỗi subagent dùng context window riêng của nó; chỉ có kết quả (results) được trả về cho orchestrator. Nhờ đó ngân sách (budget) context của orchestrator được bảo toàn.

Các bổ sung gần đây của Python SDK: `list_subagents()`, `get_subagent_messages()` để đọc transcript của subagent.

### Session store

Tương đương về protocol với bản TypeScript:

- `append(session_id, message)`, thêm một lượt hội thoại (turn).
- `load(session_id)`, khôi phục lại cuộc hội thoại.
- `list_sessions()`, liệt kê các session.
- `delete(session_id)`, xóa kèm theo cascade sang các session của subagent.
- `list_subkeys(session_id)`, liệt kê các key của subagent.

`--session-mirror` (một CLI flag) sao chép (mirror) transcript ra một file bên ngoài ngay khi nó được stream, phục vụ mục đích debug.

### Hooks

Các lifecycle hooks bạn có thể đăng ký:

- `PreToolUse`, `PostToolUse`, chặn (gate) hoặc kiểm tra (audit) các lệnh gọi tool.
- `SessionStart`, `SessionEnd`, thiết lập và dọn dẹp khi bắt đầu/kết thúc.
- `UserPromptSubmit`, xử lý input của người dùng trước khi model nhìn thấy nó.
- `PreCompact`, chạy trước khi context được nén (compaction).
- `Stop`, dọn dẹp khi agent thoát.
- `Notification`, kênh thông báo phụ (side-channel alerts).

Hooks chính là cách mà pro-workflow (tham chiếu trong chương trình học Phase 14) và các hệ thống tương tự bổ sung thêm hành vi xuyên suốt (cross-cutting behavior).

### W3C trace context

Các OTel span đang hoạt động ở phía caller sẽ được lan truyền (propagate) vào CLI subprocess thông qua header W3C trace context. Toàn bộ trace đa tiến trình (multi-process) sẽ hiển thị như một trace duy nhất trong backend giám sát của bạn.

### Claude Managed Agents

Lựa chọn hosted thay thế (beta header `managed-agents-2026-04-01`). Phù hợp cho các tác vụ async chạy dài, có sẵn prompt caching và cơ chế compaction. Đánh đổi quyền kiểm soát để lấy hạ tầng được quản lý sẵn (managed infrastructure).

### Những điểm sai lầm thường gặp khi dùng pattern này

- **Spawn subagent quá mức.** Spawn 100 subagent cho 100 tác vụ nhỏ. Chi phí overhead sẽ lấn át lợi ích. Hãy gộp (batch) chúng lại thay vì làm vậy.
- **Hook creep (hooks chồng chất dần).** Mỗi team đều thêm hooks riêng, khiến thời gian khởi động (startup time) phình to. Nên rà soát lại hooks theo quý.
- **Session phình to (bloat).** Sessions tích lũy dần khiến dung lượng tăng lên. Hãy dùng `list_sessions` kết hợp với chính sách hết hạn (expiry policy).

## Thực hành xây dựng

`code/main.py` triển khai lại hình dạng (shape) của SDK bằng stdlib:

- `Tool`, `ToolRegistry` với các built-in `read_file`, `write_file`, `list_dir`.
- `Subagent`, có context riêng, chạy tách biệt, chỉ trả về kết quả.
- `SessionStore`, gồm append, load, list, delete, list_subkeys.
- `Hooks`, gồm `pre_tool_use`, `post_tool_use`, `session_start`, `session_end`.
- Một demo: agent chính spawn 3 subagent chạy song song (mỗi subagent tách biệt), tổng hợp kết quả, và lưu lại session.

Chạy thử:

```
python3 code/main.py
```

Trace sẽ cho thấy việc tách biệt context của subagent (kích thước context của orchestrator luôn nằm trong giới hạn), việc thực thi hooks, và việc lưu trữ session.

## Ứng dụng thực tế

- **Claude Agent SDK** dành cho các sản phẩm ưu tiên Claude, muốn có hình dạng harness giống Claude Code.
- **Claude Managed Agents** dành cho các tác vụ async chạy dài được hosted.
- **OpenAI Agents SDK** (Bài 16), phiên bản tương đương phía OpenAI.
- **LangGraph kèm custom tools**, nếu bạn muốn một state machine dạng đồ thị (graph-shaped) thay vì harness này.

## Vận dụng vào sản phẩm

`outputs/skill-claude-agent-scaffold.md` dựng khung (scaffold) cho một ứng dụng Claude Agent SDK với subagents, hooks, session store, gắn kèm MCP server, và W3C trace propagation.

## Bài tập

1. Thêm một bộ spawn subagent để gộp 20 task thành các nhóm 5 subagent chạy song song. Đo kích thước context của orchestrator so với cách chạy một subagent cho mỗi task.
2. Triển khai một `PreToolUse` hook để giới hạn tốc độ (rate-limit) các lệnh gọi `write_file` (5 lần mỗi phút cho mỗi session). Trace lại hành vi này.
3. Kết nối `list_subkeys` để dựng ra một cây (tree) subagent. Việc lồng nhau (nesting) sâu sẽ trông như thế nào?
4. Chuyển (port) đoạn code demo này sang package `claude-agent-sdk` thật của Python. Điều gì thay đổi trong cách đăng ký (registration) tool?
5. Đọc tài liệu về Claude Managed Agents. Khi nào bạn nên chuyển từ self-hosted sang managed?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Agent SDK | "Claude Code dưới dạng thư viện" | Hình dạng harness: tools, MCP, hooks, subagents, session store |
| Subagent | "Agent con" | Context riêng, ngân sách (budget) riêng; kết quả được đẩy ngược lên |
| Session store | "DB lưu hội thoại" | Lưu trữ, khôi phục, liệt kê, xóa các turn, kèm cascade sang subagent |
| Hook | "Callback trong vòng đời (lifecycle)" | Trước/sau tool, session, khi submit prompt, khi compact, khi stop |
| W3C trace context | "Trace xuyên tiến trình (cross-process)" | Span cha được lan truyền vào CLI subprocess |
| Managed Agents | "Harness dạng hosted" | Công việc async chạy dài do Anthropic hosted |
| `--session-mirror` | "Bản sao transcript (mirror)" | Ghi các turn của session ra một file ngoài ngay khi chúng được stream |
| MCP server | "Bề mặt tool (tool surface)" | Nguồn tool/resource bên ngoài được gắn kèm vào agent |

## Đọc thêm

- [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview), dạng thư viện của Claude Code
- [Anthropic, Building agents with the Claude Agent SDK](https://www.anthropic.com/engineering/building-agents-with-the-claude-agent-sdk), các pattern dùng trong production
- [Claude Managed Agents overview](https://platform.claude.com/docs/en/managed-agents/overview), lựa chọn hosted thay thế
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/), phiên bản tương đương
