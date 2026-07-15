# Workbench Tối Thiểu Cho Agent

> Workbench hữu ích nhỏ nhất chỉ gồm ba file: một router điều hướng ở gốc, một state file, và một task board. Mọi thứ khác đều được xây thêm phía trên. Nếu một repo không mang nổi ba file này, không model nào cứu được nó.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 31 (Vì Sao Model Đủ Năng Lực Vẫn Thất Bại)
**Thời gian:** ~45 phút

## Mục Tiêu Học Tập

- Xác định ba file tạo thành workbench khả dụng tối thiểu.
- Giải thích vì sao một root router ngắn gọn lại tốt hơn một `AGENTS.md` dài dằng dặc, độc khối (monolithic).
- Xây dựng một state file mà agent có thể đọc ở mỗi lượt và ghi lại khi kết thúc.
- Xây dựng một task board có thể tồn tại xuyên suốt nhiều phiên làm việc mà không cần đến lịch sử chat.

## Vấn Đề

Hầu hết các team tiếp cận workbench bằng cách viết một `AGENTS.md` dài 3000 dòng rồi coi như xong việc. Model load file đó, bỏ qua những phần nó không tóm tắt nổi, và vẫn thất bại trên chính những bề mặt mà nó vẫn luôn thất bại từ trước.

Bạn cần điều ngược lại. Một root file cực nhỏ, chỉ định tuyến agent vào các file sâu hơn khi thực sự cần. Trạng thái bền vững (durable state) mà agent đọc trước khi hành động và ghi lại sau khi hành động. Một task board cho biết cái gì đang chạy, cái gì đang bị chặn, và cái gì sắp tới.

Ba file. Mỗi file có một nhiệm vụ riêng. Mỗi file đủ khả năng đọc được bởi máy (machine-readable) để có thể tiến hóa thành một hệ thống thực thụ sau này.

## Khái Niệm

```mermaid
flowchart LR
  Agent[Agent Loop] --> Router[AGENTS.md]
  Router --> State[agent_state.json]
  Router --> Board[task_board.json]
  State --> Agent
  Board --> Agent
```

### AGENTS.md là một router, không phải một cuốn cẩm nang

Một `AGENTS.md` tốt phải ngắn. Nó chỉ hướng agent tới:

- State file (bạn đang ở đâu).
- Task board (còn lại những gì).
- Các quy tắc sâu hơn (nằm dưới `docs/agent-rules.md`).
- Lệnh verification (làm sao để biết nó chạy đúng).

Bất cứ thứ gì dài hơn thì đưa vào các tài liệu sâu hơn, chỉ load khi cần. Cẩm nang dài thì bị bỏ qua. Router ngắn thì được tuân theo.

### agent_state.json là hệ thống ghi nhận (system of record)

State mang theo: id của task đang hoạt động, các file đã đụng tới, các giả định (assumptions) đã đưa ra, các blocker, và hành động kế tiếp. Agent đọc file này ở mỗi lượt. Phiên làm việc kế tiếp đọc file này thay vì phải chạy lại (replay) toàn bộ lịch sử chat.

State nằm trong một file vì lịch sử chat không đáng tin cậy. Session có thể chết. Conversation có thể bị cắt bớt (trimmed). File thì không.

### task_board.json là hàng đợi (queue)

Task board mang theo mọi task với trạng thái `todo | in_progress | done | blocked`. Đây là hàng đợi mà agent lấy ra khi state đang rỗng, và cũng là hàng đợi bạn đọc khi muốn biết agent có đang đi đúng hướng hay không.

Một task trên board có một id, một mục tiêu (goal), một owner (`builder`, `reviewer`, hoặc `human`), và tiêu chí nghiệm thu (acceptance criteria). Board được giữ nhỏ một cách có chủ đích: khi nó lớn hơn một màn hình, bạn đang gặp vấn đề về planning, chứ không phải vấn đề về board.

### Ba file là sàn (floor), không phải trần (ceiling)

Các bài học sau sẽ bổ sung scope contract, feedback runner, verification gate, checklist cho reviewer, và handoff packet. Ba file ở đây chính là nền tảng mà tất cả những thứ đó đều giả định là đã có sẵn.

## Xây Dựng

`code/main.py` viết workbench tối thiểu vào một repo trống và minh họa một lượt (turn) agent duy nhất thực hiện:

1. Đọc `agent_state.json`.
2. Lấy task kế tiếp từ `task_board.json` nếu state đang rỗng.
3. Đụng vào (touch) đúng một file nằm trong scope.
4. Ghi lại state đã cập nhật.

Chạy nó:

```
python3 code/main.py
```

Script này tạo `workdir/` ngay cạnh chính nó, đặt ba file vào đó, chạy một lượt, và in ra diff. Chạy lại lần nữa để xem lượt thứ hai tiếp tục từ đúng chỗ lượt đầu tiên dừng lại.

## Sử Dụng

Bên trong các sản phẩm agent thực tế đang chạy production, cùng ba file này xuất hiện dưới những cái tên khác nhau:

- **Claude Code:** `AGENTS.md` hoặc `CLAUDE.md` cho router, các kho lưu kiểu `.claude/state.json` cho state, hooks cho board.
- **Codex / Cursor:** workspace rules cho router, session memory cho state, các task được xếp hàng (queued) trong chat sidebar cho board.
- **Custom Python agent:** chính là những file bạn vừa viết.

Tên gọi thay đổi. Hình dạng (shape) thì không.

## Các Mẫu Hình Sản Xuất Ngoài Thực Tế

Workbench tối thiểu sống sót khi va chạm với các monorepo thực tế nhờ ba pattern được xây thêm phía trên nó. Chúng độc lập với nhau; hãy chọn những cái mà repo của bạn thực sự cần.

**`AGENTS.md` lồng nhau với nguyên tắc ưu tiên file gần nhất (nearest-wins precedence).** OpenAI vận hành 88 file `AGENTS.md` trải khắp repo chính của họ, mỗi subcomponent một file. Codex, Cursor, Claude Code, và Copilot đều đi từ file đang làm việc ngược về phía root của repo và ghép nối (concatenate) mọi `AGENTS.md` tìm được trên đường đi. Các file trong sub-directory mở rộng file ở root. Codex bổ sung `AGENTS.override.md` để thay thế thay vì mở rộng; cơ chế override này là đặc thù của Codex nên tránh dùng nó khi làm việc xuyên nhiều công cụ (cross-tool). Số liệu đo lường của Augment Code là câu quan trọng nhất: những file `AGENTS.md` tốt nhất mang lại một bước nhảy chất lượng tương đương với việc nâng cấp từ Haiku lên Opus; những file tệ nhất khiến output còn tệ hơn cả khi không có file nào.

**Các anti-pattern cần từ chối, kể cả khi trông chúng giống như đang bao phủ đầy đủ.** Các chỉ dẫn mâu thuẫn nhau âm thầm kéo agent từ chế độ interactive xuống chế độ greedy (ICLR 2026 AMBIG-SWE: tỷ lệ giải quyết 48.8% → 28%); hãy đánh số thứ tự ưu tiên thay vì xếp chồng chúng theo kiểu phẳng (flat). Các quy tắc style không thể kiểm chứng ("tuân theo Google Python Style Guide") mà không có lệnh enforcement đi kèm sẽ khiến agent tự bịa ra sự tuân thủ; hãy đi kèm mỗi quy tắc style với đúng lệnh lint tương ứng. Đặt style lên trước lệnh (command) sẽ chôn vùi đường dẫn verification; hãy để lệnh lên trước, style để sau. Viết cho người đọc thay vì viết cho agent sẽ lãng phí ngân sách context; sự ngắn gọn (terseness) chính là một tính năng.

**Symlink xuyên công cụ (cross-tool).** Một file root duy nhất với các symlink (`ln -s AGENTS.md CLAUDE.md`, `ln -s AGENTS.md .github/copilot-instructions.md`, `ln -s AGENTS.md .cursorrules`) giữ cho mọi coding agent cùng dùng chung một nguồn sự thật (source of truth). `nx ai-setup` của Nx tự động hóa việc này trên Claude Code, Cursor, Copilot, Gemini, Codex, và OpenCode chỉ từ một config duy nhất.

## Triển Khai

`outputs/skill-minimal-workbench.md` sinh ra workbench ba file cho bất kỳ repo mới nào: một router `AGENTS.md` được tinh chỉnh theo project, một `agent_state.json` với đúng các key cần thiết, và một `task_board.json` được khởi tạo sẵn với backlog hiện tại.

## Bài Tập

1. Thêm một timestamp `last_run` vào `agent_state.json`. Từ chối chạy nếu file này cũ hơn 24 giờ, trừ khi có một operator xác nhận.
2. Thêm một field `priority` vào task board và thay đổi hàm lấy task (puller) để luôn chọn task `todo` có priority cao nhất.
3. Chuyển `task_board.json` sang định dạng JSON Lines sao cho mỗi task là một dòng và diff luôn sạch trong version control.
4. Viết một `lint_workbench.py` báo lỗi (fail) nếu `AGENTS.md` dài quá 80 dòng hoặc tham chiếu tới một file không tồn tại.
5. Quyết định xem trong ba file này, mất file nào sẽ gây thiệt hại nhiều nhất. Bảo vệ quan điểm của bạn.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay gọi là | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Router | `AGENTS.md` | File gốc ngắn gọn, chỉ hướng agent tới các tài liệu và file sâu hơn |
| State file | "Ghi chú" | Bản ghi machine-readable về việc agent đang ở đâu, được ghi lại ở mỗi lượt |
| Task board | "Backlog" | Hàng đợi JSON chứa công việc, kèm status, owner, acceptance |
| System of record | "Nguồn sự thật" | File mà workbench coi là có thẩm quyền (authoritative) khi chat đã biến mất |

## Đọc Thêm

- [agents.md, open spec](https://agents.md/), được Cursor, Codex, Claude Code, Copilot, Gemini, OpenCode áp dụng
- [Augment Code, A good AGENTS.md is a model upgrade. A bad one is worse than no docs at all](https://www.augmentcode.com/blog/how-to-write-good-agents-dot-md-files), các bước nhảy chất lượng đã được đo lường
- [Blake Crosley, AGENTS.md Patterns: What Actually Changes Agent Behavior](https://blakecrosley.com/blog/agents-md-patterns), cái gì hiệu quả trên thực nghiệm, cái gì không
- [Datadog Frontend, Steering AI Agents in Monorepos with AGENTS.md](https://dev.to/datadog-frontend-dev/steering-ai-agents-in-monorepos-with-agentsmd-13g0), nguyên tắc ưu tiên lồng nhau (nested precedence) trong thực tế
- [Nx Blog, Teach Your AI Agent How to Work in a Monorepo](https://nx.dev/blog/nx-ai-agent-skills), sinh từ một nguồn duy nhất (single-source generation) trên sáu công cụ
- [The Prompt Shelf, AGENTS.md Best Practices: Structure, Scope, and Real Examples](https://thepromptshelf.dev/blog/agents-md-best-practices/), cách sắp xếp section sống sót qua review
- [Anthropic, Claude Code subagents and session store](https://docs.anthropic.com/en/docs/agents-and-tools/claude-code/sub-agents)
- Phase 14 · 31, các failure mode mà mức tối thiểu này hấp thụ
- Phase 14 · 34, schema state bền vững (durable state) mà bài học này giới thiệu trước
