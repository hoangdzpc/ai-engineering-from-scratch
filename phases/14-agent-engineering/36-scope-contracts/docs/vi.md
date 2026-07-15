# Scope Contracts và Ranh Giới Task

> Model không biết công việc kết thúc ở đâu. Một scope contract là một file cho từng task, nói rõ công việc bắt đầu từ đâu, kết thúc ở đâu, và cách rollback nếu nó lan ra ngoài phạm vi. Contract biến "stay in scope" từ một mong muốn thành một phép kiểm tra.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 32 (Minimal Workbench), Phase 14 · 33 (Rules as Constraints)
**Thời gian:** ~50 phút

## Mục Tiêu Học Tập

- Viết một scope contract mà agent đọc lúc bắt đầu task và verifier đọc lúc kết thúc task.
- Chỉ định allowed files, forbidden files, acceptance criteria, rollback plan, và approval boundaries.
- Triển khai một scope checker so sánh diff với contract và gắn cờ các vi phạm.
- Làm cho scope creep trở nên hiển thị, tự động, và có thể review được.

## Vấn Đề

Agent hay lan (creep) ra ngoài phạm vi. Task là "fix the login bug." Diff lại động vào login route, email helper, database driver, README, và release script. Mỗi lần động vào đều có lý do nghe hợp lý tại thời điểm đó. Nhưng gộp lại, chúng tạo thành một thay đổi khác hẳn so với thứ đã được review.

Scope creep là failure mode ít được giám sát nhất trong công việc của agent, bởi vì agent tường thuật lại từng bước một cách có thiện chí (in good faith). Cách khắc phục không phải là một prompt chặt chẽ hơn. Cách khắc phục là một contract nằm trên đĩa, nói rõ điều gì đã được cam kết, cùng một phép kiểm tra so sánh kết quả với cam kết đó.

## Khái Niệm

```mermaid
flowchart LR
  Task[Task] --> Contract[scope_contract.json]
  Contract --> Agent[Agent Loop]
  Agent --> Diff[final diff]
  Diff --> Checker[scope_checker.py]
  Contract --> Checker
  Checker --> Verdict{in scope?}
  Verdict -- yes --> Verify[Verification Gate]
  Verdict -- no --> Block[block + open question]
```

### Những gì nằm trong một scope contract

| Field | Mục đích |
|-------|---------|
| `task_id` | Liên kết tới task trên board |
| `goal` | Một câu mà reviewer có thể kiểm chứng |
| `allowed_files` | Các glob mà agent được phép ghi |
| `forbidden_files` | Các glob mà agent không được động vào dù là vô tình |
| `acceptance_criteria` | Các lệnh test hoặc dòng assertion chứng minh task đã hoàn thành |
| `rollback_plan` | Một đoạn văn mà operator có thể thực thi nếu cần dừng lại |
| `approvals_required` | Các hành động nằm ngoài scope cần con người ký duyệt tường minh |

Một contract thiếu `forbidden_files` là không đầy đủ. Không gian âm (negative space) chiếm một nửa contract.

### Glob, không phải raw path

Repo thật thay đổi vị trí file liên tục. Hãy neo contract vào glob (`app/**/*.py`, `tests/test_signup*.py`) để một lần refactor giữa các session không làm contract mất hiệu lực.

### Rollback là một phần của scope

Việc liệt kê cách rollback buộc người viết contract phải nghĩ tới những gì có thể sai. Một contract mà bạn không thể rollback được là một contract không nên được approve.

### Scope check là một diff check

Agent viết ra một diff. Checker đọc diff, các glob được phép, các glob bị cấm, và danh sách bất kỳ lệnh acceptance nào đã chạy. Mỗi vi phạm là một finding được gắn tag mà verification gate có thể từ chối.

### Hai tầm cao của scope: feature list và task contract

Scope contract chỉ giới hạn một task. Nó không giới hạn cả project. Một agent có thể ở đúng phạm vi trong contract cho việc fix login, nhưng ngay ở lượt tiếp theo lại quyết định rằng project cũng cần một settings page, một dark mode toggle, và một bản viết lại router. Contract chưa bao giờ được hỏi công việc nào nằm trong scope của project, chỉ hỏi file nào nằm trong scope của task.

Tầng cao thứ hai đó cần primitive riêng của nó: một `feature_list.json` mà agent đọc lúc bắt đầu session. Đó là backlog của project dưới dạng một file có thứ tự, machine-readable. Agent chọn đúng một feature có `status` là `todo`, ghi `id` của nó vào scope contract đang hoạt động, và bị cấm bắt đầu feature thứ hai trong cùng một session. "One feature at a time" không còn là một dòng trong prompt mà agent có thể biện minh để lách qua, mà trở thành một giá trị nó đọc từ đĩa và một phép kiểm tra mà gate thực thi.

```json
{
  "project": "knowledge-base",
  "active": "import-pdf",
  "features": [
    { "id": "import-pdf",   "status": "in_progress", "goal": "import a PDF into the library",        "done_when": "pytest tests/test_import.py && a sample PDF appears in the library view" },
    { "id": "full-text-search", "status": "todo",     "goal": "search document text and rank hits",   "done_when": "query returns ranked results with snippets" },
    { "id": "cite-answers", "status": "todo",         "goal": "answers carry source citations",        "done_when": "every answer renders at least one clickable citation" }
  ]
}
```

| Field | Mục đích |
|-------|---------|
| `active` | Feature duy nhất mà session hiện tại được phép động vào; rỗng nghĩa là hãy chọn một feature và gán vào |
| `features[].id` | Slug ổn định mà `task_id` của scope contract trỏ tới |
| `features[].status` | `todo`, `in_progress`, `done`, `blocked`; chỉ một `in_progress` tại một thời điểm |
| `features[].goal` | Một câu mà reviewer có thể kiểm chứng |
| `features[].done_when` | Dòng acceptance chuyển `in_progress` thành `done` |

Hai quy tắc khiến list này thực sự chịu tải chứ không chỉ mang tính trang trí. Thứ nhất, bất biến "tối đa một `in_progress`" tự nó là một startup check (Phase 14 · 33): nếu list cho thấy hai feature `in_progress`, session từ chối khởi động cho đến khi con người xử lý xong. Thứ hai, feature list là một file, không phải một chat message, bởi vì chat sẽ trôi ra khỏi context, còn file thì tồn tại xuyên suốt các session và các agent. Handoff (Phase 14 · 40) ghi lại status của feature đã hoàn thành thành `done` để session tiếp theo mở ra với một board chính xác, thay vì phải suy luận lại xem còn gì chưa xong.

Contract và list kết hợp với nhau theo nguyên tắc least privilege, giống phép merge được mô tả bên dưới: `allowed_files` của task contract phải nằm gọn trong phạm vi mà feature đang hoạt động động vào, không bao giờ nằm ngoài đó.

## Xây Dựng

`code/main.py` triển khai:

- Schema `scope_contract.json` (một tập con của JSON Schema, mảng glob).
- Một diff parser biến một danh sách file bị động vào cộng một danh sách lệnh đã chạy thành một `RunSummary`.
- Một `scope_check` trả về `(violations, in_scope, off_scope)` đối chiếu với contract.
- Hai lần chạy demo: một lần ở đúng scope, một lần bị creep. Checker gắn cờ lần creep đó với đúng file và lý do.

Chạy:

```
python3 code/main.py
```

Output: contract, hai lần chạy, verdict của mỗi lần chạy, và một file `scope_report.json` được lưu lại.

## Các Pattern Sản Xuất Trong Thực Tế

Một practitioner chạy "specsmaxxing" (viết scope contract bằng YAML trước khi gọi agent) báo cáo tỷ lệ rabbit-hole giảm từ 52% xuống 21% trong ba tuần mà không cần thay đổi model. Chính contract đã làm việc, không phải model. Có ba pattern giúp giữ vững hiệu quả này.

**Violation budget, không phải binary failure.** `agent-guardrails` (OSS merge gate được Claude Code, Cursor, Windsurf, Codex sử dụng qua MCP) cung cấp một `violationBudget` cho mỗi task: những vi phạm scope nhỏ trong ngân sách được hiển thị như warning; chỉ khi vượt ngân sách thì merge gate mới từ chối. Kết hợp với `violationSeverity: "error" | "warning"`. Ngân sách này chính là khác biệt giữa một gate được đưa vào sử dụng và một gate bị team ghét bỏ rồi tắt đi.

**Bất đối xứng mức độ nghiêm trọng (severity) theo path family.** Việc ghi ngoài scope vào `docs/**` thường chỉ là `warn`; việc ghi ngoài scope vào `scripts/**`, `migrations/**`, `config/prod/**` luôn là `block`. Sự bất đối xứng này phải nằm trong contract, không phải trong runtime, bởi vì nó mang tính đặc thù theo project và thay đổi theo từng task.

**Ngân sách thời gian và mạng bên cạnh ngân sách file.** Field `time_budget_minutes` giới hạn thời gian thực (wall clock); runtime từ chối tiếp tục vượt quá mốc đó nếu chưa được re-approve. Một allowlist `network_egress` trên hostname ngăn agent âm thầm gọi tới một API bên ngoài không thuộc task. Đây cũng là các chiều của scope; file glob là điều kiện cần, không phải điều kiện đủ.

**Ngữ nghĩa merge nhiều contract (least privilege).** Khi có hai scope contract cùng áp dụng (ví dụ một contract cho toàn project cộng một contract riêng cho task), phép merge là: **intersect** (giao) `allowed_files` (cả hai contract phải cùng cho phép path đó), **union** (hợp) `forbidden_files` (chỉ cần một bên cấm là cấm), `time_budget_minutes` lấy giá trị hạn chế nhất (min), `approvals_required` cộng dồn. `network_egress` là `None` nghĩa là không enforce, `[]` nghĩa là cấm tất cả (deny-all), `[...]` là một allowlist; khi merge, `None` sẽ nhường quyền cho bên còn lại, hai list thì giao nhau, và deny-all vẫn giữ nguyên là deny-all. Hãy nêu rõ điều này trong schema của contract để phép merge trở nên máy móc và có thể review.

## Sử Dụng

Các pattern sản xuất:

- **Claude Code slash command.** Một lệnh `/scope` viết ra contract và ghim nó làm session context. Subagent đọc contract trước khi hành động.
- **GitHub PR.** Đẩy contract như một file JSON trong PR body hoặc như một artifact được commit vào repo. CI chạy scope checker đối chiếu với diff của merge.
- **LangGraph interrupt.** Một vi phạm scope kích hoạt một interrupt; handler hỏi con người xem contract cần mở rộng hay agent cần lùi lại.

Contract đi cùng task. Khi task đóng lại, contract được lưu trữ (archive) tại `outputs/scope/closed/`.

## Đưa Vào Sản Xuất

`outputs/skill-scope-contract.md` sinh ra một scope contract cho một mô tả task, cùng một checker biết dùng glob chạy trong CI trên mọi diff của agent.

## Bài Tập

1. Thêm một field `network_egress` liệt kê các host bên ngoài được phép. Từ chối những lần chạy động tới host khác.
2. Mở rộng checker để fail mềm (soft fail) trên `docs/**` và fail cứng (hard fail) trên `scripts/**`. Giải thích lý do cho sự bất đối xứng này.
3. Làm cho contract tự suy ra `allowed_files` từ một field `goal` bằng một bộ quy tắc tĩnh (không dùng LLM). Điều gì sẽ sai ngay ở edge case đầu tiên?
4. Thêm một `time_budget_minutes` và từ chối tiếp tục khi wall clock vượt quá mốc đó.
5. Chạy hai contract trên cùng một diff. Ngữ nghĩa merge đúng đắn khi cả hai cùng áp dụng là gì?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Scope contract | "Bản brief của task" | File JSON cho từng task liệt kê file được phép/bị cấm, acceptance, rollback |
| Scope creep | "Nó còn động vào cả..." | Các file nằm ngoài contract bị thay đổi trong cùng một task |
| Rollback plan | "Ta có thể revert" | Runbook một đoạn cho operator để dừng lại |
| Approval boundary | "Cần ký duyệt" | Một hành động được liệt kê trong contract yêu cầu con người approve tường minh |
| Diff check | "Path audit" | So sánh các file bị động vào với các glob trong contract |

## Đọc Thêm

- [LangGraph human-in-the-loop interrupts](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/)
- [OpenAI Agents SDK tool approval policies](https://platform.openai.com/docs/guides/agents-sdk)
- [logi-cmd/agent-guardrails, merge gates and scope validation](https://github.com/logi-cmd/agent-guardrails), violation budget, severity tier
- [Dev|Journal, Preventing AI Agent Configuration Drift with Agent Contract Testing](https://earezki.com/ai-news/2026-05-05-i-built-a-tiny-ci-tool-to-keep-ai-agent-configs-from-drifting-in-my-repo/), chế độ `--strict` không cần dependency ngoài
- [Agentic Coding Is Not a Trap (production logs)](https://dev.to/jtorchia/agentic-coding-is-not-a-trap-i-answered-the-viral-hn-post-with-my-own-production-logs-33d9), bằng chứng specsmaxxing: 52% xuống 21%
- [OpenCode permission globs](https://opencode.ai/docs/agents/), scope theo permission chi tiết
- [Knostic, AI Coding Agent Security: Threat Models and Protection Strategies](https://www.knostic.ai/blog/ai-coding-agent-security), scope như một phần của least privilege
- [Augment Code, AI Spec Template](https://www.augmentcode.com/guides/ai-spec-template), hệ thống ranh giới ba tầng (must/ask/never)
- Phase 14 · 27, các biện pháp phòng vệ prompt injection đi kèm với scope lock
- Phase 14 · 33, bộ quy tắc mà contract này chuyên biệt hóa cho từng task
- Phase 14 · 38, verification gate mà checker báo cáo vào
