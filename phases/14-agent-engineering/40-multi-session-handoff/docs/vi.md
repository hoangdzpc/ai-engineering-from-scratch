# Multi-Session Handoff

> Session sắp kết thúc. Nhưng công việc thì chưa. Handoff packet là artifact biến "agent đã làm việc suốt một giờ" thành "session tiếp theo làm việc năng suất ngay từ phút đầu tiên". Hãy xây dựng nó một cách có chủ đích, không phải như một việc làm thêm cho có.

**Type:** Build
**Languages:** Python (stdlib)
**Prerequisites:** Phase 14 · 34 (Repo Memory), Phase 14 · 38 (Verification), Phase 14 · 39 (Reviewer)
**Time:** ~50 phút

## Learning Objectives

- Xác định bảy field mà mọi handoff packet cần có.
- Sinh ra một handoff từ các artifact trong workbench mà không cần viết tay văn xuôi.
- Rút gọn các feedback log lớn thành một bản tóm tắt vừa đủ cho handoff.
- Biến hành động đầu tiên của session tiếp theo thành một điều xác định (deterministic).

## The Problem

Session kết thúc. Agent nói "tuyệt, chúng ta đã có tiến triển." Session tiếp theo mở ra. Agent tiếp theo hỏi "chúng ta đã dừng ở đâu?" Câu trả lời của agent trước đã biến mất. Agent tiếp theo phải tự khám phá lại, chạy lại các lệnh tương tự, hỏi lại con người những câu hỏi cũ, và mất ba mươi phút để khôi phục lại ba mươi giây cuối cùng của session trước.

Chi phí của một handoff tồi tệ phải trả ở mọi session, trong suốt vòng đời của task. Cách khắc phục là một packet được sinh ra tự động khi session kết thúc: cái gì đã thay đổi, tại sao, cái gì đã thử, cái gì thất bại, cái gì còn lại, và việc đầu tiên cần làm trong lần tới.

## The Concept

```mermaid
flowchart LR
  State[agent_state.json] --> Generator[generate_handoff.py]
  Verdict[verification_report.json] --> Generator
  Review[review_report.json] --> Generator
  Feedback[feedback_record.jsonl] --> Generator
  Generator --> Handoff[handoff.md + handoff.json]
  Handoff --> Next[Next Session]
```

### Bảy field mà mọi handoff đều mang theo

| Field | Câu hỏi mà nó trả lời |
|-------|---------------------|
| `summary` | Một đoạn văn tóm tắt việc đã làm |
| `changed_files` | Diff nhìn lướt qua là hiểu |
| `commands_run` | Những gì thực sự đã được thực thi |
| `failed_attempts` | Những gì đã thử và tại sao nó không hiệu quả |
| `open_risks` | Điều gì có thể gây rắc rối cho session tiếp theo, kèm mức độ nghiêm trọng |
| `next_action` | Bước cụ thể đầu tiên mà session tiếp theo sẽ thực hiện |
| `verdict_pointer` | Đường dẫn tới các báo cáo verification và review |

Field `next_action` là field mang tính chịu lực (load-bearing). Một handoff có đủ mọi thứ trừ `next_action` chỉ là một status report, không phải một handoff.

### Handoff được sinh ra, không phải viết tay

Một handoff viết tay là một handoff sẽ bị bỏ qua vào một ngày bận rộn. Generator đọc các artifact trong workbench và xuất ra packet. Việc của agent là để lại workbench ở trạng thái mà generator có thể tóm tắt được, chứ không phải là tự viết bản tóm tắt.

### Hai dạng: human-readable và machine-readable

`handoff.md` là thứ con người đọc. `handoff.json` là thứ agent tiếp theo nạp vào. Cả hai đều đến từ cùng các artifact nguồn. Nếu chúng khác nhau, JSON là bản thắng.

### Rút gọn feedback log

`feedback_record.jsonl` đầy đủ có thể lên tới hàng trăm entry. Handoff chỉ mang theo K entry cuối cùng cộng với mọi entry có exit code khác 0. Session tiếp theo sẽ nạp log đầy đủ nếu cần, nhưng packet thì vẫn giữ nhỏ gọn.

### Để lại một trạng thái sạch

Một handoff mô tả công việc. Một trạng thái sạch làm cho công việc có thể tiếp tục được (resumable). Đây không phải là cùng một thứ. Một `handoff.md` hoàn hảo sẽ trở nên vô giá trị nếu session tiếp theo mở ra và thấy một diff áp dụng dở dang, một temp file mà agent quên xóa, một branch lạc lõng, và các test lỗi trước cả khi kịp chạy. Agent tiếp theo khi đó phải dành mười phút đầu tiên để dọn dẹp thay vì xây dựng, và chi phí này sẽ cộng dồn ở mỗi session trong suốt vòng đời của task.

Vì vậy session không kết thúc khi feature đã chạy được. Nó kết thúc khi workbench ở trạng thái mà generator có thể tóm tắt và session tiếp theo có thể tin tưởng được. Cleanup là một phase riêng, chạy trước handoff, và nó là một check, không phải một thói quen, bởi vì thói quen là thứ bị bỏ qua vào một ngày bận rộn.

| Check | Sạch nghĩa là | Bẩn thì chặn lại vì |
|-------|-------------|----------------------|
| Working tree | Mọi thay đổi đã commit hoặc được stash rõ ràng kèm ghi chú | Một diff áp dụng dở dang trông giống như công việc có chủ đích đối với agent tiếp theo |
| Temp artifacts | Không còn `*.tmp`, thư mục scratch, debug print, hay khối code bị comment out | Các file lạc lõng làm ô nhiễm diff và mô hình tư duy của agent tiếp theo |
| Tests | Xanh, hoặc đỏ nhưng có nêu rõ lỗi trong `open_risks` | Một test đỏ âm thầm là một cái bẫy mà session tiếp theo sẽ dẫm phải |
| Feature board | Trạng thái `feature_list.json` phản ánh đúng thực tế (Phase 14 · 36) | Một board cũ sẽ khiến session tiếp theo làm lại việc đã xong |
| Branch | Đang ở đúng branch mong đợi, không detached HEAD, không có branch mồ côi | Sai branch nghĩa là commit đầu tiên của session tiếp theo sẽ nằm sai chỗ |

Phase cleanup xuất ra một `clean_state.json` liệt kê các vấn đề chặn (blocking issues); một danh sách rỗng là điều kiện tiên quyết mà handoff generator kiểm tra (assert) trước khi viết packet. Một handoff được xây trên một tree bẩn không phải là một handoff, đó là một mớ hỗn độn được chuyển tiếp. Hai artifact này đi cùng nhau: cleanup chứng minh workbench an toàn để rời đi, handoff chứng minh session tiếp theo biết bắt đầu từ đâu.

## Build It

`code/main.py` triển khai:

- Một loader thu thập state, verdict, review, và feedback vào một `WorkbenchSnapshot` duy nhất.
- Một hàm `generate_handoff(snapshot) -> (markdown, payload)`.
- Một bộ lọc chọn ra K feedback entry cuối cùng cộng với mọi entry có exit code khác 0.
- Một demo run ghi ra `handoff.md` và `handoff.json` cạnh script.

Chạy nó:

```
python3 code/main.py
```

Output: một handoff body được in ra, cộng với cả hai file trên đĩa.

## Production patterns in the wild

Codex CLI, Claude Code, và OpenCode mỗi cái đều có một câu chuyện compaction khác nhau; handoff packet có cấu trúc nằm trên tất cả cả ba.

**Chiến lược compaction thì khác nhau; schema của packet thì không.** POST /v1/responses/compact của Codex CLI là một blob AES mờ (opaque) phía server (fast path cho các model OpenAI); fallback là một "handoff summary" viết tay được nối thêm vào dưới dạng message role `_summary`. Claude Code chạy compaction lũy tiến (progressive) năm giai đoạn tại 95% context. OpenCode thực hiện ẩn message theo mốc thời gian (timestamp) cộng với một bản tóm tắt LLM 5 heading. Ba cơ chế khác nhau, cùng một nhu cầu: serialize những gì còn sót lại sau nén thành một artifact có thể mang đi (portable). Packet chính là artifact đó.

**Fresh-session handoff không phải là compaction.** Compaction kéo dài một session; handoff đóng một session lại gọn gàng rồi bắt đầu session tiếp theo. Cách đóng khung của Hermes Issue #20372 (tháng 4/2026) là đúng: khi việc nén tại chỗ (in-place compression) bắt đầu làm giảm chất lượng, agent nên viết một handoff gọn, kết thúc session, và resume trong một context mới. Packet chính là thứ khiến việc chuyển tiếp này rẻ. Sai lầm là tiếp tục nén cho đến khi chất lượng sụp đổ; cách sửa là dành ngân sách cho một handoff sớm, gọn gàng.

**Chỉ nên có một handoff đang active cho mỗi branch và topic.** Sự phối hợp multi-agent đổ vỡ vì các handoff cũ (stale) nhiều hơn là vì output model tồi. Luôn bao gồm `branch`, `last_known_good_commit`, và một `status` là `active | superseded | archived`. Các handoff cũ bị archive; chỉ handoff active mới điều khiển session tiếp theo. Đây là sự khác biệt giữa handoff-as-notes (ghi chú) và handoff-as-state (trạng thái).

**Wrap up trước 50-75% context, không phải đợi đến sát tường.** Playbook theo mẫu viết tay (CLAUDE.md + HANDOVER.md) báo cáo kết quả tốt nhất khi session kết thúc ở mức 50-75% ngân sách context thay vì 95%. Generator của packet chạy sạch sẽ trước khi các artifact do nén gây ra làm ô nhiễm trạng thái nguồn. Rẻ khi viết lúc context vẫn còn nguyên vẹn; đắt đỏ khi model đã bắt đầu mất dấu.

## Use It

Các production pattern:

- **Session-end hook.** Runtime kích hoạt generator khi người dùng đóng chat. Packet được ghi vào `outputs/handoff/<session_id>/`.
- **PR template.** Markdown của generator cũng chính là một PR body. Reviewer đọc nó mà không cần mở năm file khác.
- **Cross-agent handoff.** Build với một sản phẩm (Claude Code), tiếp tục với một sản phẩm khác (Codex). Packet chính là ngôn ngữ chung (lingua franca).

Packet thì nhỏ, đều đặn, và rẻ để tạo ra. Khoản tiết kiệm chi phí này cộng dồn ở mỗi session.

## Ship It

`outputs/skill-handoff-generator.md` tạo ra một generator được tinh chỉnh theo đường dẫn artifact của một project, một hook cuối session để chạy nó, và một schema `handoff.json` mà agent tiếp theo đọc khi khởi động.

## Exercises

1. Thêm một field `assumptions_to_validate` để nêu bật mọi giả định mà builder đã log nhưng reviewer không chấm điểm trên mức 1.
2. Rút gọn feedback summary khác nhau cho các run thất bại so với các run thành công. Bảo vệ sự bất đối xứng này.
3. Thêm một danh sách "questions for the human". Ngưỡng nào để một câu hỏi được đưa vào packet thay vì vào một chat message?
4. Làm cho generator idempotent: chạy nó hai lần cho ra cùng một packet. Cái gì cần phải ổn định để điều đó đúng?
5. Thêm một phần "next session prereqs" liệt kê chính xác các artifact mà session tiếp theo phải nạp trước khi hành động.

## Key Terms

| Term | Người ta hay nói | Nó thực sự có nghĩa là gì |
|------|----------------|------------------------|
| Handoff packet | "Session summary" | Artifact được sinh ra mang bảy field, cả dạng markdown lẫn JSON |
| Next action | "What to do first" | Bước cụ thể duy nhất bắt đầu session tiếp theo |
| Feedback trim | "Log summary" | K bản ghi cuối cộng với mọi exit khác 0 |
| Status report | "What we did" | Một tài liệu thiếu `next_action`; hữu ích, nhưng không phải là một handoff |
| Verdict pointer | "Receipt" | Đường dẫn tới các báo cáo verification + review để truy vết (traceability) |

## Further Reading

- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [OpenAI Agents SDK handoffs](https://platform.openai.com/docs/guides/agents-sdk/handoffs)
- [Codex Blog, Codex CLI Context Compaction: Architecture, Configuration, Managing Long Sessions](https://codex.danielvaughan.com/2026/03/31/codex-cli-context-compaction-architecture/) — POST /v1/responses/compact và fallback cục bộ
- [Justin3go, Shedding Heavy Memories: Context Compaction in Codex, Claude Code, OpenCode](https://justin3go.com/en/posts/2026/04/09-context-compaction-in-codex-claude-code-and-opencode) — so sánh compaction giữa ba nhà cung cấp
- [JD Hodges, Claude Handoff Prompt: How to Keep Context Across Sessions (2026)](https://www.jdhodges.com/blog/ai-session-handoffs-keep-context-across-conversations/) — CLAUDE.md + HANDOVER.md, ngân sách context 50-75%
- [Mervin Praison, Managing Handoffs in Multi-Agent Coding Sessions: Fresh Context Without Losing Continuity](https://mer.vin/2026/04/managing-handoffs-in-multi-agent-coding-sessions-fresh-context-without-losing-continuity/) — góc nhìn theo hệ thống phân tán (distributed-systems)
- [Hermes Issue #20372 — automatic fresh-session handoff when compression becomes risky](https://github.com/NousResearch/hermes-agent/issues/20372)
- [Hermes Issue #499 — Context Compaction Quality Overhaul](https://github.com/NousResearch/hermes-agent/issues/499) — các prompt hướng theo handoff trong Codex CLI
- [Microsoft Agent Framework, Compaction](https://learn.microsoft.com/en-us/agent-framework/agents/conversations/compaction)
- [OpenCode, Context Management and Compaction](https://deepwiki.com/sst/opencode/2.4-context-management-and-compaction)
- [LangChain, Context Engineering for Agents](https://www.langchain.com/blog/context-engineering-for-agents)
- Phase 14 · 34 — file state mà generator đọc
- Phase 14 · 38 — verification verdict mà packet trỏ tới
- Phase 14 · 39 — báo cáo reviewer được đóng gói kèm packet
