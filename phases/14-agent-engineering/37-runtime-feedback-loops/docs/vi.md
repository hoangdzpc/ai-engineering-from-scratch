# Runtime Feedback Loops

> Các agent không thấy được output thực tế của command thì chỉ có thể đoán. Một feedback runner sẽ capture stdout, stderr, exit code, và thời gian chạy thành một bản ghi có cấu trúc mà turn tiếp theo có thể đọc được. Nhờ đó agent phản ứng dựa trên sự thật, chứ không phải dựa trên dự đoán của chính nó về sự thật.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 32 (Minimal Workbench), Phase 14 · 35 (Init Script)
**Thời gian:** ~50 phút

## Learning Objectives

- Phân biệt runtime feedback với observability telemetry.
- Xây dựng một feedback runner bao bọc các shell command và lưu lại các bản ghi có cấu trúc.
- Cắt ngắn (truncate) các output lớn một cách xác định (deterministic) để loop luôn nằm trong ngân sách token.
- Từ chối cho loop tiến tiếp khi thiếu feedback.

## The Problem

Agent nói "đang chạy test." Message tiếp theo nói "tất cả test đều pass." Sự thật là không có test nào chạy cả. Agent đã tưởng tượng ra output, hoặc nó đã chạy command nhưng chưa bao giờ đọc kết quả, hoặc nó đọc kết quả nhưng lại lặng lẽ cắt mất dòng báo lỗi.

Một feedback runner sẽ loại bỏ khoảng trống đó. Mọi command đều phải đi qua runner. Mỗi bản ghi mang theo command, stdout và stderr đã capture, exit code, thời lượng chạy thực tế (wall-clock duration), và một ghi chú một dòng của agent (agent note). Agent đọc bản ghi này ở turn kế tiếp. Verification gate đọc các bản ghi này khi task kết thúc.

## The Concept

```mermaid
flowchart LR
  Agent[Agent Loop] --> Runner[run_with_feedback.py]
  Runner --> Shell[subprocess]
  Shell --> Capture[stdout / stderr / exit / duration]
  Capture --> Record[feedback_record.jsonl]
  Record --> Agent
  Record --> Gate[Verification Gate]
```

### Một feedback record gồm những gì

| Field | Vì sao nó quan trọng |
|-------|----------------|
| `command` | Argv chính xác, không có bất ngờ do shell expansion |
| `stdout_tail` | N dòng cuối cùng, cắt ngắn theo cách xác định (deterministic) |
| `stderr_tail` | N dòng cuối cùng, tách riêng khỏi stdout |
| `exit_code` | Tín hiệu thành công rõ ràng, không mập mờ |
| `duration_ms` | Bộc lộ các probe chạy chậm và tiến trình chạy mãi không dừng |
| `started_at` | Timestamp để replay lại |
| `agent_note` | Một dòng agent viết về điều nó kỳ vọng |

### Truncation phải xác định (deterministic)

Một log 50 MB sẽ phá vỡ cả loop. Runner cắt ngắn phần đầu và phần cuối, kèm marker `...truncated N lines...`, theo cách xác định để cùng một output luôn tạo ra cùng một bản ghi. Không lấy mẫu ngẫu nhiên (sampling); những phần agent cần thấy nhất (lỗi cuối cùng, tóm tắt cuối cùng) luôn nằm ở phần đuôi (tail).

### Feedback khác với telemetry

Telemetry (Phase 14 · 23, các quy ước OTel GenAI) dành cho những người vận hành (human operator) xem lại các lần chạy theo thời gian. Feedback dành cho turn tiếp theo của lần chạy hiện tại. Chúng chia sẻ một số field nhưng nằm trong các file khác nhau với chính sách retention khác nhau.

### Từ chối tiến tiếp khi không có feedback

Nếu runner gặp lỗi trước khi capture được exit, bản ghi sẽ mang `exit_code: null` và `error: <lý do>`. Agent loop phải từ chối tuyên bố thành công khi exit là `null`. Không có exit thì không có tiến triển.

## Build It

`code/main.py` triển khai:

- `run_with_feedback(command, agent_note)` bao bọc `subprocess.run`, capture stdout/stderr/exit/duration, cắt ngắn theo cách xác định, rồi append vào `feedback_record.jsonl`.
- Một loader nhỏ để stream nội dung JSONL vào một list Python.
- Một demo chạy ba command (thành công, thất bại, chậm) và in ra bản ghi cuối cùng của mỗi command.

Chạy nó:

```
python3 code/main.py
```

Output: ba feedback record được append vào `feedback_record.jsonl`, bản ghi cuối cùng của mỗi command được in ra trực tiếp. Tail file này qua các lần chạy lại để xem loop tích lũy dần.

## Production patterns in the wild

Ba pattern giúp runner đủ vững chắc để đưa vào production.

**Redact lúc ghi, không phải lúc đọc.** Bất kỳ bản ghi nào chạm vào stdout hay stderr đều có thể làm lộ secret. Runner cần có một bước redaction trước khi append vào JSONL: loại bỏ các dòng khớp với `^Bearer `, `password=`, `api[_-]?key=`, `AKIA[0-9A-Z]{16}` (AWS), `xox[baprs]-` (Slack). Redaction lúc đọc (read time) là một cái bẫy tự hại mình (foot-gun); file trên đĩa mới chính là thứ kẻ tấn công tiếp cận được. Hãy audit các pattern redaction theo quý, đối chiếu với các định dạng secret thực tế quan sát được ở production runtime.

**Chính sách rotation, không phải một file duy nhất.** Giới hạn `feedback_record.jsonl` ở mức 1 MB mỗi file; khi tràn thì rotate sang `.1`, `.2`, và drop `.5`. Loop của agent chỉ đọc file hiện tại, nên chi phí runtime luôn bị giới hạn. Kho lưu trữ artifact của CI sẽ giữ toàn bộ tập rotation đầy đủ. Nếu không có rotation, file này sẽ trở thành điểm nghẽn (bottleneck) ở mọi lần gọi loader.

**Parent-command id cho các chuỗi retry.** Mỗi bản ghi có một `command_id`; các lần retry mang theo `parent_command_id` trỏ về lần thử trước đó. Danh sách "các lần thử thất bại" của reviewer (Phase 14 · 40) và audit của verification gate đều dựa vào chuỗi liên kết này. Thiếu liên kết này, các lần retry sẽ trông giống như các thành công độc lập, và audit sẽ che giấu mất lịch sử thất bại.

## Use It

Các production pattern:

- **Claude Code Bash tool.** Tool này đã sẵn capture stdout, stderr, exit, và duration. Runner trong bài học này là phiên bản tương đương, độc lập với framework (framework-agnostic), dành cho bất kỳ agent product nào.
- **LangGraph nodes.** Bao bọc bất kỳ shell node nào trong runner để bản ghi được lưu bên ngoài graph state.
- **CI logs.** Đẩy JSONL vào kho artifact CI của bạn; reviewer có thể replay lại bất kỳ command nào mà không cần chạy lại session.

Runner là một lớp bao mỏng (thin wrapper) tồn tại qua mọi lần di chuyển framework, vì nó sở hữu cấu trúc (shape) của bản ghi.

## Ship It

`outputs/skill-feedback-runner.md` sinh ra một `run_with_feedback.py` riêng cho project, với ngân sách truncation phù hợp, một JSONL writer được nối vào workbench, và một loader mà agent đọc ở mỗi turn.

## Exercises

1. Thêm field `cwd` cho mỗi bản ghi để cùng một command chạy từ các thư mục khác nhau vẫn phân biệt được.
2. Thêm một bước `redaction` loại bỏ các dòng khớp `^Bearer ` hoặc `password=`. Test trên một fixture record.
3. Giới hạn tổng kích thước `feedback_record.jsonl` ở mức 1 MB bằng cách rotate sang các file `.1`, `.2`. Bảo vệ (defend) chính sách rotation này.
4. Thêm `parent_command_id` để các chuỗi retry hiện rõ: command nào tạo ra input mà command tiếp theo tiêu thụ.
5. Đẩy JSONL vào một TUI nhỏ làm nổi bật lần exit khác 0 gần nhất. Nêu tám tính năng chính mà TUI phải có để hữu ích khi review.

## Key Terms

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Feedback record | "Run log" | Một entry JSONL có cấu trúc, gồm command, output, exit, duration |
| Tail truncation | "Cắt bớt log" | Capture đầu và đuôi theo cách xác định để bản ghi vừa với ngân sách token |
| Refuse-on-null | "Chặn khi thiếu dữ liệu" | Loop không được phép tiến tiếp khi `exit_code` là null |
| Agent note | "Nhãn kỳ vọng" | Dự đoán một dòng mà agent viết trước khi đọc kết quả |
| Telemetry split | "Hai file log" | Feedback cho turn tiếp theo, telemetry cho người vận hành |

## Further Reading

- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [Guardrails AI x MLflow, deterministic safety, PII, quality validators](https://guardrailsai.com/blog/guardrails-mlflow), redaction pattern như regression test
- [Aport.io, Best AI Agent Guardrails 2026: Pre-Action Authorization Compared](https://aport.io/blog/best-ai-agent-guardrails-2026-pre-action-authorization-compared/), capture trước/sau tool
- [Andrii Furmanets, AI Agents in 2026: Practical Architecture for Tools, Memory, Evals, Guardrails](https://andriifurmanets.com/blogs/ai-agents-2026-practical-architecture-tools-memory-evals-guardrails), các bề mặt observability
- Phase 14 · 23, các quy ước OTel GenAI cho phía telemetry
- Phase 14 · 24, các nền tảng agent observability (Langfuse, Phoenix, Opik)
- Phase 14 · 33, quy tắc yêu cầu phải có feedback trước khi tuyên bố hoàn thành
- Phase 14 · 38, verification gate đọc file JSONL
