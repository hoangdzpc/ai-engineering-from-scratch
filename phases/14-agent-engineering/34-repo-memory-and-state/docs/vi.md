# Repo Memory và Durable State

> Chat history có tính volatile (dễ mất). Repo mới là durable (bền vững). Workbench lưu agent state trong các file có versioning để session tiếp theo, agent tiếp theo, và reviewer tiếp theo đều đọc từ cùng một source of truth.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib + `jsonschema` optional)
**Yêu cầu trước:** Phase 14 · 32 (Minimal Workbench)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Xác định cái gì thuộc về repo memory và cái gì thuộc về chat history.
- Viết JSON Schema cho `agent_state.json` và `task_board.json`.
- Xây dựng một state manager có thể load, validate, mutate, và persist state một cách atomic.
- Dùng schema để từ chối các write sai trước khi chúng làm hỏng workbench.

## Vấn đề

Agent kết thúc một session. Chat đóng lại. Session tiếp theo mở ra và hỏi nên bắt đầu từ đâu. Model nói "để tôi kiểm tra các file", đọc các note đã cũ, rồi làm lại công việc vốn đã hoàn thành. Hoặc tệ hơn, nó ghi đè lên một file đã xong vì không ai báo cho nó biết file đó đã hoàn thành.

Cách workbench khắc phục là repo memory: state sống trong các file JSON trong repo, được ghi theo một schema, được persist một cách atomic, và diff-friendly khi code review. Chat chỉ là một feed tạm thời; repo mới là system of record.

## Khái niệm

```mermaid
flowchart LR
  Agent[Agent Loop] --> Manager[StateManager]
  Manager --> Schema[agent_state.schema.json]
  Schema --> Validate{valid?}
  Validate -- yes --> Write[agent_state.json]
  Validate -- no --> Reject[refuse + raise]
  Write --> Manager
```

### Cái gì thuộc về repo memory

| Thuộc về | Không thuộc về |
|---------|-----------------|
| Active task id | Raw chat transcripts |
| Các file đã touch trong session này | Token-level reasoning traces |
| Các assumption mà agent đã đưa ra | "The user seemed frustrated" |
| Các blocker còn mở | Sampled completions |
| Hành động tiếp theo | Vendor-specific model ids |

Phép thử ở đây là durability: liệu ba tháng nữa thông tin này còn hữu ích trong một lần CI rerun không? Nếu có, đó là repo. Nếu không, đó là telemetry.

### Schema-first state

JSON Schema chính là contract. Không có nó, mỗi agent sẽ tự bịa ra field mới, mỗi reviewer phải học một shape mới, và mỗi CI script phải xử lý riêng cho từng phiên bản cũ. Có nó rồi, một write sai sẽ bị refuse ngay.

Schema bao gồm:

- Các key bắt buộc (required keys).
- Các giá trị `status` được phép.
- Các giá trị bị cấm (ví dụ `null` cho array).
- Ràng buộc pattern (task id phải khớp `T-\d{3,}`).
- Field version cho các migration.

### Atomic writes

Các lần write state cần sống sót qua các lỗi cục bộ (partial failure): ghi vào một tempfile, fsync, rồi rename đè lên target. File state chính là source of truth; một file ghi dở còn tệ hơn cả không có file nào.

### Migrations

Khi schema thay đổi, hãy ship một migration script đi kèm với lần bump schema đó. File state mang một field `schema_version`; manager sẽ từ chối load một file có version mà nó không migrate được.

## Xây dựng nó

`code/main.py` triển khai:

- `agent_state.schema.json` và `task_board.schema.json`.
- Một validator chỉ dùng stdlib (một tập con của JSON Schema: required, type, enum, pattern, items).
- `StateManager.load`, `StateManager.update`, `StateManager.commit` với cơ chế write atomic kiểu temp-and-rename.
- Một demo mutate state, persist, reload, và chứng minh round-trip hoạt động đúng.

Chạy nó:

```
python3 code/main.py
```

Script này ghi `workdir/agent_state.json` và `workdir/task_board.json`, mutate chúng qua hai turn, và in ra state đã được validate ở mỗi bước.

## Các pattern trong thực tế

Bốn pattern sau biến cái tối thiểu của bài học này thành thứ có thể sống sót trong một multi-agent monorepo.

**Atomic temp-and-rename không phải là tùy chọn.** Một báo cáo bug từ dự án Hive vào tháng 3/2026 mô tả rất rõ failure mode này: `state.json` được ghi qua `write_text()` và các exception bị bắt rồi im lặng bỏ qua. Các write dở dang khiến session tiếp theo resume trên một state bị hỏng mà không hề có tín hiệu cảnh báo. Cách sửa luôn là: `tempfile.mkstemp` trong cùng thư mục với target, ghi, `fsync`, rồi `os.replace` (atomic rename trên cả POSIX lẫn Windows). Hàm `atomic_write` trong bài học này làm đúng như vậy.

**Idempotency keys cho mọi tool call không idempotent.** Nếu agent crash sau khi gọi một tool nhưng trước khi checkpoint kết quả, quá trình recovery sẽ retry tool call đó. Điều này an toàn với các read, nhưng nguy hiểm với email, DB insert, hay file upload. Pattern ở đây là: log ID của mọi tool call vào một `pending_calls.jsonl` trước khi thực thi. Khi retry, kiểm tra xem ID đã tồn tại chưa; nếu có, bỏ qua call đó và dùng kết quả đã cache. Cả Anthropic lẫn LangChain đều nhấn mạnh điều này trong hướng dẫn năm 2026; checkpointer của LangGraph cũng persist các pending write vì lý do tương tự.

**Tách các artifact lớn ra khỏi state.** Đừng lưu CSV, transcript dài, hay các file được generate ngay trong `agent_state.json`. Hãy lưu artifact đó thành một file riêng (hoặc upload lên object storage) và chỉ giữ đường dẫn trong state. Nhờ vậy checkpoint luôn nhỏ gọn và nhanh; artifact phát triển độc lập.

**Event sourcing để audit, snapshot để resume.** Append vào một event log (`state.events.jsonl`) mỗi khi có mutation; định kỳ snapshot ra `state.json`. Khi resume, đọc snapshot rồi replay lại mọi event xảy ra sau timestamp của snapshot đó. Cách này tốn thêm disk nhưng cho phép replay lại chính xác từng quyết định của agent, điều thiết yếu khi debug các run chạy dài hạn. Đây cũng chính là shape mà Postgres dùng nội bộ cho WAL.

**Schema migration, nếu không thì từ chối load.** Số nguyên `schema_version` chính là contract. Khi manager load một file ở một version không xác định, nó sẽ từ chối đọc. Hãy ship một migration script đi kèm mỗi lần bump schema; `tools/migrate_state.py` chạy idempotent ở mỗi lần startup.

## Ứng dụng trong thực tế

Trong production:

- **LangGraph checkpointers.** Cùng ý tưởng, khác storage. Checkpointer persist graph state vào SQLite, Postgres, hoặc một backend tùy chỉnh. Schema mà bài học này dạy chính là thứ bạn cần khi checkpointer chết và bạn phải đọc state bằng tay.
- **Letta memory blocks.** Các block persistent với schema có cấu trúc (Phase 14 · 08). Cùng kỷ luật đó nhưng áp dụng cho các persona chạy dài hạn.
- **OpenAI Agents SDK session store.** Backend có thể cắm rời (pluggable), schema-aware. File state trong bài học này chính là backend kiểu local-file.

## Triển khai nó

`outputs/skill-state-schema.md` generate ra một cặp JSON Schema riêng cho project (state + board), một `StateManager` trong Python đã nối sẵn với atomic write, và một migration scaffold để lần bump schema tiếp theo không làm hỏng workbench.

## Bài tập

1. Thêm một timestamp `last_human_touch`. Từ chối mọi write của agent trong vòng năm giây sau một lần edit của con người.
2. Mở rộng validator để hỗ trợ `oneOf` sao cho một task có thể là build task hoặc review task với các field bắt buộc khác nhau.
3. Thêm một field `schema_version` và viết migration từ v1 sang v2 (đổi tên `blockers` thành `risks`).
4. Chuyển storage backend từ local file sang SQLite. Giữ nguyên API của `StateManager`.
5. Chạy hai agent cùng ghi vào một file state với một write race 50 ms. Điều gì sẽ xảy ra sai, và atomic rename cứu bạn như thế nào?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Repo memory | "Notes file" | State được lưu trong các file có tracking trong repo, theo schema |
| Schema-first | "Validate inputs" | Định nghĩa contract trước khi có writer, từ chối mọi sai lệch (drift) |
| Atomic write | "Just rename" | Ghi vào temp, fsync, rename, để các lỗi cục bộ không thể làm hỏng dữ liệu |
| Migration | "Schema bump" | Một script biến state ở vN thành state ở v(N+1) |
| System of record | "Source of truth" | Artifact mà workbench coi là authoritative |

## Đọc thêm

- [JSON Schema specification](https://json-schema.org/specification.html)
- [LangGraph checkpointers](https://langchain-ai.github.io/langgraph/concepts/persistence/)
- [Letta memory blocks](https://docs.letta.com/concepts/memory)
- [Fast.io, AI Agent State Checkpointing: A Practical Guide](https://fast.io/resources/ai-agent-state-checkpointing/), checkpointing schema-first kèm idempotency
- [Fast.io, AI Agent Workflow State Persistence: Best Practices 2026](https://fast.io/resources/ai-agent-workflow-state-persistence/), concurrency control, TTL, event sourcing
- [Hive Issue #6263, non-atomic state.json writes silently ignored](https://github.com/aden-hive/hive/issues/6263), failure mode có thật trong một dự án thực tế
- [eunomia, Checkpoint/Restore Systems: Evolution, Techniques, Applications](https://eunomia.dev/blog/2025/05/11/checkpointrestore-systems-evolution-techniques-and-applications-in-ai-agents/), các CR primitive từ lịch sử OS áp dụng cho agent
- [Indium, 7 State Persistence Strategies for Long-Running AI Agents in 2026](https://www.indium.tech/blog/7-state-persistence-strategies-ai-agents-2026/)
- [Microsoft Agent Framework, Compaction](https://learn.microsoft.com/en-us/agent-framework/agents/conversations/compaction), vendor checkpoint manager
- Phase 14 · 08, memory blocks và sleep-time compute
- Phase 14 · 32, cái tối thiểu ba file mà bài học này hệ thống hóa
- Phase 14 · 40, các handoff packet được đọc từ cùng schema
