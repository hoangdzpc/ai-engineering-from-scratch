# Production Scaling - Queues, Checkpoints, Durability

> Việc scale các hệ thống multi-agent lên hàng nghìn run đồng thời đòi hỏi **durable execution**. Runtime của LangGraph ghi một checkpoint sau mỗi super-step, khóa theo `thread_id` (mặc định dùng Postgres); khi worker crash, lease được giải phóng và một worker khác sẽ resume. Agent có thể sleep vô thời hạn để chờ input từ con người. **MegaAgent** (arXiv:2408.09955) chạy một producer-consumer queue riêng cho từng agent với ba state (Idle / Processing / Response) và cơ chế phối hợp hai lớp (chat nội bộ trong group + chat admin liên nhóm). **Fiber/async** vượt trội hơn thread-per-job khi streaming LLM: thread ngồi idle 99% thời gian để chờ token, trong khi fiber nhường quyền (yield) một cách cộng tác (cooperatively) khi gặp I/O. Quan điểm phản biện: bài "Scaling Agentic Software" của Ashpreet Bedi lập luận nên dùng **FastAPI + Postgres và không gì khác** cho đến khi tải thực tế chứng minh điều ngược lại, kiến trúc đơn giản có thể đi xa hơn ta tưởng. Bài học này sẽ xây một checkpoint log durable, một work queue riêng cho từng agent với các state transition, một demo so sánh async với thread, và đúc kết quy tắc thực dụng "bắt đầu đơn giản".

**Type:** Learn + Build
**Languages:** Python (stdlib, `asyncio`, `sqlite3`)
**Prerequisites:** Phase 16 · 09 (Parallel Swarm Networks), Phase 16 · 13 (Shared Memory)
**Time:** ~75 phút

## Problem

Một hệ thống multi-agent dạng prototype chạy tốt trên một laptop với ba agent trong một event loop in-memory. Khi bạn đưa nó lên production:

- Agent đôi khi chạy hàng giờ liền (research dài, chờ human-in-the-loop).
- Worker process bị crash. Restart lại là mất hết state.
- Peak load gấp 10 lần trung bình, bạn cần scale ngang (horizontal scaling).
- Người dùng trả tiền theo mỗi agent-run, bạn cần cơ chế exactly-once semantics để tính phí.

Event loop in-memory không đáp ứng được bất kỳ điều nào ở trên. Bạn cần một lớp durable execution bên dưới. Các lựa chọn kinh điển năm 2026 là:

1. Một workflow engine có checkpoint (Temporal, LangGraph runtime).
2. Một message queue kèm state store (Postgres + SQS/RabbitMQ).
3. Các framework theo actor-model (producer-consumer per agent của MegaAgent).
4. Tự viết tay bằng FastAPI + Postgres (theo lập luận của Bedi).

Bài học này sẽ xây một phiên bản thu nhỏ của từng cách tiếp cận trên.

## Concept

### Durable execution, mô hình cốt lõi

Một durable-execution engine sẽ lưu (persist) toàn bộ state của chương trình sau mỗi "step" (super-step, theo cách gọi của LangGraph). Khi crash xảy ra:

```
worker crashes mid-step
  -> lease timeout
  -> another worker picks up the thread_id
  -> resumes from last checkpoint
  -> no duplicate side effects
```

Các điều kiện để cơ chế này hoạt động đúng:

- **Serializable state.** Toàn bộ state của agent phải serialize (lưu trữ) được. Function closure giữ live database connection sẽ không sống sót qua việc lưu này.
- **Deterministic resume.** Với cùng một state và cùng input, agent phải tạo ra cùng các action (hoặc phải dựa vào một oracle deterministic bên ngoài cho các lời gọi LLM).
- **Idempotent side effects.** Các lời gọi ra bên ngoài (tool call, thanh toán) phải idempotent hoặc dùng một dedup key (khóa khử trùng lặp).

LangGraph ghi checkpoint sau mỗi super-step; Temporal ghi sau mỗi activity; Restate dùng event-sourced journal. Cả ba đều triển khai cùng một mô hình này.

### Runtime của LangGraph

Mỗi agent có một `thread_id`; state là một typed dict; mỗi super-step ghi một dòng vào bảng checkpoints. Khi resume, runtime sẽ replay từ checkpoint gần nhất, chứ không chạy lại từ đầu. Agent có thể gọi `interrupt()` để chờ input từ con người; runtime sẽ persist state và giải phóng worker. Khi input tới, bất kỳ worker nào cũng có thể resume.

Đây là thiết kế tham chiếu (reference) cho production tính đến tháng 4 năm 2026.

### Per-agent queue của MegaAgent

arXiv:2408.09955 mô tả một thí nghiệm scale: hàng nghìn agent đồng thời trong một cluster. Kiến trúc như sau:

```
agent i:
  state ∈ {Idle, Processing, Response}
  in_queue   <- messages addressed to agent i
  out_queue  -> replies + side effects

coordinators:
  intra-group chat  (agents in the same group)
  inter-group admin chat  (high-level routing)
```

Cơ chế phối hợp hai lớp cho phép hội thoại trong cùng group diễn ra dày đặc, trong khi giao tiếp liên nhóm vẫn thưa thớt, đây chính là mô hình giúp giữ chi phí tăng tuyến tính (linear) khi có tới hàng nghìn agent.

### Async so với thread-per-job

Các lời gọi LLM là I/O-bound. Một thread đang chờ token tiếp theo thì idle tới 99% thời gian. Mỗi thread tốn khoảng 1MB RAM; với 10.000 lời gọi đồng thời, con số này là 10GB chỉ riêng cho stack.

Fiber (Python `asyncio`, Go goroutine, Rust `tokio`) nhường quyền một cách cộng tác (cooperatively yield) khi gặp I/O. Cũng 10.000 lời gọi đó có thể nằm gọn trong một process. Ở quy mô LLM-agent, async không còn là một tối ưu hóa, nó chính là kiến trúc.

Ngoại lệ: các tác vụ hậu xử lý CPU-bound (embedding, các thủ thuật tokenizer) vẫn cần thread hoặc process. Hãy tách riêng lớp I/O khỏi lớp CPU.

### Quan điểm phản biện của Bedi

Bài "Scaling Agentic Software" (Ashpreet Bedi, 2026) lập luận rằng phần lớn các team over-engineer trước khi họ thực sự đo lường tải thực tế. Lựa chọn mặc định thực dụng là:

- FastAPI + Postgres.
- Mỗi agent run là một dòng dữ liệu; state được cập nhật tại chỗ (in-place) với optimistic concurrency.
- Background job qua `pg_notify` hoặc một Celery worker đơn giản.
- Retry policy được viết trong application code.

Với tải dưới khoảng 100 agent-run đồng thời trên các tác vụ dễ quản lý, cách này thường là đủ. Chỉ nâng cấp khi bạn đo được nó thất bại.

Quy tắc ở đây là: chỉ nên áp dụng các framework durable-execution khi bạn gặp một vấn đề cụ thể mà kiến trúc đơn giản không giải quyết được. Áp dụng quá sớm chỉ tốn thời gian vào các nghi thức (ceremonies) không mang lại lợi ích tương xứng.

### Exactly-once semantics

Với các agent run có tính phí, bạn cần "exactly-once effective" (giao at-least-once cộng với consumer idempotent). Các kỹ thuật cụ thể:

- **Dedup key cho mỗi run.** Đưa nó vào mọi lời gọi side-effect.
- **Outbox pattern.** Side effect được ghi vào một bảng trước, sau đó một process riêng biệt mới thực thi. Cả hai bước đều phải idempotent.
- **Compensating transactions.** Khi một side effect thành công nhưng việc ghi lại (tracking write) của nó thất bại, hãy lên lịch một compensate (giao dịch bù trừ).

Đây là các pattern thuộc về database engineering, không phải đặc thù của LLM. "Thuế" duy nhất mà LLM áp lên là các lời gọi LLM chậm; mọi thứ còn lại đều là distributed systems tiêu chuẩn.

### Rainbow deployment

Hệ thống multi-agent research của Anthropic sử dụng "rainbow deployment": nhiều phiên bản của agent runtime chạy đồng thời để các agent chạy dài không phải bị kill mỗi khi có deploy code mới. Canary (thử nghiệm) phiên bản mới trên một phần traffic; các phiên bản cũ chỉ được rút lui khi agent của chúng đã hoàn thành.

Đây là cách làm chuẩn cho các hệ thống stateful chạy dài; điểm mới của năm 2026 là agent có thể sống hàng giờ liền, nên chu kỳ deploy phải thích ứng theo điều đó.

### Checklist kinh điển cho production

- Durable state (checkpoint, snapshot, hoặc outbox + replayable log).
- Idempotent side effects.
- Lớp I/O bất đồng bộ (async) cho các lời gọi LLM.
- Giao at-least-once kèm dedup.
- Rainbow/canary deployment cho các workload stateful.
- Observability: trace theo từng agent, audit super-step, bộ đếm retry.

## Build It

`code/main.py` triển khai:

- `CheckpointStore` - checkpoint log dựa trên SQLite, khóa theo thread-id. Mỗi super-step append thêm một dòng.
- `run_with_checkpoint(agent, thread_id)` - mô phỏng một crash giữa chừng khi chạy; một worker thứ hai sẽ resume từ checkpoint gần nhất.
- `AgentQueue` - state machine Idle / Processing / Response cho từng agent, kèm một work queue nhỏ.
- `demo_async_vs_threads()` - chạy 500 "lời gọi LLM" mô phỏng đồng thời bằng asyncio và bằng thread; báo cáo wall-clock time và peak memory (ước lượng gần đúng).

Chạy:

```
python3 code/main.py
```

Kết quả kỳ vọng: checkpoint resume thành công sau khi mô phỏng crash; phiên bản async xử lý 500 lời gọi đồng thời trong dưới 1 giây; phiên bản thread mất vài giây và tốn bộ nhớ nhiều hơn hẳn (theo cấp số nhân) tính trên mỗi đơn vị đồng thời.

## Use It

`outputs/skill-scaling-advisor.md` đưa ra lời khuyên chọn giải pháp durable-execution: FastAPI + Postgres, LangGraph runtime, Temporal, hay tự viết custom. Được hiệu chỉnh theo tải, nhu cầu lưu giữ state, và tần suất deploy.

## Ship It

Các bước hardening kinh điển cho production:

- **Bắt đầu đơn giản (quy tắc của Bedi).** Dùng FastAPI + Postgres cho đến khi bạn đo được nó thất bại.
- **Đo lường mọi thứ trước khi tối ưu.** Histogram latency theo từng run, thời gian từng step, số lần retry, phân loại lỗi.
- **Dùng outbox pattern cho side effect.** Đặc biệt là thanh toán và các lời gọi API bên ngoài.
- **Rainbow deploy.** Không bao giờ kill các agent run đang chạy dở trong lúc deploy.
- **Chỉ áp dụng các engine durable-execution (Temporal / LangGraph / Restate) khi** bạn gặp phải các vấn đề cụ thể: chờ human-in-the-loop hàng giờ liền, phối hợp xuyên vùng (cross-region), các chính sách retry/compensation phức tạp.
- **Dùng async cho lớp I/O.** Chỉ dùng thread cho các tác vụ hậu xử lý CPU-bound.

## Exercises

1. Chạy `code/main.py`. Xác nhận checkpoint resume hoạt động; đo sự khác biệt về mức độ đồng thời giữa async và thread.
2. Triển khai một bảng **outbox**: mỗi tool call ghi vào outbox trước, sau đó một goroutine/task riêng biệt mới thực thi. Kiểm chứng tính idempotent bằng cách chạy tool call đó hai lần.
3. Mô phỏng một **rainbow deploy**: hai phiên bản runtime chạy đồng thời; định tuyến một nửa thread_id mới cho mỗi phiên bản; xác nhận rằng các thread đang chạy dở trên phiên bản cũ không bị gián đoạn.
4. Đọc tài liệu về runtime của LangGraph (link bên dưới). Xác định những tính năng nào của runtime sẽ tốn nhiều thời gian nhất để tự tái tạo (replicate) bằng một phiên bản FastAPI + Postgres tự viết tay. Đó có phải là lý do để áp dụng nó, hay bạn có thể trì hoãn?
5. Đọc mục 3 của MegaAgent (arXiv:2408.09955). Cơ chế phối hợp hai lớp (chat nội bộ group + chat admin liên nhóm) được mô tả rõ ràng. Phác thảo cách bạn sẽ ánh xạ điều này sang một message queue với hai họ (family) queue.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|------------------------|
| Durable execution | "Persist the program state" | Engine ghi state sau mỗi super-step; crash recovery mang tính deterministic. |
| Super-step | "Transactional boundary" | Đơn vị công việc giữa các checkpoint. Thuật ngữ của LangGraph. |
| thread_id | "Agent run identifier" | Khóa gắn kết checkpoint và logic resume. |
| Idempotency | "Safe to retry" | Lặp lại một side effect cho ra kết quả giống hệt như chỉ thực hiện một lần. |
| Outbox pattern | "Decouple side effects" | Ghi intent vào một bảng; một executor riêng biệt thực hiện và đánh dấu hoàn thành. |
| At-least-once delivery | "Possible duplicates" | Ngữ nghĩa của message queue; dedup key giúp consumer trở thành effective-once. |
| Rainbow deploy | "Overlapping versions" | Nhiều phiên bản runtime chạy đồng thời trong lúc có workload chạy dài. |
| Async fiber | "Cooperative yielding" | Concurrency ở user-mode; rẻ hơn nhiều so với thread cho các tải I/O-bound. |
| Checkpoint | "State snapshot" | State đã được serialize tại một ranh giới super-step; là khóa để resume. |

## Further Reading

- [LangChain - The runtime behind production deep agents](https://www.langchain.com/conceptual-guides/runtime-behind-production-deep-agents) - Thiết kế runtime của LangGraph
- [MegaAgent](https://arxiv.org/abs/2408.09955) - producer-consumer queue riêng cho từng agent; phối hợp hai lớp ở quy mô hàng nghìn agent đồng thời
- [Matrix](https://arxiv.org/abs/2511.21686) - framework phi tập trung dùng message queue làm nền tảng phối hợp
- [Temporal docs](https://docs.temporal.io/) - workflow engine tham chiếu cho durable execution
- [Anthropic - Multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) - các bài học production bao gồm cả rainbow deployment
