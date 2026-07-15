# Async Tasks (SEP-1686), Call-Now, Fetch-Later cho các tác vụ chạy lâu

> Công việc thực tế của agent có thể tốn từ vài phút đến vài giờ: chạy CI, tổng hợp deep-research, xuất dữ liệu hàng loạt. Các tool call đồng bộ (synchronous) sẽ bị rớt kết nối, timeout, hoặc làm treo UI. SEP-1686, được merge vào ngày 2025-11-25, bổ sung một primitive mới là Tasks: bất kỳ request nào cũng có thể được augment thành một task, và kết quả có thể được fetch sau hoặc stream về qua state notifications. Lưu ý về drift-risk: Tasks vẫn còn ở dạng experimental xuyên suốt nửa đầu 2026; phần SDK surface vẫn đang được thiết kế dựa theo spec.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, async task state machine)
**Kiến thức cần có trước:** Phase 13 · 07 (MCP server), Phase 13 · 09 (transports)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Nhận biết khi nào nên nâng cấp một tool từ synchronous sang task-augmented (khi công việc phía server tốn hơn 30 giây).
- Đi qua vòng đời của task: `working` → `input_required` → `completed` / `failed` / `cancelled`.
- Lưu trữ (persist) trạng thái task để crash không làm mất công việc đang chạy dở.
- Poll `tasks/status` và fetch `tasks/result` đúng cách.

## Vấn đề

Một tool `generate_report` chạy một pipeline extraction kéo dài nhiều phút. Với mô hình synchronous, có các lựa chọn sau:

1. Giữ kết nối mở trong ba phút. Các remote transport sẽ rớt kết nối; client timeout; UI bị đơ.
2. Trả về ngay lập tức một placeholder; yêu cầu client poll một endpoint tùy chỉnh. Điều này phá vỡ tính đồng nhất (uniformity) của MCP.
3. Fire-and-forget; không có kết quả trả về.

Không phương án nào tốt cả. SEP-1686 bổ sung phương án thứ tư: task augmentation. Bất kỳ request nào (thường là `tools/call`) đều có thể được gắn tag là một task. Server trả về một task id ngay lập tức. Client poll `tasks/status` và fetch `tasks/result` khi hoàn tất. Trạng thái phía server vẫn tồn tại qua các lần restart.

## Khái niệm

### Task augmentation

Một request trở thành task bằng cách set `params._meta.task.required: true` (hoặc `optional: true`, tùy server quyết định). Server phản hồi ngay lập tức với:

```json
{
  "jsonrpc": "2.0", "id": 1,
  "result": {
    "_meta": {
      "task": {
        "id": "tsk_9f7b...",
        "state": "working",
        "ttl": 900000
      }
    }
  }
}
```

`ttl` là cam kết của server về việc giữ lại state; sau khi hết ttl, kết quả task sẽ bị bỏ đi.

### Opt-in theo từng tool

Tool annotations có thể khai báo mức hỗ trợ task:

- `taskSupport: "forbidden"`, tool này luôn chạy synchronous. An toàn cho các tool nhanh.
- `taskSupport: "optional"`, client có thể yêu cầu task-augmentation.
- `taskSupport: "required"`, client BẮT BUỘC phải dùng task augmentation.

Một tool `generate_report` nên là `required`. Một tool `notes_search` nên là `forbidden`.

### Các trạng thái (states)

```
working  -> input_required -> working  (loop via elicitation)
working  -> completed
working  -> failed
working  -> cancelled
```

State machine chỉ ghi thêm (append-only): một khi đã vào `completed`, `failed`, hoặc `cancelled`, task đó là terminal (kết thúc).

### Các method

- `tasks/status {taskId}`, trả về trạng thái hiện tại và một progress hint.
- `tasks/result {taskId}`, block hoặc trả về 404 nếu chưa xong.
- `tasks/cancel {taskId}`, idempotent; các trạng thái terminal sẽ bị bỏ qua.
- `tasks/list`, tùy chọn (optional); liệt kê các task đang active và mới hoàn thành gần đây.

### Streaming state changes

Khi server hỗ trợ, client có thể subscribe để nhận state notifications:

```
server -> notifications/tasks/updated {taskId, state, progress?}
```

Các client stream thay vì poll sẽ có UX tốt hơn. Polling luôn được hỗ trợ như là bề mặt (surface) tối thiểu.

### Durable state

Spec yêu cầu các server khai báo hỗ trợ task phải persist state. Một lần crash không được làm mất các kết quả đã completed trong phạm vi ttl. Các store có thể từ SQLite, Redis, đến filesystem. Harness của Lesson 13 dùng filesystem.

### Ngữ nghĩa của cancellation

`tasks/cancel` là idempotent. Nếu task đang chạy dở, server sẽ cố gắng dừng nó lại (kiểm tra cơ chế executor-cooperative cancellation). Nếu đã ở trạng thái terminal rồi, request này là no-op.

### Crash recovery

Khi tiến trình server restart:

1. Load tất cả các task state đã được persist.
2. Đánh dấu bất kỳ task nào đang `working` mà tiến trình đã chết thành `failed` với lỗi `CRASH_RECOVERY`.
3. Giữ lại các task `completed` / `failed` / `cancelled` trong phạm vi ttl của chúng.

### Async tasks kết hợp với sampling

Một task có thể tự gọi `sampling/createMessage`. Đây là cách các task research chạy lâu hoạt động: thread của task phía server sẽ sample model của client khi cần, trong khi UI của client hiển thị task ở trạng thái `working` với các cập nhật progress định kỳ.

### Tại sao đây vẫn là experimental

SEP-1686 được ship vào ngày 2025-11-25 nhưng roadmap tổng thể vẫn còn nêu ra ba vấn đề chưa giải quyết: durable subscription primitives, subtasks (quan hệ parent-child giữa các task), và việc chuẩn hóa result-TTL. Kỳ vọng spec sẽ tiếp tục thay đổi trong suốt 2026. Code production chỉ nên xem Tasks là ổn định (stable) cho trường hợp phổ biến, và cần đề phòng các thay đổi SDK trong tương lai liên quan đến subtasks.

## Thực hành

`code/main.py` triển khai một task store durable (lưu trên filesystem) và một tool `generate_report` chạy trong một background thread. Client gọi tool, nhận ngay một task id, poll `tasks/status` trong lúc worker cập nhật progress, và fetch `tasks/result` khi xong. Cancellation hoạt động; crash recovery được mô phỏng bằng cách kill worker thread rồi reload lại state.

Những điểm cần chú ý:

- Task state JSON được persist vào `/tmp/lesson-13-tasks/<id>.json`.
- Worker thread cập nhật field `progress`; khi poll sẽ thấy nó tăng dần.
- Cancellation từ phía client sẽ set một event; worker kiểm tra và thoát sớm.
- Việc reload state sau khi "crash" đánh dấu task đang chạy dở thành `failed` với `CRASH_RECOVERY`.

## Sản phẩm bàn giao

Bài học này tạo ra `outputs/skill-task-store-designer.md`. Với một tool chạy lâu (research, build, export), skill này sẽ thiết kế task store (hình dạng state, ttl, durability), chọn đúng flag taskSupport, và phác thảo các progress notifications.

## Bài tập

1. Chạy `code/main.py`. Khởi động một task `generate_report`, poll status, rồi fetch kết quả.

2. Thêm một lệnh gọi `tasks/cancel` giữa lúc đang chạy. Xác nhận worker tuân theo và state chuyển thành `cancelled`.

3. Mô phỏng crash recovery: kill worker thread, restart loader, và quan sát chế độ lỗi `CRASH_RECOVERY`.

4. Mở rộng store sang SQLite. Lợi ích về durability vẫn giữ nguyên; các tùy chọn query sẽ mở rộng thêm (liệt kê tất cả task từ session X).

5. Đọc bài viết về roadmap MCP cho năm 2026. Xác định vấn đề còn tồn đọng nào liên quan đến Tasks có khả năng ảnh hưởng nhất đến thiết kế SDK API trong năm tới.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Task | "Long-running tool call" | Request được augment với `_meta.task` để thực thi bất đồng bộ (async) |
| SEP-1686 | "Tasks spec" | Spec Evolution Proposal đã bổ sung Tasks vào ngày 2025-11-25 |
| `_meta.task` | "Task envelope" | Metadata theo từng request chứa id, state, ttl |
| taskSupport | "Tool flag" | `forbidden` / `optional` / `required` cho từng tool |
| `tasks/status` | "Poll method" | Lấy trạng thái hiện tại và progress hint (nếu có) |
| `tasks/result` | "Fetch result" | Trả về payload đã hoàn thành hoặc 404 nếu chưa xong |
| `tasks/cancel` | "Stop it" | Request hủy có tính idempotent |
| ttl | "Retention budget" | Số mili-giây server cam kết giữ lại task state |
| `notifications/tasks/updated` | "State push" | Sự kiện thay đổi trạng thái do server chủ động gửi |
| Durable store | "Crash-safe state" | Lớp lưu trữ Filesystem / SQLite / Redis |

## Đọc thêm

- [MCP, GitHub SEP-1686 issue](https://github.com/modelcontextprotocol/modelcontextprotocol/issues/1686), đề xuất gốc và toàn bộ thảo luận
- [WorkOS, MCP async tasks for AI agent workflows](https://workos.com/blog/mcp-async-tasks-ai-agent-workflows), phân tích thiết kế kèm lý do
- [DeepWiki, MCP task system and async operations](https://deepwiki.com/modelcontextprotocol/modelcontextprotocol/2.7-task-system-and-async-operations), cơ chế hoạt động và state machine
- [FastMCP, Tasks](https://gofastmcp.com/servers/tasks), các pattern triển khai task ở cấp SDK
- [MCP blog, 2026 roadmap](https://blog.modelcontextprotocol.io/posts/2026-mcp-roadmap/), các vấn đề còn tồn đọng và ưu tiên năm 2026 bao gồm cả subtasks
