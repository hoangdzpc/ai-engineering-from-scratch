# Long-Running Background Agents: Durable Execution

> Các agent chạy dài hạn (long-horizon) trong production không chạy theo kiểu `while True`. Mỗi lệnh gọi LLM trở thành một activity có checkpoint, retry, và replay. Tích hợp Temporal với OpenAI Agents SDK đã GA (general availability) vào tháng 3 năm 2026. Claude Code Routines (của Anthropic) chạy các lệnh gọi Claude Code theo lịch mà không cần một process cục bộ tồn tại liên tục. Các session tạm dừng khi cần input từ con người, sống sót qua các lần deploy, và tiếp tục từ checkpoint mới nhất được đánh dấu bằng `thread_id`. Đằng sau lớp vỏ tiện dụng mới này là một pattern cũ, workflow orchestration, cộng thêm một yếu tố mới: các lệnh gọi LLM đóng vai trò activity không xác định (non-deterministic), phải được replay một cách xác định (deterministic) khi phục hồi.

**Type:** Learn
**Languages:** Python (stdlib, một state machine durable-execution tối giản)
**Prerequisites:** Phase 15 · 10 (Permission modes), Phase 15 · 01 (Long-horizon agents)
**Time:** ~60 phút

## The Problem

Hãy hình dung một agent chạy trong bốn giờ. Nó gọi ba tool, hỏi ý kiến người dùng hai lần, và thực hiện bốn mươi lệnh gọi LLM. Giữa chừng, máy chủ mà nó đang chạy bị khởi động lại. Chuyện gì xảy ra?

- Với một vòng lặp `while True` thô sơ: mọi thứ mất sạch. Lần chạy khởi động lại từ đầu. Ba lệnh gọi tool (với các side effect thật) được thực thi lại. Người dùng bị hỏi lại những thứ họ đã duyệt rồi. Bốn mươi lệnh gọi LLM bị tính phí lại.
- Với durable execution: lần chạy tiếp tục từ checkpoint gần nhất. Các activity đã hoàn thành không bị thực thi lại, kết quả của chúng được replay từ event log bền vững (durable log). Người dùng không phải duyệt lại những thứ đã duyệt. Các lệnh gọi LLM đã thực hiện không bị tính phí lại.

Đây chính là pattern mà các workflow engine đã triển khai từ cả chục năm nay (Temporal, Cadence, Cherami của Uber). Điều mới ở đây là các lệnh gọi LLM giờ trở thành một dạng activity, không xác định, đắt đỏ, có side effect, và chúng khớp với pattern này một cách rất tự nhiên.

Chủ đề xuyên suốt bài học: độ tin cậy của agent chạy dài hạn suy giảm theo thời gian (METR quan sát thấy "35-minute degradation", tỷ lệ thành công giảm gần như theo hàm bậc hai (quadratically) khi kéo dài thời lượng tác vụ). Durable execution cho phép các lần chạy dài hơn mức mà độ tin cậy thực tế hỗ trợ, đây là một cách thất bại an toàn nếu thiết kế đúng, và không an toàn nếu thiết kế sai.

## The Concept

### Activities, workflows, và replay

- **Workflow**: mã điều phối (orchestration code) có tính xác định (deterministic). Định nghĩa trình tự các activity, các nhánh rẽ, các điểm chờ. Phải xác định để có thể được replay lại từ event log mà không có sự phân kỳ (divergence) bất ngờ.
- **Activity**: một đơn vị công việc không xác định, có khả năng thất bại. Ví dụ: lệnh gọi LLM, lệnh gọi tool, ghi file, request HTTP. Mỗi activity được ghi log cùng với input, và (khi hoàn tất) output của nó.
- **Event log**: kho lưu trữ bền vững (durable backing store). Mọi lần bắt đầu, hoàn thành, thất bại, retry của activity, và mọi quyết định của workflow đều được ghi lại.
- **Replay**: khi phục hồi, mã workflow chạy lại từ đầu; mọi activity đã hoàn thành trước đó sẽ trả về kết quả đã ghi log mà không thực thi lại. Chỉ những activity chưa hoàn thành mới thực sự được chạy.

Đây cùng một hình dạng như React re-render dựa trên virtual DOM, hay Git dựng lại working tree từ các commit. Tính xác định (determinism) trong orchestrator chính là thứ khiến durability trở nên rẻ.

### Vì sao lệnh gọi LLM khớp với pattern này

Lệnh gọi LLM có các đặc điểm:
- Không xác định (temperature > 0; ngay cả temperature 0 cũng trôi dạt giữa các phiên bản model).
- Đắt đỏ (cả về tiền lẫn độ trễ).
- Có khả năng thất bại (rate limit, timeout).
- Có side effect (nếu chúng gọi tool).

Đây đúng là hồ sơ (profile) của một activity. Bọc mỗi lệnh gọi LLM thành một activity mang lại cho bạn retry với exponential backoff, checkpoint qua các lần khởi động lại, và một trace có thể replay để debug.

### Checkpoint được đánh dấu bằng `thread_id`

LangGraph, Microsoft Agent Framework, Cloudflare Durable Objects, và Claude Code Routines đều hội tụ về cùng một hình dạng API: một `thread_id` (hoặc tương đương) định danh session; mỗi lần chuyển trạng thái được lưu vào một backend (mặc định PostgreSQL, SQLite cho dev, Redis cho cache); khi resume, hệ thống đọc checkpoint mới nhất.

Lựa chọn backend rất quan trọng:

- **PostgreSQL**: bền vững, truy vấn được, sống sót qua các lần deploy. Mặc định của LangGraph.
- **SQLite**: chỉ dùng cho local-dev; mất dữ liệu khi đổi host.
- **Redis**: nhanh nhưng chỉ tồn tại tạm thời (ephemeral) trừ khi cấu hình AOF/snapshot.
- **Cloudflare Durable Objects**: phân tán trong suốt (transparently distributed); được xác định phạm vi bằng một key duy nhất; tồn tại từ vài giờ đến vài tuần.

### Human-input như một trạng thái hạng nhất (first-class state)

Propose-then-commit (Lesson 15) đòi hỏi một trạng thái "đang chờ con người" bền vững (durable). Workflow tạm dừng, hàng đợi bên ngoài giữ request đang chờ, và một lần duyệt (approval) sẽ khiến workflow tiếp tục đúng từ điểm đó. Nếu không có durability, đây chỉ là cơ chế best-effort; có durability, một lần duyệt qua đêm có thể đến và workflow tiếp tục vào sáng hôm sau.

### 35-minute degradation

METR quan sát thấy mọi lớp agent được đo đều cho thấy độ tin cậy suy giảm sau khoảng ~35 phút hoạt động liên tục. Gấp đôi thời lượng tác vụ khiến tỷ lệ thất bại tăng gần gấp bốn lần. Durable execution không sửa được vấn đề này; nó chỉ cho phép bạn chạy lâu hơn mức mà hồ sơ độ tin cậy hỗ trợ. Pattern an toàn là kết hợp durability với các checkpoint yêu cầu HITL (human-in-the-loop) mới mỗi khi vào lại (re-entry), cùng với các budget kill switch (Lesson 13) giới hạn tổng compute bất kể thời gian thực (wall-clock time) trôi bao lâu.

### Khi nào durable execution là câu trả lời sai

- Các lần chạy ngắn hơn vài phút, không có input từ con người. Chi phí phụ trội (overhead) vượt quá lợi ích.
- Truy xuất thông tin chỉ đọc (read-only) hoàn toàn.
- Các tác vụ mà tính đúng đắn đòi hỏi phải hoàn thành trọn vẹn trong một context window (một số tác vụ reasoning; một số tác vụ sinh nội dung one-shot).

```figure
memory-consolidation
```

## Use It

`code/main.py` triển khai một engine durable-execution tối giản bằng Python stdlib. Nó hỗ trợ:

- Decorator `@activity` ghi log input và output vào một event log dạng JSON.
- Một hàm workflow sắp xếp trình tự các activity.
- Một hàm `run_or_replay(workflow, event_log)` replay lại các activity đã hoàn thành mà không thực thi lại chúng.

Driver mô phỏng một workflow gồm ba activity, bị crash giữa chừng, và cho thấy (a) một lần retry thô sơ thực thi lại toàn bộ so với (b) một lần replay chỉ chạy activity còn thiếu.

## Ship It

`outputs/skill-durable-execution-review.md` review một đề xuất triển khai agent chạy dài hạn để kiểm tra hình dạng durable-execution có đúng không: activity, tính xác định (determinism), backend checkpoint, trạng thái human-input, và chính sách HITL-on-resume.

## Exercises

1. Chạy `code/main.py`. Quan sát sự khác biệt về số lần thực thi activity giữa retry thô sơ và replay. Thay đổi điểm crash và cho thấy số lượng replay thay đổi tương ứng.

2. Chuyển đổi toy engine để sử dụng `thread_id` một cách tường minh. Mô phỏng hai session chạy đồng thời cùng chia sẻ engine và xác nhận event log của chúng không xung đột.

3. Chọn một activity trong toy engine. Đưa vào một yếu tố không xác định (một timestamp wall-clock bên trong một quyết định của workflow). Chứng minh sự phân kỳ (divergence) khi replay. Giải thích cách các engine thật xử lý vấn đề này (đăng ký side-effect, các API `Workflow.now()`).

4. Đọc bài viết "Runtime behind production deep agents" của LangChain. Liệt kê mọi trạng thái mà runtime lưu lại và nêu tên failure mode mà mỗi trạng thái đó khắc phục.

5. Thiết kế một chính sách checkpoint cho một tác vụ coding tự động kéo dài 6 giờ. Bạn checkpoint ở đâu? Resume-on-crash trông như thế nào? Điều gì đòi hỏi HITL mới?

## Key Terms

| Term | What people say | What it actually means |
|---|---|---|
| Workflow | "Kịch bản của agent" | Mã điều phối có tính xác định; replay được từ event log |
| Activity | "Một bước" | Đơn vị không xác định (lệnh gọi LLM, lệnh gọi tool); được ghi log trước và sau |
| Event log | "Kho lưu trữ nền" | Bản ghi bền vững của mọi lần chuyển trạng thái |
| Replay | "Resume" | Chạy lại workflow; các activity đã hoàn thành trả về kết quả đã ghi log mà không thực thi lại |
| Checkpoint | "Điểm lưu" | Trạng thái đã lưu, đánh dấu bằng thread_id; bản mới nhất thắng khi resume |
| thread_id | "Khóa session" | Định danh xác định phạm vi trạng thái bền vững |
| 35-minute degradation | "Suy giảm độ tin cậy" | METR: tỷ lệ thành công giảm gần như theo hàm bậc hai theo thời lượng tác vụ |
| Non-determinism | "Trôi dạt khi replay" | Wall clock, random, output của LLM; phải được đăng ký như một side effect |

## Further Reading

- [Anthropic, Claude Code Agent SDK: agent loop](https://code.claude.com/docs/en/agent-sdk/agent-loop), budget, turn, và ngữ nghĩa resume.
- [Microsoft, Agent Framework: human-in-the-loop and checkpointing](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop), hình dạng RequestInfoEvent.
- [LangChain, The Runtime Behind Production Deep Agents](https://www.langchain.com/conceptual-guides/runtime-behind-production-deep-agents), các yêu cầu runtime cụ thể.
- [OpenAI Agents SDK + Temporal integration (Trigger.dev announcement)](https://trigger.dev), hình dạng activity cho lệnh gọi LLM.
- [Anthropic, Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy), tham chiếu về 35-minute degradation.
