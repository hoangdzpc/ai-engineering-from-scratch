# Human-in-the-Loop: Propose-Then-Commit

> Đồng thuận năm 2026 về HITL rất cụ thể. Nó không phải là "agent hỏi, user click Approve." Đó là propose-then-commit: hành động được đề xuất sẽ được lưu bền vững (persisted) vào một durable store kèm idempotency key; được hiển thị cho reviewer cùng với intent, data lineage, các permission bị chạm tới, blast radius, và một rollback plan; chỉ được commit sau khi có xác nhận tích cực (positive acknowledgement); và được verify sau khi thực thi để xác nhận side effect thực sự đã xảy ra. `interrupt()` của LangGraph kết hợp với PostgreSQL checkpointing, `RequestInfoEvent` của Microsoft Agent Framework, và `waitForApproval()` của Cloudflare đều triển khai cùng một hình dạng (shape) như vậy. Failure mode kinh điển là rubber-stamp approval: nút "Approve?" được click mà không có review thực sự. Biện pháp giảm thiểu (mitigation) đã được ghi nhận là challenge-and-response với một checklist tường minh.

**Loại:** Learn
**Ngôn ngữ:** Python (stdlib, propose-then-commit state machine kèm idempotency)
**Kiến thức cần có trước:** Phase 15 · 12 (Durable execution), Phase 15 · 14 (Tripwires)
**Thời gian:** ~60 phút

## Vấn Đề

Một agent thực hiện một hành động. Người dùng phải quyết định: approve hay không. Nếu quyết định được đưa ra tức thì, thì đó gần như không phải là một review. Nếu quyết định có cấu trúc (structured), nó sẽ chậm nhưng đáng tin cậy. Câu hỏi kỹ thuật ở đây là làm sao để khiến một structured review trở thành con đường ít trở ngại nhất (path of least resistance).

Pattern HITL của thời kỳ 2023 là một synchronous prompt: "Agent muốn gửi email cho X với nội dung Y, approve?" Người dùng click Approve. Mọi người cảm thấy hệ thống an toàn. Trên thực tế, bề mặt này bị rubber-stamp rất nhiều: người dùng approve rất nhanh, các approval gần như không dự đoán được điều gì, và khi agent làm sai, audit trail cho thấy một chuỗi dài các approval mà người dùng không thể nhớ nổi.

Pattern của năm 2026, propose-then-commit, chuyển HITL sang một nền tảng bền vững (durable substrate), đính kèm metadata có cấu trúc, và yêu cầu một commit tích cực. Mọi managed agent SDK đều có một phiên bản của nó: `interrupt()` của LangGraph, `RequestInfoEvent` của Microsoft Agent Framework, `waitForApproval()` của Cloudflare. Tên API khác nhau, nhưng hình dạng (shape) thì không.

## Khái Niệm

### State machine của propose-then-commit

1. **Propose.** Agent tạo ra một hành động được đề xuất. Hành động này được lưu vào một durable store (PostgreSQL, Redis, Durable Object). Bao gồm:
   - intent (tại sao agent làm việc này)
   - data lineage (nguồn dữ liệu nào dẫn tới đề xuất này)
   - permissions touched (những scope / file / endpoint nào bị chạm tới)
   - blast radius (trường hợp xấu nhất là gì)
   - rollback plan (nếu đã commit, làm sao để hoàn tác)
   - idempotency key (duy nhất cho mỗi đề xuất; gửi lại vẫn trả về cùng một record)
2. **Surface.** Reviewer nhìn thấy đề xuất cùng toàn bộ metadata. Reviewer là một con người (không phải chính agent tự review lại chính mình).
3. **Commit.** Có xác nhận tích cực. Hành động được thực thi.
4. **Verify.** Sau khi thực thi, side effect được đọc lại và xác nhận. Nếu bước verify thất bại, hệ thống đang ở một trạng thái xấu đã biết (known bad state) và cơ chế alerting sẽ được kích hoạt.

### Idempotency key

Nếu không có idempotency key, một retry sau một lỗi thoáng qua (transient failure) có thể khiến một hành động đã được approve bị thực thi hai lần (double-execute). Ví dụ cụ thể: người dùng approve "chuyển $100 từ A sang B." Mạng chập chờn. Workflow retry. Người dùng chỉ approve một lần nhưng giao dịch chuyển tiền lại được thực thi hai lần. Idempotency key gắn approval với một side effect duy nhất, không trùng lặp; lần thực thi thứ hai sẽ chỉ là một no-op.

Đây chính là pattern idempotency mà Stripe và AWS API sử dụng. Việc tái sử dụng nó cho các approval của agent được nêu rõ ràng trong tài liệu của Microsoft Agent Framework.

### Durability: tại sao approval phải tồn tại lâu hơn cả process

Phòng chờ approval là một phần state mà agent không sở hữu. Workflow đang bị tạm dừng (Bài 12). Khi approval đến, workflow sẽ tiếp tục (resume) từ đúng điểm đó. Đây chính là lý do LangGraph kết hợp `interrupt()` với PostgreSQL checkpointing chứ không chỉ dùng in-memory state, để một approval đến sau hai ngày vẫn thấy workflow còn nguyên vẹn.

### Rubber-stamp approval và biện pháp giảm thiểu bằng challenge-and-response

UI mặc định cho HITL (các nút "Approve" / "Reject") tạo ra những approval nhanh chóng nhưng không có review thực sự. Biện pháp giảm thiểu đã được ghi nhận: một checklist challenge-and-response yêu cầu câu trả lời tích cực cho các câu hỏi cụ thể trước khi nút Approve được kích hoạt. Hình dạng cụ thể:

- "Bạn có hiểu resource nào bị chạm tới không? [ ]"
- "Bạn đã xác minh blast radius là chấp nhận được chưa? [ ]"
- "Bạn có rollback plan nếu việc này thất bại không? [ ]"

Đây không phải là thủ tục hành chính vì bản thân nó, mà là một forcing function. Reviewer không thể tick vào các ô đó thì hoặc phải hỏi thêm để làm rõ (escalation), hoặc từ chối (safe default). Nghiên cứu về agent-safety của Anthropic trích dẫn tường minh checklist-driven HITL như một biện pháp giảm thiểu cho các pattern rubber-stamp approval.

### Thế nào là "có hệ quả" (consequential)

Không phải mọi hành động đều cần propose-then-commit. Hướng dẫn năm 2026:

- **Hành động có hệ quả (consequential)** (luôn cần HITL): các ghi (write) không thể hoàn tác, giao dịch tài chính, giao tiếp ra bên ngoài (outbound communication), thay đổi database production, các thao tác hệ thống file mang tính phá hủy.
- **Hành động có thể hoàn tác (reversible)** (đôi khi cần HITL): chỉnh sửa file cục bộ, thay đổi trên staging-env, các ghi (write) có thể hoàn tác với rollback rõ ràng.
- **Các đọc và kiểm tra (reads and inspections)** (không bao giờ cần HITL): đọc một file, liệt kê resource, gọi một API chỉ đọc (read-only).

### Verification sau hành động

"Commit đã chạy" không giống với "side effect đã xảy ra." Các tình huống network-partition và race condition có thể tạo ra một workflow tưởng rằng đã thành công trong khi backend không hề lưu (persist) dữ liệu. Bước verify sẽ đọc lại resource đích sau khi commit để xác nhận. Đây chính là pattern giống như database transaction dùng mệnh đề `RETURNING`, hoặc `GetObject` sau `PutObject` của AWS.

### EU AI Act Điều 14

Điều 14 quy định phải có sự giám sát của con người (human oversight) hiệu quả đối với các hệ thống AI rủi ro cao trong EU. "Hiệu quả" ở đây không mang tính hình thức. Ngôn ngữ quy định (regulatory language) loại trừ rõ ràng các pattern rubber-stamp. Propose-then-commit kết hợp với challenge-and-response là hình dạng có thể vượt qua sự soi xét của Điều 14, theo tài liệu tuân thủ (compliance docs) của Microsoft Agent Governance Toolkit.

## Thực Hành

`code/main.py` triển khai một state machine propose-then-commit bằng Python stdlib. Durable store là một file JSON. Idempotency key là một hash của (thread_id, action_signature). Driver mô phỏng ba trường hợp: một luồng approval sạch sẽ (clean approval flow), một retry sau lỗi thoáng qua (transient failure, không được phép double-execute), và so sánh giữa một luồng rubber-stamp mặc định với một luồng challenge-and-response.

## Bàn Giao

`outputs/skill-hitl-design.md` review một HITL workflow được đề xuất theo hình dạng propose-then-commit và gắn cờ (flag) những metadata, idempotency, verification, hoặc lớp challenge-and-response nào còn thiếu.

## Bài Tập

1. Chạy `code/main.py`. Xác nhận rằng việc retry một đề xuất đã được approve sẽ dùng lại durable record và không thực thi lại (re-execute). Bây giờ hãy đổi idempotency key để bao gồm cả timestamp, và cho thấy việc retry sẽ khiến hành động bị thực thi hai lần (double-execute).

2. Mở rộng proposal record với một trường `rollback`. Mô phỏng một lần thực thi mà bước verify thất bại. Cho thấy rollback được kích hoạt tự động.

3. Đọc tài liệu về `RequestInfoEvent` của Microsoft Agent Framework. Xác định một trường metadata mà API này có nhưng toy engine của chúng ta còn thiếu. Thêm nó vào và giải thích nó bảo vệ chống lại điều gì.

4. Thiết kế một checklist challenge-and-response cho một hành động cụ thể (ví dụ: "đăng bài lên một tài khoản Twitter công khai"). Reviewer phải trả lời ba câu hỏi nào? Vì sao lại là ba câu hỏi đó?

5. Chọn một trường hợp mà một prompt "Approve?" đồng bộ (synchronous) là đủ (không cần durable store). Giải thích vì sao, và gọi tên nhóm rủi ro (risk class) mà bạn đang chấp nhận.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|---|---|---|
| Propose-then-commit | "Approval hai giai đoạn" | Proposal được lưu bền vững + commit tích cực + verify |
| Idempotency key | "Token an toàn khi retry" | Duy nhất cho mỗi proposal; lần thực thi thứ hai là no-op |
| Data lineage | "Nó đến từ đâu" | Nội dung nguồn cụ thể đã dẫn tới đề xuất này |
| Blast radius | "Trường hợp xấu nhất" | Phạm vi ảnh hưởng nếu hành động đi sai hướng |
| Rubber-stamp | "Approve nhanh" | "Approve" được click mà không có review thực sự |
| Challenge-and-response | "Checklist ép buộc" | Reviewer phải xác nhận tích cực cho các câu hỏi cụ thể |
| RequestInfoEvent | "Primitive của MS Agent Framework" | Yêu cầu HITL bền vững kèm metadata có cấu trúc |
| `interrupt()` / `waitForApproval()` | "Các primitive của framework" | Phiên bản tương đương của LangGraph / Cloudflare cho cùng một hình dạng |

## Đọc Thêm

- [Microsoft Agent Framework, Human in the loop](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop), `RequestInfoEvent`, các approval bền vững.
- [Cloudflare Agents, Human in the loop](https://developers.cloudflare.com/agents/concepts/human-in-the-loop/), `waitForApproval()` và Durable Objects.
- [Anthropic, Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy), HITL như một biện pháp giảm thiểu rủi ro dài hạn (long-horizon risk).
- [EU AI Act, Điều 14: Human oversight](https://artificialintelligenceact.eu/article/14/), nền tảng quy định cho các hệ thống rủi ro cao.
- [Anthropic, Claude's Constitution (tháng 1, 2026)](https://www.anthropic.com/news/claudes-constitution), khung tư duy hiến định (constitutional framing) xoay quanh sự giám sát (oversight).
