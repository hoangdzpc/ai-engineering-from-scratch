# Checkpoints và Rollback

> Mọi graph-state transition đều được persist. Khi một worker crash, lease của nó hết hạn và một worker khác sẽ tiếp quản từ checkpoint mới nhất. Cloudflare Durable Objects giữ state qua nhiều giờ hoặc nhiều tuần. Propose-then-commit (Lesson 15) định nghĩa một rollback plan cho từng action. Post-action verification khép kín vòng lặp đó. EU AI Act Article 14 bắt buộc phải có effective human oversight đối với các hệ thống rủi ro cao, trên thực tế điều này có nghĩa là checkpoint phải query được, rollback phải được diễn tập, và audit trail phải sống sót qua một lần deploy. Failure mode gay gắt nhất: không có idempotency key và precondition check, một lần retry sau một lỗi tạm thời có thể khiến một action đã được duyệt thực thi hai lần. Post-action verification chính là thứ bắt được lỗi đó.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, state machine cho checkpoint và rollback)
**Điều kiện tiên quyết:** Phase 15 · 12 (Durable execution), Phase 15 · 15 (Propose-then-commit)
**Thời gian:** ~60 phút

## Vấn Đề

Durable execution (Lesson 12) giúp một agent bị crash có thể resume được. Propose-then-commit (Lesson 15) giúp một action đã được duyệt có thể audit được. Lesson này nối hai mảnh đó lại: điều gì xảy ra khi một action đã được duyệt thực thi dở dang, crash, rồi resume? Rollback chạy vào lúc nào, và chạy trên state nào?

Các hệ thống thực tế nối dây theo những cách khác nhau:

- **LangGraph** checkpoint mọi graph-state transition vào PostgreSQL. Khi worker crash, lease được giải phóng và một worker khác resume từ checkpoint mới nhất. Workflow tạm dừng tại `interrupt()`, và bản thân điểm dừng này cũng được persist.
- **Cloudflare Durable Objects** giữ state theo từng key qua nhiều giờ hoặc nhiều tuần. Computation được đặt cùng chỗ (co-located) với storage cho action đã được duyệt.
- **Microsoft Agent Framework** phơi bày các primitive `Checkpoint` trong workflow API; replay cộng với idempotency xử lý việc retry.

Trong mọi trường hợp, tổ hợp thực sự hiệu quả là: idempotency key (ngăn double-execute) + precondition check (state vẫn còn giống lúc chúng ta duyệt) + post-action verify (side effect thực sự đã xảy ra) + rollback khi verify thất bại.

## Khái Niệm

### Mọi transition đều được persist

Một graph-state transition là bất kỳ bước nào đưa workflow từ một named state sang một named state khác. Cách triển khai ngây thơ chỉ persist tại một số commit point cụ thể; cách triển khai production persist mọi transition. Chi phí (thêm vài lần ghi) là nhỏ so với lợi ích về độ tin cậy (replay có thể "hạ cánh" ở bất kỳ đâu, lease recovery chính xác).

### Lease recovery

Khi một worker crash, workflow không bị mất; lease (một claim ngắn hạn xác nhận worker này đang thực thi run này) đơn giản là hết hạn. Một worker khác sẽ tiếp quản từ checkpoint mới nhất và resume. Cơ chế lease chính là thứ giúp các hệ thống production sống sót qua rolling deploy mà không mất công việc đang dang dở (in-flight).

### Idempotency cộng với precondition

Chỉ dùng idempotency thôi thì chưa đủ. Hãy xét: một workflow được duyệt để "chuyển $100 từ A sang B khi balance > $1000." Workflow được commit, crash giữa chừng, rồi resume. Nếu chỉ kiểm tra idempotency key, và việc thực thi được resume, thì lệnh chuyển tiền chạy đúng một lần (đúng). Nhưng hãy xét trường hợp giữa lúc crash và lúc resume, balance của A giảm xuống còn $500 do một workflow khác. Idempotency check vẫn pass; nhưng precondition thì không. Không có precondition check, chúng ta sẽ vô tình cho phép overdraft.

Mọi action có hệ quả (consequential action) đều cần cả hai:

- **Idempotency key**: ngăn double-execute.
- **Precondition check**: xác nhận state vẫn còn nhất quán với những gì đã được duyệt.

### Post-action verification

"Tool trả về 200" không phải là verification. Verification thực sự phải đọc lại target state và xác nhận side effect thực sự đã xảy ra. Một số pattern:

- Cập nhật database: `UPDATE ... RETURNING *` rồi assert dòng trả về khớp với intended state.
- Gửi email: kiểm tra thư mục sent để tìm message ID sau khi gửi.
- Ghi file: đọc lại file và hash nó.
- Gọi API: thực hiện `GET` tiếp theo trên resource mục tiêu.

Nếu verify thất bại, workflow đang ở trong một known-bad state. Rollback sẽ được kích hoạt.

### Rollback plan

Mọi action có hệ quả trong propose-then-commit (Lesson 15) đều mang theo một rollback plan. Các loại:

- **In-band rollback**: đảo ngược side effect trực tiếp (`DELETE` sau `INSERT`, gửi email đính chính sau khi đã gửi email gốc).
- **Compensating transaction**: một action mới trung hòa action gốc (pattern SAGA chuẩn).
- **Out-of-band rollback**: cảnh báo con người, tạm dừng workflow, để lại bad state cho việc điều tra.

Rollback dạng no-op ("chúng ta không thể undo cái này") phải được nêu rõ trong proposal. Những action không có rollback đòi hỏi HITL chặt chẽ hơn tại thời điểm commit (xem challenge-and-response ở Lesson 15).

### Cách hiểu vận hành của EU AI Act Article 14

Article 14 yêu cầu "effective human oversight" đối với các hệ thống rủi ro cao. Về mặt vận hành, người triển khai hiểu điều này là:

- Checkpoint phải query được bởi một auditor.
- Rollback phải được diễn tập (test end-to-end ít nhất một lần).
- Audit trail phải sống sót qua một lần deploy (checkpoint backend không phải là ephemeral).
- Các lần verification thất bại phải được cảnh báo (alert), không chỉ log âm thầm.

Một workflow crash giữa lúc commit, resume, rồi hoàn tất side effect mà không đi qua một pathway verify + rollback thì không vượt qua được bài kiểm tra Article 14.

### Failure mode gay gắt nhất: double-execute

Sự cố production phổ biến nhất trong lĩnh vực này:

1. Action được duyệt, idempotency key k.
2. Commit bắt đầu, thực thi, trả về 200.
3. Workflow crash trước khi persist trạng thái "committed".
4. Workflow resume; thấy trạng thái "approved but not committed"; thực thi lại.
5. Side effect bắn ra hai lần.

Cách giảm thiểu: persist một "in-flight" intent trước khi thực thi, thực thi với idempotency key, rồi chỉ đánh dấu "committed" sau khi post-action verification thành công. Nếu action đã bắn ra nhưng việc ghi status thất bại, ta biết cần verify và (nếu cần) bắn lại. Nếu việc ghi status thành công nhưng action thất bại, ta verify rồi bắn đúng một lần thông qua recovery path.

## Thực Hành

`code/main.py` triển khai một workflow có checkpoint với idempotency, precondition, verify, và rollback. Driver mô phỏng bốn kịch bản: chạy sạch (clean run), retry sau crash (idempotency bắt được), precondition thất bại (workflow abort mà không bắn action), verify thất bại (rollback kích hoạt).

## Triển Khai

`outputs/skill-rollback-rehearsal.md` thiết kế một bài test rollback-rehearsal cho một workflow được đề xuất, và audit checkpoint backend về khả năng persist audit trail.

## Bài Tập

1. Chạy `code/main.py`. Xác nhận bốn kịch bản. Đối với trường hợp crash-during-commit, xác nhận action chỉ bắn ra đúng một lần qua các lần retry.

2. Sửa pattern "đánh dấu done trước, rồi mới làm" thành ghi status sau khi action đã chạy. Chạy lại kịch bản crash. Đo xem có bao nhiêu action bị trùng lặp bắn ra.

3. Thiết kế một rollback plan cho một action production cụ thể (ví dụ: "post vào một Slack channel"). Phân loại nó là in-band, compensating, hay out-of-band. Giải thích lý do lựa chọn.

4. Chọn một workflow bạn đã biết. Xác định mọi state transition. Đánh dấu mỗi transition với một yêu cầu durability (persist / không persist). Đếm xem có bao nhiêu transition hiện tại bạn chưa persist.

5. Test rehearsed-rollback: thiết kế một bài test end-to-end chạy một workflow thật, làm nó crash, và xác nhận rollback path có kích hoạt. Bài test đó assert những gì?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|---|---|---|
| Checkpoint | "Điểm lưu" | Mọi graph-state transition đều được persist vào một durable store |
| Lease | "Claim của worker" | Claim ngắn hạn xác nhận một worker đang thực thi một run; hết hạn khi crash |
| Precondition | "Cổng kiểm tra state" | Assertion rằng state vẫn còn nhất quán với action đã được duyệt |
| Post-action verify | "Kiểm tra đọc lại" | Xác nhận side effect thực sự đã xảy ra trong hệ thống mục tiêu |
| In-band rollback | "Undo trực tiếp" | Đảo ngược side effect bằng thao tác nghịch đảo |
| Compensating transaction | "Undo kiểu SAGA" | Một action mới trung hòa action gốc |
| Mark-as-done-first | "Thứ tự ghi status" | Persist trạng thái committed trước khi trả về từ commit |
| Article 14 | "Human oversight của EU AI Act" | Về vận hành: checkpoint query được, rollback được diễn tập, audit trail có thể kiểm chứng |

## Đọc Thêm

- [Microsoft Agent Framework, Checkpointing và HITL](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop), các primitive checkpoint và lease recovery.
- [Cloudflare Agents, Human in the loop](https://developers.cloudflare.com/agents/concepts/human-in-the-loop/), Durable Objects như một state substrate.
- [EU AI Act, Article 14: Human oversight](https://artificialintelligenceact.eu/article/14/), nền tảng pháp lý.
- [Anthropic, Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy), khung đánh giá độ tin cậy cho các workflow dài hạn.
- [Anthropic, Claude Code Agent SDK: agent loop](https://code.claude.com/docs/en/agent-sdk/agent-loop), hình dạng workflow cho Claude Code Routines.
