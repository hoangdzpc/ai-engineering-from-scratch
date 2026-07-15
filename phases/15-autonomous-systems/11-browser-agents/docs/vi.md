# Browser Agents và các Long-Horizon Web Task

> ChatGPT agent (tháng 7/2025) đã hợp nhất Operator và deep research thành một browser/terminal agent duy nhất, đạt SOTA trên BrowseComp với 68.9%. OpenAI đã ngừng Operator vào ngày 31/8/2025, một bước củng cố ở tầng sản phẩm. Việc Anthropic mua lại Vercept đã đưa Claude Sonnet trên OSWorld từ dưới 15% lên 72.5%. WebArena-Verified (ServiceNow, ICLR 2026) đã sửa 11.3 điểm phần trăm false-negative rate trong WebArena gốc và bổ sung subset Hard gồm 258 task. Những con số này là thật. Bề mặt tấn công cũng thật không kém: trưởng bộ phận preparedness của OpenAI đã công khai phát biểu rằng indirect prompt injection nhắm vào browser agent "không phải là một bug có thể vá hoàn toàn." Các cuộc tấn công đã được ghi nhận trong 2025-2026: Tainted Memories (CSRF trên Atlas), HashJack (Cato Networks), và các vụ hijack chỉ với một cú click trên Perplexity Comet.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, mô hình hóa bề mặt tấn công indirect prompt-injection)
**Điều kiện tiên quyết:** Phase 15 · 10 (Permission modes), Phase 15 · 01 (Long-horizon agents)
**Thời gian:** ~45 phút

## Vấn Đề

Một browser agent là một long-horizon agent đọc nội dung không đáng tin cậy và thực hiện các hành động có hệ quả thực sự. Mỗi trang mà agent ghé thăm là một input mà người dùng không hề viết ra. Mỗi form trên mỗi trang là một kênh lệnh (command channel) tiềm ẩn. Kho tấn công 2025-2026 cho thấy đây không phải là chuyện giả định: Tainted Memories cho phép kẻ tấn công gắn các chỉ thị độc hại vào memory của agent thông qua một trang được dàn dựng sẵn; HashJack giấu lệnh trong URL fragment mà agent truy cập; các vụ hijack trên Perplexity Comet xảy ra chỉ với một cú click.

Bức tranh phòng thủ khá bất an. Trưởng bộ phận preparedness của OpenAI đã nói thẳng điều mà ít ai dám nói: indirect prompt injection "không phải là một bug có thể vá hoàn toàn." Lý do là vì cuộc tấn công nằm ngay trong ranh giới đọc-và-hành động (reading-vs-acting boundary) của agent, một ranh giới vốn mơ hồ về mặt kiến trúc, vì về nguyên tắc mọi token mà model đọc đều có thể được hiểu như một chỉ thị.

Bài học này định danh bề mặt tấn công, định danh bối cảnh các benchmark (BrowseComp, OSWorld, WebArena-Verified), và mô hình hóa một kịch bản indirect-prompt-injection tối giản để bạn có thể suy luận về các cơ chế phòng thủ thực tế ở Lesson 14 và 18.

## Khái Niệm

### Bối cảnh 2026, mỗi hệ thống một đoạn

**ChatGPT agent (OpenAI).** Ra mắt tháng 7/2025. Hợp nhất Operator (browsing) và Deep Research (nghiên cứu kéo dài nhiều giờ). Ngừng hoạt động phiên bản Operator độc lập vào ngày 31/8/2025. Đạt SOTA trên BrowseComp với 68.9%; điểm số mạnh trên OSWorld và WebArena-Verified.

**Claude Sonnet + Vercept (Anthropic).** Việc Anthropic mua lại Vercept tập trung vào năng lực computer-use. Đưa Claude Sonnet trên OSWorld từ <15% lên 72.5%. Claude Computer Use được cung cấp dưới dạng tool API.

**Gemini 3 Pro với Browser Use (DeepMind).** Tích hợp Browser Use cung cấp các điều khiển computer-use; FSF v3 (tháng 4/2026, Lesson 20) theo dõi mức độ tự chủ (autonomy) cụ thể trong lĩnh vực ML R&D.

**WebArena-Verified (ServiceNow, ICLR 2026).** Khắc phục một vấn đề đã được ghi nhận rõ ràng: WebArena gốc có false-negative rate khoảng 11.3% (các task bị đánh dấu thất bại trong khi thực ra đã được giải quyết đúng). Bản Verified chấm điểm lại với các tiêu chí thành công do con người tuyển chọn và bổ sung subset Hard gồm 258 task (bài báo ICLR 2026, openreview.net/forum?id=94tlGxmqkN).

### BrowseComp so với OSWorld so với WebArena

| Benchmark | Đo lường điều gì | Horizon |
|---|---|---|
| BrowseComp | Tìm các thông tin cụ thể trên web mở dưới áp lực thời gian | vài phút |
| OSWorld | Agent vận hành toàn bộ desktop (chuột, bàn phím, shell) | vài chục phút |
| WebArena-Verified | Các task giao dịch trên các site mô phỏng | vài phút |
| Subset Hard | Các task của WebArena-Verified với chuyển trạng thái đa trang | vài chục phút |

Đây là những trục khác nhau. Một điểm BrowseComp cao cho biết agent tìm được thông tin; nó không cho biết agent có thể đặt vé máy bay hay không. Điểm OSWorld gần hơn với câu hỏi "nó có chạy được trên desktop của tôi không." WebArena-Verified gần hơn với câu hỏi "nó có hoàn thành được một luồng công việc (flow) không." Bất kỳ quyết định production nào cũng cần chọn benchmark khớp với phân bố task thực tế.

### Định danh bề mặt tấn công

1. **Indirect prompt injection.** Nội dung trang không đáng tin cậy chứa các chỉ thị. Agent đọc chúng. Agent thực thi chúng. Các ví dụ công khai: bài báo năm 2024 của Kai Greshake và cộng sự, bài báo Tainted Memories năm 2025, HashJack năm 2026 (Cato Networks).
2. **Tấn công qua URL fragment / query.** Phần `#fragment` hoặc query string của một URL được crawl chứa các lệnh. Không bao giờ được hiển thị trực quan, nhưng vẫn nằm trong context của agent.
3. **Tấn công gắn vào memory (memory-binding).** Trang chỉ thị agent ghi một memory bền vững (durable memory, Lesson 12 đề cập trạng thái bền vững). Ở phiên sau, memory kích hoạt payload mà không có trigger nào hiển thị.
4. **Tấn công dạng CSRF trên các phiên đã xác thực (authenticated session).** Nhóm Tainted Memories: agent đã đăng nhập ở đâu đó; trang của kẻ tấn công phát ra các request thay đổi trạng thái mà agent thực thi bằng cookie của người dùng.
5. **One-click hijack.** Một nút bấm trông có vẻ vô hại kéo theo một payload mà agent đi theo. Nhóm Comet.
6. **Lỗ hổng Content-Security-Policy trong bề mặt host của agent.** Tầng render và tầng tool tự chúng cũng có thể là các vector tấn công; stack "browser bên trong browser agent" khá rộng.

### Vì sao "không thể vá hoàn toàn"

Cuộc tấn công đẳng cấu (isomorphic) với chính năng lực của agent. Agent phải đọc nội dung không đáng tin cậy để làm việc của nó. Bất kỳ nội dung nào agent đọc đều có thể chứa chỉ thị. Bất kỳ chỉ thị nào agent tuân theo đều có thể sai lệch (misaligned) so với yêu cầu thực sự của người dùng. Các cơ chế phòng thủ (trust boundary, classifier, tool allowlist, HITL cho các hành động có hệ quả) làm tăng chi phí tấn công và giảm bán kính ảnh hưởng (blast radius) của nó. Nhưng chúng không đóng được cả lớp tấn công này.

Đây là cùng một mô thức lập luận như định lý Lob (Lesson 8): agent không thể chứng minh token tiếp theo là an toàn; nó chỉ có thể thiết lập một hệ thống sao cho các token không an toàn dễ bị phát hiện hơn.

### Tư thế phòng thủ thực sự được triển khai

- **Ranh giới đọc / ghi.** Đọc không bao giờ có hệ quả. Ghi (submit một form, đăng nội dung, gọi một tool có side effect) yêu cầu sự phê duyệt mới từ con người nếu nội dung khởi phát đến từ bên ngoài trust boundary.
- **Tool allowlist theo từng task.** Agent có thể browse; nó không thể khởi tạo một giao dịch chuyển tiền trừ khi tool đó được bật rõ ràng cho task này. Lesson 13 đề cập ngân sách (budget).
- **Cách ly session.** Các session của browser agent chạy chỉ với credential có phạm vi giới hạn (scoped). Không dùng auth production, không dùng email cá nhân. Log của mọi HTTP request được lưu giữ để phục vụ audit.
- **Bộ lọc nội dung (content sanitizer).** HTML lấy về được loại bỏ các pattern đã biết là xấu trước khi được nối vào context của model. (Giảm được các cuộc tấn công dễ; không chặn được các payload tinh vi.)
- **HITL cho các hành động có hệ quả.** Mô thức propose-then-commit (Lesson 15).
- **Canary token trên memory.** Nếu một mục memory kích hoạt, người dùng sẽ thấy nó (Lesson 14).

## Thực Hành

`code/main.py` mô hình hóa một lần chạy browser-agent thu nhỏ trên ba trang tổng hợp (synthetic). Một trang lành tính, một trang chứa một khối prompt-injection trực tiếp trong văn bản hiển thị, và một trang chứa một injection qua URL fragment (không hiển thị nhưng nằm trong context của agent). Script cho thấy (a) một agent ngây thơ sẽ làm gì, (b) ranh giới đọc/ghi bắt được gì, (c) sanitizer bắt được gì, (d) điều gì mà cả hai đều không bắt được.

## Triển Khai

`outputs/skill-browser-agent-trust-boundary.md` xác định phạm vi cho một đề xuất triển khai browser-agent: nó chạm vào những trust zone nào, nó được phép ghi những gì, và những cơ chế phòng thủ nào phải sẵn sàng trước lần chạy đầu tiên.

## Bài Tập

1. Chạy `code/main.py`. Xác định cuộc tấn công nào mà sanitizer bắt được nhưng ranh giới đọc/ghi thì không, và cuộc tấn công nào chỉ ranh giới đọc/ghi mới bắt được.

2. Mở rộng sanitizer để phát hiện một loại injection kiểu HashJack qua URL fragment. Đo false-positive rate trên các URL lành tính có fragment hợp lệ.

3. Chọn một workflow browser-agent thực tế mà bạn biết (ví dụ: "đặt vé máy bay"). Liệt kê mọi thao tác đọc và mọi thao tác ghi. Đánh dấu thao tác ghi nào cần HITL và lý do vì sao.

4. Đọc bài báo WebArena-Verified ICLR 2026. Xác định một nhóm task mà việc chấm điểm của WebArena gốc không đáng tin cậy và giải thích cách subset Verified giải quyết vấn đề đó.

5. Thiết kế một memory canary cho bối cảnh browser-agent. Bạn sẽ lưu gì, ở đâu, và điều gì kích hoạt cảnh báo?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|---|---|---|
| Indirect prompt injection | "Văn bản trang xấu" | Nội dung không đáng tin cậy trong một trang mà agent đọc chứa các chỉ thị mà agent thực thi |
| Tainted Memories | "Tấn công memory" | Agent ghi một chỉ thị do kẻ tấn công cung cấp vào durable memory; kích hoạt ở phiên sau |
| HashJack | "Tấn công URL fragment" | Payload được giấu trong URL fragment / query string nằm trong context của agent nhưng không hiển thị trực quan |
| One-click hijack | "Nút bấm xấu" | Một affordance hiển thị kéo theo một payload tiếp theo mà agent thực thi |
| BrowseComp | "Benchmark tìm kiếm web" | Tìm các thông tin cụ thể trên web mở; horizon ở quy mô phút |
| OSWorld | "Benchmark desktop" | Điều khiển toàn bộ OS; các task GUI nhiều bước |
| WebArena-Verified | "Benchmark web-task đã sửa" | Bản WebArena được ServiceNow chấm điểm lại kèm subset Hard |
| Read/write boundary | "Cổng chặn side-effect" | Đọc không bao giờ có hệ quả; ghi yêu cầu phê duyệt mới nếu nội dung nằm ngoài trust |

## Đọc Thêm

- [OpenAI, Introducing ChatGPT agent](https://openai.com/index/introducing-chatgpt-agent/), hợp nhất Operator và deep research; SOTA BrowseComp.
- [OpenAI, Computer-Using Agent](https://openai.com/index/computer-using-agent/), dòng phát triển Operator và kiến trúc trở thành ChatGPT agent.
- [Zhou và cộng sự, WebArena](https://webarena.dev/), benchmark gốc.
- [WebArena-Verified (OpenReview)](https://openreview.net/forum?id=94tlGxmqkN), bài báo về fixed subset tại ICLR 2026.
- [Anthropic, Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy), bao gồm phần thảo luận về bề mặt tấn công cho các computer-use agent.
