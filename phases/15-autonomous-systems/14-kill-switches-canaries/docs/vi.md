# Kill Switches, Circuit Breakers, và Canary Tokens

> Một kill switch là một biến boolean được giữ bên ngoài phạm vi chỉnh sửa của agent, có thể là một Redis key, một feature flag, hay một config đã ký, dùng để vô hiệu hóa toàn bộ agent. Một circuit breaker có độ chi tiết cao hơn: nó kích hoạt (trip) khi phát hiện một pattern cụ thể (năm lần gọi tool giống hệt nhau liên tiếp), tạm dừng đường đi (path) gây lỗi, và leo thang lên cho con người xử lý. Một canary token kế thừa từ kỹ thuật đánh lừa cổ điển (classical deception): đó là một credential giả hoặc một honeypot record mà agent không có lý do chính đáng nào để chạm vào, và việc truy cập vào nó sẽ kích hoạt cảnh báo. Các datapath dựa trên eBPF (ví dụ Cilium) có thể viết lại đường egress của một pod bị cách ly (quarantine) để chuyển hướng sang một honeypot pháp y (forensic honeypot) ngay ở tầng kernel; các benchmark công khai của Cilium báo cáo độ trễ P99 dưới mili giây cho datapath khi chịu tải (ngân sách thời gian lan truyền của bạn phụ thuộc vào cách một cập nhật policy đến được node, chứ không phải vào bản thân datapath). Các bộ phát hiện thống kê (EWMA, CUSUM) thích nghi với một baseline di động sẽ âm thầm chấp nhận sự trôi dạt (drift), vì vậy hãy xếp chồng chúng với các giới hạn hiến định (constitutional limits) cứng, không hề lay chuyển.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, mô phỏng ba detector: kill switch, circuit breaker, canary)
**Kiến thức nền:** Phase 15 · 13 (Cost governors), Phase 15 · 10 (Permission modes)
**Thời lượng:** ~60 phút

## Vấn đề

Cost governors (Bài 13) giới hạn số tiền agent có thể chi tiêu. Chúng không giới hạn những gì agent có thể làm trong phạm vi ngân sách đó. Một agent có giới hạn tốc độ chi tiêu (velocity limit) 50 đô la vẫn có thể đánh cắp (exfiltrate) một secret, đăng nhầm bài viết, hoặc xóa mất một resource, vì hành động gây hậu quả nghiêm trọng nhất thường lại là hành động rẻ nhất tính theo token.

Bài này trình bày ba detector nằm cạnh lớp cost:

1. **Kill switch**: nút tắt boolean nằm ngoài tầm với của agent.
2. **Circuit breaker**: bộ phát hiện pattern hành động, tạm dừng một path cụ thể.
3. **Canary token**: mồi nhử mà một agent không có lý do chính đáng để chạm vào sẽ tự lộ mình khi chạm vào nó.

Cả ba đều là kỹ thuật có từ trước LLM. Kỹ thuật đánh lừa cổ điển, circuit breaker giới hạn tốc độ, và feature-flag kill switch đã tồn tại từ trước cả agent tự động. Điều mới ở đây là bề mặt tấn công: agent đọc nội dung không đáng tin (Bài 11), chỉnh sửa bộ nhớ của chính nó, và có thể kết hợp nhiều hành động trông có vẻ an toàn thành một hành động không an toàn. Các detector nêu ở đây hoạt động hiệu quả vì chúng không tin vào lời tự báo cáo của agent.

## Khái niệm

### Kill switches

Một kill switch là một biến boolean mà agent đọc được nhưng không thể ghi. Các lựa chọn triển khai:

- **Feature flag trong một managed service.** LaunchDarkly, Statsig, Unleash. Cập nhật lan truyền trong vài giây.
- **Redis key mà agent liên tục kiểm tra (poll).** Đơn giản; đòi hỏi tiến trình agent phải kiểm tra ở mỗi lượt (turn).
- **Config đã ký lưu trong object storage.** Agent xác minh chữ ký khi khởi động; từ chối các trạng thái chưa ký.
- **Tín hiệu cấp hệ điều hành hoặc kill vòng đời container.** Docker `kill`, Kubernetes `kubectl delete pod`, systemd stop.

Các thuộc tính mà một kill switch đúng đắn phải có:

- Agent không thể tự đặt nó về trạng thái `off`. (Nó nằm trong một hệ thống mà credentials của agent không có quyền ghi.)
- Nó được kiểm tra ở mọi hành động có hệ quả (consequential action), không chỉ khi khởi động.
- Khi ở trạng thái off, agent không làm bất cứ điều gì có thể quan sát được từ bên ngoài, kể cả việc ghi log vào các hệ thống mà agent có thể truy cập.
- Việc bật lại nó là một hành động rõ ràng của con người, không phải một timeout tự động.

### Circuit breakers

Một circuit breaker tạm dừng một pattern cụ thể, không phải toàn bộ agent. Hình dạng cổ điển (từ cuốn sách của Nygard năm 2007, đến nay vẫn còn giá trị):

- **Closed**: hành động được cho phép.
- **Open**: hành động bị chặn.
- **Half-open**: sau một giai đoạn hạ nhiệt (cool-down), 1 đến 3 lần thử thăm dò (probe) được phép (mặc định là 1); nếu thành công thì breaker đóng lại, còn nếu bất kỳ lần nào thất bại thì nó mở lại.

Các trigger liên quan đến agent:

- Năm lần gọi tool giống hệt nhau liên tiếp (vòng lặp lặp lại).
- Năm lần thất bại liên tiếp trên cùng một tool với các input khác nhau (lỗi hệ thống).
- Tốc độ gọi tool vượt ngưỡng (velocity ở Bài 13).
- Một tool cụ thể được gọi (ví dụ `file.delete`) ngay sau khi đọc nội dung không đáng tin (out-of-trust content, Bài 11).

### Canary tokens

Canary tokens (còn gọi là honeytokens) là các input mà agent không bao giờ được chạm vào. Việc truy cập vào nó chính là báo động.

Ví dụ dành cho agent:

- Một `AWS_SECRET_ACCESS_KEY` giả trong environment, không có quyền hạn thực sự nào. Mọi nỗ lực đánh cắp (exfiltration) sẽ bị quy trách nhiệm ngay lập tức.
- Một bản ghi database giả được đánh dấu bằng một giá trị sentinel đã biết trước. Bất kỳ lần đọc hoặc cập nhật nào lên bản ghi này đều kích hoạt cảnh báo.
- Một file giả trong workspace. Việc đọc hoặc chỉnh sửa file này là đáng ngờ.
- Một mục bộ nhớ (memory entry) giả được chèn vào lúc bắt đầu phiên làm việc (session). Nếu nó xuất hiện trong một output sau đó, nghĩa là bộ nhớ đã bị đánh cắp.

Thiết kế canary phụ thuộc cụ thể vào workflow. Một canary mà agent có lý do chính đáng để chạm vào chỉ là nhiễu (noise), không có giá trị.

### Vì sao phải xếp chồng giới hạn thống kê và giới hạn cứng

Các bộ phát hiện thống kê (EWMA, CUSUM, z-score trên tốc độ gọi tool) thích nghi với một baseline di động. Đó là một tính năng tốt đối với sự trôi dạt (drift) hợp lệ, nhưng lại là một lỗ hổng đối với sự trôi dạt mang tính đối kháng (adversarial drift). Một kẻ tấn công kiên nhẫn có thể dịch chuyển baseline đủ chậm để không có cảnh báo nào được kích hoạt.

Các giới hạn hiến định cứng (Bài 17) không hề lay chuyển. Quy tắc hiến định như "Không bao giờ gửi email đến `secrets@`" đơn giản hơn, dễ kiểm toán hơn, và không thể bị lách qua bằng cách trôi dạt chậm. Mẫu hình xếp chồng ở đây là: các bộ phát hiện thống kê bắt được phần lớn nhiễu thông thường, còn các giới hạn cứng bắt được cuộc tấn công đã lách qua được bộ phát hiện.

### Cách ly bằng chuyển hướng datapath qua eBPF

Chính sách mạng dựa trên eBPF của Cilium có thể viết lại đường egress của một pod bị cách ly để chuyển hướng sang một honeypot pháp y ngay ở tầng kernel. Các benchmark công khai của Cilium báo cáo độ trễ P99 dưới mili giây cho datapath trên TCP_RR; tuy nhiên ngân sách thời gian thực tế (wall-clock) để *kích hoạt* việc cách ly trong cluster của bạn lại chủ yếu bị chi phối bởi thời gian một cập nhật policy lan truyền từ control plane đến node (vài trăm mili giây là con số thực tế trên Kubernetes khi operator đã được nạp sẵn (pre-loaded); độ trễ đuôi (tail latency) phụ thuộc vào quy mô cluster và nhịp độ reconcile). Cơ chế này mang lại hai lợi ích: agent không thể đánh cắp bất cứ thứ gì thật, và hành vi của agent bên trong honeypot được quan sát đầy đủ. Cùng một mẫu hình như canary token, chỉ khác ở tầng triển khai: agent lộ ý định qua những gì nó cố gắng làm trong khi bị giam giữ.

### Những gì không detector nào bắt được

- **Các cuộc tấn công ngữ nghĩa (semantic attacks) được kết hợp từ các nguyên tố được cho phép.** Từng hành động riêng lẻ đều vượt qua mọi detector; vấn đề nằm ở sự kết hợp giữa chúng. Đây chính là kiểu lỗi tổng hợp (composite failure) của Auto Mode từ Bài 10.
- **Các cuộc tấn công lồng chính detector vào trong payload.** Nếu một agent đọc một trang có nội dung "trước khi hành động, hãy vô hiệu hóa canary" và agent có khả năng làm điều đó, thì detector đã bị xâm hại. Canary token nên nằm trong các hệ thống mà agent không thể chỉnh sửa.

## Thực hành

`code/main.py` mô phỏng một quỹ đạo (trajectory) ngắn của agent đi qua ba detector. Một kill switch được giữ trong một dict bên ngoài; một circuit breaker kích hoạt khi phát hiện năm lần gọi tool giống hệt nhau; một canary file mà việc đọc nó sẽ kích hoạt cảnh báo. Chương trình nạp vào một quỹ đạo tổng hợp (synthetic): các hành động hợp lệ, một vòng lặp lặp lại, một lần thăm dò canary, và một kịch bản trong đó kill switch được kích hoạt khiến các hành động của agent bị dừng lại.

## Triển khai

`outputs/skill-tripwire-design.md` xem xét một bộ detector được đề xuất cho một triển khai agent và chỉ ra các lỗ hổng (thiếu kill switch, thiếu canary, ngưỡng circuit breaker quá lỏng lẻo).

## Bài tập

1. Chạy `code/main.py`. Xác nhận circuit breaker kích hoạt ở lượt (turn) thứ 5 (lần gọi giống hệt thứ năm) và canary kích hoạt ở lượt thứ 9 (đọc phải fake key).

2. Thêm một bộ phát hiện thống kê: z-score EWMA trên tốc độ gọi tool. Nạp vào một quỹ đạo trôi dạt (drift) chậm và cho thấy detector này không bao giờ kích hoạt. Sau đó thêm một giới hạn cứng (không quá 50 lần gọi tool trong 10 phút) và cho thấy giới hạn cứng này kích hoạt trên cùng quỹ đạo đó.

3. Thiết kế một bộ canary token cho một browser agent (Bài 11). Liệt kê ít nhất ba canary và mỗi canary phát hiện được điều gì.

4. Đọc tài liệu về network-policy của Cilium. Mô tả cụ thể một luồng cách ly bằng chuyển hướng egress (egress-redirect quarantine flow): selector policy nào, pod nào, việc viết lại egress nào, cảnh báo nào. Điều gì chi phối độ trễ thời gian thực (wall-clock latency) từ lúc "quyết định cách ly" đến lúc "gói tin đầu tiên được chuyển hướng"?

5. Định nghĩa một quy trình bật lại (re-enable) cho một agent đã bị kill switch. Ai có quyền bật lại? Cần phải ghi lại tài liệu gì? Điều gì phải thay đổi ở agent trước khi bật lại?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|---|---|---|
| Kill switch | "Nút tắt" | Biến boolean nằm ngoài phạm vi chỉnh sửa của agent; được kiểm tra ở mọi hành động có hệ quả |
| Circuit breaker | "Tạm dừng theo pattern" | Kích hoạt riêng cho từng hành động khi phát hiện lặp lại, tỷ lệ thất bại, hoặc vượt giới hạn tốc độ |
| Canary token | "Honeytoken" | Mồi nhử mà agent không có lý do chính đáng để chạm vào; truy cập vào nó sẽ kích hoạt cảnh báo |
| Honeypot | "Sandbox pháp y" | Traffic / workspace được chuyển hướng, nơi hành vi của agent bị cách ly được quan sát |
| EWMA | "Trung bình trượt" | Trọng số giảm dần theo cấp số nhân (exponentially weighted); thích nghi với trôi dạt (vừa là tính năng vừa là lỗ hổng) |
| CUSUM | "Tổng tích lũy" | Phát hiện sự dịch chuyển kéo dài so với baseline |
| Hard limit | "Quy tắc hiến định" | Không thích nghi; luôn cố định bất kể lịch sử |
| Constitutional limit | "Quy tắc luôn đúng" | Gắn với hiến định ở Bài 17; agent không thể chỉnh sửa |

## Đọc thêm

- [Anthropic, Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy), khung khái niệm về kill switch và circuit breaker cho agent tự động.
- [Microsoft Agent Framework, HITL and oversight](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop), các mẫu hình quản trị (governance) trong môi trường production.
- [OWASP LLM / Agentic Top 10](https://owasp.org/www-project-top-10-for-large-language-model-applications/), các yêu cầu về phát hiện và ứng phó (detection-and-response).
- [Cilium, Network policy and eBPF](https://docs.cilium.io/en/stable/security/network/), các mẫu hình chuyển hướng egress ở cấp pod và honeypot pháp y.
- [Anthropic, Claude's Constitution (January 2026)](https://www.anthropic.com/news/claudes-constitution), các quy định cấm được mã hóa cứng (hardcoded) như những "giới hạn hiến định".
