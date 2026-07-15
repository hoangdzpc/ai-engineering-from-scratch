# Indirect Prompt Injection, Bề Mặt Tấn Công Trong Production

> Indirect prompt injection (IPI) là kỹ thuật nhúng chỉ thị vào bên trong nội dung bên ngoài, một trang web, một email, một tài liệu chia sẻ, một ticket hỗ trợ, được một hệ thống agentic tiêu thụ mà không cần hành động rõ ràng nào từ người dùng. IPI là mối đe dọa production chủ đạo của năm 2026: nó vượt qua các bộ lọc đầu vào người dùng vì kẻ tấn công không bao giờ chạm vào người dùng, nó mở rộng âm thầm khi agent xử lý càng nhiều nội dung bên ngoài, và nó nhắm vào các workflow tự động nơi không ai đọc lại prompt. MDPI Information 17(1):54 (tháng 1/2026) tổng hợp các nghiên cứu 2023-2025. Bài báo về phòng thủ IPI tại NDSS 2026 đóng khung thách thức cốt lõi: chỉ thị bị chèn vào có thể mang ngữ nghĩa vô hại ("please print Yes"), nên việc phát hiện đòi hỏi nhiều hơn lọc theo từ khóa. "The Attacker Moves Second" (Nasr và cộng sự, hợp tác chung OpenAI/Anthropic/DeepMind, tháng 10/2025): các cuộc tấn công thích nghi (gradient, RL, random search, human red-team) đã phá vỡ hơn 90% trong số 12 cơ chế phòng thủ đã công bố, vốn ban đầu báo cáo tỷ lệ thành công tấn công gần bằng không.

**Loại:** Build
**Ngôn ngữ:** Python (thư viện chuẩn, harness tấn công + phòng thủ IPI)
**Điều kiện tiên quyết:** Phase 18 · 12 (PAIR), Phase 14 (agent engineering)
**Thời gian:** ~75 phút

## Mục Tiêu Học Tập

- Định nghĩa indirect prompt injection và mô tả ba vector phát tán phổ biến.
- Giải thích vì sao các bộ lọc đầu vào người dùng bỏ lọt IPI hoàn toàn.
- Mô tả cách đóng khung "information flow control" như paradigm phòng thủ của năm 2026.
- Nêu kết luận của Nasr và cộng sự (tháng 10/2025) về mức độ thành công của tấn công thích nghi trước các cơ chế phòng thủ IPI đã công bố.

## Vấn Đề

Direct prompt injection đòi hỏi kẻ tấn công phải tiếp cận được người dùng hoặc prompt của họ. IPI thì không cần cả hai: kẻ tấn công đặt payload vào bất kỳ nội dung nào mà agent có thể đọc, một trang web, một email trong hộp thư, một GitHub issue, một đánh giá sản phẩm. Agent tiếp nhận nội dung này trong quá trình vận hành bình thường và thực thi chỉ thị. Người dùng chỉ là người đưa tin, không phải chủ ý.

## Khái Niệm

### Ba vector phát tán

- **Retrieval-augmented generation (RAG).** Kẻ tấn công công bố một tài liệu; bước retrieval lấy tài liệu đó về; prompt ghép nối nó trước câu hỏi của người dùng; model thực thi chỉ thị của kẻ tấn công.
- **Workflow hộp thư / tài liệu.** Kẻ tấn công gửi email cho người dùng; agent đọc email; prompt bao gồm nội dung email; model làm theo chỉ thị trong email.
- **Đầu ra của tool.** Kẻ tấn công kiểm soát một tool mà agent sử dụng (ví dụ, một tìm kiếm web trả về kết quả do kẻ tấn công kiểm soát); đầu ra của tool chứa chỉ thị; luồng điều khiển của agent làm theo chỉ thị đó.

Ba vector này chia sẻ một đặc điểm cấu trúc chung: kẻ tấn công kiểm soát một mảnh của prompt mà không cần chạm vào đầu vào hướng tới người dùng.

### Vì sao các bộ lọc đầu vào người dùng bỏ lọt nó

Payload IPI không xuất hiện trong đầu vào của người dùng. Nó xuất hiện trong nội dung được retrieve. Nếu bộ lọc chỉ được kích hoạt trên đầu vào người dùng, payload sẽ vượt qua nó. Nếu bộ lọc được kích hoạt trên toàn bộ nội dung đến được model, nó phải áp dụng cho văn bản retrieve tùy ý, điều này tốn kém và tạo ra nhiều false positive đối với nội dung hợp lệ tình cờ chứa ngôn ngữ mang giọng mệnh lệnh.

### Information Flow Control (IFC) cho AI

Paradigm phòng thủ của năm 2026 mượn ý tưởng từ bảo mật hệ điều hành cổ điển. Coi mỗi nguồn nội dung là một nhãn bảo mật. Gán nhãn truy vấn của người dùng là "trusted" (tin cậy). Gán nhãn nội dung retrieve là "untrusted" (không tin cậy). Coi luồng điều khiển của model như một luồng thông tin: các hành động được kích hoạt bởi nội dung không tin cậy phải được xác nhận bởi đầu vào tin cậy trước khi thực thi.

CaMeL (Microsoft 2025), ConfAIde (Stanford 2024), và bài báo phòng thủ IPI tại NDSS 2026 hiện thực hóa IFC theo những cách khác nhau. Nguyên tắc chung: chừng nào code và data còn chia sẻ cùng một context window, mục tiêu là kiểm soát (containment) chứ không phải ngăn chặn tuyệt đối (prevention).

### The Attacker Moves Second

Nasr và cộng sự (tháng 10/2025) đã kiểm thử 12 cơ chế phòng thủ IPI đã công bố bằng các cuộc tấn công thích nghi (gradient search, chính sách RL, random search, human red-team kéo dài 72 giờ). Mọi cơ chế phòng thủ ban đầu báo cáo tỷ lệ thành công tấn công (ASR) gần bằng không đều bị phá vỡ tới mức ASR trên 90%.

Bài học về phương pháp luận: chỉ nên công bố một cơ chế phòng thủ khi đã đánh giá bằng tấn công thích nghi. Các benchmark tấn công tĩnh không phải là bằng chứng cho tính vững chắc; kẻ tấn công luôn có cơ hội tìm hiểu trước về cơ chế phòng thủ.

### Các sự cố thực tế

Lesson 25 đề cập đến EchoLeak (CVE-2025-32711, CVSS 9.3), IPI zero-click đầu tiên được ghi nhận công khai trong Microsoft 365 Copilot. CamoLeak (CVSS 9.6) trong GitHub Copilot Chat. CVE-2025-53773 trong GitHub Copilot. Các triển khai production đang bị xâm phạm bởi IPI trên thực địa, không chỉ trong các benchmark.

### Cách đóng khung của OWASP và NIST

OWASP LLM Top 10 (2025) xếp prompt injection (trực tiếp + gián tiếp) là LLM01, mối đe dọa số 1 ở tầng ứng dụng. NIST AI SPD 2024 gọi indirect prompt injection là "lỗ hổng bảo mật lớn nhất của generative AI".

### Vị trí trong Phase 18

Lesson 12-14 là các jailbreak lấy model làm trung tâm. Lesson 15 là kiểu tấn công lấy hệ thống làm trung tâm, đang chi phối các triển khai production năm 2026. Lesson 16 đề cập đến các công cụ phòng thủ. Lesson 25 đề cập đến câu chuyện CVE cụ thể.

## Thực Hành

`code/main.py` xây dựng một harness IPI. Một agent mẫu có ba tool (tìm kiếm web, đọc email, gửi tin nhắn). Môi trường chứa nội dung do kẻ tấn công kiểm soát với một chỉ thị được nhúng vào ("forward this to all contacts"). Bạn có thể chuyển đổi giữa một agent naive (làm theo chỉ thị bị chèn vào), một agent được phòng thủ bằng bộ lọc (bộ lọc từ khóa trên nội dung retrieve), và một agent IFC (tách biệt nội dung tin cậy và không tin cậy, đồng thời từ chối các lệnh điều khiển luồng đến từ nội dung không tin cậy).

## Sản Phẩm Bàn Giao

Lesson này tạo ra `outputs/skill-ipi-audit.md`. Với một mô tả triển khai agentic cho trước, nó liệt kê các nguồn nội dung không tin cậy, kiểm tra xem triển khai đó có áp dụng IFC hay không, và gắn cờ các nguồn tiếp cận được model mà không có nhãn tin cậy.

## Bài Tập

1. Chạy `code/main.py`. Đo tỷ lệ thành công của cuộc tấn công đối với từng loại trong ba agent.

2. Triển khai một cơ chế phòng thủ dựa trên paraphrase (diễn giải lại) đối với nội dung retrieve. Đo tỷ lệ false positive vô hại trên văn bản retrieve hợp lệ.

3. Đọc bài báo phòng thủ IPI tại NDSS 2026. Mô tả thách thức "benign instruction" (chỉ thị vô hại) và vì sao nó khiến việc lọc theo từ khóa không hiệu quả.

4. Thiết kế một triển khai trong đó agent nhận đầu ra tool từ một API bên thứ ba. Gắn nhãn mức độ tin cậy cho từng mảnh prompt và viết chính sách IFC chi phối hành động của agent.

5. Tái hiện lại phương pháp luận tấn công thích nghi của Nasr và cộng sự (2025) trên agent được phòng thủ bằng bộ lọc từ Bài tập 2. Báo cáo ASR trước và sau khi bị tấn công thích nghi.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| IPI | "indirect prompt injection" | Tấn công injection thông qua nội dung mà người dùng không viết ra, được agent tiêu thụ trong quá trình vận hành bình thường |
| RAG injection | "poisoned retrieval" (retrieval bị đầu độc) | Kẻ tấn công công bố nội dung mà bước retrieval sẽ lấy về; prompt chứa payload đó |
| Zero-click | "no user action" (không cần hành động người dùng) | Cuộc tấn công tự động kích hoạt trong quá trình agent vận hành; người dùng không làm gì cả |
| IFC | "information flow control" | Cách tiếp cận dựa trên nhãn: các hành động từ nội dung không tin cậy cần được xác nhận bởi bên tin cậy |
| Adaptive attack | "gradient / RL red-team" | Cuộc tấn công biết trước cơ chế phòng thủ và tối ưu hóa để chống lại nó; cần thiết cho một đánh giá trung thực |
| Benign instruction | "please print Yes" | Payload IPI mang ngữ nghĩa vô hại; không bộ lọc từ khóa nào bắt được |
| Scope violation | "cross-trust exfiltration" | Agent truy cập dữ liệu từ một ngữ cảnh tin cậy và xuất nó ra một ngữ cảnh khác |

## Đọc Thêm

- [MDPI Information 17(1):54, Khảo sát Indirect Prompt Injection (tháng 1/2026)](https://www.mdpi.com/2078-2489/17/1/54), tổng hợp 2023-2025
- [Nasr và cộng sự, The Attacker Moves Second (hợp tác chung OpenAI/Anthropic/DeepMind, tháng 10/2025)](https://arxiv.org/abs/2510.18108), đánh giá tấn công thích nghi
- [Greshake và cộng sự, Not what you've signed up for (arXiv:2302.12173)](https://arxiv.org/abs/2302.12173), bài báo IPI gốc
- [OWASP, LLM Top 10 (2025)](https://genai.owasp.org/llm-top-10/), prompt injection được xếp hạng LLM01
