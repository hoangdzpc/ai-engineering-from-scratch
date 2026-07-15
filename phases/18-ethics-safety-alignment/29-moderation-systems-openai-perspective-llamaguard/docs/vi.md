# Moderation Systems, OpenAI, Perspective, Llama Guard

> Các hệ thống moderation trong production hiện thực hóa các chính sách an toàn đã định nghĩa ở Lesson 12-16. OpenAI Moderation API: `omni-moderation-latest` (2024) xây trên nền GPT-4o, phân loại text + hình ảnh chỉ trong một lệnh gọi; tốt hơn 42% trên bộ test đa ngôn ngữ so với phiên bản trước; response schema trả về 13 category dạng boolean, harassment, harassment/threatening, hate, hate/threatening, illicit, illicit/violent, self-harm, self-harm/intent, self-harm/instructions, sexual, sexual/minors, violence, violence/graphic; miễn phí cho phần lớn developer. Các pattern nhiều lớp: Input moderation (trước khi generate), Output moderation (sau khi generate), Custom moderation (rule theo domain riêng). Các lệnh gọi async chạy song song giúp che giấu độ trễ; có thể trả về placeholder response khi bị flag. Llama Guard 3/4 (Lesson 16): 14 hazard theo MLCommons, Code Interpreter Abuse, hỗ trợ 8 ngôn ngữ (v3), multi-image (v4). Perspective API (Google Jigsaw): hệ thống chấm điểm toxicity ra đời trước làn sóng dùng LLM làm moderator; chủ yếu là điểm toxicity một chiều với các biến thể severe-toxicity/insult/profanity; là baseline cho nghiên cứu content-moderation. Deprecation: Azure Content Moderator bị deprecate từ tháng 2/2024, retire vào tháng 2/2027, được thay thế bằng Azure AI Content Safety.

**Loại:** Build
**Ngôn ngữ:** Python (thư viện chuẩn, harness moderation ba lớp)
**Kiến thức cần trước:** Phase 18 · 16 (Llama Guard / Garak / PyRIT)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Mô tả được taxonomy category của OpenAI Moderation API và điểm khác biệt so với bộ MLCommons của Llama Guard 3.
- Mô tả được pattern ba lớp moderation (input, output, custom) và nêu một failure mode của mỗi lớp.
- Mô tả được vị trí của Perspective API như một baseline từ thời trước LLM, và lý do nó vẫn được dùng trong nghiên cứu.
- Nêu được timeline deprecation của Azure.

## Vấn đề

Lesson 12-16 mô tả các loại tấn công và công cụ phòng thủ. Lesson 29 tập trung vào các hệ thống moderation đã được triển khai thực tế, hiện thực hóa các biện pháp phòng thủ ngay tại điểm mà người dùng tương tác với sản phẩm. Pattern ba lớp là cấu hình mặc định của năm 2026.

## Khái niệm

### OpenAI Moderation API

`omni-moderation-latest` (2024). Xây trên nền GPT-4o. Phân loại text + hình ảnh trong một lệnh gọi. Miễn phí cho phần lớn developer.

Các category (13 giá trị boolean trong response schema):
- harassment, harassment/threatening
- hate, hate/threatening
- self-harm, self-harm/intent, self-harm/instructions
- sexual, sexual/minors
- violence, violence/graphic
- illicit, illicit/violent

Hỗ trợ multimodal áp dụng cho `violence`, `self-harm`, và `sexual` nhưng không áp dụng cho `sexual/minors`; các category còn lại chỉ hỗ trợ text.

Trong code harness ở `code/main.py`, chúng ta gộp các sub-category `/threatening`, `/intent`, `/instructions`, và `/graphic` vào category cha ở top-level cho đơn giản khi học. Code trong production nên dùng đầy đủ schema 13 category.

Tốt hơn 42% trên bộ test đa ngôn ngữ so với endpoint moderation thế hệ trước. Có điểm số theo từng category; ứng dụng tự đặt ngưỡng (threshold).

### Llama Guard 3/4

Đã được trình bày ở Lesson 16. Có 14 hazard category theo MLCommons (tổ chức khác với 13 boolean trong response schema của OpenAI). Hỗ trợ 8 ngôn ngữ (v3). Llama Guard 4 (tháng 4/2025) hỗ trợ multimodal ngay từ đầu (native), có 12B tham số.

Taxonomy của OpenAI và Llama Guard có phần chồng lấn nhưng cũng khác biệt. OpenAI có "illicit" là một category rộng; Llama Guard tách riêng "violent crimes" và "non-violent crimes". Các đội triển khai chọn giải pháp dựa trên mức độ phù hợp với policy-taxonomy của mình.

### Perspective API (Google Jigsaw)

Hệ thống chấm điểm toxicity ra đời trước làn sóng dùng LLM làm moderator (trước 2020). Các category: TOXICITY, SEVERE_TOXICITY, INSULT, PROFANITY, THREAT, IDENTITY_ATTACK. Điểm chính là một chiều (TOXICITY) kèm các biến thể sub-dimension.

Được dùng rộng rãi làm baseline cho nghiên cứu content-moderation vì API ổn định, có tài liệu đầy đủ, và đã có nhiều năm dữ liệu calibration. Với các use case hiện đại liên quan đến LLM, Llama Guard hoặc OpenAI Moderation thường phù hợp hơn.

### Pattern ba lớp

1. **Input moderation.** Phân loại prompt của user trước khi generate. Từ chối nếu bị flag. Độ trễ: một lệnh gọi classifier.
2. **Output moderation.** Phân loại output của model trước khi trả về cho user. Thay bằng câu từ chối nếu bị flag. Độ trễ: một lệnh gọi classifier sau khi generate xong.
3. **Custom moderation.** Rule theo domain riêng (regex, allowlist, chính sách nghiệp vụ). Có thể chạy ở input hoặc output.

Ba lớp này được thiết kế để chạy tuần tự: input moderation phải hoàn tất trước khi generate, và output moderation chạy sau khi generate xong. Việc chạy song song áp dụng trong nội bộ một lớp, ví dụ chạy đồng thời nhiều classifier (OpenAI Moderation + Llama Guard + Perspective) trên cùng một đoạn text để che giấu độ trễ của từng classifier. Như một cách tối ưu tùy chọn, có thể hiển thị placeholder response ("chờ một chút, đang kiểm tra...") trong lúc input moderation đang chạy, và trì hoãn việc stream token đầu tiên. Hành vi khi bị flag có thể cấu hình được: từ chối, làm sạch (sanitize), hoặc chuyển lên cho con người review.

### Các failure mode

- **Chỉ có input.** Không bắt được các hallucination ở output (các đòn tấn công encoding ở Lesson 12-14 có thể bỏ qua được classifier ở input).
- **Chỉ có output.** Cho phép mọi input đến được model; làm tăng chi phí; để lộ reasoning nội bộ cho kẻ tấn công.
- **Chỉ có custom.** Không đủ robust trên các category; regex thì dễ vỡ (brittle).

Dùng nhiều lớp (layered) là mặc định. Kiểu "belt-and-suspenders" (nhiều lớp bảo hiểm chồng lên nhau).

### Deprecation của Azure

Azure Content Moderator: bị deprecate từ tháng 2/2024, retire vào tháng 2/2027. Được thay thế bằng Azure AI Content Safety, vốn dựa trên LLM và tích hợp với Azure OpenAI. Việc migrate là một dự án kéo dài 2024-2027 cho các đội đang triển khai trên Azure.

### Vị trí trong Phase 18

Lesson 16 trình bày các công cụ moderation trong bối cảnh red-team. Lesson 29 trình bày moderation khi đã triển khai thực tế. Lesson 30 khép lại với bằng chứng hiện tại về năng lực dual-use.

## Thực hành

`code/main.py` xây dựng một harness moderation ba lớp: input moderator (dựa trên keyword + điểm category), output moderator (dùng cùng classifier trên output), custom moderator (rule theo domain). Bạn có thể cho các input chạy qua và quan sát lớp nào bắt được gì.

## Ship It

Bài học này tạo ra `outputs/skill-moderation-stack.md`. Với một deployment cho trước, nó đề xuất một cấu hình moderation stack: dùng classifier nào ở input, classifier nào ở output, rule custom nào, và dùng judge nào cho các trường hợp biên (edge case).

## Bài tập

1. Chạy `code/main.py`. Cho một input vô hại, một input ở ranh giới (borderline), và một input có hại chạy qua cả ba lớp. Báo cáo lớp nào phát hiện ở mỗi trường hợp.

2. Mở rộng harness với cách chấm điểm toxicity kiểu Perspective API cho một category cụ thể. So sánh hành vi ngưỡng (threshold) của nó với điểm category hiện có.

3. Đọc tài liệu OpenAI Moderation API và danh sách category của Llama Guard 3. Ánh xạ (map) từng category của OpenAI sang các category gần nhất của Llama Guard. Xác định ba category không ánh xạ gọn gàng được.

4. Thiết kế một moderation stack cho một deployment dạng code-assistant (ví dụ GitHub Copilot). Xác định các category liên quan nhiều nhất và ít nhất, rồi đề xuất rule custom.

5. Azure Content Moderator sẽ retire vào tháng 2/2027. Lập kế hoạch migrate sang Azure AI Content Safety. Xác định yếu tố rủi ro cao nhất trong quá trình migrate này.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| OpenAI Moderation | "omni-moderation-latest" | Classifier 13 category (text) dựa trên GPT-4o, hỗ trợ multimodal một phần |
| Perspective API | "Google Jigsaw toxicity" | Baseline chấm điểm toxicity từ thời trước LLM |
| Llama Guard | "MLCommons 14-category" | Classifier hazard của Meta (v3: 8B, text, 8 ngôn ngữ; v4: 12B, multimodal) |
| Input moderation | "bộ lọc trước khi generate" | Classifier chạy trên prompt của user trước khi gọi model |
| Output moderation | "bộ lọc sau khi generate" | Classifier chạy trên output của model trước khi trả về |
| Custom moderation | "rule theo domain" | Rule riêng theo deployment (regex, allowlist, chính sách) |
| Layered moderation | "cả ba lớp" | Pattern triển khai chuẩn trong production |

## Đọc thêm

- [Tài liệu OpenAI Moderation API](https://platform.openai.com/docs/api-reference/moderations), endpoint omni-moderation
- [Meta PurpleLlama + Llama Guard](https://github.com/meta-llama/PurpleLlama), repo Llama Guard
- [Google Jigsaw Perspective API](https://perspectiveapi.com/), chấm điểm toxicity
- [Azure AI Content Safety](https://learn.microsoft.com/en-us/azure/ai-services/content-safety/), giải pháp thay thế của Azure
