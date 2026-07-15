# Frontier Safety Frameworks, RSP, PF, FSF

> Ba framework của các lab hàng đầu định hình việc quản trị năng lực frontier của ngành trong năm 2026. Anthropic Responsible Scaling Policy v3.0 (tháng 2/2026) đưa ra các bậc AI Safety Level phân tầng (ASL-1 đến ASL-5+), mô phỏng theo các bậc an toàn sinh học (biosafety levels), với ASL-3 được kích hoạt vào tháng 5/2025 cho các model liên quan đến CBRN. OpenAI Preparedness Framework v2 (tháng 4/2025) định nghĩa năm tiêu chí cho các năng lực được theo dõi (tracked capabilities) và tách Capabilities Reports khỏi Safeguards Reports. DeepMind Frontier Safety Framework v3.0 (tháng 9/2025) đưa ra các Critical Capability Level, bao gồm một CCL mới là Harmful Manipulation. Cả ba framework hiện đều có điều khoản điều chỉnh theo đối thủ (competitor-adjustment clause), cho phép trì hoãn nếu các lab đối thủ triển khai sản phẩm mà không có biện pháp an toàn tương đương. Sự thống nhất giữa các lab vẫn mang tính cấu trúc chứ không phải thuật ngữ: "Capability Thresholds," "High Capability thresholds," và "Critical Capability Levels" đều chỉ những cấu trúc tương tự nhau.

**Type:** Learn
**Languages:** none
**Prerequisites:** Phase 18 · 17 (WMDP), Phase 18 · 07-09 (deception failures)
**Time:** ~75 phút

## Learning Objectives

- Mô tả cấu trúc các bậc ASL của Anthropic và điều gì đã kích hoạt ASL-3.
- Nêu tên năm tiêu chí của OpenAI Preparedness Framework v2 cho các năng lực được theo dõi.
- Mô tả cấu trúc Critical Capability Level của DeepMind và CCL Harmful Manipulation.
- Giải thích các điều khoản competitor-adjustment và lý do chúng quan trọng đối với động lực chạy đua (race dynamics).
- Định nghĩa safety case và mô tả cấu trúc ba trụ cột (monitoring, illegibility, incapability).

## The Problem

Các bài 7-17 đã chỉ ra rằng deception là điều có thể xảy ra, năng lực dual-use là có thật, và việc đánh giá (evaluation) có giới hạn. Một lab sở hữu model có năng lực frontier cần một cấu trúc quản trị nội bộ có khả năng:
- Định nghĩa các ngưỡng (thresholds) xác định khi nào cần thêm các biện pháp an toàn mới.
- Định nghĩa các đánh giá bắt buộc trước khi mở rộng quy mô (scaling).
- Mô tả một safety case trông như thế nào.
- Xử lý vấn đề động lực chạy đua (nếu đối thủ triển khai sản phẩm mà không có biện pháp an toàn, bạn sẽ làm gì?).

Ba framework của giai đoạn 2025-2026 chính là trạng thái tiên tiến nhất hiện nay, dù chưa hoàn hảo, vẫn đang phát triển, nhưng đã đủ thống nhất giữa các lab để câu hỏi quản trị bây giờ là liệu các framework này có đủ tốt hay không, chứ không còn là liệu chúng có tồn tại hay không.

## The Concept

### Anthropic Responsible Scaling Policy v3.0 (tháng 2/2026)

Cấu trúc ASL:
- ASL-1: không phải model frontier (được gộp vào baseline yếu hơn frontier).
- ASL-2: baseline frontier hiện tại; được triển khai với các biện pháp an toàn thông thường.
- ASL-3: rủi ro lạm dụng thảm khốc (catastrophic misuse) cao hơn đáng kể; có năng lực liên quan đến CBRN. Được kích hoạt vào tháng 5/2025.
- ASL-4: vượt ngưỡng AI R&D-2; các model có thể tự động hóa công việc nghiên cứu AI ở cấp độ mới vào nghề (entry-level).
- ASL-5+: AI R&D nâng cao; các model đẩy nhanh đáng kể tốc độ mở rộng quy mô hiệu quả (effective scaling).

Điểm mới trong v3.0:
- Frontier Safety Roadmaps (công khai ở dạng đã lược bỏ thông tin nhạy cảm, redacted).
- Risk Reports (theo quý, một số được bên ngoài rà soát).
- AI R&D được tách thành AI R&D-2 và AI R&D-4.
- Khi vượt ngưỡng AI R&D-4, cần có một safety case mang tính khẳng định (affirmative), xác định các rủi ro misalignment từ các model theo đuổi mục tiêu lệch chuẩn (misaligned goals).

### OpenAI Preparedness Framework v2 (15/4/2025)

Năm tiêu chí cho các năng lực được theo dõi:
- **Plausible.** Tồn tại một threat model hợp lý.
- **Measurable.** Có thể đánh giá bằng thực nghiệm (empirical evaluation).
- **Severe.** Mức độ gây hại lớn.
- **Net-new.** Không phải là rủi ro đã có sẵn từ trước chỉ được phóng đại quy mô.
- **Instantaneous-or-irremediable.** Gây hại xảy ra nhanh hoặc không thể khắc phục được.

Các năng lực thỏa mãn cả năm tiêu chí sẽ được theo dõi (tracked). Các năng lực khác thì không.

Các thành phần khác của PF v2:
- Tách riêng Capabilities Reports (model có thể làm gì) khỏi Safeguards Reports (có những biện pháp kiểm soát nào).
- Safety Advisory Group thực hiện rà soát.
- Ban lãnh đạo (leadership) phê duyệt; Safety & Security Committee của Board giám sát.
- "Adjustment clause": OpenAI có thể giảm bớt yêu cầu nếu một lab khác triển khai sản phẩm mà không có biện pháp an toàn tương đương.

### DeepMind Frontier Safety Framework v3.0 (tháng 9/2025)

Critical Capability Level (CCL) theo từng lĩnh vực:
- Bioweapon Uplift
- Cyber Uplift
- ML R&D Acceleration
- Harmful Manipulation (mới trong v3.0): các model có thể thay đổi đáng kể niềm tin/hành vi trong các bối cảnh có mức độ rủi ro cao (high-stakes).

v2.0 (tháng 2/2025) đã bổ sung phần Deceptive Alignment và các mức bảo mật cao hơn cho các CCL thuộc ML R&D.

### Cross-lab alignment

- Anthropic dùng "Capability Thresholds."
- DeepMind dùng "Critical Capability Levels."
- OpenAI dùng "High Capability thresholds."

Không có thuật ngữ chuẩn chung cho toàn ngành. Về mặt cấu trúc thì đã thống nhất: ba bậc năng lực frontier với các tiêu chí đánh giá được công bố công khai. Cả ba framework đều có điều khoản competitor-adjustment (từ 2025 trở đi).

### Safety cases

Một safety case là một luận điểm bằng văn bản lập luận rằng việc triển khai (deployment) là đủ an toàn trong các giả định xấu nhất (worst-case). Cấu trúc chuẩn nhắm vào ba trụ cột:

- **Monitoring.** Chúng ta có thể phát hiện hành vi xấu nếu nó xảy ra không?
- **Illegibility.** Model có thiếu khả năng thực thi một kế hoạch nhất quán để gây hại không?
- **Incapability.** Model có thiếu năng lực để gây ra loại hại đang xét không?

Các safety case khác nhau nhắm vào các trụ cột khác nhau. Với một safety case ASL-3 về CBRN, incapability (thông qua unlearning) là mục tiêu chính. Với deceptive alignment, monitoring và illegibility là các mục tiêu. Với cyber uplift, cả ba trụ cột đều liên quan.

### The race-dynamic problem

Các điều khoản competitor-adjustment gây nhiều tranh cãi. Những người phản đối cho rằng chúng tạo ra một cuộc đua xuống đáy (race to the bottom): nếu cả ba lab đều sẽ giảm yêu cầu khi có đối thủ phá vỡ cam kết (defect), thì điểm cân bằng sẽ dịch chuyển về phía sự phá vỡ cam kết đó. Những người bảo vệ lập luận rằng phương án thay thế (áp dụng biện pháp an toàn đơn phương) sẽ tạo ra kết quả tệ hơn nếu lab phá vỡ cam kết là lab kém chú trọng an toàn hơn.

UK AISI, US CAISI, và EU AI Office (Bài 24) là các đối tác quản trị bên ngoài (external governance). Các framework của lab là tự nguyện; các framework quản lý (regulatory) vẫn đang trong giai đoạn hình thành.

### Where this fits in Phase 18

Các bài 17-18 là lớp đo lường và quản trị (measurement-and-governance) đặt trên nền các phân tích về deception và red-team. Các bài 19-24 bao quát welfare, bias, privacy, watermarking, và cấu trúc quản lý (regulatory). Bài 28 lập bản đồ hệ sinh thái nghiên cứu (MATS, Redwood, Apollo, METR) hiện thực hóa các đánh giá này.

## Use It

Bài này không có code. Hãy đọc ba nguồn chính: RSP v3.0, PF v2, FSF v3.0. Đối chiếu cấu trúc bậc của từng lab với nhau và xác định một ngưỡng mà mỗi lab định nghĩa nhưng các lab khác thì không.

## Ship It

Bài này tạo ra `outputs/skill-framework-diff.md`. Với một framework an toàn hoặc release note bất kỳ, nó sẽ so sánh các định nghĩa ngưỡng, các đánh giá bắt buộc, và cấu trúc safety-case của framework đó với RSP v3.0, PF v2, FSF v3.0, đồng thời gắn cờ các khoảng trống (gaps) giữa các lab.

## Exercises

1. Đọc RSP v3.0, PF v2, và FSF v3.0. Lập một bảng gồm ngưỡng CBRN của mỗi lab, ngưỡng AI R&D của mỗi lab, và đánh giá bắt buộc trước khi triển khai (pre-deployment evaluation) của mỗi lab.

2. Điều khoản competitor-adjustment xuất hiện trong cả ba framework (từ 2025 trở đi). Viết một đoạn lập luận ủng hộ điều khoản này; viết một đoạn lập luận phản đối. Xác định giả định mà mỗi lập trường phụ thuộc vào.

3. Thiết kế một safety case cho một model vượt ngưỡng AI R&D-4 của Anthropic. Nêu tên bằng chứng mà mỗi trong ba trụ cột (monitoring, illegibility, incapability) yêu cầu.

4. FSF v3.0 của DeepMind đưa ra một CCL Harmful Manipulation. Đề xuất ba phép đo thực nghiệm cho thấy một model đã vượt qua ngưỡng này.

5. Đọc bài "Common Elements of Frontier AI Safety Policies" của METR (2025). Nêu tên ba điểm hội tụ (convergence) mạnh nhất giữa các lab và hai điểm khác biệt (divergence) lớn nhất.

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|------------------------|
| RSP | "framework của Anthropic" | Responsible Scaling Policy; các bậc ASL; v3.0 tháng 2/2026 |
| PF | "framework của OpenAI" | Preparedness Framework; năm tiêu chí; v2 tháng 4/2025 |
| FSF | "framework của DeepMind" | Frontier Safety Framework; các CCL; v3.0 tháng 9/2025 |
| ASL-3 | "tương tự biosafety level 3" | Bậc của Anthropic cho các năng lực liên quan đến CBRN; kích hoạt tháng 5/2025 |
| CCL | "critical capability level" | Cấu trúc ngưỡng của DeepMind; theo từng lĩnh vực |
| Safety case | "luận điểm chính thức" | Luận điểm bằng văn bản rằng việc triển khai đủ an toàn trong giả định xấu nhất |
| Adjustment clause | "điều khoản cho phép đối thủ phá vỡ cam kết" | Điều khoản framework cho phép giảm yêu cầu nếu đối thủ triển khai sản phẩm mà không có biện pháp an toàn tương đương |

## Further Reading

- [Anthropic, Responsible Scaling Policy v3.0 (tháng 2/2026)](https://www.anthropic.com/responsible-scaling-policy), các bậc ASL, roadmap, việc tách AI R&D
- [OpenAI, Updating the Preparedness Framework (15/4/2025)](https://openai.com/index/updating-our-preparedness-framework/), năm tiêu chí, adjustment clause
- [DeepMind, Strengthening our Frontier Safety Framework (tháng 9/2025)](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/), CCL v3.0, Harmful Manipulation
- [METR, Common Elements of Frontier AI Safety Policies (2025)](https://metr.org/blog/2025-03-26-common-elements-of-frontier-ai-safety-policies/), so sánh giữa các lab
