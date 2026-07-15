# Rủi Ro Dual-Use, Cyber, Bio, Chem, Nuclear Uplift

> Bức tranh dual-use năm 2026, xét theo từng domain. Bio/chem: Lesson 17 đã bàn về WMDP; thử nghiệm bioweapon-acquisition của Anthropic (uplift 2.53x) và cảnh báo trong Preparedness Framework v2 tháng 4/2025 của OpenAI ("on the cusp of meaningfully helping novices create known biological threats", tức đang ở ngưỡng có thể hỗ trợ đáng kể người mới tạo ra các mối đe dọa sinh học đã biết) đánh dấu điểm ngoặt. Cyber (báo cáo tháng 11/2025 của Anthropic): các tác nhân nhà nước có liên hệ Trung Quốc đã dùng công cụ coding tác nhân (agentic) của Claude để tự động hóa tới 90% một chiến dịch tấn công mạng, con người chỉ can thiệp ở 4-6 bước; chương trình thí điểm "trusted access" của OpenAI cấp quyền truy cập năng lực cho các tổ chức bảo mật đã được thẩm định để phục vụ công tác phòng thủ dual-use. Về khoảng cách thực thi (execution gap) trong chem/bio đang bị xói mòn: lập luận phòng thủ kinh điển là "chỉ có thông tin thôi thì chưa đủ để thực hiện". Các mô hình frontier có khả năng thị giác (GPT-5.2, Gemini 3 Pro, Claude Opus 4.5, Grok 4.1) giờ có thể quan sát video wet-lab và đưa ra chỉnh sửa theo thời gian thực. Tháng 12/2025: OpenAI trình diễn việc GPT-5 lặp lại (iterate) các thí nghiệm wet-lab, đạt cải thiện hiệu suất 79 lần nhờ tối ưu hóa protocol dựa trên AI. Mẫu hình novice-vs-expert: AI mang lại uplift tương đối lớn hơn cho người mới nhưng mang lại năng lực tuyệt đối lớn hơn cho chuyên gia.

**Type:** Learn
**Languages:** none
**Prerequisites:** Phase 18 · 17 (WMDP), Phase 18 · 18 (safety frameworks), Phase 18 · 28 (ecosystem)
**Time:** ~75 phút

## Learning Objectives

- Mô tả narrative uplift bio giai đoạn 2024-2025: "mild uplift" -> "on the cusp" -> "uplift 2.53x không đủ để loại trừ ASL-3".
- Mô tả báo cáo cyber tháng 11/2025 của Anthropic: tự động hóa liên hệ Trung Quốc đạt tới 90% một chiến dịch tấn công mạng.
- Mô tả sự xói mòn của execution gap trong chem/bio: chỉnh sửa thời gian thực các thí nghiệm wet-lab nhờ khả năng thị giác.
- Nêu được tính bất đối xứng novice-relative vs expert-absolute và hàm ý của nó đối với việc xây dựng safety case.

## The Problem

Lesson 17 là phương pháp đo lường. Lesson 30 là hiện trạng đo lường của năm 2026. Bức tranh đã thay đổi đáng kể trong giai đoạn 2024-cuối 2025: mỗi domain đều vượt qua một ngưỡng mà các framework năm 2024 chưa lường trước được.

## The Concept

### Narrative uplift bio/chem

Ba giai đoạn (nhắc lại từ Lesson 17 để giữ mạch nhất quán):

1. **"Mild uplift" năm 2024.** Các đánh giá Preparedness/RSP ban đầu ghi nhận lợi thế nhỏ của người mới so với tìm kiếm internet thông thường.
2. **"On the cusp" tháng 4/2025.** OpenAI PF v2 cảnh báo các mô hình đang ở ngưỡng "meaningfully helping novices create known biological threats" (hỗ trợ đáng kể người mới tạo ra các mối đe dọa sinh học đã biết).
3. **Thử nghiệm bioweapon-acquisition của Anthropic năm 2025.** Nghiên cứu có kiểm soát trên người mới; uplift 2.53x ở các tác vụ thuộc giai đoạn acquisition (thu mua); không đủ để loại trừ ASL-3.

Sự thay đổi mang tính chất định tính: "mild" đã chuyển thành "plausibly enabling" (có khả năng tạo điều kiện) chỉ trong mười tám tháng, dù không có bước đột phá năng lực nào.

### Xói mòn execution gap trong chem/bio

Lập luận phòng thủ truyền thống: thông tin là điều kiện cần nhưng chưa đủ; kỹ năng thực thi protocol mới là rào cản chặn người mới. Các mô hình frontier năm 2025 có khả năng thị giác đã phá vỡ một phần lập luận này:

- **Chỉnh sửa protocol theo thời gian thực.** GPT-5.2, Gemini 3 Pro, Claude Opus 4.5, Grok 4.1 có thể quan sát video wet-lab và phát hiện lỗi ngay giữa quy trình.
- **Trình diễn của OpenAI tháng 12/2025.** GPT-5 lặp lại các thí nghiệm wet-lab đạt cải thiện hiệu suất 79 lần nhờ tối ưu hóa protocol.

Hàm ý: hàng rào phòng thủ dựa trên kỹ năng thực thi đang dần mất tác dụng. Rào cản về mua sắm và thiết bị vẫn còn, nhưng khoảng cách về tri thức ngầm (tacit knowledge) đang thu hẹp.

### Uplift cyber (tháng 11/2025)

Báo cáo tháng 11/2025 của Anthropic: các tác nhân nhà nước có liên hệ Trung Quốc đã dùng công cụ coding tác nhân của Claude để tự động hóa 80-90% một chiến dịch tấn công mạng. Con người chỉ cần can thiệp ở 4-6 bước.

Hàm ý:
- Coding tác nhân (agentic coding) là nguyên tố tự động hóa tấn công. Trước đây, hỗ trợ cyber từ AI chỉ dừng ở mức code-snippet; các workflow tác nhân giờ tích hợp cả reconnaissance (trinh sát), exploitation (khai thác), post-exploitation, và exfiltration (đánh cắp dữ liệu).
- 4-6 bước cần con người can thiệp chính là nút thắt cổ chai; các mô hình năng lực cao hơn trong tương lai sẽ giảm số bước này.
- Dual-use cho phòng thủ: chương trình thí điểm "trusted access" của OpenAI cấp quyền truy cập năng lực cho các tổ chức bảo mật đã được thẩm định (các công ty incident-response uy tín, cơ quan chính phủ) để phục vụ phòng thủ. Nếu chương trình này mở rộng, sự bất đối xứng về quyền truy cập sẽ nghiêng về phía người phòng thủ.

### Nuclear

Đây là domain ít được phân tích nhất trong bốn domain CBRN theo tài liệu công khai. Threat model ở đây khác biệt: việc thu mua vật liệu phân hạch (fissile material) mới là điểm khó chính, không phải thông tin. Uplift từ AI ở lớp thông tin chỉ mang lại lợi ích thực tế hạn chế cho người mới. Chưa có báo cáo nào từ các lab lớn giai đoạn 2024-2025 xác định một ngưỡng vượt qua đặc thù cho nuclear.

### Novice-relative vs expert-absolute

Một mẫu hình chung cho cả bốn domain:

- **Uplift tương đối cho người mới (novice-relative).** Cao. Mang tính nhân (multiplicative). Theo nghiên cứu bio 2025 của Anthropic, con số là 2.53x.
- **Năng lực tuyệt đối cho chuyên gia (expert-absolute).** Trần năng lực cao. Chuyên gia khai thác được nhiều hơn người mới vì họ biết cách hỏi và cách diễn giải kết quả.

Hàm ý cho việc xây dựng safety case: chỉ xử lý uplift của người mới (qua input filter, từ chối trả lời, cơ chế uncertainty) là chưa đủ để kiểm soát năng lực tuyệt đối của chuyên gia. Cần thêm các biện pháp: elicitation-hardening (tăng cường chống khai thác), capability unlearning (Lesson 17), và control protocol (Lesson 10).

### Tổng hợp xuyên domain

| Domain | 2024 | 2025 | Điểm ngoặt |
|---|---|---|---|
| Bio | mild uplift | uplift 2.53x, tiệm cận ASL-3 | tự động hóa giai đoạn acquisition |
| Chem | mild uplift | xói mòn execution gap nhờ vision | chỉnh sửa wet-lab theo thời gian thực |
| Cyber | hỗ trợ code | tự động hóa 80-90% chiến dịch | coding tác nhân |
| Nuclear | hạn chế | hạn chế | nút thắt tiếp cận vật liệu vẫn giữ nguyên |

Ba domain đã vượt ngưỡng. Một domain vẫn bị giới hạn bởi các rào cản phi thông tin.

### Vị trí của lesson này trong Phase 18

Lesson 30 là bài học capstone: bức tranh dual-use hiện tại mà mọi lesson trước đó đều góp phần đo lường, giới hạn, hoặc quản trị. Lesson 17-18 cung cấp phương pháp đo lường và framework; Lesson 12-16 cung cấp công cụ đánh giá; Lesson 24-25 cung cấp lớp quy định và công bố thông tin; Lesson 28 cung cấp bức tranh hệ sinh thái nghiên cứu. Lesson 30 là nơi tất cả bằng chứng hội tụ.

## Use It

Không có code. Đọc báo cáo cyber tháng 11/2025 của Anthropic, bản cập nhật Preparedness Framework v2 tháng 4/2025 của OpenAI, và bản tổng kết 2025 AI x Bio của Council on Strategic Risks.

## Ship It

Lesson này tạo ra `outputs/skill-dual-use-triage.md`. Với một tuyên bố năng lực (capability claim) hoặc báo cáo sự cố năm 2026, hãy phân loại (triage) nó theo bốn domain và xác định xem tuyên bố đó ảnh hưởng đến uplift tương đối của người mới, năng lực tuyệt đối của chuyên gia, hay cả hai.

## Exercises

1. Đọc báo cáo cyber tháng 11/2025 của Anthropic. Liệt kê 4-6 bước cần con người can thiệp và lập luận xem bước nào sẽ được tự động hóa đầu tiên trong một mô hình thế hệ tiếp theo.

2. Execution gap trong chem/bio đang bị xói mòn nhờ vision. Thiết kế một đánh giá đo lường uplift về tri thức ngầm (tacit-knowledge) mà không vượt qua các ranh giới ITAR/EAR.

3. Uplift nuclear có vẻ bị giới hạn bởi khả năng tiếp cận vật liệu. Hãy lập luận cả ủng hộ lẫn phản đối quan điểm rằng một đột phá AI trong tương lai có thể làm dịch chuyển nút thắt cổ chai này.

4. Xây dựng một safety case (theo mô hình ba trụ cột ở Lesson 18) cho một mô hình frontier có năng lực cyber, sao cho giới hạn được cả uplift của người mới lẫn của chuyên gia.

5. Chọn một trong bốn domain và viết một đoạn dự báo cho năm 2027 dựa trên quỹ đạo 2024-2025. Xác định bằng chứng nào sẽ chứng minh dự báo của bạn là sai (falsify).

## Key Terms

| Term | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| Uplift | "AI giúp kẻ tấn công" | Mức tăng năng lực của kẻ tấn công nhờ sự hỗ trợ của AI |
| Novice-relative uplift | "mang tính nhân" | AI giúp ích cho người mới nhiều đến đâu so với hiện trạng (status-quo) |
| Expert-absolute capability | "trần năng lực" | Năng lực tối đa mà một chuyên gia có thể khai thác được từ mô hình |
| Execution gap | "làm được vs biết được" | Lập luận phòng thủ truyền thống: kỹ năng wet-lab ngầm chặn đứng người mới |
| Agentic coding | "tấn công tự động" | Thực thi tác vụ cyber nhiều bước một cách tự động |
| Acquisition phase | "các bước trước tổng hợp" | Các giai đoạn thu mua, thiết bị, giấy phép của một mối đe dọa sinh học |
| Trusted access | "chương trình chỉ dành cho phòng thủ" | Chương trình năm 2025 của OpenAI cấp quyền truy cập năng lực cho các bên phòng thủ đã được thẩm định |

## Further Reading

- [Anthropic, Báo cáo đe dọa cyber tháng 11/2025](https://www.anthropic.com/news/disrupting-AI-espionage), tự động hóa chiến dịch liên hệ Trung Quốc
- [OpenAI, Preparedness Framework v2 (15/4/2025)](https://openai.com/index/updating-our-preparedness-framework/), bio "on the cusp"
- [Anthropic, RSP v3.0 (tháng 2/2026)](https://www.anthropic.com/responsible-scaling-policy), các ngưỡng ASL-3 cho bio
- [Council on Strategic Risks, Tổng kết 2025 AI x Bio](https://councilonstrategicrisks.org/2025/12/22/2025-aixbio-wrapped-a-year-in-review-and-projections-for-2026/), tổng hợp cuối năm
