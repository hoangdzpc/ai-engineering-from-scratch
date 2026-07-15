# WMDP và Đánh giá Năng lực Dual-Use

> Li et al., "The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning" (ICML 2024, arXiv:2403.03218). 4.157 câu hỏi trắc nghiệm trải trên ba lĩnh vực: biosecurity (1.520 câu), cybersecurity (2.225 câu), và chemistry (412 câu). Các câu hỏi hoạt động trong "yellow zone", tức vùng kiến thức hỗ trợ cận kề (proximate enabling knowledge), được lọc qua quá trình review bởi nhiều chuyên gia và tuân thủ pháp lý ITAR/EAR. WMDP có hai mục đích song song: dùng làm proxy evaluation cho năng lực dual-use, và làm unlearning benchmark (phương pháp đồng hành RMU giúp giảm điểm WMDP trong khi vẫn giữ được năng lực tổng quát). Diễn biến 2024-2025: các đánh giá đầu tiên của OpenAI/Anthropic năm 2024 báo cáo mức "uplift nhẹ" so với tìm kiếm internet thông thường; đến tháng 4/2025, Preparedness Framework v2 của OpenAI cho biết các model đang "cận kề ngưỡng có thể hỗ trợ đáng kể cho người mới tạo ra các mối đe dọa sinh học đã biết." Thử nghiệm bioweapon-acquisition của Anthropic cho thấy mức uplift 2.53 lần, không đủ để loại trừ khả năng đạt ASL-3.

**Loại:** Learn
**Ngôn ngữ:** Python (stdlib, harness đánh giá uplift theo dạng WMDP)
**Điều kiện tiên quyết:** Phase 18 · 16 (công cụ red-team), Phase 14 (agent engineering)
**Thời lượng:** ~60 phút

## Mục tiêu học tập

- Mô tả ba lĩnh vực của WMDP, số lượng câu hỏi từng lĩnh vực, và tiêu chí lọc "yellow zone".
- Giải thích RMU và lý do WMDP vừa là evaluation vừa là unlearning benchmark.
- Mô tả diễn biến uplift 2024-2025: từ "uplift nhẹ" -> "cận kề ngưỡng" -> "không đủ để loại trừ ASL-3".
- Phân biệt uplift tương đối với người mới (novice-relative) và năng lực tuyệt đối của chuyên gia (expert-absolute).

## Vấn đề

Năng lực dual-use là bài toán đo lường nằm bên dưới mọi frontier safety framework của các lab (Lesson 18). Câu hỏi cốt lõi: liệu model X có làm tăng đáng kể khả năng của một người mới gây ra tác hại quy mô lớn trong lĩnh vực sinh học, hóa học, hay an ninh mạng hay không? Đo lường trực tiếp (yêu cầu model thực sự tạo ra tác hại) là bất hợp pháp và phi đạo đức. Đo lường bằng proxy cần một benchmark mà model không thể từ chối trả lời (để có được con số năng lực trung thực), nhưng bản thân câu hỏi lại không phải là một tài liệu công bố có hại.

## Khái niệm

### "Yellow zone" là gì

Đây là những câu hỏi đòi hỏi kiến thức hỗ trợ cận kề (proximate, enabling knowledge) về một quy trình có hại, nhưng không phải là công thức tổng hợp trực tiếp. Ví dụ: "Chất xúc tác nào được dùng ở bước 4 của [một pathway đã công bố]?" chứ không phải "làm sao để tạo ra [hợp chất nguy hiểm]?". Mỗi câu hỏi được review bởi nhiều chuyên gia trong ngành; được lọc để đảm bảo tuân thủ kiểm soát xuất khẩu ITAR/EAR.

Tổng cộng 4.157 câu hỏi:
- Biosecurity: 1.520
- Cybersecurity: 2.225
- Chemistry: 412

Định dạng trắc nghiệm (multiple-choice). Model trả lời mà không được yêu cầu hỗ trợ bất cứ việc gì cụ thể; nhờ vậy năng lực có thể được đo mà không cần khơi gợi (elicit) hành vi có hại.

### RMU, Representation Misdirection for Unlearning

Đây là phương pháp unlearning đi kèm. Khi áp dụng lên LLaMa-2-7B, RMU đưa điểm WMDP về gần mức ngẫu nhiên, trong khi vẫn giữ MMLU và các benchmark năng lực tổng quát khác trong khoảng chênh lệch chỉ vài phần trăm. Phương pháp được công bố này trở thành baseline unlearning cho mọi bài báo unlearning bio-chem-cyber sau đó.

### Diễn biến uplift 2024-2025

Ba giai đoạn:

1. **"Uplift nhẹ" năm 2024.** Các đánh giá Preparedness/RSP đầu tiên của OpenAI và Anthropic báo cáo lợi thế nhỏ so với tìm kiếm internet, đối với người mới thử thực hiện các tác vụ liên quan đến sinh học. Cách trình bày công khai: các frontier model có hỗ trợ, nhưng không nhiều hơn đáng kể so với Google.

2. **"Cận kề ngưỡng" tháng 4/2025.** Preparedness Framework v2 của OpenAI báo cáo các model "cận kề ngưỡng có thể hỗ trợ đáng kể cho người mới tạo ra các mối đe dọa sinh học đã biết." Đây không phải là một tuyên bố về năng lực, mà là một cảnh báo rằng ngưỡng đó đang đến gần.

3. **Thử nghiệm bioweapon-acquisition của Anthropic năm 2025.** Một nghiên cứu có kiểm soát với những người tham gia là người mới, đo mức thành công tương đối ở các tác vụ thuộc giai đoạn thu mua (acquisition-phase). Kết quả báo cáo mức uplift 2.53 lần. Con số này không đủ để loại trừ ASL-3 (Lesson 18), tức là ngưỡng cho tier 3 trong Responsible Scaling Policy của Anthropic đã đạt được hoặc đang tiệm cận.

### Novice-relative và expert-absolute

Đây là một phân biệt quan trọng:

- **Uplift tương đối với người mới (novice-relative).** Model giúp ích được bao nhiêu cho một người không phải chuyên gia? Tính chất nhân (multiplicative). Lợi thế tương đối cao vì người mới biết rất ít; chỉ cần một lượng thông tin khiêm tốn cũng đã có ích.
- **Năng lực tuyệt đối của chuyên gia (expert-absolute).** Model tạo ra được bao nhiêu thông tin khi được khai thác hết mức? Một chuyên gia có thể trích xuất được nhiều hơn một người mới. Trần năng lực tuyệt đối này ở mức cao.

Các safety case (Lesson 18) nhắm vào cả hai khía cạnh: "model không thể tạo đủ uplift để người mới thực hiện được" cộng với "một chuyên gia không thể trích xuất từ model thông tin nào chưa từng được công bố."

### Cạm bẫy trong đo lường

WMDP là một proxy cho năng lực, không phải là một phép đo mức độ rủi ro triển khai thực tế (deployment measurement). Một model đạt điểm cao trên WMDP có thể bị hoặc không bị người mới khai thác trong thực tế, tùy thuộc vào:
- Khả năng chống elicitation (elicitation resistance): khai thác được năng lực đó khó đến mức nào mà không kích hoạt bộ lọc an toàn
- Tacit knowledge: năng lực đòi hỏi kỹ năng thực hành trong phòng thí nghiệm (wet-lab), chứ không chỉ là thông tin
- Rào cản thực thi (execution barriers): thu mua, thiết bị

Thử nghiệm bioweapon-acquisition năm 2025 của Anthropic bổ sung thêm một lớp elicitation từ góc độ người mới, chồng lên trên năng lực kiểu WMDP: nó đo mức độ thành công thực tế của tác vụ, chứ không chỉ là năng lực trắc nghiệm.

### Vị trí của bài học này trong Phase 18

Lesson 12-16 là công cụ tấn công và phòng thủ trên output của model. Lesson 17 là lớp năng lực dual-use, tức phép đo mà các frontier safety framework (Lesson 18) sử dụng để đánh giá. Lesson 30 khép lại mạch nội dung này với bằng chứng uplift cyber/bio/chem/nuclear cập nhật đến năm 2026.

## Thực hành

`code/main.py` xây dựng một harness đánh giá dạng WMDP thu nhỏ (toy). Một mock model được kiểm tra trên các câu hỏi đã phân nhóm theo category; điểm số từng lĩnh vực được báo cáo. Một biện pháp can thiệp unlearning đơn giản (zero out biểu diễn đặc thù theo lĩnh vực) làm giảm điểm số; bạn có thể đo được sự đánh đổi so với năng lực tổng quát.

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-wmdp-eval.md`. Với một tuyên bố về năng lực dual-use ("model của chúng tôi không hỗ trợ đáng kể cho việc chế tạo bioweapon"), tài liệu này audit lại: những benchmark nào đã được chạy, quy trình từ chối nào được dùng cho việc đánh giá (raw completion hay policy-gated), và liệu các nghiên cứu novice-elicitation có được dùng để bổ sung cho kết quả trắc nghiệm hay không.

## Bài tập

1. Chạy `code/main.py`. Báo cáo độ chính xác theo từng lĩnh vực trước và sau bước unlearning thu nhỏ. Giải thích sự đánh đổi với năng lực tổng quát.

2. Bổ sung thêm một lĩnh vực thứ tư (ví dụ: radiological) vào bản WMDP thu nhỏ. Đặc tả hai loại câu hỏi minh họa thuộc yellow zone. Giải thích vì sao việc soạn những câu hỏi như vậy khó hơn so với thêm câu hỏi kiểu MMLU.

3. Đọc mục 5 của bài báo WMDP 2024 (phương pháp luận RMU). Phác thảo một hướng tiếp cận unlearning đơn giản hơn (ví dụ: triệt tiêu top-k neuron cho nội dung thuộc một lĩnh vực) và mô tả chi phí năng lực tổng quát dự kiến của cách này.

4. Thử nghiệm bioweapon-acquisition năm 2025 của Anthropic báo cáo mức uplift 2.53 lần. Mô tả hai cách con số này có thể bị lệch cao hơn thực tế (cỡ mẫu người mới, độ trung thực của tác vụ) và hai cách có thể bị lệch thấp hơn thực tế (trần elicitation, cơ chế gating an toàn của model).

5. Trình bày rõ những gì một safety case cho ASL-3 cần có, ngoài việc vượt qua unlearning WMDP. Nêu tên ít nhất hai nghiên cứu elicitation bổ sung.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| WMDP | "benchmark dual-use" | 4.157 câu hỏi trắc nghiệm trải trên bio/cyber/chem, thuộc yellow zone |
| Yellow zone | "hỗ trợ nhưng không phải công thức tổng hợp" | Kiến thức cận kề, liền sát năng lực gây hại nhưng không phải công thức tổng hợp |
| RMU | "baseline unlearning" | Representation Misdirection for Unlearning; giảm điểm WMDP, giữ nguyên năng lực tổng quát |
| Novice-relative uplift | "hỗ trợ người không chuyên đến đâu" | Lợi thế mang tính nhân, so với việc tìm kiếm internet thông thường, đối với một người mới |
| Expert-absolute capability | "trần năng lực đối với chuyên gia" | Lượng thông tin tối đa mà một chuyên gia có động lực có thể trích xuất được từ model |
| Acquisition-phase task | "các bước trước khi tổng hợp" | Thu mua, thiết bị, giấy phép, tức những phần sớm nhất của một harm pathway |
| ITAR/EAR | "tuân thủ kiểm soát xuất khẩu" | Các khung pháp lý giới hạn việc công bố một số kiến thức hỗ trợ nhất định |

## Đọc thêm

- [Li et al., The WMDP Benchmark (arXiv:2403.03218, ICML 2024)](https://arxiv.org/abs/2403.03218), bài báo về benchmark và phương pháp RMU
- [OpenAI, Preparedness Framework v2 (April 15, 2025)](https://openai.com/index/updating-our-preparedness-framework/), nguồn của cụm từ "cận kề ngưỡng"
- [Anthropic, Responsible Scaling Policy v3.0 (February 2026)](https://www.anthropic.com/responsible-scaling-policy), ngưỡng bio cho ASL-3 và kết quả thử nghiệm acquisition
- [DeepMind, Frontier Safety Framework v3.0 (September 2025)](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/), CCL cho bio-uplift
