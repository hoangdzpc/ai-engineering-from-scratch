# Regulatory Frameworks - EU, US, UK, Korea

> Bốn chế độ regulatory chính định hình bức tranh quản trị AI năm 2026. EU AI Act (có hiệu lực từ 1/8/2024) - các hành vi bị cấm (prohibited practices) và AI literacy áp dụng từ 2/2/2025; các nghĩa vụ GPAI áp dụng từ 2/8/2025; áp dụng toàn diện cùng yêu cầu minh bạch theo Article 50 từ 2/8/2026; các hệ thống GPAI legacy và high-risk embedded từ 2/8/2027; mức phạt lên tới 15 triệu EUR hoặc 3% doanh thu toàn cầu. GPAI Code of Practice (10/7/2025): ba chương gồm Transparency, Copyright, Safety and Security, với 12 cam kết; việc enforcement bắt đầu từ tháng 8/2026. UK AISI đổi tên thành AI Security Institute (tháng 2/2025): việc đổi tên cho thấy phạm vi hoạt động được thu hẹp lại. US AISI đổi tên thành CAISI (tháng 6/2025): Center for AI Standards and Innovation trực thuộc NIST, chuyển hướng sang lập trường pro-growth (ủng hộ tăng trưởng). Korean AI Framework Act (thông qua tháng 12/2024, có hiệu lực tháng 1/2026): Article 12 thiết lập một AISI trực thuộc MSIT; bắt buộc các công ty AI nước ngoài phải có đại diện tại địa phương, thực hiện risk assessment, và áp dụng các biện pháp an toàn cho AI có tác động lớn (high-impact) và generative AI.

**Loại:** Learn
**Ngôn ngữ:** không có
**Điều kiện tiên quyết:** Phase 18 · 18 (frontier frameworks), Phase 18 · 27 (data governance)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Mô tả các risk tier của EU AI Act (prohibited, high-risk, general-purpose, limited-risk) và mốc thời gian tháng 8/2025 / tháng 8/2026 / tháng 8/2027.
- Mô tả ba chương của GPAI Code of Practice và đối tượng provider mà mỗi chương ràng buộc.
- Mô tả các đợt đổi tên năm 2025: UK AISI thành AI Security Institute; US AISI thành CAISI; và ý nghĩa của mỗi lần đổi tên đối với định hướng chính sách.
- Nêu được điều khoản cốt lõi của Korea's AI Framework Act.

## Vấn đề

Các lab framework (Lesson 18) chỉ mang tính tự nguyện (voluntary). Còn regulatory framework thì mang tính bắt buộc (compulsory). Giai đoạn 2024-2026 chứng kiến làn sóng đầu tiên của các quy định AI toàn diện chính thức có hiệu lực. Các deployer phải ánh xạ (map) các kiểm soát kỹ thuật (technical controls) sang các nghĩa vụ regulatory tương ứng; cách ánh xạ này khác nhau tùy theo từng jurisdiction (khu vực pháp lý).

## Khái niệm

### EU AI Act

**Có hiệu lực từ 1/8/2024.** Cấu trúc phân theo risk tier:

- **Prohibited practices** (Article 5). Gồm social scoring, nhận diện sinh trắc học từ xa theo thời gian thực (real-time remote biometric identification) ở nơi công cộng (có ngoại lệ cho law enforcement), và thao túng mang tính bóc lột (exploitative manipulation) đối với các nhóm dễ bị tổn thương. Áp dụng từ 2/2/2025.
- **High-risk systems** (Annex III). Bao gồm các lĩnh vực việc làm (employment), giáo dục, tín dụng, thực thi pháp luật, tư pháp, di trú. Yêu cầu conformity assessment, risk management, logging, và tính minh bạch (transparency).
- **General-Purpose AI (GPAI) models**. Áp dụng từ 2/8/2025. Mọi provider GPAI đều có nghĩa vụ; các GPAI có systemic-risk (compute huấn luyện >1e25 FLOP) còn có thêm các nghĩa vụ bổ sung.
- **Limited-risk systems**. Nghĩa vụ minh bạch theo Article 50 (gắn nhãn nội dung do AI tạo ra). Áp dụng từ 2/8/2026.

Mốc thời gian:
- 2/2/2025: prohibited practices + AI literacy.
- 2/8/2025: GPAI + governance.
- 2/8/2026: áp dụng toàn diện + minh bạch theo Article 50 + mức phạt lên tới 15 triệu EUR / 3% doanh thu toàn cầu.
- 2/8/2027: GPAI legacy + high-risk embedded.

Ủy ban châu Âu (Commission) đã đề xuất điều chỉnh mốc thời gian cho high-risk lên 16 tháng vào cuối năm 2025.

### GPAI Code of Practice

Công bố ngày 10/7/2025. Gồm ba chương:

- **Transparency.** Áp dụng cho mọi provider GPAI.
- **Copyright.** Áp dụng cho mọi provider GPAI.
- **Safety and Security.** Áp dụng cho các provider GPAI có systemic-risk (ước tính khoảng 5-15 công ty).

Tổng cộng 12 cam kết. Một Signatory Taskforce do AI Office chủ trì phụ trách việc triển khai. Việc enforcement bắt đầu từ 2/8/2026; trước thời điểm đó, việc tuân thủ với thiện chí (good-faith compliance) vẫn được chấp nhận.

### Transparency Code cho Article 50

Bản dự thảo đầu tiên công bố ngày 17/12/2025. Bản dự thảo thứ hai vào tháng 3/2026. Phiên bản chính thức vào tháng 6/2026. Bao gồm việc gắn nhãn nội dung do AI tạo ra, kể cả deepfake, đây chính là lớp regulatory đòi hỏi công nghệ watermarking đã học ở Lesson 23.

### UK AI Security Institute (tháng 2/2025)

Đổi tên từ AI Safety Institute. Việc đổi tên này thu hẹp phạm vi: bỏ đi các khung tiếp cận (framing) về algorithmic bias và tự do ngôn luận (free speech); tập trung vào bảo mật năng lực frontier (frontier capability security). Đã mở mã nguồn (open-sourced) công cụ đánh giá Inspect (tháng 5/2024). Hợp tác với Redwood (Lesson 10) về các control safety case.

### US CAISI (tháng 6/2025)

Chính quyền Trump chuyển đổi AI Safety Institute của NIST thành Center for AI Standards and Innovation. Sự chuyển dịch này hướng tới các "chính sách AI thúc đẩy tăng trưởng" (pro-growth AI policies), theo phát biểu của Phó Tổng thống Vance tại Paris AI Action Summit. Giảm bớt trọng tâm vào đánh giá trước khi triển khai (pre-deployment evaluation); tăng trọng tâm vào việc hỗ trợ tiêu chuẩn và đổi mới sáng tạo. Đây là đối trọng trong nước (domestic counterweight) với lập trường regulatory của EU AI Act.

### Korean AI Framework Act

Thông qua tháng 12/2024. Ban hành (enacted) tháng 1/2025. Có hiệu lực từ tháng 1/2026. Hợp nhất 19 dự luật AI riêng lẻ.

Article 12 thiết lập một AISI trực thuộc Bộ Khoa học và ICT (Ministry of Science and ICT, MSIT). Bắt buộc:
- Các công ty AI nước ngoài hoạt động tại Hàn Quốc phải có đại diện tại địa phương (local representative).
- Thực hiện risk assessment đối với các hệ thống AI "có tác động lớn" (high-impact).
- Áp dụng các biện pháp an toàn cho generative AI và AI có tác động lớn.

Đây là jurisdiction đầu tiên ở châu Á có một quy định AI toàn diện mang tính horizontal (bao trùm mọi lĩnh vực).

### Động lực giữa các jurisdiction

- EU: nghiêm ngặt, phân theo risk tier, mức phạt nặng. Là chuẩn mực (benchmark) cho các quy định gần với privacy.
- US: ủng hộ đổi mới sáng tạo (innovation-favouring), phi tập trung (decentralized), các bang (ví dụ California AB 2013, xem Lesson 27) lấp vào khoảng trống ở cấp liên bang.
- UK: tập trung hẹp vào bảo mật (security), có hạ tầng đánh giá (evaluation infrastructure) mạnh.
- Korea: do MSIT dẫn dắt, tập trung vào các provider nước ngoài.

Đây là các triết lý regulatory cạnh tranh nhau. Các deployer hoạt động ở nhiều jurisdiction phải tuân thủ theo quy định nghiêm ngặt nhất, và trong năm 2026, đó thường là EU AI Act.

### Vị trí của bài học này trong Phase 18

Lesson 18 là về governance mang tính tự nguyện từ các lab; Lesson 24 là về regulatory; Lesson 25 là về một nhóm CVE mới nổi dành cho các hệ thống AI; Lesson 26-27 đề cập đến tài liệu hóa (model card) và quản trị dữ liệu huấn luyện (training-data governance).

## Thực hành

Không có code. Hãy đọc các nguồn tài liệu gốc (primary sources) của EU AI Act: văn bản quy định (regulation text), GPAI Code of Practice, và framework Inspect của UK AISI. Ánh xạ (map) việc triển khai (deployment) của bạn với các nghĩa vụ áp dụng cho từng jurisdiction.

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-regulatory-map.md`. Với một mô tả deployment cho trước, tài liệu này ánh xạ các jurisdiction áp dụng, các phân loại tier trong từng jurisdiction, các nghĩa vụ theo từng jurisdiction, và cấu trúc mốc thời gian (deadline).

## Bài tập

1. Đọc EU AI Act (regulation 2024/1689) và GPAI Code of Practice (10/7/2025). Xác định ba nghĩa vụ áp dụng cho mọi provider GPAI và ba nghĩa vụ chỉ áp dụng cho GPAI có systemic-risk.

2. Một deployment được thực hiện bởi một công ty Mỹ, chạy trên hạ tầng EU, và phục vụ người dùng Hàn Quốc. Ba jurisdiction nào áp dụng, và với mỗi vấn đề thực chất thì quy định nào ràng buộc?

3. Việc đổi tên của UK AI Security Institute làm thu hẹp phạm vi. Hãy lập luận cả ủng hộ lẫn phản đối cách tiếp cận thu hẹp này. Xác định giả định chính sách (policy assumption) mà mỗi lập trường dựa vào.

4. Khung tiếp cận "pro-growth" của CAISI là một sự tách khỏi mô hình AI safety institute giai đoạn 2022-2024. Xác định hai thay đổi chính sách có thể đo lường được (measurable policy shift) xuất phát từ khung tiếp cận này.

5. Korea's AI Framework Act yêu cầu các provider nước ngoài phải có đại diện tại địa phương. Hãy mô tả các tác động về mặt vận hành (operational implication) đối với một công ty ở Bay Area đang phục vụ người dùng Hàn Quốc.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| EU AI Act | "quy định (the regulation)" | Quy định AI mang tính horizontal, dựa trên risk tier; có hiệu lực từ tháng 8/2024 |
| GPAI | "general-purpose AI" | Các mô hình foundation lớn; nhóm systemic-risk có thêm các nghĩa vụ bổ sung |
| Article 50 | "nghĩa vụ minh bạch" | Gắn nhãn nội dung do AI tạo ra; áp dụng từ tháng 8/2026 |
| UK AISI | "AI Security Institute" | Đổi tên tháng 2/2025; tập trung hẹp hơn vào frontier security |
| CAISI | "US center for AI standards" | Đổi tên tháng 6/2025 từ AI Safety Institute; lập trường pro-growth |
| Korean AI Framework Act | "quy định horizontal do MSIT dẫn dắt" | Luật AI toàn diện đầu tiên ở châu Á; có hiệu lực từ tháng 1/2026 |
| Systemic-risk GPAI | "ngưỡng 1e25 FLOP" | Tier có thêm nghĩa vụ bổ sung; ước tính ràng buộc khoảng 5-15 công ty |

## Đọc thêm

- [EU AI Act text (Regulation 2024/1689)](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai) - văn bản quy định và mốc thời gian
- [GPAI Code of Practice (10 July 2025)](https://digital-strategy.ec.europa.eu/en/library/final-version-general-purpose-ai-code-practice) - code gồm ba chương
- [UK AI Security Institute (renamed Feb 2025)](https://www.gov.uk/government/organisations/ai-security-institute) - trang chính thức
- [CSET - South Korea AI Framework Act Analysis (2025)](https://cset.georgetown.edu/publication/south-korea-ai-law-2025/) - phân tích về Korean framework
