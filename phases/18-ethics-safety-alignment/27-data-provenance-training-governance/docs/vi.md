# Data Provenance and Training-Data Governance

> EU AI Act yêu cầu các tiêu chuẩn opt-out có thể đọc được bằng máy (machine-readable) cho GPAI trước tháng 8/2025 (thông qua ngoại lệ TDM của EU Copyright Directive). California AB 2013 (ký ban hành 2024), luật minh bạch dữ liệu huấn luyện cho Generative AI, yêu cầu các nhà phát triển công bố bản tóm tắt các dataset với 12 trường bắt buộc. Sự hội tụ quan điểm của các DPA (Data Protection Authority) năm 2025 về legitimate interest: Irish DPC (21/5/2025) chấp nhận việc Meta huấn luyện LLM trên nội dung công khai first-party của người dùng trưởng thành ở EU/EEA kèm các biện pháp bảo vệ, sau ý kiến của EDPB; Tòa án Khu vực Cấp cao Cologne (23/5/2025) bác đơn yêu cầu cấm; DPA Hamburg dừng thủ tục khẩn cấp; UK ICO (23/9/2025) đưa ra phản hồi quản lý tích cực đối với các biện pháp bảo vệ khi LinkedIn huấn luyện AI (minh bạch, đơn giản hóa opt-out, kéo dài thời gian phản đối) và tiếp tục giám sát, đây không phải là một sự chấp thuận chính thức. ANPD của Brazil (2/7/2024) đình chỉ việc Meta xử lý dữ liệu vì thiếu minh bạch thông tin; biện pháp phòng ngừa này được gỡ bỏ vào 30/8/2024 sau khi Meta nộp kế hoạch tuân thủ. Vấn đề cốt lõi về tính không thể đảo ngược (irreversibility): các khung cookie-consent được thiết kế cho việc theo dõi thời gian thực, có thể đảo ngược; một khi dữ liệu đã nằm trong trọng số của model, việc xóa bỏ có chọn lọc (surgical erasure) là bất khả thi, không có cơ chế right-to-erasure thực tế theo GDPR cho các mạng neural đã huấn luyện. Cửa sổ tuân thủ (compliance window) nằm ở thời điểm thu thập dữ liệu. Data Provenance Initiative (dataprovenance.org, Longpre, Mahari, Lee và cộng sự, "Consent in Crisis", tháng 7/2024): một cuộc khảo sát quy mô lớn cho thấy AI data commons đang suy giảm nhanh chóng khi các nhà xuất bản bổ sung các hạn chế robots.txt.

**Type:** Learn
**Languages:** Python (stdlib, công cụ sinh khung scaffolding 12 trường theo California AB 2013)
**Prerequisites:** Phase 18 · 24 (regulatory), Phase 18 · 26 (cards)
**Time:** ~60 phút

## Learning Objectives

- Mô tả 12 trường bắt buộc của California AB 2013 về minh bạch dữ liệu huấn luyện cho Generative AI.
- Trình bày quan điểm năm 2025 của các DPA về việc huấn luyện LLM dựa trên legitimate interest (Irish DPC, UK ICO, Hamburg, Cologne).
- Mô tả vấn đề tính không thể đảo ngược: tại sao right-to-erasure của GDPR không có tương đương thực tế cho các mạng neural đã huấn luyện.
- Trình bày phát hiện "Consent in Crisis" của Data Provenance Initiative.

## The Problem

Quản trị dữ liệu huấn luyện (training-data governance) là bước thượng nguồn của mọi model card (Bài 26) và nghĩa vụ pháp lý (Bài 24). Trong giai đoạn 2024-2025, khung pháp lý đã hội tụ về ba nguyên tắc: hạ tầng opt-out, công bố thông tin theo từng dataset, và các ngoại lệ dựa trên legitimate interest cho dữ liệu công khai. Các nhà cung cấp không tuân thủ ngay tại thời điểm thu thập dữ liệu thì không thể khắc phục ở các bước sau.

## The Concept

### California AB 2013

Ký ban hành năm 2024. Tài liệu phải được đăng công khai trước hoặc vào ngày 1/1/2026 đối với các hệ thống được phát hành từ ngày 1/1/2022 trở về sau. Section 3111(a) yêu cầu các nhà phát triển công bố bản tóm tắt cấp cao về các dataset dùng để huấn luyện, gồm 12 mục theo luật định:
1. Nguồn hoặc chủ sở hữu của các dataset.
2. Mô tả cách các dataset phục vụ mục đích của hệ thống AI.
3. Số lượng data point trong dataset (được phép nêu khoảng ước lượng; ước tính cho các dataset động).
4. Mô tả loại data point (loại nhãn đối với dataset có gán nhãn; đặc điểm chung đối với dataset không gán nhãn).
5. Dataset có chứa dữ liệu được bảo vệ bởi copyright, trademark, hoặc patent hay không, hoặc hoàn toàn thuộc public domain.
6. Dataset được mua hay được cấp phép (licensed).
7. Dataset có chứa personal information hay không (theo Cal. Civ. Code §1798.140(v)).
8. Dataset có chứa aggregate consumer information hay không (theo Cal. Civ. Code §1798.140(b)).
9. Việc làm sạch, xử lý, hoặc chỉnh sửa khác bởi nhà phát triển, kèm mục đích dự kiến.
10. Khoảng thời gian dữ liệu được thu thập, kèm thông báo nếu việc thu thập vẫn đang diễn ra.
11. Ngày các dataset được sử dụng lần đầu trong quá trình phát triển.
12. Hệ thống có sử dụng hoặc liên tục sử dụng synthetic data generation hay không.

Mục 12 (synthetic data) là điểm mới so với datasheets của Gebru và cộng sự năm 2018. Mục 7 (personal information) kích hoạt các nghĩa vụ theo Privacy Rights Act (CPRA). Luật này miễn trừ cho các hệ thống về bảo mật/toàn vẹn, vận hành máy bay, và các hệ thống chỉ phục vụ an ninh quốc gia thuộc liên bang (Section 3111(b)).

### EU AI Act (Bài 24) và TDM opt-out

Ngoại lệ text-and-data-mining của EU Copyright Directive cho phép huấn luyện trên nội dung công khai trừ khi rightholder từ chối (opt-out). Chương Copyright trong EU AI Act GPAI Code of Practice yêu cầu các nhà cung cấp GPAI phải tôn trọng các tín hiệu opt-out có thể đọc được bằng máy (robots.txt, tuyên bố "No AI Training" của C2PA, v.v.).

### Sự hội tụ quan điểm của các DPA năm 2025 về legitimate interest

Irish DPC (21/5/2025): kế hoạch của Meta huấn luyện trên nội dung công khai first-party của người dùng trưởng thành ở EU/EEA được chấp nhận kèm các biện pháp bảo vệ, sau ý kiến của EDPB. Tòa án Khu vực Cấp cao Cologne (23/5/2025) bác đơn yêu cầu cấm đối với Meta: cơ chế opt-out là đủ. DPA Hamburg dừng thủ tục khẩn cấp để đảm bảo tính nhất quán trên toàn EU. UK ICO (23/9/2025) đưa ra phản hồi quản lý tích cực, không phải một sự chấp thuận chính thức, đối với việc LinkedIn nối lại huấn luyện AI kèm các biện pháp bảo vệ tương tự và tiếp tục giám sát.

Nguyên tắc chung: legitimate interest có thể biện minh cho việc huấn luyện trên nội dung công khai first-party kèm cơ chế opt-out. Consent không phải là điều kiện bắt buộc.

### ANPD của Brazil (tháng 6/2024)

Đình chỉ việc Meta xử lý dữ liệu người dùng Brazil cho mục đích huấn luyện AI vì thiếu minh bạch thông tin. Kết quả khác so với các DPA của EU, ANPD ưu tiên tính minh bạch hơn là tính hợp lệ của legitimate interest.

### Vấn đề tính không thể đảo ngược

Cookie-consent được thiết kế cho việc theo dõi thời gian thực, có thể đảo ngược. Dữ liệu huấn luyện thì khác: một khi dữ liệu đã đi vào trọng số của model, việc xóa bỏ có chọn lọc là bất khả thi. Huấn luyện lại từ đầu là biện pháp khắc phục toàn diện duy nhất, và điều này tốn kém đến mức không khả thi.

Các biện pháp khắc phục một phần:
- **Unlearning.** Xóa bỏ mang tính xấp xỉ; được đo lường bằng MIA (Bài 22).
- **Định vị dựa trên influence function.** Xác định các trọng số chịu ảnh hưởng nhiều nhất từ dữ liệu đó; cập nhật có chọn lọc.
- **Fine-tune-suppression.** Huấn luyện model để từ chối đưa ra output bắt nguồn từ dữ liệu đó.

Không biện pháp nào giải quyết triệt để vấn đề này. Cửa sổ tuân thủ nằm ở thời điểm thu thập dữ liệu.

### Data Provenance Initiative

dataprovenance.org. Longpre, Mahari, Lee và cộng sự, "Consent in Crisis" (tháng 7/2024): một cuộc khảo sát quy mô lớn về AI training data commons. Phát hiện: các nhà xuất bản đang bổ sung các hạn chế robots.txt với tốc độ ngày càng tăng. Phần "commons" mở cho việc huấn luyện đang thu hẹp nhanh chóng. Từ 2023 sang 2024, khoảng 25% các nguồn dữ liệu huấn luyện hàng đầu đã bổ sung một hình thức hạn chế nào đó. Hệ quả: khả năng có sẵn dữ liệu huấn luyện trong tương lai phụ thuộc vào các mô hình thu thập dữ liệu mới (licensing, sinh dữ liệu tổng hợp, khuyến khích sự tham gia tự nguyện).

### Where this fits in Phase 18

Bài 26 là tài liệu ở cấp độ model. Bài 27 là quản trị ở cấp độ dataset. Cùng nhau, chúng tạo nên lớp minh bạch (transparency layer). Bài 28 khảo sát hệ sinh thái nghiên cứu xoay quanh các vấn đề này.

## Use It

`code/main.py` sinh ra một khung scaffold tóm tắt dataset gồm 12 trường tuân thủ California AB 2013 cho một dataset mẫu (toy dataset). Bạn có thể điền vào các trường và quan sát trường nào kích hoạt các nghĩa vụ liên quan đến privacy hoặc copyright.

## Ship It

Bài học này tạo ra `outputs/skill-provenance-check.md`. Với một dataset được dùng để huấn luyện, nó kiểm tra mức độ bao phủ 12 trường theo AB 2013, mức độ tuân thủ hạ tầng opt-out, sự phù hợp với quan điểm của các DPA, và đánh giá rủi ro về tính không thể đảo ngược.

## Exercises

1. Chạy `code/main.py`. Tạo bản tóm tắt 12 trường cho một dataset mẫu và xác định trường nào còn thiếu thông tin chi tiết.

2. Cơ chế TDM opt-out của EU Copyright Directive có thể đọc được bằng máy. Đề xuất một định dạng chuẩn cho tín hiệu opt-out này và so sánh với robots.txt và "No AI Training" của C2PA.

3. Đọc "Consent in Crisis" (tháng 7/2024) của Data Provenance Initiative. Mô tả ba loại nội dung bị hạn chế nhanh nhất và lập luận về một hệ quả kinh tế.

4. Sự hội tụ quan điểm của các DPA năm 2025 chấp nhận legitimate interest cho việc huấn luyện trên nội dung công khai. Xây dựng một kịch bản trong đó legitimate interest không đủ để biện minh, và xác định cơ sở pháp lý mà nhà cung cấp cần thay thế.

5. Phác thảo một bản manifest về provenance của dữ liệu huấn luyện, kết hợp các trường của AB 2013 với một chuỗi provenance được ký bằng C2PA cho mỗi dataset. Xác định một rào cản kỹ thuật và một rào cản pháp lý.

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|------------------------|
| AB 2013 | "luật California" | Luật minh bạch dữ liệu huấn luyện cho Generative AI; 12 trường bắt buộc |
| TDM exception | "text-and-data-mining" | Ngoại lệ dữ liệu huấn luyện của EU Copyright Directive kèm cơ chế opt-out |
| Legitimate interest | "cơ sở pháp lý của EU" | Cơ sở theo GDPR Article 6 có thể biện minh cho việc huấn luyện trên nội dung công khai |
| Opt-out signal | "tín hiệu no-train đọc được bằng máy" | robots.txt, "No AI Training" của C2PA, TDM.Reservation |
| Irreversibility | "không thể un-train" | Dữ liệu trong trọng số model không thể xóa bỏ có chọn lọc |
| Unlearning | "xóa bỏ mang tính xấp xỉ" | Các can thiệp sau huấn luyện nhằm giảm sự phụ thuộc của model vào dữ liệu cụ thể |
| Consent in Crisis | "cuộc khảo sát của DPI" | Phát hiện tháng 7/2024 về tốc độ hạn chế robots.txt ngày càng tăng |

## Further Reading

- [California AB 2013](https://leginfo.legislature.ca.gov/faces/billNavClient.xhtml?bill_id=202320240AB2013) — Luật minh bạch dữ liệu huấn luyện cho Generative AI
- [EU AI Act + GPAI Code of Practice (Bài 24)](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai) — Chương Copyright
- [Longpre, Mahari, Lee và cộng sự — Consent in Crisis (dataprovenance.org, tháng 7/2024)](https://www.dataprovenance.org/consent-in-crisis-paper) — Khảo sát của DPI
- [IAPP — Các sửa đổi GDPR trong EU Digital Omnibus (2025)](https://iapp.org/news/a/eu-digital-omnibus-amendments-to-gdpr-to-facilitate-ai-training-miss-the-mark) — Bối cảnh pháp lý
