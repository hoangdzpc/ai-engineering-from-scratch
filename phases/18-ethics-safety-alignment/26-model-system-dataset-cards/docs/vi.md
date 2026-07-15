# Model, System, và Dataset Cards

> Ba định dạng tài liệu cấu trúc nên tính minh bạch của AI. Model Cards (Mitchell et al. 2019), giống như nhãn dinh dưỡng cho model: training data, các phân tích định lượng phân rã theo nhóm (disaggregated analyses), các cân nhắc về đạo đức, những lưu ý cần biết (caveats); chỉ 0.3% model card trên Hugging Face có ghi các cân nhắc đạo đức (Oreamuno et al. 2023). Datasheets for Datasets (Gebru et al. 2018, CACM), động lực xây dựng, thành phần dữ liệu, quy trình thu thập, gán nhãn, phân phối, bảo trì; theo lối tương tự như datasheet của linh kiện điện tử. Data Cards (Pushkarna et al., Google 2022), chi tiết được phân lớp theo dạng module (telescopic, periscopic, microscopic) đóng vai trò như "boundary object" cho nhiều nhóm độc giả khác nhau. Các phát triển 2024-2025: sinh tự động bằng LLM (CardGen, Liu et al. 2024); mức độ chi tiết của model card tương quan với việc tăng tới 29% lượt tải trên HF (Liang et al. 2024); các attestation có thể xác minh (Laminator, Duddu et al. 2024); bổ sung báo cáo tính bền vững cho carbon/nước (Jouneaux et al. tháng 7/2025); các card theo quy định EU/ISO đang xuất hiện. System Cards (Sidhpurwala 2024; công trình về tính minh bạch cấp hệ thống của Meta; "Blueprints of Trust" arXiv:2509.20394), tài liệu hóa toàn bộ hệ thống AI từ đầu đến cuối, bao gồm các năng lực bảo mật, bảo vệ chống prompt-injection, phát hiện rò rỉ dữ liệu (data-exfiltration detection), sự phù hợp với các giá trị con người.

**Loại:** Build
**Ngôn ngữ:** Python (thư viện chuẩn, công cụ sinh model-card + datasheet + system-card)
**Kiến thức cần có trước:** Phase 18 · 18 (các framework an toàn), Phase 18 · 24 (quy định pháp lý)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Mô tả được model card gốc của Mitchell et al. 2019 và datasheet của Gebru et al. 2018.
- Mô tả được cách phân lớp telescopic/periscopic/microscopic của Data Cards.
- Mô tả được System Cards và phạm vi bao phủ đầu-cuối của chúng.
- Nêu được ba phát triển trong giai đoạn 2024-2025 (sinh tự động, attestation có thể xác minh, báo cáo tính bền vững).

## Vấn đề

Các khung pháp lý (Bài 24) và chính sách an toàn của các lab (Bài 18) đều yêu cầu tài liệu hóa. Các định dạng tài liệu đã phát triển từ mức riêng cho model (model card) sang mức riêng cho dataset (datasheet) rồi đến mức riêng cho toàn hệ thống (system card). Mỗi định dạng giải quyết một phạm vi minh bạch khác nhau. Công việc tự động hóa và attestation có thể xác minh trong 2024-2025 nhắm vào vấn đề lâu năm là mức độ áp dụng (adoption) còn thấp.

## Khái niệm

### Model Cards (Mitchell et al. 2019)

Các mục:
- Thông tin chi tiết về model.
- Mục đích sử dụng dự kiến.
- Các yếu tố (factor) (các yếu tố nhân khẩu học hoặc môi trường liên quan để đánh giá).
- Các chỉ số (metric).
- Dữ liệu đánh giá.
- Dữ liệu huấn luyện.
- Phân tích định lượng (phân rã theo các yếu tố).
- Các cân nhắc về đạo đức.
- Lưu ý và khuyến nghị.

Vấn đề về mức độ áp dụng: cuộc kiểm toán của Oreamuno et al. 2023 trên các model card của Hugging Face phát hiện chỉ 0.3% có ghi các cân nhắc đạo đức.

### Datasheets for Datasets (Gebru et al. 2018)

Theo lối tương tự datasheet của linh kiện điện tử. Các mục:
- Động lực (tại sao dataset được tạo ra).
- Thành phần (dataset chứa những gì).
- Quy trình thu thập (dataset được xây dựng như thế nào).
- Gán nhãn (nếu có).
- Cách sử dụng (mục đích dự kiến, mục đích bị cấm, rủi ro).
- Phân phối.
- Bảo trì.

Được công bố trên CACM năm 2021. Datasheet là tài liệu ở tầng thượng nguồn; model card phụ thuộc vào tính chính xác của datasheet.

### Data Cards (Pushkarna et al., Google 2022)

Chi tiết được phân lớp theo dạng module. Ba mức độ phóng to:
- **Telescopic.** Tóm tắt mức cao dành cho người không chuyên.
- **Periscopic.** Tổng quan mức trung dành cho các nhà thực hành ML.
- **Microscopic.** Tài liệu chi tiết ở mức feature dành cho kiểm toán viên.

Khung tư duy "boundary object": các nhóm độc giả khác nhau trích xuất những thông tin khác nhau từ cùng một tài liệu.

### System Cards

Phạm vi: toàn bộ hệ thống AI đầu-cuối, bao gồm model + safety stack + bối cảnh triển khai. Các mục thường bao gồm:
- Năng lực bảo mật.
- Bảo vệ chống prompt-injection.
- Phát hiện rò rỉ dữ liệu (data-exfiltration detection).
- Sự phù hợp với các giá trị con người đã nêu.
- Ứng phó sự cố.

Công trình của Sidhpurwala 2024 và công trình về tính minh bạch cấp hệ thống của Meta. "Blueprints of Trust" (arXiv:2509.20394) chính thức hóa System Card như phần bổ trợ ở tầng triển khai cho Model Cards.

### Các phát triển 2024-2025

- **CardGen (Liu et al. 2024).** Sinh model card tự động bằng LLM; báo cáo cho thấy tính khách quan cao hơn nhiều card do con người viết trên các trường tiêu chuẩn hóa của Mitchell 2019.
- **Tương quan với lượt tải (Liang et al. 2024).** Model card càng chi tiết thì tương quan với tỷ lệ tải xuống trên HF tăng tới 29%, cho thấy áp lực áp dụng giờ đây đến từ thị trường, không chỉ từ tuân thủ pháp lý.
- **Laminator (Duddu et al. 2024).** Attestation có thể xác minh thông qua TEE phần cứng / chữ ký mật mã học, cho phép model card mang theo bằng chứng cho tuyên bố (proof-of-claim), chứ không chỉ là tuyên bố suông.
- **Tính bền vững (Jouneaux et al. tháng 7/2025).** Bổ sung các trường về carbon, nước, và dấu chân năng lượng tính toán; các tiêu chuẩn ISO đang manh nha hình thành.
- **Các card theo quy định pháp lý.** Chương Minh bạch trong Bộ Quy tắc Thực hành GPAI của EU AI Act (Bài 24) yêu cầu model card như một artifact tuân thủ.

### Vị trí của bài này trong Phase 18

Bài 24-25 là các tầng pháp lý và CVE. Bài 26 là tầng tài liệu hóa. Bài 27 là quản trị dữ liệu huấn luyện, là tầng thượng nguồn của datasheet. Bài 28 là hệ sinh thái nghiên cứu sản sinh ra các đánh giá được tham chiếu trong các card.

## Thực hành

`code/main.py` sinh ra một model card, datasheet, và system card tối giản cho một triển khai mẫu (toy deployment). Mỗi loại đều tuân theo cấu trúc mục chuẩn. Bạn có thể xem xét định dạng và so sánh ba phạm vi này.

## Sản phẩm bàn giao

Bài này tạo ra `outputs/skill-card-audit.md`. Với một model card, datasheet, hoặc system card cho trước, công cụ này kiểm toán mức độ bao phủ các mục, mức độ phân rã định lượng, và liệu có attestation có thể xác minh hay không.

## Bài tập

1. Chạy `code/main.py`. Xem xét các card được sinh ra. Xác định các mục còn yếu (chỉ có placeholder) và nêu rõ bằng chứng nào sẽ giúp củng cố chúng.

2. Mở rộng model card với một phân tích định lượng phân rã theo hai nhóm nhân khẩu học (Bài 20).

3. Đọc Oreamuno et al. 2023 về tỷ lệ áp dụng 0.3%. Đề xuất một thay đổi cấu trúc cho đặc tả model card để tăng mức độ áp dụng mục cân nhắc đạo đức.

4. Laminator (Duddu et al. 2024) dùng TEE để tạo attestation có thể xác minh. Thiết kế một trường trong model card mang theo attestation mật mã học cho một kết quả đánh giá và mô tả vai trò của bên xác minh (verifier).

5. Viết một System Card (System Card, không phải Model Card) cho một trong các dự án trước đây của bạn hoặc một triển khai giả định. Xác định mục có giá trị cao nhất đối với kiểm toán viên bên thứ ba.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| Model Card | "card kiểu Mitchell" | Tài liệu chuẩn cho các model ML theo Mitchell et al. 2019 |
| Datasheet | "datasheet kiểu Gebru" | Tài liệu chuẩn cho dataset theo Gebru et al. 2018 |
| Data Card | "card kiểu Pushkarna" | Tài liệu dữ liệu phân lớp theo module của Google 2022 |
| System Card | "card triển khai" | Tài liệu hóa hệ thống AI đầu-cuối, bao gồm cả safety stack |
| Boundary object | "nhiều độc giả, một tài liệu" | Khung tư duy của Data Cards: cùng một tài liệu phục vụ nhiều nhóm độc giả khác nhau |
| Verifiable attestation | "attestation kiểu Laminator" | Bằng chứng mật mã học hoặc TEE gắn kèm với một tuyên bố trong tài liệu |
| Sustainability field | "dấu chân carbon / nước" | Trường bổ sung mới nổi năm 2025 cho hạch toán môi trường |

## Đọc thêm

- [Mitchell et al. — Model Cards for Model Reporting (arXiv:1810.03993, FAT* 2019)](https://arxiv.org/abs/1810.03993), model card kinh điển
- [Gebru et al. — Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010), bài báo về datasheet
- [Pushkarna et al. — Data Cards (Google 2022)](https://arxiv.org/abs/2204.01075), tài liệu dữ liệu phân lớp
- [Sidhpurwala et al. — Blueprints of Trust (arXiv:2509.20394)](https://arxiv.org/abs/2509.20394), sự chính thức hóa System Card
