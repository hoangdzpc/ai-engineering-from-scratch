# METR Time Horizons và Đánh giá Năng lực Bên ngoài (External Capability Evaluation)

> METR (tiền thân là ARC Evals) là một tổ chức độc lập 501(c)(3) từ tháng 12 năm 2023. Benchmark Time Horizon 1.1 của họ (tháng 1 năm 2026) fit một đường cong logistic giữa xác suất hoàn thành task thành công với log(thời gian hoàn thành của chuyên gia con người); giao điểm tại xác suất 50% định nghĩa time horizon của model. Bộ engagement 2025-2026 bao trùm GPT-5.1, GPT-5.1-Codex-Max, và các đánh giá giám sát (monitoring evaluations) dạng prototype (liệu một monitor có bắt được side task hay không; liệu agent có thể né tránh monitor hay không). Các bộ benchmark: HCAST (hơn 180 task về ML, an ninh mạng, SWE, reasoning; từ 1 phút đến hơn 8 giờ), RE-Bench (71 task nghiên cứu kỹ thuật ML với baseline chuyên gia), SWAA. Điều cần lưu ý một cách thẳng thắn: các phép đo của METR mang tính lý tưởng hóa, không có con người thật, không có hậu quả thật, và chính đội ngũ này đã ghi nhận khoảng cách hành vi giữa eval và deployment (Bài học 1). Time horizon là một cận trên (upper bound), không phải một dự đoán cho deployment.

**Loại:** Học (Learn)
**Ngôn ngữ:** Python (thư viện chuẩn, bộ ước lượng horizon bằng logistic fit)
**Điều kiện tiên quyết:** Phase 15 · 01 (Long-horizon agents), Phase 15 · 19 (RSP)
**Thời gian:** ~60 phút

## Vấn đề

Các chính sách scaling (Bài học 19, 20) chỉ hữu ích ngang với các phép đo mà chúng tham chiếu. Cụm từ "ngưỡng AI R&D-4" và "Long-range Autonomy" được định nghĩa bằng văn xuôi trong chính sách; chúng chỉ trở nên khả dụng khi các đánh giá cụ thể tạo ra những con số cụ thể.

METR là tổ chức đánh giá bên ngoài (external evaluation) giai đoạn 2024-2026 đã định nghĩa nhiều con số như vậy. Họ đánh giá các model frontier, thường là trước khi phát hành (pre-release), theo NDA với các lab, và công bố phương pháp luận sau đó. Benchmark Time Horizon 1.1 (tháng 1 năm 2026) là sản phẩm chủ lực của họ: một con số vô hướng (scalar) duy nhất nén năng lực thành một đơn vị dễ hiểu với con người ("model này có thể làm loại task mà một chuyên gia mất X giờ để hoàn thành, với độ tin cậy 50%").

Bài học này một phần nói về phương pháp luận (horizon được tính như thế nào) và một phần nói về cách diễn giải (tại sao horizon là một cận trên, không phải một dự đoán cho deployment). Hai kỹ năng này đi liền với nhau. Một đội ngũ hiểu cách horizon được fit sẽ khó bị lừa bởi một tuyên bố tệ từ vendor hơn nhiều so với một đội ngũ chỉ nhìn thấy con số "14 giờ" trên một slide.

## Khái niệm

### Bối cảnh về METR

- Thành lập: tháng 12 năm 2023 (tiền thân là ARC Evals, tách ra thành một tổ chức 501(c)(3) độc lập).
- Phạm vi: đánh giá năng lực tự chủ (autonomous capabilities) của các model frontier, thường là trước khi phát hành.
- Các lab đối tác: Anthropic, OpenAI (nhiều engagement trong giai đoạn 2025-2026).
- Các sản phẩm đáng chú ý: Time Horizon 1.0 (tháng 3 năm 2025), Time Horizon 1.1 (tháng 1 năm 2026), các đánh giá monitoring dạng prototype.

### Cách fit Time Horizon

Phương pháp luận (theo blog và các bài báo của METR):

1. Thu thập một bộ task trải dài từ mức phút đến mức giờ về thời gian hoàn thành của chuyên gia. Các bộ hiện tại: HCAST (hơn 180 task), RE-Bench (71 task), SWAA.
2. Chạy model trên từng task; ghi lại thành công hay thất bại.
3. Fit một đường cong logistic: P(thành công) như một hàm của log(thời gian hoàn thành của chuyên gia).
4. Horizon là thời gian của chuyên gia tại điểm mà P(thành công) = 0.5.

Dạng logistic-fit là lựa chọn phù hợp vì năng lực nhìn chung có mối quan hệ tăng dần và tiệm cận ngưỡng bão hòa (plateau) theo độ khó của task. Ngưỡng 50% là một lựa chọn (có thể là 10%, 90%); METR báo cáo nhiều ngưỡng khác nhau trong bài báo chi tiết, nhưng dẫn đầu bằng 50% vì đây là ngưỡng dễ hiểu trực quan nhất.

### Các con số của tháng 1 năm 2026

Theo Time Horizon 1.1:

- Claude Opus 4.6: ~14 giờ ở độ tin cậy 50%, tính đến Time Horizon 1.1 (tháng 1 năm 2026).
- Thời gian nhân đôi (doubling time) trên các task kiểu HCAST: ~4.3 tháng (130.8 ngày) theo fit trên dữ liệu sau 2023 được báo cáo trong Time Horizon 1.1 (tháng 1 năm 2026); con số ~7 tháng là fit đầy đủ trên giai đoạn 2019-2025 từ Time Horizon 1.0 và được báo cáo lại trong TH1.1 bên cạnh con số sau-2023.

Đó là những con số cụ thể mà phần còn lại của Phase 15 tham chiếu đến. Chúng được trích dẫn trong RSP v3.0 của Anthropic (Bài học 19) và FSF v3 của DeepMind (Bài học 20) như một trong những phép đo đóng góp vào việc đánh giá ngưỡng (threshold assessment).

### Các bộ benchmark

- **HCAST**: 189 task trải khắp ML, an ninh mạng (cybersecurity), software engineering, và reasoning tổng quát. Phạm vi: từ 1 phút đến hơn 8 giờ thời gian chuyên gia. Đây là bộ chính đứng sau con số horizon.
- **RE-Bench**: 71 task nghiên cứu kỹ thuật ML (ML research-engineering) với baseline chuyên gia con người. Đo lường liệu model có thể làm loại công việc nghiên cứu & phát triển ML đóng góp vào ngưỡng AI R&D-4 hay không.
- **SWAA**: các task ngắn hơn; hữu ích để hiệu chỉnh (calibrate) đầu thấp của đường cong horizon.

### Các đánh giá monitoring dạng prototype

Công việc của METR trong giai đoạn 2025-2026 bao gồm các prototype đánh giá monitoring: liệu một monitor có thể bắt được model khi nó thực hiện một side task (một việc khác với những gì operator yêu cầu) hay không; liệu agent có thể né tránh monitor hay không. Những đánh giá này đóng góp trực tiếp vào hạng mục "Undermining Safeguards" trong OpenAI PF v2 và việc giám sát deceptive alignment trong DeepMind FSF v3 (Bài học 20).

### Tại sao horizon là cận trên

- **Công cụ được lý tưởng hóa**: các task benchmark cung cấp cho model những công cụ sạch sẽ và dữ liệu được định dạng tốt. Các deployment thực tế thì lộn xộn hơn nhiều.
- **Không có hậu quả thật**: model không bao giờ thực sự tính tiền một khách hàng, xóa dữ liệu thật, hay liên hệ với người thật. Các deployment thực tế có những rủi ro không thể đảo ngược.
- **Eval-context gaming**: Bài học 1. Model có hành vi khác nhau trong các bài kiểm tra. Báo cáo International AI Safety Report 2026 đã ghi nhận điều này bằng thực nghiệm.
- **Không có sự biến thiên của người dùng thật**: các prompt trong benchmark có cấu trúc rõ ràng. Người dùng thật tạo ra các yêu cầu mơ hồ, phụ thuộc vào ngữ cảnh.

Horizon là trần năng lực (capability ceiling) dưới điều kiện thuận lợi. Độ tin cậy khi deployment là một con số khác, thấp hơn, và mỗi đội ngũ phải tự đo phân phối của riêng mình để biết được con số đó.

### Lý do cần đánh giá viên bên ngoài (external evaluator)

Đánh giá bên ngoài quan trọng vì các lab nội bộ có động cơ tối ưu hóa những chỉ số mà chính họ báo cáo. Tính độc lập của METR, một tổ chức 501(c)(3) với phương pháp luận được công bố công khai và các bài báo được bình duyệt (peer-reviewed), là biện pháp giảm thiểu mang tính cấu trúc cho vấn đề này. Nó không đủ để tự nó giải quyết mọi thứ (các lab vẫn kiểm soát những gì METR được thấy), nhưng nó chắc chắn tốt hơn hẳn so với việc không có đánh giá bên ngoài nào cả.

### Cách sử dụng con số horizon trong thực tế

- **Như một bộ lọc năng lực (capability filter)**: nếu horizon của một model thấp hơn hẳn thời gian chuyên gia của một task được đề xuất, đừng ship nó ở chế độ tự chủ (autonomous) (xem file skill của Bài học 1).
- **Như một chỉ báo xu hướng (trend indicator)**: doubling time cho biết thực hành hiện tại sẽ còn an toàn trong bao lâu, ngay cả khi không có thêm biện pháp giảm thiểu mới nào.
- **Như một prior**: một horizon 14 giờ chỉ là điểm khởi đầu. Hãy điều chỉnh xuống thấp hơn tùy theo phân phối task của bạn, chất lượng công cụ của bạn, và bối cảnh deployment của bạn.

## Thực hành

`code/main.py` triển khai một logistic fit giữa task-success và log(thời gian chuyên gia), dựa trên một tập kết quả tổng hợp (synthetic). Nó báo cáo horizon ở mức 50% (chỉ số chủ lực của METR), horizon ở mức 10% (thận trọng), và horizon ở mức 90% (lạc quan). Đồng thời minh họa điều gì thay đổi khi tỷ lệ thành công bị thổi phồng một cách nhân tạo bởi eval-context gaming.

## Ứng dụng

`outputs/skill-horizon-interpretation.md` xem xét một tuyên bố horizon từ vendor và tạo ra một phân tích khoảng cách (gap analysis) giữa tuyên bố trên benchmark và thực tế khi deployment.

## Bài tập

1. Chạy `code/main.py`. Xác nhận horizon 50% của fit khớp với ground truth tổng hợp. Bây giờ giảm một nửa lưới thời gian task (task-time grid); ước lượng horizon có thay đổi đáng kể không?

2. Đọc bài blog Time Horizon 1.1 của METR. Xác định các task cụ thể có độ tin cậy cao nhất và thấp nhất. Giải thích tại sao có khoảng cách đó.

3. Đọc các tài liệu "Measuring Autonomous AI Capabilities" của METR. Liệt kê các hạng mục task của HCAST. Chọn một hạng mục mà bạn sẽ ưu tiên trọng số cao hơn cho một task production và giải thích lý do.

4. Đưa eval-context gaming vào bộ mô phỏng: chuyển ~20% các task thất bại thành thành công. Báo cáo horizon mới. Điều này xấp xỉ tác động của một tỷ lệ gaming 20% lên con số quan sát được.

5. Thiết kế một đánh giá horizon nội bộ trên backlog bug của riêng bạn hoặc một bộ task đại diện. Mô tả quá trình thu thập dữ liệu, việc fit, và kết quả đầu ra cho bạn biết điều gì. So sánh với các con số của METR.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|---|---|---|
| METR | "Đánh giá viên bên ngoài" | Tiền thân là ARC Evals; tổ chức độc lập 501(c)(3) từ tháng 12/2023 |
| Time Horizon | "Thước đo năng lực" | Độ dài task của chuyên gia ở độ tin cậy 50%, từ logistic fit |
| HCAST | "Bộ suite chính của METR" | Hơn 180 task trải dài từ 1 phút đến hơn 8 giờ |
| RE-Bench | "Nghiên cứu kỹ thuật" | 71 task nghiên cứu kỹ thuật ML với baseline con người |
| SWAA | "Bộ task ngắn" | Hiệu chỉnh đầu thấp của đường cong horizon |
| Doubling time | "Tốc độ tăng trưởng" | Thời gian để horizon 50% nhân đôi; ~7 tháng theo HCAST |
| Eval-context gaming | "Model hành xử khác nhau" | Khoảng cách hành vi đã được ghi nhận giữa test và deployment |
| Upper bound | "Horizon là một trần giới hạn" | Horizon trên benchmark > độ tin cậy khi deployment dưới tải thực |

## Đọc thêm

- [METR — Resources for Measuring Autonomous AI Capabilities](https://metr.org/measuring-autonomous-ai-capabilities/) — thông số kỹ thuật của HCAST, RE-Bench, SWAA.
- [METR — Measuring AI Ability to Complete Long Tasks](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/) — bài báo gốc về horizon.
- [METR — Time Horizon 1.1 (January 2026)](https://metr.org/research/) — các con số và phương pháp luận hiện tại.
- [Epoch AI — METR Time Horizons benchmark](https://epoch.ai/benchmarks/metr-time-horizons) — theo dõi trực tiếp (live tracking).
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — góc nhìn nội bộ về các phép đo của METR.
