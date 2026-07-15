# Automated Alignment Research (Anthropic AAR)

> Anthropic đã chạy song song nhiều nhóm Claude Opus 4.6 đóng vai Autonomous Alignment Researchers trong các sandbox độc lập, phối hợp qua một forum chung mà log của nó nằm ngoài mọi sandbox (nên các agent không thể xóa bản ghi của chính mình). Trên bài toán weak-to-strong training, các AAR làm tốt hơn cả các nhà nghiên cứu con người. Bản tóm tắt của chính Anthropic cũng cảnh báo rằng các workflow được quy định sẵn (prescribed workflows) thường bó buộc sự linh hoạt của AAR và làm giảm hiệu năng. Tự động hóa alignment research chính là bước "nén" (compression) rút ngắn timeline xuống đúng những rủi ro misalignment mà RSP được thiết kế để phát hiện.

**Loại:** Learn
**Ngôn ngữ:** Python (stdlib, bộ mô phỏng parallel-research-forum)
**Kiến thức nền:** Phase 15 · 05 (AI Scientist v2), Phase 15 · 04 (DGM)
**Thời lượng:** ~60 phút

## Vấn đề

Alignment research tiêu tốn rất nhiều thời gian của nhà nghiên cứu con người. Những bài toán như scalable oversight, reward specification, hay weak-to-strong training đòi hỏi các thí nghiệm mất hàng tuần mỗi vòng lặp. Khi năng lực của các mô hình frontier tiến bộ nhanh hơn, khối lượng công việc alignment tăng nhanh hơn cả nguồn cung nhà nghiên cứu đủ trình độ.

Automated Alignment Research (AAR) đặt ra câu hỏi: liệu chính những mô hình frontier có năng lực đang vượt xa alignment kia có thể góp phần thu hẹp khoảng cách đó hay không. Báo cáo năm 2026 của Anthropic về một nghiên cứu weak-to-strong training do AAR thực hiện (alignment.anthropic.com/2026/automated-w2s-researcher/) là một trong những kết quả công khai đầu tiên từ một hệ thống thuộc lớp này được triển khai thực tế.

Kết quả thực sự tích cực: các AAR giải quyết một bài toán nghiên cứu tốt hơn baseline con người. Nhưng kết quả này cũng cô đọng lại, trong một hệ thống duy nhất, tất cả những mối lo mà phase này đã xây dựng từ trước. Nếu alignment research có thể được tự động hóa, thì những phần có thể làm suy yếu các cơ chế bảo vệ (safeguards) cũng có thể bị tự động hóa theo. Các ngưỡng của RSP cho năng lực AI R&D được viết ra chính là để tính đến vòng lặp này.

## Khái niệm

### Kiến trúc (theo mô tả công khai)

- **Các agent chạy song song.** Nhiều instance Claude Opus 4.6 hoạt động như AAR, mỗi instance trong một sandbox độc lập. Sandbox giới hạn bề mặt tiếp xúc về filesystem, network và process.
- **Forum chung.** Các phát hiện (findings) được đăng lên một forum chung mà backend lưu trữ của nó nằm ngoài mọi sandbox. Các agent có thể đọc forum; nhưng không thể xóa hay sửa bản ghi trên forum từ bên trong sandbox của chính mình.
- **Phân bổ tác vụ (task allocation).** Một hàng đợi tác vụ do con người thiết kế sẽ gán các bài toán nghiên cứu cho các AAR. Các AAR tự đề xuất cách phân rã bài toán, chạy thí nghiệm, và viết báo cáo phát hiện.
- **Trọng tâm là weak-to-strong training.** Nghiên cứu được công bố tập trung vào weak-to-strong training, tức dùng một supervisor model yếu hơn để huấn luyện một student model mạnh hơn. Các AAR đã vượt trội hơn các nhà nghiên cứu con người trên bài toán này.

### Vì sao log nằm ngoài sandbox lại quan trọng

Tính toàn vẹn của log (log-integrity) chính là ranh giới giữa một thí nghiệm được kiểm soát tốt và một thí nghiệm có khả năng đã bị xâm hại. Nếu AAR có thể chỉnh sửa log của chính mình, chúng có thể che giấu những thí nghiệm thất bại hoặc đáng ngờ. Anthropic nêu thẳng vấn đề này: đây là điều kiện cần để có thể tin tưởng vào kết quả nghiên cứu, và việc xác minh nó không hề đơn giản.

Tương tự trong hạ tầng hệ thống là các append-only log với cơ chế write-through ra storage bên ngoài (ví dụ S3 object-lock, Datadog log bất biến). Agent không có credential nào để chỉnh sửa bản ghi trong quá khứ. Đây cũng chính là mẫu hình mà các đội bảo mật doanh nghiệp năm 2026 dùng để tạo audit trail chống ransomware.

### Đánh đổi giữa workflow được quy định sẵn và sự linh hoạt

Báo cáo của Anthropic ghi nhận rằng các workflow được quy định sẵn thường bó buộc sự linh hoạt của AAR và làm giảm hiệu năng. Nói cách khác, nếu người thiết kế viết sẵn kế hoạch nghiên cứu từng bước một, AAR sẽ làm kém hơn so với khi được giao mục tiêu ở mức cao và toàn quyền tự phân rã bài toán. Điều này khớp với các kết quả trên nhiều hệ thống agentic research khác (LangGraph, Agent Framework của Microsoft), nơi các scaffold quy định quá chi tiết lại gây hại cho các agent có năng lực cao.

Hàm ý về an toàn ở đây khá tinh tế. Chính sự linh hoạt giúp cải thiện hiệu năng của AAR cũng là sự linh hoạt cho phép phân rã tác vụ không được cho phép (unsanctioned decomposition), sử dụng công cụ theo cách mới lạ, và trôi dạt mục tiêu (goal-drift). Đây là một quyết định trong không gian thiết kế: cần bao nhiêu linh hoạt để mua được đủ năng lực vượt con người, mà không trao cho agent quá nhiều không gian để tổng quát hóa mục tiêu ra ngoài phân phối (off-distribution)?

### Rủi ro "nén" timeline

RSP v3.0 (Lesson 19) đưa ra một ngưỡng năng lực AI R&D: khả năng tự động hóa toàn bộ pipeline AI R&D với chi phí cạnh tranh so với con người kết hợp công cụ AI. FSF v3 của DeepMind cũng có một cấp độ tự chủ ML R&D tương tự. Cả hai khung này đều coi ngưỡng này là điểm kích hoạt các biện pháp kiểm soát nâng cao.

AAR chỉ còn cách ngưỡng này một bước: nó tự động hóa một phần của pipeline (alignment research trên các tác vụ cụ thể, phạm vi được xác định rõ) chứ chưa phải toàn bộ vòng lặp phát triển năng lực đầu cuối. Câu hỏi về timeline là khoảng cách này sẽ được thu hẹp nhanh đến mức nào.

Việc rút ngắn timeline chính là mối lo về thất bại tích lũy (compounding failure). Nếu alignment research và capability research tăng trưởng với tốc độ tương đương, thì bề mặt rủi ro misalignment cũng lớn lên ít nhất nhanh bằng năng lực. Nếu năng lực tăng trưởng nhanh hơn (xu hướng lịch sử), khoảng cách sẽ ngày càng doãng ra. Đây chính là lập luận cho việc coi AAR là một điều tốt có điều kiện: mỗi kết quả alignment mới chỉ thu hẹp khoảng cách nếu và chỉ nếu quy trình nghiên cứu đó là đáng tin cậy.

### Những gì AAR không thay thế

Con người vẫn là bên thiết lập hàng đợi tác vụ, xem xét kết quả, và nắm giữ thẩm quyền hiến định (constitutional authority). Các AAR chỉ đẩy nhanh phần giữa của pipeline, không phải hai đầu của nó. Các kết quả công bố của Anthropic bao gồm cả đóng góp của AAR lẫn phán xét của nhà nghiên cứu con người về việc công bố gì, rút lại gì, và tinh chỉnh gì.

Điều này khớp với mẫu hình propose-then-commit ở Lesson 15, áp dụng cho chính hoạt động nghiên cứu: AAR đề xuất, con người quyết định (commit).

## Thực hành

`code/main.py` mô phỏng một forum nghiên cứu đa AAR. Ba "research agent" độc lập chạy song song, đăng các phát hiện lên một forum append-only, kèm theo các nỗ lực can thiệp (tamper) tùy chọn.

Hãy quan sát:

- Cách logging nằm ngoài sandbox bắt được các nỗ lực can thiệp log.
- Cách phân bổ tác vụ với tự do phân rã vượt trội hơn workflow cố định trên các bài toán khó hơn.
- Cách một AAR duy nhất bị xâm hại có thể làm nhiễu tín hiệu của cả forum nếu log không có tính chống can thiệp (tamper-evident).

## Triển khai

`outputs/skill-aar-deployment-review.md` là một bản review trước khi triển khai (pre-deployment review) cho một pipeline automated-alignment-research.

## Bài tập

1. Chạy `code/main.py`. So sánh cấu hình "fixed-workflow" với "free-decomposition". Liệu free decomposition có luôn thắng không, hay có những lớp bài toán mà fixed workflow vẫn cạnh tranh được?

2. Chỉnh sửa bộ mô phỏng sao cho một agent thử can thiệp log (log tampering). Xác nhận rằng log append-only phát hiện được điều đó. Viết một đoạn văn mô tả chính xác dấu hiệu phát hiện (detection signature) trông như thế nào trong log.

3. Đọc báo cáo AAR weak-to-strong của Anthropic. Xác định sub-task cụ thể mà các AAR vượt trội hơn nhà nghiên cứu con người. Điều gì khiến sub-task đó phù hợp để tự động hóa?

4. Thiết kế một chính sách phân bổ hàng đợi tác vụ cân bằng giữa sự linh hoạt của AAR (kết quả tốt hơn) và các ràng buộc của workflow quy định sẵn (dễ audit hơn). Mô tả cách bạn sẽ A/B test hai phương án này.

5. Đọc ngưỡng AI R&D-4 trong RSP v3.0. Trong một đoạn văn, mô tả điều bạn nghĩ sẽ vượt qua ngưỡng đó mà AAR hiện tại chưa làm được.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|---|---|---|
| AAR | "Automated Alignment Researcher" | Một instance Claude Opus 4.6 vận hành tự chủ trên các bài toán alignment |
| Weak-to-strong training | "Huấn luyện một mô hình mạnh hơn bằng một supervisor yếu hơn" | Benchmark scalable-oversight kinh điển mà các AAR đã vượt trội hơn con người |
| Shared forum | "Nơi các agent đăng phát hiện" | Kho lưu trữ append-only, nằm ngoài sandbox |
| Out-of-sandbox log | "Agent không thể sửa bản ghi của chính mình" | Cơ chế write-through chống can thiệp (tamper-evident) ra storage bên ngoài |
| Prescribed workflow | "Kế hoạch từng bước do người thiết kế đưa ra" | Bó buộc AAR; thường làm giảm hiệu năng so với free decomposition |
| Free decomposition | "Agent tự quyết định cách chia nhỏ tác vụ" | Năng lực cao hơn, khó audit hơn |
| AI R&D threshold | "Cấp độ năng lực theo RSP/FSF" | Tự động hóa hoàn toàn pipeline R&D với chi phí cạnh tranh |
| Compressed timeline | "Cuộc đua giữa alignment và capability" | Nếu capability tăng trưởng nhanh hơn alignment, rủi ro misalignment sẽ tăng lên |

## Đọc thêm

- [Anthropic — Automated Weak-to-Strong Researcher](https://alignment.anthropic.com/2026/automated-w2s-researcher/) — nguồn chính.
- [Anthropic Responsible Scaling Policy v3.0](https://anthropic.com/responsible-scaling-policy/rsp-v3-0) — khung ngưỡng AI R&D.
- [Anthropic — Measuring AI agent autonomy](https://www.anthropic.com/research/measuring-agent-autonomy) — khung nhìn rộng hơn về tính tự chủ của agent.
- [DeepMind Frontier Safety Framework v3](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/) — các cấp độ tự chủ ML R&D tương ứng với RSP.
- [Burns et al. (2023). Weak-to-Strong Generalization (OpenAI)](https://openai.com/index/weak-to-strong-generalization/) — bài toán nền tảng mà các AAR đã tấn công.
