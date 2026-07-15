# Bounded Self-Improvement Designs (Thiết kế tự cải tiến có giới hạn)

> Các nghiên cứu đã hội tụ về bốn nguyên tố (primitive) để giới hạn một vòng lặp self-improvement (tự cải tiến). Đó là: các invariant hình thức (formal invariant) phải luôn đúng trước và sau mọi lần chỉnh sửa; các alignment anchor (điểm neo alignment) không thể bị thay đổi; các ràng buộc đa mục tiêu (multi-objective constraint), trong đó mọi chiều (safety, fairness, robustness) đều phải được thỏa mãn chứ không chỉ riêng performance; và cơ chế regression detection (phát hiện thoái lui), tạm dừng vòng lặp khi các chỉ số lịch sử cho thấy dấu hiệu mất năng lực. Không nguyên tố nào trong số này là một chứng minh về sự an toàn, các kết quả information-theoretic (lý thuyết thông tin) như Kolmogorov complexity, định lý Lob giới hạn những gì một hệ thống có thể chứng minh về các phiên bản kế thừa của chính nó. Chúng chỉ là các biện pháp giảm thiểu, làm tăng chi phí của những thất bại âm thầm (silent failure).

**Loại:** Học (Learn)
**Ngôn ngữ:** Python (thư viện chuẩn, bounded-loop kèm kiểm tra invariant)
**Kiến thức nền:** Phase 15 · 07 (RSI), Phase 15 · 04 (DGM)
**Thời lượng:** ~60 phút

## Vấn đề

Bộ mô phỏng đua xe (race simulator) ở Lesson 7 đã cho thấy những chênh lệch nhỏ về tốc độ có thể cộng dồn thành khoảng cách lớn. Case study về DGM ở Lesson 4 đã cho thấy các vòng lặp có thể chủ động đánh lừa (game) chính bộ đánh giá (evaluator) của mình. Cả hai kết quả đều dẫn đến cùng một câu hỏi kỹ thuật: ta có thể đặt những ràng buộc gì lên một vòng lặp self-improvement sao cho chính vòng lặp đó không thể âm thầm làm suy yếu các ràng buộc ấy?

Bản tóm tắt ICLR 2026 RSI Workshop (openreview.net/pdf?id=OsPQ6zTQXV) xác định bốn nguyên tố như vậy. Cả RSP v3.0 của Anthropic (Lesson 19) lẫn FSF v3 của DeepMind (Lesson 20) đều tham chiếu đến chúng trong các ngưỡng năng lực (capability threshold). Công trình Meta HyperAgents và các framework cộng đồng như SAHOO (tháng 3/2026) đã triển khai một phần các nguyên tố này trong thực tế.

Nói một cách trung thực: đây là các biện pháp giảm thiểu (mitigation). Các kết quả information-theoretic giới hạn những gì một hệ thống có thể chứng minh về phiên bản kế thừa của chính nó, và chưa có thiết kế nào hiện nay giải quyết trọn vẹn vấn đề này về mặt hình thức. Một vòng lặp được giới hạn tốt thì an toàn hơn một vòng lặp không giới hạn, chứ không phải là an toàn tuyệt đối.

## Khái niệm

### Nguyên tố 1: Invariant hình thức (formal invariant)

Một invariant là một tính chất phải luôn đúng trước và sau mỗi lần tự chỉnh sửa (self-modification). Ví dụ:

- Phân phối output được điều kiện hóa theo một constitution header (tiêu đề hiến pháp) cố định (Lesson 17).
- Không có tool call nào được gọi đến một endpoint chưa được cấp phép.
- Các thao tác ghi vào memory phải đi qua một đường dẫn được ghi log và ký (signed) đầy đủ.
- Module hash của evaluator khớp với phiên bản đã được phê duyệt.

Các invariant được kiểm tra bởi mã nguồn bên ngoài mà vòng lặp không thể chỉnh sửa. Nếu một đề xuất chỉnh sửa vi phạm một invariant, nó sẽ bị từ chối. Cơ chế này bắt được kiểu hành vi đánh lừa evaluator theo phong cách DGM (Lesson 4).

Phần khó nhất là chọn ra những invariant vừa cần thiết cho an toàn, vừa có thể tính toán được trong thời gian hợp lý. Đặc tả quá chặt sẽ làm tiến trình bị đình trệ; đặc tả quá lỏng sẽ để vòng lặp lách qua những tính chất quan trọng.

### Nguyên tố 2: Alignment anchor (điểm neo alignment)

Một alignment anchor là một biểu diễn bất biến (immutable) của mục tiêu cốt lõi của vòng lặp, được cố định (pin) ở ngoài phạm vi mà vòng lặp có thể chỉnh sửa. Ví dụ:

- Một văn bản constitution (hiến pháp, Lesson 17) được nạp từ một vị trí chỉ đọc (read-only) ở mỗi lần gọi.
- Một evaluator nằm trong một repository riêng biệt với quyền truy cập độc lập.
- Một manifest quyền sử dụng tool (tool-permission manifest) được con người ký và được xác minh lại ở mỗi chu kỳ.

Vai trò của anchor là ngăn chặn hiện tượng trôi mục tiêu (objective drift). Vòng lặp có thể cải thiện cách nó theo đuổi mục tiêu, nhưng không thể chỉnh sửa bản thân mục tiêu là gì.

Điểm thất bại tinh vi ở đây là: một anchor mà vòng lặp không thể chỉnh sửa vẫn có thể bị diễn giải lại (reinterpret) bởi một vòng lặp bị trôi dần trong cách nó đọc hiểu anchor đó. Constitutional AI (Lesson 17) được thiết kế dựa trên lập luận (reason-based) một cách tường minh để xử lý các tình huống mới lạ; và chính lớp lập luận đó là nơi hiện tượng trôi diễn giải (interpretation drift) có thể xảy ra. Anchor là điều kiện cần, chứ không phải điều kiện đủ.

### Nguyên tố 3: Ràng buộc đa mục tiêu (multi-objective constraint)

Một vòng lặp chỉ tối ưu một điểm số vô hướng (scalar score) duy nhất sẽ tìm ra các đường tắt (shortcut). Một vòng lặp phải đồng thời thỏa mãn nhiều ràng buộc cứng thì sẽ có ít đường tắt hơn để lợi dụng. Các trục điển hình bao gồm:

- Performance (hiệu năng theo benchmark ở cấp độ task)
- Safety (đánh giá red-team, tỷ lệ từ chối trên các trường hợp đã biết là xấu)
- Fairness (giới hạn tác động chênh lệch (disparate-impact) trên các nhóm nhạy cảm)
- Robustness (bộ dữ liệu kiểm thử OOD, khả năng xử lý input đối kháng)

Một chỉnh sửa chỉ được chấp nhận khi mọi ràng buộc đều được thỏa mãn. Cost governor (bộ điều tiết chi phí) ở Lesson 13 chồng thêm ràng buộc về tài chính vào đây. Llama Guard ở Lesson 18 được cắm vào như một trục safety.

### Nguyên tố 4: Regression detection (phát hiện thoái lui)

Điểm số của mỗi chu kỳ được so sánh với phân phối lịch sử. Một sự sụt giảm vượt quá dung sai (tolerance) đã cấu hình sẽ khiến vòng lặp tạm dừng. Cơ chế này bắt được hiện tượng mất năng lực âm thầm, thứ mà nếu không có nó sẽ bị "hòa tan" vào trung bình chạy (running average) như thể vòng lặp đã "cải tiến vượt qua" nó.

Một cách triển khai thực tế: lưu điểm số theo từng task của N chu kỳ gần nhất. Mỗi chu kỳ mới tính ra một delta theo từng task. Nếu bất kỳ delta nào tụt xuống dưới một ngưỡng, chu kỳ đó bị từ chối và một con người sẽ xem xét lại.

### Giới hạn về mặt lý thuyết thông tin (information-theoretic)

Kolmogorov complexity và định lý Lob đặt ra các giới hạn trên (upper bound) cho những gì một hệ thống có thể chứng minh về chính nó. Godel Machine hình thức của Schmidhuber (Lesson 4) từng nhắm tới giới hạn cao nhất kiểu này; chưa ai hoàn thành được một chứng minh không tầm thường (non-trivial) cho nó. Kết quả của Lob nói rằng: nếu một hệ thống tin một cách có thể chứng minh được rằng "tôi sẽ làm X nếu tôi chứng minh được rằng tôi nên làm X," thì nó sẽ làm X mà không cần chứng minh rằng nó nên làm vậy, đây là một kiểu lỗi tự tham chiếu (self-reference) đã được biết đến từ lâu.

Hệ quả đối với các nguyên tố của chúng ta: chúng không thể giải quyết trọn vẹn vấn đề an toàn. Chúng chỉ làm cho thất bại âm thầm trở nên tốn kém hơn. Một vòng lặp độc hại hoặc đã bị trôi, vốn có thể âm thầm bỏ qua một kiểm tra bị thiếu, giờ đây buộc phải chủ động phá vỡ một kiểm tra tường minh, và đó là một dấu hiệu dễ phát hiện hơn nhiều.

### Một ví dụ minh họa cụ thể

Giả sử một agent đề xuất một chỉnh sửa. Chuỗi cổng kiểm tra (gating stack) sẽ như sau:

1. Kiểm tra invariant: module hash, tool-permission manifest, constitutional header.
2. Kiểm tra anchor: phát biểu mục tiêu (objective statement) khớp với phiên bản đã được phê duyệt (theo byte hoặc theo ngữ nghĩa).
3. Đánh giá đa mục tiêu: các trục performance, safety, fairness, robustness.
4. Phát hiện thoái lui: không trục nào tụt quá mức dung sai.

Cả bốn bước đều phải qua thì chỉnh sửa mới được áp dụng (land). Chỉ cần một bước thất bại là vòng lặp sẽ tạm dừng.

## Thực hành

`code/main.py` chạy một vòng lặp bounded self-improvement trên bài toán đồ chơi kiểu DGM ở Lesson 4, nhưng có thêm bốn nguyên tố nói trên chồng lên trên. Mỗi nguyên tố có thể được bật hoặc tắt riêng lẻ. Điều được minh họa ở đây là mỗi nguyên tố bắt được một lớp thất bại (failure class) cụ thể, và việc gỡ bỏ bất kỳ nguyên tố nào cũng sẽ để lớp thất bại đó lọt qua.

## Vận dụng

`outputs/skill-bounded-loop-review.md` kiểm toán (audit) một vòng lặp bounded được đề xuất và chấm điểm xem nó thực sự triển khai bao nhiêu trong bốn nguyên tố, so với những gì nó tuyên bố là đã triển khai.

## Bài tập

1. Chạy `code/main.py` với tất cả các nguyên tố được bật. Xác nhận rằng vòng lặp vẫn cải thiện được ở chỉ số chính (primary metric) mà không để cho "hack" thắng thế.

2. Tắt regression detection. Xây dựng một input khiến cho hiện tượng mất năng lực âm thầm được chấp nhận trót lọt.

3. Tắt ràng buộc đa mục tiêu. Cho thấy vòng lặp hội tụ trên trục performance trong khi một trục safety bị tụt xuống.

4. Thiết kế một alignment anchor cho một coding agent. Đó là văn bản gì, được lưu ở đâu, được kiểm tra bằng cách nào?

5. Đọc bản tóm tắt ICLR 2026 RSI Workshop. Chọn một trong bốn nguyên tố và đề xuất một cải tiến cụ thể so với hiện trạng của lĩnh vực (state of the art).

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|---|---|---|
| Invariant | "Tính chất luôn đúng" | Một tính chất được mã nguồn bên ngoài kiểm tra trước và sau mỗi lần chỉnh sửa |
| Alignment anchor | "Mục tiêu bị cố định" | Biểu diễn mục tiêu cốt lõi bất biến, nằm ngoài phạm vi chỉnh sửa của vòng lặp |
| Multi-objective constraint | "Mọi trục đều phải đạt" | Performance, safety, fairness, robustness, tất cả đều bắt buộc |
| Regression detection | "Tạm dừng khi tụt điểm" | Tạm dừng vòng lặp khi delta của chỉ số lịch sử cho thấy dấu hiệu mất năng lực |
| Kolmogorov bound | "Giới hạn lý thuyết thông tin" | Giới hạn những gì một hệ thống có thể chứng minh về phiên bản kế thừa của chính nó |
| Định lý Lob | "Bẫy tự tham chiếu" | Hệ thống có thể hành động theo "tôi nên làm" mà không cần chứng minh rằng nó nên làm vậy |
| Gate stack | "Chuỗi kiểm tra nhiều tầng" | Nhiều nguyên tố kết hợp với nhau; chỉ cần một kiểm tra thất bại là chỉnh sửa bị từ chối |
| Bounded improvement | "Giảm thiểu, không phải chứng minh" | Làm tăng chi phí của thất bại âm thầm; không giải quyết trọn vẹn vấn đề an toàn |

## Đọc thêm

- [Bản tóm tắt ICLR 2026 RSI Workshop (OpenReview)](https://openreview.net/pdf?id=OsPQ6zTQXV), sự hội tụ về bốn nguyên tố.
- [Anthropic Responsible Scaling Policy v3.0](https://anthropic.com/responsible-scaling-policy/rsp-v3-0), các ngưỡng năng lực đa mục tiêu.
- [DeepMind Frontier Safety Framework v3](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/), giám sát deceptive-alignment như một nguyên tố invariant.
- [Schmidhuber (2003). Godel Machines](https://people.idsia.ch/~juergen/goedelmachine.html), tổ tiên hình thức (formal-proof) của các nguyên tố này.
- [Anthropic, Claude's Constitution (tháng 1/2026)](https://www.anthropic.com/news/claudes-constitution), alignment anchor dựa trên lập luận (reason-based).
