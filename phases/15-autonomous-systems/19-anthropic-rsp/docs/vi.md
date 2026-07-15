# Anthropic Responsible Scaling Policy v3.0

> RSP v3.0 có hiệu lực từ 24/2/2026, thay thế chính sách năm 2023. Cơ chế giảm thiểu rủi ro hai tầng: những gì Anthropic sẽ tự làm một mình so với những gì được đóng khung như khuyến nghị cho toàn ngành (bao gồm cả tiêu chuẩn bảo mật RAND SL-4). Bổ sung Frontier Safety Roadmaps và Risk Reports như những tài liệu thường trực thay vì chỉ công bố một lần. Bỏ cam kết tạm dừng (pause commitment) của năm 2023. Đưa vào ngưỡng AI R&D-4: một khi vượt qua ngưỡng này, Anthropic phải công bố một affirmative case xác định các rủi ro misalignment và biện pháp giảm thiểu. Claude Opus 4.6 chưa vượt ngưỡng này. Anthropic phát biểu trong thông báo v3.0 rằng "việc khẳng định chắc chắn loại trừ khả năng này đang trở nên khó khăn". SaferAI từng chấm RSP 2023 ở mức 2.2; họ hạ điểm v3.0 xuống 1.9, đưa Anthropic vào nhóm "yếu" (weak) cùng với OpenAI và DeepMind. Các ngưỡng định tính (qualitative) đã thay thế các cam kết định lượng (quantitative) của năm 2023; việc loại bỏ điều khoản tạm dừng là bước thụt lùi rõ rệt nhất.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, engine ra quyết định theo ngưỡng RSP)
**Điều kiện tiên quyết:** Phase 15 · 06 (AAR), Phase 15 · 07 (RSI)
**Thời gian:** ~45 phút

## Vấn đề

Các phòng lab tiên phong (frontier labs) công bố các chính sách scaling vừa mang tính tài liệu kỹ thuật, vừa mang tính tài liệu quản trị, vừa là tín hiệu gửi tới các nhà quản lý. RSP v3.0 là tài liệu hiện hành của Anthropic. Đọc kỹ tài liệu này quan trọng không phải vì việc tuân thủ nó có tính ràng buộc (thực tế là không), mà vì cách nó được đóng khung phản ánh cách một lab hình dung về rủi ro thảm họa (catastrophic risk) và cách họ truyền đạt các đánh đổi (trade-off) đó ra công chúng.

Đơn vị hữu ích nhất để phân tích là phần khác biệt (diff) giữa v3.0 và v2.0. Những gì được thêm vào: Frontier Safety Roadmaps, Risk Reports, ngưỡng AI R&D-4. Những gì bị loại bỏ: cam kết tạm dừng năm 2023. Những gì được đóng khung lại: một lịch trình giảm thiểu rủi ro hai tầng, chia giữa hành động đơn phương của Anthropic và khuyến nghị cho toàn ngành. Đánh giá độc lập từ bên ngoài, SaferAI, đã hạ điểm từ 2.2 (v2) xuống 1.9 (v3.0). Đây chính là cách một chính sách scaling có thể trở nên kém chặt chẽ hơn trong khi trông có vẻ hoàn thiện hơn.

## Khái niệm

### Lịch trình giảm thiểu rủi ro hai tầng

- **Hành động đơn phương của Anthropic (Anthropic unilateral actions)**: những gì Anthropic sẽ làm bất kể các lab khác làm gì. Bao gồm việc dừng training khi vượt ngưỡng, các biện pháp bảo mật cụ thể, các cổng kiểm soát triển khai (deployment gates) cụ thể.
- **Khuyến nghị toàn ngành (Industry-wide recommendations)**: những gì Anthropic cho rằng cả ngành nên làm cùng nhau. Bao gồm tiêu chuẩn bảo mật RAND SL-4. Đây không phải là cam kết từ phía Anthropic; đây là hoạt động vận động chính sách (policy advocacy).

Cấu trúc hai tầng này không xuất hiện trong v2. Điều đó có nghĩa là người đọc cần xem kỹ mỗi cam kết nằm ở cột nào. Một biện pháp bảo mật nằm trong cột "khuyến nghị toàn ngành" không phải là lời hứa của Anthropic; đó chỉ là kỳ vọng của Anthropic.

### Ngưỡng AI R&D-4

Đây là mức năng lực (capability level) mà RSP v3.0 xác định là ngưỡng quan trọng tiếp theo. Cụ thể: một mô hình có khả năng tự động hóa một phần đáng kể công việc nghiên cứu AI với chi phí cạnh tranh. Một khi Anthropic tin rằng một mô hình đã vượt qua ngưỡng này, họ phải công bố một affirmative case xác định các rủi ro misalignment và biện pháp giảm thiểu trước khi tiếp tục mở rộng quy mô (scaling).

Theo thông báo v3.0, Claude Opus 4.6 chưa vượt ngưỡng này. Tài liệu bổ sung thêm: "việc khẳng định chắc chắn loại trừ khả năng này đang trở nên khó khăn". Cách diễn đạt này quan trọng; nó thừa nhận rằng ngưỡng này đã đủ gần để trở thành một mối lo ngại thực sự, chứ không còn là một giới hạn mang tính suy đoán xa vời.

Lesson 6 (Automated Alignment Research) và Lesson 7 (Recursive Self-Improvement) đóng góp trực tiếp vào ngưỡng này. Việc các hệ thống automated alignment researcher vượt qua các tiêu chuẩn chất lượng nghiên cứu là bằng chứng cho thấy ngưỡng AI R&D-4 đang đến gần.

### Frontier Safety Roadmaps và Risk Reports

v3.0 nâng cấp hai loại tài liệu lên thành tài liệu thường trực:

- **Frontier Safety Roadmap**: tài liệu hướng tới tương lai, mô tả công việc an toàn đã lên kế hoạch, các kỳ vọng về năng lực, và các nghiên cứu giảm thiểu rủi ro.
- **Risk Report**: tài liệu nhìn lại (retrospective) về các mô hình cụ thể sau khi ra mắt, mô tả năng lực quan sát được và rủi ro còn tồn đọng (residual risk).

Cả hai đều công khai. Cả hai đều được cập nhật theo một tần suất đã công bố. Giá trị sử dụng ở đây là: người đọc có thể theo dõi xem những gì Anthropic nói sẽ làm trong một Roadmap so với những gì họ thực sự báo cáo trong một Risk Report ra sao.

### Việc loại bỏ điều khoản tạm dừng

RSP 2023 từng có một cam kết tạm dừng rõ ràng: nếu một mô hình vượt qua các ngưỡng năng lực cụ thể, việc training sẽ tạm dừng cho tới khi có các biện pháp giảm thiểu. v3.0 thay thế điều khoản tạm dừng rõ ràng đó bằng một công thức mềm hơn (công bố một affirmative case, rồi tiếp tục nếu các biện pháp giảm thiểu được xem là đủ). SaferAI và các nhà phân tích khác đã chỉ thẳng ra đây là bước thụt lùi mạnh nhất trong tài liệu mới.

Lập luận chính sách cho sự thay đổi này: các ngưỡng định lượng của năm 2023 hóa ra không thể chạm tới được với các benchmark năng lực của thời kỳ 2026, vì bản thân các benchmark đó đã được tái điều chỉnh thang đo (re-scaled). Lập luận phản bác: một điều khoản tạm dừng trong một chính sách scaling chính là một cơ chế cam kết (commitment device); loại bỏ nó đồng nghĩa với việc làm mất đi độ tin cậy của chính sách.

### Việc hạ điểm của SaferAI

SaferAI là một tổ chức độc lập chuyên chấm điểm các tài liệu kiểu RSP. Đánh giá công khai của họ: RSP 2023 của Anthropic đạt 2.2 điểm (trên thang điểm mà 4.0 là RSP tốt nhất hiện có và 1.0 là mức tối thiểu chấp nhận được). v3.0 chỉ đạt 1.9. Điều này đưa Anthropic từ nhóm "trung bình" (moderate) xuống nhóm "yếu" (weak), cùng nhóm với OpenAI và DeepMind.

Các yếu tố dẫn tới việc hạ điểm, theo SaferAI:
- Các ngưỡng định tính đã thay thế các ngưỡng định lượng.
- Cam kết tạm dừng bị loại bỏ.
- Các biện pháp giảm thiểu cho ngưỡng AI R&D-4 được mô tả dưới dạng "affirmative case" thay vì các biện pháp cụ thể.
- Cơ chế rà soát phụ thuộc vào Safety Advisory Group của chính Anthropic, với sự giám sát độc lập còn hạn chế.

### Bài học này không phải là gì

Đây không phải là một bài học về tuân thủ. RSP v3.0 không phải là một quy định pháp lý; không có gì buộc Anthropic phải tuân theo nó. Bài học nằm ở việc đọc tài liệu này với sự cụ thể và tinh thần hoài nghi mà nó xứng đáng nhận được. Các chính sách scaling là tín hiệu công khai chủ yếu mà các phòng lab tiên phong phát ra về lập trường của họ đối với rủi ro thảm họa. Đọc hiểu tốt các tài liệu này là một kỹ năng thực tiễn cho bất kỳ ai có công việc phụ thuộc vào các năng lực frontier.

## Thực hành

`code/main.py` triển khai một engine ra quyết định nhỏ, mô phỏng theo hình dạng đánh giá ngưỡng của RSP: cho một mô hình ứng viên và một tập các số đo năng lực, engine trả về việc ngưỡng AI R&D-4 có bị vượt qua hay không, các phần bắt buộc phải có trong affirmative case, và liệu việc triển khai (deployment) có thể tiếp tục hay không. Engine này được thiết kế cố ý đơn giản; mục đích là để làm rõ ràng logic của tài liệu.

## Sản phẩm

`outputs/skill-scaling-policy-review.md` đánh giá một chính sách scaling (của Anthropic, OpenAI, DeepMind, hoặc nội bộ) đối chiếu với tài liệu tham chiếu v3.0: cấu trúc hai tầng, các ngưỡng, các cam kết tạm dừng, và việc rà soát độc lập.

## Bài tập

1. Chạy `code/main.py`. Nhập vào ba mô hình tổng hợp (synthetic) ở các mức năng lực khác nhau. Xác nhận bộ đánh giá ngưỡng hoạt động đúng như kỳ vọng và tạo ra đúng mẫu affirmative case.

2. Đọc toàn văn RSP v3.0 (32 trang). Xác định mọi cam kết nằm trong tầng "khuyến nghị toàn ngành". Trong số đó, cam kết nào lẽ ra đã thuộc tầng "hành động đơn phương của Anthropic" ở phiên bản v2?

3. Đọc phương pháp chấm điểm RSP của SaferAI. Tái lập điểm số 1.9 cho v3.0 bằng cách áp dụng bộ tiêu chí của họ lên tài liệu. Tiêu chí nào trong bộ rubric là nguyên nhân chính dẫn tới việc hạ điểm?

4. Điều khoản tạm dừng năm 2023 đã bị loại bỏ. Đề xuất một cam kết thay thế vừa giữ được độ tin cậy của chính sách, vừa thừa nhận vấn đề tái điều chỉnh thang đo benchmark của năm 2026.

5. So sánh RSP v3.0 với OpenAI Preparedness Framework v2 (Lesson 20). Chọn ra một điểm mà v3.0 mạnh hơn. Chọn ra một điểm mà Preparedness Framework mạnh hơn.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|---|---|---|
| RSP | "Chính sách scaling của Anthropic" | Responsible Scaling Policy; v3.0 có hiệu lực từ 24/2/2026 |
| AI R&D-4 | "Ngưỡng tự động hóa nghiên cứu" | Năng lực tự động hóa một phần đáng kể nghiên cứu AI với chi phí cạnh tranh |
| Affirmative case | "Luận cứ về an toàn" | Lập luận được công bố rằng các rủi ro đã được xác định và biện pháp giảm thiểu là đủ |
| Frontier Safety Roadmap | "Kế hoạch hướng tới tương lai" | Tài liệu thường trực về công việc an toàn đã lên kế hoạch và năng lực dự kiến |
| Risk Report | "Nhìn lại về một mô hình" | Tài liệu thường trực về năng lực quan sát được và rủi ro còn tồn đọng sau khi ra mắt |
| Two-tier mitigation | "Đơn phương và toàn ngành" | Cam kết của Anthropic tách biệt với khuyến nghị cho toàn ngành |
| Pause commitment | "Điều khoản năm 2023" | Lời hứa rõ ràng về việc tạm dừng training; đã bị loại bỏ ở v3.0 |
| SaferAI rating | "Điểm RSP độc lập" | Bộ tiêu chí đánh giá của bên thứ ba; v3.0 đạt 1.9 (v2 từng đạt 2.2) |

## Đọc thêm

- [Anthropic, Responsible Scaling Policy v3.0](https://anthropic.com/responsible-scaling-policy/rsp-v3-0), toàn văn chính sách 32 trang.
- [Anthropic, thông báo RSP v3.0](https://www.anthropic.com/news/responsible-scaling-policy-v3), tóm tắt các thay đổi so với v2.
- [Anthropic, Frontier Safety Roadmap](https://www.anthropic.com/research/frontier-safety), tài liệu thường trực được dẫn chiếu từ RSP v3.0.
- [Anthropic, Risk Report: Claude Opus 4.6](https://www.anthropic.com/research/risk-report-claude-opus-4-6), báo cáo nhìn lại về mô hình frontier hiện tại.
- [Anthropic, Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy), kết nối AI R&D-4 với việc đo lường tính tự chủ (autonomy).
