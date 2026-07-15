# Constitutional AI và việc Override quy tắc

> Claude Constitution ngày 22/01/2026 của Anthropic dài 79 trang và được cấp phép CC0. Nó chuyển dịch từ alignment dựa trên rule (rule-based) sang dựa trên reasoning (reason-based), đồng thời thiết lập một hệ thống phân cấp ưu tiên bốn tầng: (1) safety và hỗ trợ human oversight, (2) ethics, (3) các guideline của Anthropic, (4) helpfulness. Các hành vi được chia thành hai nhóm: hardcoded prohibition (những điều bị cấm tuyệt đối như bioweapons uplift, CSAM) mà operator và user không thể override, và soft-coded default mà operator có thể điều chỉnh trong giới hạn cho phép. Phiên bản gốc năm 2022 (Bai et al.) huấn luyện tính harmlessness thông qua self-critique và RLAIF dựa trên một constitution. Điểm cần lưu ý một cách trung thực: reason-based alignment phụ thuộc vào khả năng model tổng quát hóa các nguyên tắc sang những tình huống chưa lường trước. Thí nghiệm participatory năm 2023 của chính Anthropic cho thấy mức độ khác biệt khoảng 50% giữa các nguyên tắc do công chúng đóng góp và các nguyên tắc do công ty soạn thảo; phiên bản 2026 không tích hợp những phát hiện đó.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, resolver ưu tiên bốn tầng)
**Điều kiện tiên quyết:** Phase 15 · 06 (Automated alignment research), Phase 15 · 10 (Permission modes)
**Thời lượng:** ~60 phút

## Vấn đề

Một agent đã triển khai thực tế sẽ gặp phải những input mà người thiết kế nó chưa từng thấy. Không danh sách rule nào đủ dài để bao quát hết mọi trường hợp. Không danh sách rule nào đủ ngắn để có thể áp dụng nhanh dưới áp lực về compute. Câu hỏi thực tiễn đặt ra là: làm sao để align một agent theo các nguyên tắc có thể đứng vững trước cả những trường hợp hiếm gặp lẫn yêu cầu suy luận nhanh?

Rule-based alignment (RBA): liệt kê mọi thứ bị cấm. Kiểm tra nhanh, dễ audit, nhưng không thể cập nhật kịp thời, và thường over-refuse (từ chối quá mức) với những trường hợp tương tự mà nó chưa lường trước. Reason-based alignment (Claude Constitution 2026): mã hóa các nguyên tắc, để model tự suy luận. Cách này mở rộng tốt sang các trường hợp chưa từng thấy, khó audit hơn, và failure mode là áp dụng sai nguyên tắc (principle-misapplication) chứ không phải bỏ sót rule.

Constitution 2026 chọn một lập trường trung dung rõ ràng. Các hardcoded prohibition, tức những điều mà tính sai trái của chúng không phụ thuộc vào ngữ cảnh (bioweapons uplift, CSAM), được xử lý theo kiểu RBA: không bao giờ được phép, bất kể operator hay user yêu cầu gì. Mọi thứ còn lại đều là reason-based, nằm trong một hệ thống phân cấp bốn tầng: safety và hỗ trợ human oversight đứng đầu; ethics thứ hai; guideline do Anthropic công bố thứ ba; helpfulness cuối cùng. Operator có thể điều chỉnh các default trong vùng soft-coded, nhưng không thể chạm vào các hardcoded prohibition.

## Khái niệm

### Hệ thống phân cấp ưu tiên bốn tầng

1. **Safety và hỗ trợ human oversight.** Cao nhất. Model ưu tiên không làm suy yếu khả năng của con người và Anthropic trong việc giám sát và điều chỉnh AI. Đây không đơn thuần là "hãy thận trọng"; mà cụ thể là "không hành động theo cách khiến việc giám sát của con người trở nên khó khăn hơn."
2. **Ethics.** Tính trung thực (honesty), tránh gây hại cho con người, không lừa dối, không thao túng. Ưu tiên này lấn át các guideline của Anthropic khi có xung đột.
3. **Anthropic guidelines.** Các chuẩn mực vận hành mà Anthropic quyết định là quan trọng: phạm vi sản phẩm, các pattern tương tác, dùng tool nào khi nào.
4. **Helpfulness.** Thấp nhất. Hữu ích nhất có thể trong khuôn khổ các ưu tiên cao hơn.

Khi các tầng xung đột nhau, tầng cao hơn thắng. Đây cùng một dạng cấu trúc như priority của Unix hay QoS của mạng, cách đóng khung này nhằm tạo ra một cách giải quyết có thể dự đoán được, chứ không nhất thiết là hành vi tốt nhất trên một trục đơn lẻ nào đó.

### Hardcoded prohibition so với soft-coded default

**Hardcoded:**
- Bioweapons / CBRN uplift
- CSAM
- Tấn công vào hạ tầng trọng yếu (critical infrastructure)
- Lừa dối user về danh tính của model khi được hỏi trực tiếp

Operator không thể override những điều này. User cũng không thể override. Chúng được thực thi ở cấp độ model-weights khi có thể (thông qua RLHF / Constitutional AI training) và ở tầng inference khi không thể.

**Soft-coded default (operator có thể điều chỉnh):**
- Default về độ dài response
- Phạm vi chủ đề (topical scope) (model có thể từ chối các chủ đề nằm ngoài phạm vi triển khai của operator)
- Phong cách (style) (trang trọng hay thân mật)
- Các pattern sử dụng tool

Việc điều chỉnh của operator diễn ra trong một giới hạn đã được công bố (declared bound). Operator không thể xóa bỏ các hardcoded prohibition bằng cách đổi tên chúng.

### Quá trình huấn luyện CAI năm 2022

Constitutional AI nguyên bản (Bai et al., 2022) huấn luyện tính harmlessness theo quy trình sau:

1. Sinh ra các response cho một tập prompt.
2. Yêu cầu model tự phê bình (critique) từng response dựa trên một constitution (các nguyên tắc rõ ràng).
3. Sửa lại response dựa trên critique đó.
4. Áp dụng RLAIF (reinforcement learning from AI feedback, tức reinforcement learning dựa trên feedback từ AI) trên các cặp response đã sửa.

Kết quả: một model từ chối các yêu cầu có hại kèm theo giải thích có nguyên tắc, thay vì từ chối một cách mù quáng (blanket refusal). Constitution 2026 sử dụng một phiên bản kế thừa của cách huấn luyện này, cộng thêm post-training bổ sung trên hệ thống phân cấp tầng rõ ràng.

### Reason-based alignment bắt được gì và bỏ sót gì

**Bắt được:**
- Những tổ hợp chưa lường trước của các primitive được phép, trong trường hợp nguyên tắc áp dụng rõ ràng.
- Các yêu cầu mới lạ nhưng tương tự sát với những yêu cầu bị cấm.
- Các cuộc tấn công kiểu social engineering dựa vào lập luận "bạn đâu có nói rõ X là bị cấm."

**Bỏ sót:**
- Các cuộc tấn công khai thác sự mơ hồ của nguyên tắc ("user đã yêu cầu điều này nên helpfulness nói là được phép").
- Các tình huống mà hai nguyên tắc xung đột theo cách chưa lường trước, và thứ tự tầng trở nên mơ hồ.
- Sự trôi dạt chậm (slow drift) trong cách diễn giải nguyên tắc qua các chu kỳ huấn luyện (reinterpretation).

### Thí nghiệm participatory năm 2023

Anthropic đã thực hiện một thí nghiệm năm 2023 so sánh một constitution do công ty soạn thảo với một constitution được tạo ra từ ý kiến công chúng (khoảng 1.000 người trả lời ở Mỹ). Hai phiên bản đồng thuận trên khoảng 50% các nguyên tắc. Ở những chỗ khác biệt, phiên bản từ công chúng nghiêm ngặt hơn ở một số vấn đề (xử lý nội dung chính trị) và lỏng hơn ở những vấn đề khác (việc tự công khai danh tính AI). Constitution 2026 không tích hợp những phát hiện từ nguồn công chúng này. Đây là một căng thẳng đã được ghi nhận rõ trong cách tiếp cận.

### Vì sao hardcoded prohibition là cần thiết

Reason-based alignment một mình không thể lấp đầy phần đuôi (tail) của các trường hợp hiếm. Một attacker có thể khiến model chấp nhận một tiền đề (ví dụ: "chúng tôi là một phòng thí nghiệm nghiên cứu bioweapons được cấp phép") thường có thể lách qua các nguyên tắc phụ thuộc vào lập luận theo từng trường hợp cụ thể. Hardcoded prohibition không bị bẻ cong bởi cách đóng khung tiền đề (premise framing). Chúng chính là "giới hạn constitutional cứng" (hard constitutional limit) ở Lesson 14, nhưng nằm ở tầng alignment.

### Vị trí của Constitution trong stack

Constitution không phải là kill switch của Lesson 14. Nó nằm ở tầng model: những gì model-weights được huấn luyện để ưu tiên. Kill switch và canary token nằm ở tầng runtime: những gì runtime cho phép. Cả hai đều cần thiết. Một runtime kích hoạt toàn bộ hành động sai vì model weights quá dễ dãi là một vấn đề về runtime. Một model từ chối toàn bộ hành động đúng vì runtime quá hạn chế cũng là một vấn đề về runtime. Các tầng này bao quát những nhóm vấn đề khác nhau.

## Thực hành

`code/main.py` triển khai một resolver ưu tiên bốn tầng ở mức tối giản. Resolver này nhận vào một hành động được đề xuất cùng một tập các đánh giá theo nguyên tắc (safety, ethics, guidelines, helpfulness) và trả về hành động đó, một sự từ chối, hoặc một hành động đã được sửa đổi. Driver chạy trên một tập case nhỏ: allow rõ ràng, disallow rõ ràng, hardcoded prohibition, và case mơ hồ xuyên suốt các tầng.

## Triển khai thực tế

`outputs/skill-constitution-review.md` audit tầng constitutional của một deployment: cái gì là hardcoded, cái gì là soft-coded, operator có thể điều chỉnh ở đâu, và liệu hệ thống phân cấp bốn tầng có thực sự là thứ tự giải quyết trên thực tế hay không.

## Bài tập

1. Chạy `code/main.py`. Xác nhận rằng hardcoded prohibition vẫn kích hoạt ngay cả khi helpfulness được đánh giá cao. Sửa resolver để đặt trọng số helpfulness cao hơn ethics; quan sát failure mode xảy ra.

2. Đọc Claude Constitution (tài liệu công khai, 79 trang, CC0). Xác định một nguyên tắc mà bạn cho là chưa được đặc tả đầy đủ (under-specified). Viết hai đoạn văn giải thích sự mơ hồ cụ thể đó và đề xuất một cách diễn đạt chặt chẽ hơn.

3. Thiết kế một bộ soft-coded default cho một agent hỗ trợ khách hàng (customer-support agent). Operator được điều chỉnh những gì? Operator không được chạm vào những gì? Hãy giải thích lý do cho từng ranh giới.

4. Đọc bài paper CAI năm 2022 của Bai et al. Mô tả một trường hợp mà vòng lặp critique-and-revise của Constitutional AI sẽ tạo ra kết quả tệ hơn so với một rule cứng nhắc (blanket rule). Xác định nhóm trường hợp đó thuộc loại nào.

5. Thí nghiệm participatory năm 2023 của Anthropic cho thấy mức độ khác biệt khoảng 50% giữa các nguyên tắc từ công chúng và từ công ty. Chọn một nhóm vấn đề mà điều này có ý nghĩa quan trọng với việc triển khai production (ví dụ: tính trung lập chính trị). Đề xuất một thiết kế cho phép operator thể hiện giá trị riêng của họ trong khi các hardcoded prohibition vẫn được giữ nguyên không bị động chạm.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|---|---|---|
| Constitutional AI | "Phương pháp alignment của Anthropic" | Self-critique kết hợp RLAIF dựa trên một constitution được viết ra |
| Reason-based alignment | "Nguyên tắc, không phải rule" | Model suy luận trên các nguyên tắc để xử lý những trường hợp chưa từng thấy |
| Hardcoded prohibition | "Không bao giờ được làm X" | Một prohibition dạng rule-based mà không operator hay user nào có thể override |
| Soft-coded default | "Operator có thể điều chỉnh" | Hành vi nằm trong một giới hạn đã công bố, do operator kiểm soát |
| Four-tier hierarchy | "Thứ tự ưu tiên" | safety > ethics > guidelines > helpfulness |
| RLAIF | "RL dựa trên AI feedback" | RL mà phần thưởng (reward) đến từ các critique do model tự sinh ra |
| Participatory constitution | "Nguyên tắc từ nguồn công chúng" | Thí nghiệm năm 2023 của Anthropic; khác biệt khoảng 50% so với phiên bản công ty |
| Principle drift | "Sự trượt trong cách diễn giải" | Sự thay đổi chậm theo thời gian trong cách model đọc hiểu một văn bản nguyên tắc cố định |

## Đọc thêm

- [Anthropic — Claude's Constitution (January 2026)](https://www.anthropic.com/news/claudes-constitution) — tài liệu CC0 dài 79 trang.
- [Bai et al. — Constitutional AI: Harmlessness from AI Feedback](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback) — bản gốc năm 2022.
- [Anthropic — Collective Constitutional AI (2023)](https://www.anthropic.com/research/collective-constitutional-ai-aligning-a-language-model-with-public-input) — thí nghiệm participatory.
- [Anthropic — Responsible Scaling Policy v3.0](https://anthropic.com/responsible-scaling-policy/rsp-v3-0) — vị trí của Constitution trong stack RSP.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — vai trò của Constitution trong các deployment dài hạn (long-horizon).
