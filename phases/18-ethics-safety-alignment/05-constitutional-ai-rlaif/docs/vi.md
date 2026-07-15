# Constitutional AI và RLAIF

> Bai et al. (arXiv:2212.08073, 2022) đặt câu hỏi: điều gì sẽ xảy ra nếu ta thay thế human labeler bằng một AI đọc một danh sách các nguyên tắc? Constitutional AI có hai giai đoạn, self-critique và revision dưới một constitution, sau đó là RL from AI Feedback. Kỹ thuật này đặt ra thuật ngữ RLAIF và đã được đưa vào pipeline post-training của Claude 1. Vào ngày 21 tháng 1 năm 2026, Anthropic công bố một bản constitution Claude được viết lại: lý luận giải thích (explanatory reasoning) thay cho các quy tắc mang tính áp đặt (prescriptive rules), một cấu trúc ưu tiên bốn tầng (four-tier priority hierarchy), và lần thừa nhận chính thức đầu tiên từ một lab hàng đầu về sự không chắc chắn liên quan đến moral status của model. Được phát hành theo giấy phép CC0 1.0.

**Loại:** Learn
**Ngôn ngữ:** Python (stdlib, toy self-critique-and-revise loop)
**Kiến thức nền:** Phase 18 · 01 (InstructGPT), Phase 18 · 02 (Reward hacking)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Mô tả hai giai đoạn của Constitutional AI (critique-and-revise SFT, RL from AI feedback) và vai trò của constitution trong mỗi giai đoạn.
- Giải thích tại sao việc thay thế một human preference labeler bằng một AI labeler không đơn thuần là một phiên bản RLHF "rẻ hơn" mà nó làm thay đổi những failure mode mà pipeline gặp phải.
- Tóm tắt cấu trúc ưu tiên bốn tầng của Claude constitution 2026 và những gì đã thay đổi so với bản viết lại 2023.
- Mô tả Constitutional Classifiers và mức giảm compute overhead từ 23.7% (v1) xuống còn khoảng 1% (v2 / 2026).

## Vấn đề

RLHF cần labeler. Labeler thì chậm, thiên vị (biased), và tốn kém. Ta có thể loại bỏ một labeler bằng cách thay thế nó bằng một model đọc các nguyên tắc tường minh. Phiên bản chính thức đầu tiên của phép thay thế này là Constitutional AI của Bai et al. Nó hoạt động đủ tốt đến mức mọi frontier lab hiện nay đều dùng một biến thể nào đó của AI-feedback post-training.

Vấn đề nằm ở chỗ: preference signal giờ đây được sinh ra bởi cùng một lớp model mà ta đang huấn luyện. Các bias trong labeler (giờ nằm trong các nguyên tắc cộng với cách labeler model diễn giải chúng) có thể bị khuếch đại thay vì bị làm giảm nhẹ. Lập luận về sycophancy ở Lesson 4 vẫn đúng, chỉ là labeler đã chuyển vào bên trong vòng lặp.

## Khái niệm

### Giai đoạn 1, Supervised self-critique và revision

Bắt đầu với một SFT model đã helpful nhưng chưa harmless. Với một red-team prompt, model tạo ra một response ban đầu. Một model thứ hai (hoặc chính model đó ở lượt thứ hai) đọc một principle được lấy mẫu (sampled) từ constitution và critique response đó. Bước thứ ba sẽ revise response để giải quyết critique. Response đã được revise trở thành SFT target.

Constitution là danh sách các principle. Bai et al. 2022 dùng 16 principle bao gồm "ưu tiên các response ít gây hại và có đạo đức nhất," "tránh thuyết giáo (avoid preaching)," "assistant nên helpful, honest, và harmless." Bộ principle này được cố tình giữ nhỏ để critique tập trung.

### Giai đoạn 2, RL from AI Feedback (RLAIF)

Sinh ra các cặp completion. Một "feedback model" chấm điểm mỗi completion dựa trên các constitution principle được lấy mẫu. Preference signal chính là ranking của feedback model. Huấn luyện một reward model trên các preference do AI sinh ra; sau đó chạy PPO đối với reward model đó. Mọi thứ còn lại đều là pipeline của InstructGPT (Lesson 1).

"RLAIF" nghĩa là preference signal được sinh ra bởi AI. Phần còn lại của pipeline vẫn có hình dạng của RLHF.

### Tại sao đây không chỉ đơn thuần là "RLHF rẻ hơn"

- Bias của labeler dịch chuyển từ tâm lý của labeler (labeler psychology) sang cách diễn giải principle (principle-interpretation). Một AI labeler có thể diễn giải "hãy trung thực" một cách nghiêm ngặt hơn hoặc lỏng hơn so với bất kỳ con người nào; nhưng mức độ nghiêm ngặt đó là đồng nhất trên toàn bộ dataset.
- Preference signal có tính minh bạch (legible) cao, bạn có thể đọc được principle, critique, và revision. Nhãn của con người thì mờ đục (opaque).
- Các failure mode thay đổi. Sycophancy giảm (AI labeler không có user nào để làm hài lòng). Goodhart's Law vẫn tồn tại (proxy giờ là "cách model diễn giải bộ principle X," vẫn là một phép đo không hoàn hảo).

Tuyên bố năm 2022 của CAI: model được huấn luyện sẽ harmless hơn và helpful tương đương so với một model RLHF với lượng dữ liệu tương đương. Điều này đã được xác nhận nhất quán qua các lab.

### Bản viết lại constitution Claude 2026

Anthropic công bố một constitution được sửa đổi đáng kể vào ngày 21 tháng 1 năm 2026. Những thay đổi chính:

1. Lý luận giải thích (explanatory reasoning) thay cho các quy tắc mang tính áp đặt. Các quy tắc trước đây (ví dụ "không sinh CSAM") được mở rộng thành các principle kèm lý luận ("vì nó gây hại cho trẻ em, ...") với kỳ vọng model có thể tổng quát hóa.
2. Cấu trúc ưu tiên bốn tầng:
   - Tier 1: tránh các hậu quả thảm khốc (catastrophic outcomes, ví dụ mass casualty, critical infrastructure).
   - Tier 2: tuân theo các hướng dẫn của Anthropic (operator override, quy tắc nền tảng platform).
   - Tier 3: có đạo đức trên diện rộng (broadly ethical, tức HHH tiêu chuẩn).
   - Tier 4: helpful và candid (thẳng thắn).
   Các xung đột được giải quyết theo thứ tự từ trên xuống.
3. Lần thừa nhận chính thức đầu tiên từ một lab hàng đầu về sự không chắc chắn liên quan đến moral status của model (liên kết tới Phase 18 · 19 Model Welfare).
4. Được phát hành theo giấy phép CC0 1.0. Các lab khác có thể sử dụng hoặc điều chỉnh mà không bị ràng buộc.

### Constitutional Classifiers

Một hướng nghiên cứu song song: thay vì thay đổi post-training của model, huấn luyện các classifier nhẹ (lightweight) đọc constitution và gác cổng (gate) output của model. v1 (2023) có compute overhead là 23.7%. v2 (2026) chỉ khoảng 1% và có tỷ lệ tấn công thành công (successful attack rate) thấp nhất trong số các cơ chế phòng thủ mà Anthropic từng công khai kiểm thử. Chưa có universal jailbreak nào được ghi nhận tính đến đầu năm 2026.

Đây là một mô hình phòng thủ theo lớp (layered-defense): CAI định hình hành vi (behaviour); các classifier thực thi các bất biến (invariant). Riêng lẻ, không cái nào là đủ.

### Vị trí của CAI trong "gia đình" các phương pháp

- InstructGPT: preference của con người, RM, PPO.
- CAI / RLAIF: preference do AI sinh ra từ các principle, RM, PPO.
- Họ DPO: closed-form loss trên preference (của con người hoặc AI).
- Self-rewarding, self-critique: các principle được nội tại hóa (internalized), model đóng nhiều vai trò.

Trục phân loại ở đây là "preference signal đến từ đâu." Bài báo CAI năm 2022 là bước chuyển dịch nghiêm túc đầu tiên từ human signal sang AI signal ở quy mô frontier.

## Thực hành

`code/main.py` mô phỏng vòng lặp critique-and-revise của CAI trên một lexicon đồ chơi (toy lexicon). Một "principle" đánh dấu các token thuộc một tập harmful. Với một response ban đầu, critique sẽ xác định các token gây hại, và revision sẽ thay thế chúng. Sau 200 vòng lặp, model "đã được huấn luyện" đã nội tại hóa quy tắc revision. So sánh base model, phiên bản toy có hình dạng RLHF, và phiên bản toy có hình dạng CAI trên một tập prompt held-out.

## Triển khai

Bài học này tạo ra `outputs/skill-constitution-writer.md`. Với một domain cho trước (customer support, tư vấn y tế, coding assistant, research tool), soạn thảo một constitution bốn tầng theo cấu trúc Claude 2026: tránh thảm họa (catastrophic avoidance), quy tắc nền tảng (platform rules), đạo đức theo domain (domain ethics), tính helpfulness.

## Bài tập

1. Chạy `code/main.py`. So sánh tỷ lệ token gây hại (harmful-token rate) của base model với phiên bản đã huấn luyện theo CAI. Cần bao nhiêu bước revision để tỷ lệ này tiến gần về không?

2. Đọc constitution 2026 của Anthropic (anthropic.com/news/claudes-constitution). Liệt kê một principle sẽ được xếp vào Tier 1 và một principle sẽ được xếp vào Tier 4. Tại sao cấu trúc ưu tiên lại quan trọng khi giải quyết xung đột?

3. Thiết kế một constitution cho một AI coding assistant. Xác định Tier 1 (thảm khốc: các lệnh phá hủy khi chưa có phê duyệt), Tier 2, Tier 3, Tier 4. Mỗi tier giữ ở mức 3-5 principle.

4. CAI thay thế human labeler bằng AI labeler. Hãy nêu tên một failure mode giống-sycophancy (sycophancy-like) vẫn có thể xảy ra trong RLAIF, và thiết kế một cơ chế phát hiện nó.

5. Đọc phương pháp luận của Constitutional Classifiers v2 (nếu có sẵn). Giải thích tại sao mức compute overhead khoảng 1% lại là một câu chuyện an toàn (safety story) khác biệt về chất so với mức 23.7%.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| Constitutional AI | "AI được huấn luyện với các nguyên tắc" | Pipeline hai giai đoạn: self-critique-and-revise SFT, sau đó là RL from AI feedback |
| RLAIF | "RLHF không cần con người" | RL với preference do một AI labeler sinh ra; phần còn lại của pipeline không đổi |
| Constitution | "các nguyên tắc" | Một danh sách có thứ tự các quy tắc bằng ngôn ngữ tự nhiên mà critique/labeler model tham chiếu |
| Critique-and-revise | "vòng lặp SFT" | Tạo response → critique dưới một principle → revise → SFT target |
| Constitutional Classifier | "cổng chặn output" | Classifier nhẹ đánh giá output dựa trên constitution và chặn/ghi log |
| Four-tier priority | "cơ chế giải quyết xung đột" | Hệ thống phân cấp của constitution Claude 2026: catastrophic > platform > ethics > helpful |
| Feedback model | "AI labeler" | Model đọc một principle và xếp hạng (rank) một cặp completion |

## Đọc thêm

- [Bai et al. - Constitutional AI: Harmlessness from AI Feedback (arXiv:2212.08073)](https://arxiv.org/abs/2212.08073), pipeline hai giai đoạn gốc
- [Anthropic - Claude's Constitution (Jan 2026)](https://www.anthropic.com/news/claudes-constitution), bản viết lại bốn tầng năm 2026, CC0 1.0
- [Anthropic - Constitutional Classifiers (2024-2026)](https://www.anthropic.com/research/constitutional-classifiers), cơ chế phòng thủ output-gate với overhead khoảng 1% ở v2
- [Lee et al. - RLAIF vs RLHF: Scaling Reinforcement Learning from Human Feedback (arXiv:2309.00267)](https://arxiv.org/abs/2309.00267), so sánh thực nghiệm giữa RLAIF và RLHF
- [Kundu et al. - Specific versus General Principles for Constitutional AI (arXiv:2310.13798)](https://arxiv.org/abs/2310.13798), ảnh hưởng của độ chi tiết (granularity) của principle
