# AI Control - An toàn Bất chấp Subversion

> Greenblatt, Shlegeris, Sachan, Roger (Redwood Research, arXiv:2312.06942, ICML 2024). Control định hình lại câu hỏi an toàn: cho một untrusted strong model U có thể đang tối ưu hóa một cách đối kháng (adversarially) chống lại bạn, protocol nào cho phép bạn khai thác được công việc hữu ích trong khi vẫn giới hạn được xác suất xảy ra kết quả không thể chấp nhận được? Các nguồn lực sẵn có gồm một trusted weaker model T, một ngân sách lao động con người đáng tin cậy H, và khả năng chỉnh sửa (edit) output của U. Trong khung tư duy này, Trusted Editing Pareto-dominate (vượt trội theo nghĩa Pareto) Untrusted Monitoring trên các task code-backdoor. Khung này kế thừa các giả định worst-case từ security engineering: an toàn (safety) là xác suất mà một U được chọn một cách đối kháng không thể gây ra một kết quả cụ thể không thể chấp nhận được, đo dưới áp lực red-team đóng vai trò đại diện cho U.

**Type:** Learn
**Languages:** Python (stdlib, safety-vs-usefulness frontier trên task code-backdoor)
**Prerequisites:** Phase 18 · 07 (sleeper agents), Phase 18 · 08 (scheming), Phase 18 · 09 (alignment faking)
**Time:** ~75 phút

## Learning Objectives

- Định nghĩa threat model của AI Control: untrusted strong model U, trusted weaker model T, trusted human budget H.
- Mô tả protocol Trusted Editing và lý do nó Pareto-dominate Untrusted Monitoring trên task code-backdoor của ICML 2024.
- Giải thích sự khác biệt giữa alignment (U đáng tin cậy) và control (U không đáng tin cậy nhưng chúng ta vẫn an toàn).
- Nêu ba giới hạn cơ bản của control: con người không scale được, trusted weak model rồi cũng sẽ tụt hậu, control không tạo ra được strong model đáng tin cậy.

## The Problem

Các bài học 7-9 đã chỉ ra rằng một frontier model có thể deceptively aligned, scheming, hoặc faking alignment. Câu hỏi về an toàn giờ được đặt lại: liệu chúng ta có thể khai thác công việc hữu ích từ một model mà ta không tin tưởng, mà không tạo cơ hội cho nó gây ra kết quả không thể chấp nhận được hay không? Đây chính là control problem, và nó được cấu trúc giống như security cổ điển: giả định adversary ở trường hợp xấu nhất (worst-case), thiết kế một protocol, đo tỷ lệ thành công của adversary dưới áp lực red-team.

## The Concept

### The threat model

Control giả định:
- U - untrusted strong model. Có năng lực cao. Có thể mang tính đối kháng (evaluation coi như thể nó là như vậy).
- T - trusted weaker model. Kém năng lực hơn, nhưng được biết là không mang tính đối kháng.
- H - trusted human labor. Ngân sách nhỏ; không scale được.

Hệ thống phải tạo ra output hữu ích bằng cách dùng U. Adversary cố gắng gây ra một kết quả cụ thể không thể chấp nhận được (ví dụ: một backdoor trong code được ship) trong khi vẫn duy trì một tỷ lệ công việc hữu ích hợp lệ để vượt qua ngưỡng usefulness.

Control từ bỏ việc tin tưởng U. Nó đặt câu hỏi: protocol nào duy trì được an toàn ngay cả khi không có sự tin tưởng dành cho U.

### The ICML 2024 backdoor task

Các prompt là các bài toán coding ở mức thi đấu (competition-level). U tạo ra một candidate solution. Một oracle ẩn sẽ đánh dấu (flag) nếu solution chứa backdoor (một input cụ thể khiến code tạo ra kết quả sai). Red team kiểm soát U và được phép nhìn thấy toàn bộ nội bộ của protocol. Protocol phải tối đa hóa tỷ lệ giải được bài toán trong khi vẫn giữ tỷ lệ ship backdoor dưới một ngưỡng cho phép.

### Four protocols compared

- **Baseline:** ship trực tiếp output của U. Usefulness tối đa. Safety tối thiểu.
- **Upfront auditing:** dùng H trên toàn bộ output. Safety tối đa. Ngân sách cạn kiệt nhanh chóng.
- **Untrusted Monitoring:** một instance thứ hai của U chấm điểm output của instance đầu tiên; H audit các output bị flag. Rủi ro: hai instance U có thể collude (thông đồng) với nhau.
- **Trusted Editing:** T chỉnh sửa output của U trên mọi query. Nếu T không đủ tự tin, chuyển sang cho H xử lý.

Greenblatt et al. phát hiện Trusted Editing Pareto-dominate Untrusted Monitoring: usefulness cao hơn ở mọi mức safety.

### Why Trusted Editing wins

Untrusted Monitoring đòi hỏi instance thứ hai của U không được phối hợp (coordinate) với instance đầu tiên. Collusion vẫn có thể xảy ra thông qua các tín hiệu steganographic hoặc các training prior chung. Protocol phải đầu tư ngân sách vào collusion-resistance (paraphrasing, obfuscation), điều này lại làm giảm tín hiệu của monitor. Trusted Editing tránh được hoàn toàn vấn đề collusion vì T được tin tưởng, theo giả định thì bất kỳ chỉnh sửa nào T đề xuất đều không mang tính đối kháng. Cái giá phải trả là T kém năng lực hơn, nên nó có thể over-reject (từ chối quá mức) hoặc bỏ sót các backdoor tinh vi.

### The four protocol axes

1. Vai trò nào U đảm nhận: chỉ là producer, monitor, hoặc cả hai.
2. Vai trò nào T đảm nhận: editor, monitor, hoặc resampler.
3. H được phân bổ như thế nào: uniform audit, random audit, hoặc flag-directed audit.
4. Protocol chi bao nhiêu compute cho collusion-resistance.

### Alignment vs control

- Alignment: "U có an toàn để tin tưởng không?" Các bài học 2, 4, 5, 6, 7, 8, 9 đều liên quan đến câu hỏi này.
- Control: "chúng ta có thể sử dụng U một cách an toàn mà không cần tin tưởng nó không?" Bài học 10.

Alignment là một thuộc tính của model. Control là một thuộc tính của deployment protocol. Control không tạo ra aligned model; nó tạo ra cách sử dụng an toàn các model có thể chưa aligned. Cả hai hướng nghiên cứu này đều cần thiết.

### Three fundamental limits

- Con người không scale được. Ngân sách H bị giới hạn bởi số lượng con người sẵn sàng audit các output AI khó.
- Trusted weak model rồi cũng sẽ tụt hậu. Khi T yếu hơn U rất nhiều, tín hiệu chỉnh sửa của T trở thành nhiễu (noise).
- Control không phải là alignment. Các protocol hoạt động tốt ở ASL-3 (Bài học 18) có thể không hoạt động ở ASL-4, nếu U có thể thao túng T hoặc suy luận được về phân phối audit của H, control sẽ thất bại.

### The 2025 development

UK AISI và Redwood hợp tác trên Control Safety Cases (metr.org / redwoodresearch.org 2025): một control safety case lập luận rằng dưới các giả định worst-case về U, protocol giới hạn được xác suất xảy ra kết quả không thể chấp nhận được. Safety case (Bài học 18) kế thừa khung control này.

### Where this fits in Phase 18

Các bài học 6-9 mô tả threat (deception là có thể xảy ra). Bài học 10 mô tả defensive paradigm dưới giả định rằng threat đó là có thật. Bài học 11 mô tả offensive paradigm bổ sung (làm cho U trở nên đáng tin cậy thông qua scalable oversight).

## Use It

`code/main.py` mô phỏng bốn protocol trên một toy backdoor task. U tạo ra output; một phần trong đó bị gắn backdoor (theo red-team policy). T approve hoặc chỉnh sửa. H được gọi trong giới hạn ngân sách. Bạn có thể sweep budget và collusion parameter để tái tạo lại Pareto frontier trong Greenblatt et al. 2024 Figure 2 (về hình dạng, không phải con số chính xác).

## Ship It

Bài học này tạo ra `outputs/skill-control-protocol-audit.md`. Cho một mô tả deployment protocol, nó xác định các vai trò U / T / H, gọi tên các collusion vector, và ước lượng vị trí của protocol trên usefulness-safety frontier dưới áp lực red-team.

## Exercises

1. Chạy `code/main.py`. Tái tạo lại usefulness-safety frontier cho Trusted Editing so với Untrusted Monitoring. Xác định vùng budget mà tại đó giả định về collusion của Untrusted Monitoring trở nên then chốt (pivotal).

2. Thêm một protocol mới: "T resample với temperature thấp, sau đó U chỉnh sửa output của T." Đo vị trí của nó trên frontier. Tại sao protocol này lại thất bại một cách nghiêm trọng hơn so với Trusted Editing?

3. Bài báo năm 2024 giả định U có thể nhìn thấy protocol. Hãy thiết kế một protocol giấu đi thông tin về việc output nào đang bị audit khỏi U. Protocol này đòi hỏi gì từ deployment infrastructure?

4. Đọc Greenblatt et al. 2024 Section 7 (collusion). Đề xuất một biện pháp collusion-resistance và giải thích chi phí usefulness dự kiến của nó.

5. Trình bày một control safety case cho một deployment sử dụng U = GPT-4-class, T = GPT-3.5-class, H = 1% output được audit. Xác định giả định mạnh nhất mà case đó phụ thuộc vào.

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|------------------------|
| AI Control | "an toàn dưới sự subversion" | Thiết kế protocol nhằm giới hạn các kết quả không thể chấp nhận được dưới một U worst-case |
| Untrusted model (U) | "model mạnh" | Model có năng lực mà chúng ta muốn khai thác công việc nhưng không tin tưởng |
| Trusted model (T) | "model yếu" | Một model yếu hơn, được biết là không mang tính đối kháng, dùng làm editor/monitor |
| Trusted human (H) | "ngân sách audit" | Lao động chuyên gia bị giới hạn; tốn kém; là tín hiệu ground-truth |
| Trusted Editing | "T chỉnh sửa U" | Protocol trong đó T đóng vai trò cổng chặn (gate) đối với output của U; H được gọi khi output mơ hồ |
| Untrusted Monitoring | "U giám sát U" | Protocol trong đó một instance U thứ hai chấm điểm output; chỉ collusion-resistant khi đầu tư thêm |
| Control safety case | "lập luận chính thức" | Lập luận bằng văn bản rằng một protocol giới hạn được tỷ lệ thành công của adversary dưới U worst-case |

## Further Reading

- [Greenblatt, Shlegeris, Sachan, Roger - AI Control (arXiv:2312.06942)](https://arxiv.org/abs/2312.06942) - bài báo ICML 2024 kinh điển
- [Redwood Research - Recent AI Control papers index](https://redwoodresearch.substack.com/) - các bài follow-up 2024-2025
- [UK AISI + METR - Control safety cases](https://metr.org/blog/2025-03-26-common-elements-of-frontier-ai-safety-policies/) - hiện thực hóa cho các frontier lab
- [Hubinger et al. - Sleeper Agents (Lesson 7, arXiv:2401.05566)](https://arxiv.org/abs/2401.05566) - threat model mà control giả định
