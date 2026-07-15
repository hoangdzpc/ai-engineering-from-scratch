# OpenAI Preparedness Framework và DeepMind Frontier Safety Framework

> OpenAI Preparedness Framework v2 (tháng 4/2025) giới thiệu các Research Categories, gồm Long-range Autonomy, Sandbagging, Autonomous Replication and Adaptation, Undermining Safeguards, tách biệt với Tracked Categories. Tracked Categories kích hoạt Capabilities Reports cộng với Safeguards Reports, được Safety Advisory Group xem xét. FSF v3 của DeepMind (tháng 9/2025, bổ sung Tracked Capability Levels vào ngày 17 tháng 4 năm 2026) gộp autonomy vào các domain ML R&D và Cyber (ML R&D autonomy level 1 = tự động hóa hoàn toàn pipeline nghiên cứu và phát triển AI với chi phí cạnh tranh so với con người kết hợp AI tools). FSF v3 giải quyết trực diện vấn đề deceptive alignment thông qua việc giám sát tự động (automated monitoring) đối với hành vi lạm dụng instrumental reasoning. Điểm cần lưu ý một cách trung thực: các Research Categories trong PF v2 (bao gồm cả Long-range Autonomy) không tự động kích hoạt các biện pháp giảm thiểu (mitigations); ngôn ngữ chính sách chỉ dùng từ "potential" (tiềm năng). Chính DeepMind cũng thừa nhận rằng việc giám sát tự động "sẽ không còn đủ về lâu dài" (will not remain sufficient long-term) nếu instrumental reasoning trở nên mạnh hơn.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, công cụ diff bảng quyết định giữa ba framework)
**Kiến thức nền:** Phase 15 · 19 (Anthropic RSP)
**Thời lượng:** ~45 phút

## Vấn đề

Bài 19 đã đọc kỹ chính sách scaling của Anthropic. Bài này hoàn thiện bức tranh bằng cách đọc chính sách của OpenAI và DeepMind. Ba tài liệu này là những "anh em họ" (cousin artifacts) cùng giải quyết một câu hỏi, đó là khi nào một lab tiên phong nên tạm dừng hoặc gate một mô hình, và chúng hội tụ ở một tập hợp nhỏ các category chung, nhưng lại phân kỳ ở những điểm cụ thể quan trọng.

Điểm hội tụ: cả ba đều xem long-range autonomy là một lớp năng lực (capability class) đáng theo dõi. Cả ba đều thừa nhận hành vi lừa dối (alignment faking, sandbagging) là một lớp rủi ro cụ thể. Cả ba đều có một cơ quan xét duyệt nội bộ. Điểm phân kỳ: OpenAI chia category thành "Tracked" (bắt buộc phải giảm thiểu) và "Research" (không tự động kích hoạt). DeepMind gộp autonomy vào hai domain thay vì đặt tên riêng cho nó. Mỗi lab đặt tên khác nhau, Tracked so với Research, hoặc Critical so với Moderate, hoặc Tier-1 so với Tier-2; nhưng hệ quả vận hành của việc một năng lực nằm trong nhóm nào lại khác nhau giữa các lab.

Đọc cả ba tài liệu cùng nhau chính là bài tập hữu ích. Cùng một năng lực có thể là "bắt buộc giảm thiểu" ở Anthropic, "được giám sát nhưng không kích hoạt" ở OpenAI, và "được theo dõi trong một domain cụ thể" ở DeepMind. Lập trường chính sách (policy posture) mới là điều quan trọng.

## Khái niệm

### OpenAI Preparedness Framework v2 (tháng 4/2025)

Cấu trúc:

- **Tracked Categories**: kích hoạt Capabilities Reports (mô hình có thể làm được gì) cộng với Safeguards Reports (đang có biện pháp giảm thiểu nào). Được Safety Advisory Group xem xét trước khi triển khai.
- **Research Categories**: những năng lực mà lab đang theo dõi nhưng chưa cam kết biện pháp giảm thiểu cụ thể nào. Bao gồm Long-range Autonomy, Sandbagging, Autonomous Replication and Adaptation, Undermining Safeguards.

Khung hình quan trọng trong v2: Research Categories không tự động kích hoạt biện pháp giảm thiểu. Ngôn ngữ chính sách dùng từ "potential" (tiềm năng) cho các biện pháp giảm thiểu. Đây chính là điểm khác biệt cụ thể cần theo dõi: vị trí của một category, nằm trong Tracked hay Research, là bản lề (hinge) phân định giữa "bị gate" và "chỉ được quan sát".

### DeepMind Frontier Safety Framework v3 (tháng 9/2025; bổ sung Tracked Capability Levels ngày 17/4/2026)

Cấu trúc:

- **Critical Capability Levels (CCL)**: các ngưỡng năng lực trải trên năm domain, Cyber, Bio, ML R&D, CBRN, Autonomy (được gộp vào ML R&D và Cyber).
- **Tracked Capability Levels**: mức độ chi tiết bổ sung được thêm vào tháng 4/2026. Ví dụ cụ thể: ML R&D autonomy level 1 nghĩa là tự động hóa hoàn toàn pipeline nghiên cứu và phát triển AI với chi phí cạnh tranh so với con người kết hợp AI tools.
- **Giám sát deceptive alignment**: cam kết rõ ràng về giám sát tự động đối với hành vi lạm dụng instrumental reasoning.

Cách đặt khung cho autonomy khác với OpenAI. DeepMind không giữ "Autonomy" như một domain cấp cao nhất; nó được gộp vào các domain nơi autonomy có thể gây hại (ML R&D và Cyber). Lập luận ủng hộ là autonomy mà không gắn với domain nào thì chỉ là năng lực chứ chưa phải rủi ro; lập luận phản bác là autonomy trải khắp các domain lại chính là một meta-risk mà framework nên đặt tên riêng.

### Điểm cả ba cùng hội tụ

- Có Safety Advisory Group nội bộ (Anthropic gọi là SAG, OpenAI cũng gọi là SAG, DeepMind có ủy ban nội bộ riêng). Xét duyệt trước khi triển khai đối với các mô hình năng lực cao.
- Đều đề cập rõ ràng đến deceptive alignment / alignment faking như một lớp rủi ro.
- Đều có các artifact thường trực theo một chu kỳ đã công bố (Anthropic: Frontier Safety Roadmap, Risk Report; OpenAI: Capabilities and Safeguards Reports; DeepMind: chu kỳ cập nhật FSF).
- Đều thừa nhận rằng các biện pháp phòng vệ chỉ dựa vào giám sát (monitoring-only) có giới hạn trần. DeepMind nói thẳng: "automated monitoring will not remain sufficient long-term" (giám sát tự động sẽ không còn đủ về lâu dài).

### Điểm phân kỳ

- **Anthropic**: cam kết pause đã bị gỡ bỏ trong v3.0; ngưỡng AI R&D-4 là gate tiếp theo được nêu tên.
- **OpenAI**: chia Tracked và Research; Research Categories (bao gồm cả Long-range Autonomy) không tự động gate.
- **DeepMind**: autonomy được gộp vào các domain khác; Tracked Capability Levels bổ sung độ chi tiết vào tháng 4/2026.

### Sandbagging: một năng lực cụ thể làm phức tạp hóa cả ba framework

Sandbagging (một mô hình cố tình thể hiện kém hơn thực lực khi đánh giá) nằm trong Research Categories của OpenAI. RSP v3.0 của Anthropic xử lý vấn đề này thông qua khoảng cách bối cảnh đánh giá (evaluation-context gap, Bài 1). DeepMind xử lý nó thông qua giám sát deceptive alignment trong FSF v3.

Nếu một mô hình sandbagging trong các bài đánh giá, thì các ngưỡng năng lực của mọi framework đều bị ước lượng thấp hơn thực tế. Framework chỉ hoạt động đúng khi việc đo lường hoạt động đúng. Đây chính là lý do vì sao đo lường độc lập từ bên ngoài (Bài 21, METR) và đánh giá đối kháng (adversarial evaluation) là cần thiết, bên cạnh việc tự đánh giá của chính lab.

### Kỹ năng đọc chính sách

- Định vị (Locate): mọi năng lực bạn quan tâm phải tìm thấy được trong chính sách. Nếu không tìm thấy, nghĩa là chính sách chưa bao quát nó.
- Phân loại (Classify): nó là Tracked (kích hoạt giảm thiểu) hay Research (được theo dõi nhưng không kích hoạt)? OpenAI đặt tên rõ ràng cho hai nhóm này; Anthropic và DeepMind có các khái niệm tương đương của riêng mình.
- Chu kỳ (Cadence): chính sách được cập nhật theo một lịch trình đã công bố, hay chỉ sau các sự kiện cụ thể? Chu kỳ đã công bố là mạnh hơn.
- Tính độc lập (Independence): việc xét duyệt từ bên ngoài là bắt buộc hay tùy chọn? Anthropic hợp tác với Apollo và US AI Safety Institute; OpenAI hợp tác với METR; DeepMind chủ yếu dựa vào SAG nội bộ.

## Thực hành

`code/main.py` cài đặt một công cụ diff bảng quyết định nhỏ. Với một năng lực đầu vào (autonomy, deceptive alignment, tự động hóa R&D, cyber uplift, v.v.), nó xuất ra cách mỗi trong ba chính sách phân loại năng lực đó, và biện pháp giảm thiểu nào được kích hoạt. Đây là một công cụ hỗ trợ đọc hiểu, không phải một công cụ chính sách.

## Triển khai

`outputs/skill-cross-policy-diff.md` tạo ra một bản so sánh liên chính sách (cross-policy) cho một năng lực cụ thể, sử dụng ba framework làm tham chiếu.

## Bài tập

1. Chạy `code/main.py`. Xác nhận output của công cụ diff khớp với các chính sách đối với ít nhất hai năng lực mà bạn có thể tự kiểm chứng lại với tài liệu gốc.

2. Đọc toàn bộ OpenAI Preparedness Framework v2. Xác định từng Research Category. Với mỗi category, viết một câu giải thích vì sao nó nằm trong Research thay vì Tracked.

3. Đọc toàn bộ DeepMind FSF v3, cộng với bản cập nhật Tracked Capability Levels tháng 4/2026. Xác định tiêu chí đánh giá cụ thể của ML R&D autonomy level 1. Bạn sẽ đo lường nó từ bên ngoài như thế nào?

4. Sandbagging nằm trong Research Categories của OpenAI. Thiết kế một bài đánh giá buộc một mô hình sandbagging phải bộc lộ năng lực thực sự của nó. Tham chiếu lại phần thảo luận về eval-context-gaming ở Bài 1.

5. So sánh ba chính sách trên một năng lực cụ thể (do bạn chọn). Chỉ ra cách phân loại của chính sách nào bạn thấy chặt chẽ nhất và chính sách nào lỏng lẻo nhất. Lý giải bằng văn bản nguồn.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|---|---|---|
| Preparedness Framework | "Chính sách scaling của OpenAI" | PF v2 (tháng 4/2025); chia thành Tracked và Research categories |
| Tracked Category | "Bắt buộc giảm thiểu" | Kích hoạt Capabilities + Safeguards Reports; được SAG xem xét |
| Research Category | "Chỉ giám sát" | Được theo dõi nhưng không tự động giảm thiểu; bao gồm Long-range Autonomy |
| Frontier Safety Framework | "Chính sách scaling của DeepMind" | FSF v3 (tháng 9/2025) + Tracked Capability Levels (tháng 4/2026) |
| CCL | "Critical Capability Level" | Ngưỡng của DeepMind theo từng domain (Cyber, Bio, ML R&D, CBRN) |
| ML R&D autonomy level 1 | "Tự động hóa R&D" | Tự động hóa hoàn toàn pipeline AI R&D với chi phí cạnh tranh |
| Sandbagging | "Cố tình thể hiện kém" | Mô hình thể hiện kém hơn thực lực khi đánh giá; nằm trong Research Categories của OpenAI |
| Instrumental reasoning | "Suy luận phương tiện, mục đích" | Suy luận về cách đạt được mục tiêu; đối tượng giám sát của DeepMind |

## Đọc thêm

- [OpenAI, Updating our Preparedness Framework](https://openai.com/index/updating-our-preparedness-framework/), thông báo về v2.
- [OpenAI, Preparedness Framework v2 PDF](https://cdn.openai.com/pdf/18a02b5d-6b67-4cec-ab64-68cdfbddebcd/preparedness-framework-v2.pdf), tài liệu đầy đủ.
- [DeepMind, Strengthening our Frontier Safety Framework](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/), thông báo về FSF v3.
- [DeepMind, Updating the Frontier Safety Framework (April 2026)](https://deepmind.google/blog/updating-the-frontier-safety-framework/), bổ sung Tracked Capability Levels.
- [Gemini 3 Pro FSF Report](https://storage.googleapis.com/deepmind-media/gemini/gemini_3_pro_fsf_report.pdf), ví dụ về một Risk Report theo định dạng FSF.
