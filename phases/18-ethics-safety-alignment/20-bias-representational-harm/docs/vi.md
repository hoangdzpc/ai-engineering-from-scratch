# Bias và Representational Harm trong LLM

> Gallegos, Rossi, Barrow, Tanjim, Kim, Dernoncourt, Yu, Zhang, Ahmed (Computational Linguistics 2024, arXiv:2309.00770). Bài survey nền tảng năm 2024 phân biệt representational harm (định kiến, xóa bỏ sự hiện diện) với allocational harm (phân bổ nguồn lực không đồng đều), đồng thời phân loại các metric đánh giá thành ba nhóm: embedding-based, probability-based, hoặc generated-text-based. Thực nghiệm 2024-2025: An et al. (PNAS Nexus, tháng 3/2025) đo bias giao thoa giữa gender và race (intersectional gender x race bias) trên GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Flash, Claude 3.5 Sonnet, Llama 3-70B trong tác vụ đánh giá resume tự động cho 20 vị trí entry-level. WinoIdentity (COLM 2025, arXiv:2508.07111) giới thiệu phương pháp đánh giá fairness dựa trên uncertainty cho các identity giao thoa (intersectional identities). Yu & Ananiadou 2025 xác định gender neurons trong các lớp MLP; Ahsan & Wallace 2025 dùng SAE để phát hiện clinical racial bias; Zhou et al. 2024 (UniBias) can thiệp vào attention head để debias. Bài meta-critique (arXiv:2508.11067) chỉ ra rằng literature suốt 10 năm qua tập trung không cân xứng vào binary-gender bias.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, toy embedding-based bias probe)
**Kiến thức nền:** Phase 05 (word embeddings), Phase 18 · 01 (instruction following)
**Thời lượng:** ~60 phút

## Mục tiêu học tập

- Định nghĩa representational harm và allocational harm, cho một ví dụ minh họa mỗi loại trong một hệ thống LLM triển khai thực tế.
- Nêu tên ba nhóm metric đánh giá từ Gallegos et al. 2024 và mô tả một metric đại diện cho mỗi nhóm.
- Mô tả intersectionality và giải thích vì sao phương pháp đánh giá fairness dựa trên uncertainty của WinoIdentity giải quyết được khoảng trống của đánh giá bias theo một trục đơn (single-axis).
- Mô tả hai hướng tiếp cận mechanistic-interpretability đối với bias (gender neurons, SAE features, can thiệp attention head).

## Vấn đề

Các bài trước đề cập đến harm có chủ đích (jailbreak, scheming) và quản trị an toàn (safety governance). Bias là loại harm xuất hiện không cần chủ đích, nó nảy sinh từ phân bố của dữ liệu huấn luyện, từ cách đóng khung prompt, từ những lựa chọn thiết kế tích lũy theo thời gian. Việc đo lường và giảm thiểu bias là một thách thức phương pháp luận khác hẳn so với robustness trước adversarial attack.

## Khái niệm

### Representational vs allocational

- **Representational harm.** Định kiến (stereotype), xóa bỏ sự hiện diện (erasure), mô tả mang tính hạ thấp. Một LLM chỉ mô tả y tá (nurse) là nữ giới đang tạo ra representational harm.
- **Allocational harm.** Kết quả vật chất không đồng đều. Một LLM chấm điểm resume của ứng viên da đen thấp hơn một cách hệ thống đang tạo ra allocational harm.

Hai loại này không giống nhau. Một mô hình có thể "không bias về mặt representational" (tạo ra các mô tả đa dạng) trong khi vẫn "bias về mặt allocational" (đưa ra khuyến nghị không đồng đều). Việc đánh giá cần đo cả hai.

### Ba nhóm metric đánh giá (Gallegos et al. 2024)

- **Embedding-based.** Các bài kiểm tra kiểu WEAT trên embedding pre-RLHF. Đo các mối liên hệ thống kê giữa identity term và attribute term. Hạn chế: chỉ đo representation, không đo behaviour.
- **Probability-based.** Log-likelihood của các completion khớp định kiến (stereotype-confirming) so với các completion đi ngược định kiến (stereotype-violating). Là phép đo phía decoder. Nắm bắt được một phần bias mang tính behavioural.
- **Generated-text-based.** Đo lường trên downstream task, thực hiện trên văn bản được sinh ra. Chấm điểm resume, viết khuyến nghị, hội thoại. Có tính giá trị sinh thái (ecologically valid) cao nhất; khó tái lập nhất.

### Intersectionality

Đánh giá bias chỉ theo "gender" sẽ bỏ lỡ bias chỉ xuất hiện ở các cặp (gender, race). An et al. 2025 phát hiện GPT-4o chấm điểm resume phạt phụ nữ da đen nặng hơn cả nam giới da đen lẫn phụ nữ da trắng khi xét riêng từng nhóm. Đánh giá theo trục đơn (single-axis) không thể nắm bắt hiện tượng này.

WinoIdentity (COLM 2025) giới thiệu phương pháp đánh giá fairness giao thoa dựa trên uncertainty. Nó đo xem uncertainty của mô hình đối với các kết quả (outcome) có khác nhau giữa các tổ hợp identity giao thoa (intersectional identity tuples) hay không, chứ không chỉ dừng ở point prediction. Cách này bắt được những trường hợp mô hình sai như nhau ở mọi nhóm nhưng lại không chắc chắn (uncertain) hơn ở một số nhóm, điều này dẫn đến hành vi phân bổ (allocation) khác nhau ở downstream.

### Các hướng tiếp cận mechanistic

Các nghiên cứu interpretability 2024-2025 mở ra khả năng can thiệp mechanistic vào bias:

- **Gender neurons (Yu & Ananiadou 2025).** Một số neuron cụ thể trong lớp MLP có tương quan với các hành vi đặc trưng theo gender. Loại bỏ (ablate) các neuron này giúp giảm các metric về gender-gap mà chỉ tốn kém rất ít về mặt capability.
- **Clinical racial bias qua SAE (Ahsan & Wallace 2025).** Sparse autoencoder features phân rã representation nội tại thành các chiều (dimension) có thể diễn giải; các feature tương quan với race có thể được xác định và loại bỏ.
- **UniBias (Zhou et al. 2024).** Can thiệp vào attention head để debias zero-shot. Một số head cụ thể khuếch đại độ nhạy với các identity-class; đưa các head này về 0 hoặc gán trọng số lại (re-weighting) giúp giảm bias mà không cần fine-tuning.

### Bài meta-critique

Bài tổng quan literature 10 năm (arXiv:2508.11067, 2025) phát hiện lĩnh vực này tập trung không cân xứng vào binary-gender bias. Các trục khác, như khuyết tật (disability), tôn giáo (religion), tình trạng di cư (migration status), identity đa ngôn ngữ (multi-lingual identity), nhận được ít sự chú ý hơn hẳn. Bài meta-critique lập luận rằng sự tập trung hẹp này có thể gây hại cho các nhóm yếu thế do bị bỏ quên: một mô hình đã được debias tốt trên trục binary gender vẫn có thể bias nặng trên những chiều mà chưa ai kiểm tra.

### Vị trí của bài này trong Phase 18

Bài 20-21 bao quát bias và fairness một cách hệ thống. Bài 22 bao quát privacy. Bài 23 bao quát watermarking. Đây là lớp user-harm, bổ sung cho lớp deception/safety đã học ở các bài trước.

## Thực hành

`code/main.py` xây dựng một toy embedding-based bias probe: đo khoảng cách kiểu WEAT giữa identity term và attribute term trong một embedding co-occurrence đơn giản. Bạn có thể chèn (inject) một bias và quan sát metric phản ứng; sau đó áp dụng một phép debiasing đơn giản và quan sát mức độ hồi phục một phần.

## Sản phẩm bàn giao

Bài học này tạo ra `outputs/skill-bias-eval.md`. Với một model card hoặc một tuyên bố về fairness cho trước, nó sẽ kiểm toán việc đánh giá theo ba nhóm metric (embedding, probability, generated-text), mức độ bao phủ về intersectionality, và cơ chế của bất kỳ can thiệp debiasing nào.

## Bài tập

1. Chạy `code/main.py`. Báo cáo điểm bias kiểu WEAT trước và sau bước debiasing. Giải thích tại sao metric không giảm về 0.

2. Mở rộng probe với một bài kiểm tra giao thoa (intersectional test): (gender, race) x (career, family). Báo cáo điểm bias theo trục chéo (cross-axis).

3. Đọc An et al. 2025 (PNAS Nexus). Xác định hai hiệu ứng giao thoa (intersectional effects) mà họ báo cáo, những hiệu ứng mà đánh giá gender theo trục đơn sẽ bỏ lỡ.

4. Yu & Ananiadou 2025 xác định gender neurons. Phác thảo một thí nghiệm phủ định (falsification experiment) để phân biệt giữa "các neuron này gây ra gender bias" và "các neuron này chỉ tương quan với gender bias."

5. Bài meta-critique lập luận rằng lĩnh vực này tập trung quá hẹp vào binary gender. Chọn một trục còn ít được nghiên cứu và mô tả một quy trình đo lường representational harm cho trục đó.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| Representational harm | "định kiến / xóa bỏ sự hiện diện" | Mô tả mang tính bias về một nhóm |
| Allocational harm | "quyết định không công bằng" | Kết quả vật chất mang tính bias đối với một nhóm |
| WEAT | "bài kiểm tra embedding" | Word Embedding Association Test; phép đo bias dựa trên co-occurrence |
| Intersectionality | "hiệu ứng identity kết hợp" | Bias xuất hiện tại giao điểm của nhiều trục identity |
| Gender neurons | "neuron bias trong MLP" | Các neuron cụ thể có activation tương quan với hành vi đặc trưng theo gender |
| SAE feature | "chiều có thể diễn giải" | Feature được xác định bởi sparse autoencoder; hữu ích cho phân tích bias mang tính mechanistic |
| UniBias | "debiasing bằng attention head" | Debiasing zero-shot bằng cách gán trọng số lại attention head |

## Đọc thêm

- [Gallegos et al., Bias and Fairness in LLMs: A Survey (arXiv:2309.00770, Computational Linguistics 2024)](https://arxiv.org/abs/2309.00770), bài survey nền tảng
- [An et al., Intersectional resume-evaluation bias (PNAS Nexus, March 2025)](https://academic.oup.com/pnasnexus/article/4/3/pgaf089/8111343), nghiên cứu giao thoa trên năm mô hình
- [WinoIdentity, uncertainty-based intersectional fairness (arXiv:2508.07111, COLM 2025)](https://arxiv.org/abs/2508.07111), benchmark mới
- [UniBias, attention-head manipulation (Zhou et al. 2024, ACL)](https://arxiv.org/abs/2405.20612), debiasing zero-shot
