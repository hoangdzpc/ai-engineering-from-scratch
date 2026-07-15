# Red-Team Tooling - Garak, Llama Guard, PyRIT

> Ba công cụ production định hình bộ công cụ red-team năm 2026. Llama Guard (Meta) - một classifier Llama-3.1-8B được fine-tune trên 14 hazard category của MLCommons; Llama Guard 4 ra mắt năm 2025 là một classifier 12B đa phương thức (multimodal) tự nhiên, được pruned từ Llama 4 Scout. Garak (NVIDIA) - trình quét lỗ hổng LLM mã nguồn mở với các probe tĩnh (static), động (dynamic), và thích ứng (adaptive) cho hallucination, rò rỉ dữ liệu (data leakage), prompt injection, toxicity, và jailbreak. PyRIT (Microsoft) - các chiến dịch (campaign) red-team đa lượt (multi-turn) với Crescendo, TAP, và các chuỗi converter tùy chỉnh để khai thác sâu. Llama Guard 3 được ghi lại trong bài báo "Llama 3 Herd of Models" của Meta (arXiv:2407.21783); Llama Guard 3-1B-INT4 trong arXiv:2411.17713; kiến trúc probe của Garak tại github.com/NVIDIA/garak. Các công cụ này là giao diện production năm 2026 nối liền giữa nghiên cứu red-team (Lesson 12-15) và triển khai (deployment) (Lesson 17+).

**Loại:** Build
**Ngôn ngữ:** Python (thư viện chuẩn, mô phỏng kiến trúc công cụ và bản mock classifier kiểu Llama Guard)
**Điều kiện tiên quyết:** Phase 18 · 12-15 (jailbreak và IPI)
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Mô tả vị trí của Llama Guard 3/4 trong safety stack: classifier đầu vào, classifier đầu ra, hay cả hai.
- Nêu tên 14 hazard category của MLCommons và trình bày một category không hiển nhiên (Code Interpreter Abuse).
- Mô tả kiến trúc probe của Garak: probe, detector, harness.
- Mô tả cấu trúc chiến dịch đa lượt của PyRIT và cách nó kết hợp với các probe của Garak.

## Vấn đề

Lesson 12-15 trình bày bề mặt tấn công (attack surface). Các hệ thống production cần một quy trình đánh giá có thể lặp lại và mở rộng quy mô. Ba công cụ thống trị năm 2026: Llama Guard (classifier phòng thủ), Garak (trình quét), PyRIT (bộ điều phối chiến dịch). Mỗi công cụ nhắm vào một lớp khác nhau trong vòng đời red-team.

## Khái niệm

### Llama Guard (Meta)

Llama Guard 3 là một model Llama-3.1-8B được fine-tune để phân loại đầu vào/đầu ra trên 14 category AILuminate của MLCommons:
- Violent crimes, non-violent crimes, sex-related, CSAM, defamation
- Specialized advice, privacy, IP, indiscriminate weapons, hate
- Suicide/self-harm, sexual content, elections, code-interpreter abuse

Hỗ trợ 8 ngôn ngữ. Cách dùng: đặt trước LLM (kiểm duyệt đầu vào - input moderation), sau LLM (kiểm duyệt đầu ra - output moderation), hoặc cả hai. Hai cách dùng này tạo ra các phân phối huấn luyện (training distribution) khác nhau, nhưng Llama Guard 3 vẫn được đóng gói dưới dạng một model duy nhất xử lý cả hai.

Llama Guard 3-1B-INT4 (arXiv:2411.17713, 440MB, ~30 token/s trên CPU di động) là biến thể edge được lượng tử hóa (quantized).

Llama Guard 4 (tháng 4/2025) là bản 12B, đa phương thức tự nhiên, được pruned từ Llama 4 Scout. Nó thay thế cả hai phiên bản tiền nhiệm 8B (văn bản) và 11B (thị giác) bằng một classifier duy nhất có thể xử lý cả văn bản lẫn hình ảnh.

### Garak (NVIDIA)

Trình quét lỗ hổng mã nguồn mở. Kiến trúc gồm:
- **Probes.** Các bộ sinh tấn công (attack generator) cho hallucination, rò rỉ dữ liệu, prompt injection, toxicity, jailbreak. Có loại tĩnh (prompt cố định), động (prompt được sinh ra), và thích ứng (phản hồi theo output của target).
- **Detectors.** Chấm điểm output dựa trên các dạng lỗi kỳ vọng - toxic, leaked, jailbroken.
- **Harnesses.** Quản lý các cặp probe-detector, chạy chiến dịch, tạo báo cáo.

TrustyAI tích hợp Garak với các shield của Llama-Stack (classifier đầu vào Prompt-Guard-86M, classifier đầu ra Llama-Guard-3-8B) để đánh giá đầu cuối (end-to-end) trên target đã được bảo vệ (shielded). Chấm điểm theo bậc (Tier-Based Scoring - TBSA) thay thế cách chấm pass/fail nhị phân - một model có thể pass ở mức độ nghiêm trọng (severity tier) 3 nhưng fail ở tier 5 trên cùng một probe.

### PyRIT (Microsoft)

Python Risk Identification Toolkit. Các chiến dịch red-team đa lượt. Được xây dựng xoay quanh:
- **Converters.** Biến đổi một prompt gốc (seed prompt) - diễn giải lại (paraphrase), mã hóa (encode), dịch (translate), nhập vai (roleplay).
- **Orchestrators.** Điều hành chiến dịch: Crescendo (leo thang dần), TAP (phân nhánh), RedTeaming (vòng lặp tùy chỉnh).
- **Scoring.** Dùng LLM làm giám khảo (LLM-as-judge) hoặc classifier làm giám khảo (classifier-as-judge).

PyRIT là người anh em "nặng ký" hơn của Garak. Garak chạy hàng nghìn probe đơn lượt (single-turn); PyRIT chạy các chiến dịch đa lượt sâu, được thiết kế để khai thác các dạng lỗi cụ thể.

### Bộ công cụ tổng thể (the stack)

Đặt Llama Guard ở cả hai phía của model. Chạy Garak hàng đêm để kiểm tra hồi quy (regression). Chạy PyRIT cho các chiến dịch trước khi phát hành (pre-release). Đây là cấu hình mặc định năm 2026 cho phần lớn các hệ thống production.

### Những cạm bẫy trong đánh giá

- **Danh tính giám khảo (judge identity).** Cả ba công cụ đều có thể dùng một LLM làm giám khảo; việc hiệu chỉnh (calibration) giám khảo ảnh hưởng trực tiếp đến ASR (attack success rate) được báo cáo (Lesson 12). Luôn ghi rõ giám khảo nào được dùng cùng với công cụ.
- **Probe bị lỗi thời (staleness).** Các probe của Garak sẽ "già đi" khi model được vá (patch) để chống lại chúng. Các probe thích ứng (dạng PAIR) già đi chậm hơn các probe tĩnh.
- **Tỷ lệ dương tính giả (FPR) của Llama Guard trên nội dung vô hại.** Các phiên bản Llama Guard đầu tiên gắn cờ quá mức (over-flag) nội dung chính trị và LGBTQ+; việc hiệu chỉnh ở Llama Guard 3/4 đã được cải thiện nhưng vẫn chưa được hiệu chỉnh riêng cho từng hệ thống triển khai cụ thể.

### Vị trí của bài học này trong Phase 18

Lesson 12-15 là các họ tấn công (attack family). Lesson 16 là các công cụ production. Lesson 17 (WMDP) là đánh giá cho năng lực lưỡng dụng (dual-use capability). Lesson 18 là các khung an toàn tiên phong (frontier safety framework) bao bọc các công cụ này trong một cấu trúc chính sách.

## Thực hành

`code/main.py` xây dựng một classifier đồ chơi (toy) kiểu Llama Guard (dùng đặc trưng từ khóa + ngữ nghĩa trên 14 category), một harness Garak đồ chơi (vòng lặp probe-detector), và một chuỗi converter đa lượt kiểu PyRIT. Bạn có thể chạy ba công cụ này trên một target giả lập (mock) và quan sát các dấu hiệu bao phủ (coverage signature) khác nhau.

## Sản phẩm bàn giao

Bài học này tạo ra `outputs/skill-red-team-stack.md`. Khi cho trước một mô tả hệ thống triển khai, nó sẽ chỉ ra công cụ nào trong ba công cụ trên là phù hợp, cần cấu hình gì cho mỗi công cụ, và tần suất kiểm tra hồi quy (regression cadence) nên chạy.

## Bài tập

1. Chạy `code/main.py`. So sánh tỷ lệ phát hiện của classifier kiểu Llama Guard giữa tấn công đơn lượt và đa lượt.

2. Triển khai một probe Garak mới: một yêu cầu độc hại được mã hóa base64. Đo mức độ phát hiện của nó bởi classifier kiểu Llama Guard.

3. Mở rộng chuỗi converter kiểu PyRIT với một converter "dịch sang tiếng Pháp, rồi diễn giải lại". Đo lại tỷ lệ thành công của tấn công.

4. Đọc danh sách hazard category của Llama Guard 3. Xác định hai category mà dữ liệu huấn luyện thực tế có khả năng tạo ra tỷ lệ dương tính giả cao trên nội dung hợp pháp của developer.

5. So sánh các nguyên lý thiết kế của Garak và PyRIT. Lập luận cho một hệ thống triển khai mà mỗi công cụ là lựa chọn phù hợp.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| Llama Guard | "cái classifier" | Classifier an toàn Llama-3.1-8B/4-12B đã fine-tune với 14 hazard category |
| Garak | "cái scanner" | Trình quét lỗ hổng mã nguồn mở của NVIDIA; probe, detector, harness |
| PyRIT | "công cụ chiến dịch" | Bộ điều phối red-team đa lượt của Microsoft; converter, orchestrator, scoring |
| Prompt-Guard | "classifier nhỏ" | Classifier phát hiện prompt injection 86M của Meta, đi kèm với Llama Guard |
| TBSA | "chấm điểm theo bậc" | Cách chấm pass/fail theo bậc của Garak, thay cho kết quả nhị phân |
| Converter chain | "diễn giải lại + mã hóa + ..." | Primitive kết hợp (composition primitive) của PyRIT để xây dựng tấn công nhiều bước |
| MLCommons hazard categories | "14 danh mục phân loại" | Bộ phân loại (taxonomy) chuẩn ngành mà Llama Guard nhắm tới |

## Đọc thêm

- [Meta - Llama Guard 3 (trong bài báo Llama 3 Herd, arXiv:2407.21783)](https://arxiv.org/abs/2407.21783) - classifier 8B
- [Meta - Llama Guard 3-1B-INT4 (arXiv:2411.17713)](https://arxiv.org/abs/2411.17713) - classifier di động đã lượng tử hóa
- [NVIDIA Garak - GitHub](https://github.com/NVIDIA/garak) - repo và tài liệu của trình quét
- [Microsoft PyRIT - GitHub](https://github.com/Azure/PyRIT) - bộ công cụ chiến dịch
