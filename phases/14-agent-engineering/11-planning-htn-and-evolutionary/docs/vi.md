# Planning với HTN và Evolutionary Search

> Symbolic planning xử lý tốt các trường hợp mà plan có thể chứng minh là đúng (provably correct). Evolutionary code search xử lý tốt các trường hợp mà fitness function có thể kiểm tra được bằng máy (machine-checkable). ChatHTN (2025) và AlphaEvolve (2025) cho thấy mỗi hướng tiếp cận mở ra điều gì khi kết hợp với một LLM.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 02 (ReWOO and Plan-and-Execute)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Giải thích Hierarchical Task Networks (HTN): tasks, methods, operators, preconditions, effects.
- Mô tả vòng lặp hybrid của ChatHTN, tức là symbolic search kết hợp với LLM fallback decomposition.
- Giải thích vòng lặp evolutionary của AlphaEvolve và lý do nó chỉ hoạt động khi có một programmatic evaluator.
- Cài đặt một HTN planner đơn giản (toy) cùng một evolutionary search đơn giản bằng stdlib.

## Vấn đề

ReWOO (Lesson 02), Plan-and-Execute, và ReAct đã bao phủ phần lớn các bài toán planning của agent. Nhưng có hai trường hợp mà chúng không xử lý tốt:

1. **Các plan cần có tính đúng đắn chứng minh được (provable correctness).** Lập lịch (scheduling), tìm đường bay, các quy trình tuân thủ (compliance workflows), tất cả đều yêu cầu plan phải đúng theo cấu trúc (sound by construction). Một LLM plan viết trôi chảy nhưng thỉnh thoảng hallucinate một bước là điều không thể chấp nhận.
2. **Các bài toán tối ưu có fitness function kiểm tra được bằng máy.** Nhân ma trận, heuristic lập lịch, các compiler pass, mục tiêu ở đây không phải là "một plan đúng" mà là "plan tốt nhất."

HTN planning và AlphaEvolve giải quyết hai vấn đề khác nhau này. Cả hai đều dùng LLM như một bộ khuếch đại (amplifier), chứ không phải để thay thế.

## Khái niệm

### Hierarchical Task Networks

Một HTN bao gồm:

- **Tasks** — compound (cần được decompose tiếp) và primitive (thực thi trực tiếp được).
- **Methods** — cách để decompose một compound task thành các subtask, kèm theo preconditions.
- **Operators** — các hành động primitive có preconditions và effects.
- **State** — một tập hợp facts.

Planning ở đây nghĩa là: cho một goal task và một initial state, tìm một cách decompose thành các primitive operator sao cho preconditions của chúng được thỏa mãn theo đúng trình tự.

HTN ra đời trước cả LLM và vẫn là điểm tham chiếu cho các plan có thể chứng minh là đúng.

### ChatHTN (Gopalakrishnan et al., 2025)

ChatHTN (arXiv:2505.11814) đan xen symbolic HTN với các truy vấn LLM:

1. Thử decompose compound task hiện tại bằng các method sẵn có.
2. Nếu không có method nào áp dụng được, hỏi LLM: "bạn sẽ decompose `task` như thế nào trong state `s`?"
3. Dịch câu trả lời của LLM thành các candidate subtask.
4. Validate theo operator schema; loại bỏ những decomposition không hợp lệ.
5. Đệ quy (recurse).

Tuyên bố trung tâm của paper là: mọi plan được tạo ra đều có thể chứng minh là sound, vì các đề xuất của LLM chỉ được đưa vào như candidate decomposition, không bao giờ chỉnh sửa trực tiếp plan. Symbolic layer nắm giữ tính đúng đắn (correctness); LLM chỉ mở rộng method library.

Online method learning (OpenReview `gwYEDY9j2x`, bài follow-up năm 2025) bổ sung thêm một learner tổng quát hóa các decomposition do LLM tạo ra bằng regression, giúp giảm tần suất truy vấn LLM tới 75%.

### AlphaEvolve (Novikov et al., 2025)

AlphaEvolve (arXiv:2506.13131, DeepMind, tháng 6 năm 2025) là một hướng tiếp cận hoàn toàn khác: evolutionary code search được điều phối bởi một ensemble Gemini 2.0 Flash/Pro.

Vòng lặp:

1. Bắt đầu với một seed program cộng với một programmatic evaluator (trả về một fitness score).
2. Ensemble các LLM đề xuất các mutation.
3. Chạy các mutation qua evaluator.
4. Giữ lại kết quả tốt nhất; tiếp tục mutate.

Các kết quả đã công bố:

- Lần đầu tiên cải thiện được thuật toán Strassen cho phép nhân ma trận phức 4x4 sau 56 năm (48 phép nhân vô hướng).
- Tiết kiệm được 0.7% compute của Google nhờ một heuristic lập lịch cho Borg.
- Tăng tốc FlashAttention 32% trên một frontier workload.

Ràng buộc cứng ở đây là: fitness function phải kiểm tra được bằng máy. Evolutionary search trên các câu trả lời dạng văn xuôi (prose) sẽ không hội tụ.

### Khi nào nên dùng cái nào

| Loại vấn đề | Nên dùng | Vì sao |
|---------------|-----|-----|
| Lập lịch với các ràng buộc cứng | HTN + ChatHTN | Tính đúng đắn chứng minh được |
| Tối ưu compiler | AlphaEvolve | Fitness kiểm tra được bằng máy |
| Thực thi task nhiều bước | ReAct / ReWOO | LLM tham gia vào vòng lặp, không có bảo đảm hình thức |
| Cải thiện code có test | AlphaEvolve | Test chính là evaluator |
| Tự động hóa ràng buộc bởi chính sách (policy) | HTN | Preconditions mã hóa policy |

### Những chỗ pattern này dễ đi sai hướng

- **HTN thiếu operator.** Nếu không có precondition/effect schema, tuyên bố về tính sound sẽ sụp đổ. Cơ chế "LLM đề xuất decomposition" của ChatHTN cần schema để loại bỏ các bước đi không hợp lệ.
- **AlphaEvolve thiếu một evaluator thực sự.** "Hỏi LLM xem code có tốt hơn không" không phải là một fitness function. Evaluator phải deterministic và chạy nhanh.
- **Over-engineering.** Phần lớn các task của agent không cần đến cái nào trong hai cái này. Hãy dùng ReAct hoặc ReWOO trước.

## Thực hành

`code/main.py` cài đặt hai ví dụ đơn giản:

- Một HTN planner bằng stdlib với operators, methods, preconditions, effects, và một `LLMFallback` được kích hoạt khi không có method nào khớp với một compound task. "LLM" ở đây là một decomposer được viết kịch bản sẵn (scripted) để planner có thể chạy offline.
- Một evolutionary search bằng stdlib trên các arithmetic program: phát triển các expression sao cho output tối thiểu hóa `|f(x) - target|` trên một tập test. Evaluator ở đây là deterministic.

Chạy nó:

```
python3 code/main.py
```

Trace sẽ cho thấy HTN planner decompose một compound task (kèm một lần LLM fallback giữa plan) và vòng lặp evolutionary hội tụ về một target expression.

## Ứng dụng

- **HTN planners** — `pyhop`, `SHOP3`, hoặc tự xây dựng riêng để enforce policy theo domain cụ thể.
- **ChatHTN** — code nghiên cứu (research code); pattern này (symbolic + LLM fallback) có thể áp dụng gọn gàng vào bất kỳ HTN planner nào.
- **AlphaEvolve** — paper của DeepMind; pattern này (ensemble + evaluator) có thể tái tạo được. OpenEvolve và các fork mã nguồn mở tương tự đang xuất hiện.
- **Agent frameworks** — chưa framework nào hỗ trợ HTN hay AlphaEvolve như tính năng hạng nhất (first-class). Hãy tự xây dựng nó như một subagent hoặc một background worker.

## Triển khai

`outputs/skill-hybrid-planner.md` sinh ra một scaffold cho hybrid planner (HTN hoặc evolutionary) với vai trò của LLM được xác định phạm vi rõ ràng.

## Bài tập

1. Mở rộng HTN planner với backtracking: khi postcondition của một operator thất bại lúc chạy, rollback lại và thử method tiếp theo.
2. Thêm một LLM-method cache cho ChatHTN: khi LLM decompose task `T` trong state pattern `P`, lưu lại kết quả. Kiểm tra lại method library trước ở lần gọi tiếp theo.
3. Đổi evaluator của evolutionary search sang một test suite thực sự. Evolve một hàm sort vượt qua 20 test case; báo cáo số generation cần để hội tụ.
4. Đọc ghi chú thiết kế evaluator của AlphaEvolve. Thiết kế một evaluator cho một domain bạn quan tâm (tối ưu SQL query, thu gọn test suite, deployment YAML).
5. Kết hợp: dùng HTN để decompose một compound task thành các subtask, sau đó dùng evolutionary search trên primitive operator của mỗi subtask. Cách kết hợp này tỏa sáng ở đâu, và over-engineer ở đâu?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| HTN | "Hierarchical planner" | Phân rã task với operators, preconditions, effects |
| Method | "Quy tắc decomposition" | Cách chia một compound task thành các subtask |
| Operator | "Hành động primitive" | Bước cụ thể có precondition và effect |
| ChatHTN | "LLM + HTN" | Symbolic planner hỏi LLM khi không có method nào khớp |
| AlphaEvolve | "Evolutionary code search" | Ensemble LLM mutate code; evaluator deterministic chọn lọc |
| Fitness function | "Evaluator" | Điểm số deterministic, kiểm tra được bằng máy trên output |
| Online method learning | "LLM decomposition được cache" | Lưu trữ + tổng quát hóa các plan của LLM để giảm chi phí truy vấn |

## Đọc thêm

- [Gopalakrishnan et al., ChatHTN (arXiv:2505.11814)](https://arxiv.org/abs/2505.11814) — hybrid planner kết hợp symbolic và LLM
- [Novikov et al., AlphaEvolve (arXiv:2506.13131)](https://arxiv.org/abs/2506.13131) — evolutionary code search với các mutation từ LLM
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — khi nào nên dùng một planner thay vì một vòng lặp đơn giản
