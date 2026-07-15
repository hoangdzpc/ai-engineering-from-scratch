# Reviewer Agent: Tách Builder Khỏi Marker

> Agent viết ra code không thể tự chấm điểm cho nó. Reviewer là một vòng lặp thứ hai, có system prompt khác, mục tiêu khác, và quyền truy cập chỉ đọc vào mọi thứ builder tạo ra. Khoảng cách giữa builder và reviewer chính là nơi phần lớn độ tin cậy của hệ thống nằm ở đó.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 38 (Verification Gate)
**Thời gian:** ~55 phút

## Mục Tiêu Học Tập

- Nêu được lý do vì sao cùng một agent không thể tự review công việc của chính mình một cách đáng tin cậy.
- Xây dựng một vòng lặp reviewer agent, tiêu thụ artifact từ builder và xuất ra một review report có cấu trúc.
- Viết một reviewer rubric chấm điểm theo các chiều cụ thể, không phải theo cảm tính.
- Kết nối reviewer vào workbench sao cho bước review của con người bắt đầu từ một artifact thật, chứ không phải từ con số không.

## Vấn Đề

Bạn yêu cầu agent sửa một bug. Nó sửa bốn file, chạy test, và báo cáo xong. Verification gate (Phase 14 · 38) xác nhận acceptance đã chạy và scope được giữ đúng. Gate báo `passed: true`. Bạn merge. Hai ngày sau bạn phát hiện ra fix đó chỉ giải quyết đúng một nửa sai của bug.

Acceptance là điều kiện cần, không phải điều kiện đủ. Reviewer đặt ra những câu hỏi mà acceptance không thể hỏi: thay đổi này có giải quyết đúng vấn đề không? Nó có mở rộng scope mà không báo hiệu không? Nó có ghi lại những giả định lẽ ra cần được đặt câu hỏi không? Nó có để lại workbench ở trạng thái mà phiên làm việc tiếp theo có thể tiếp nhận được không?

## Khái Niệm

```mermaid
flowchart LR
  Builder[Builder Agent] --> Artifacts[diff + state + feedback + verdict]
  Artifacts --> Reviewer[Reviewer Agent]
  Reviewer --> Rubric[reviewer_checklist.md]
  Reviewer --> Report[review_report.json]
  Report --> Human[Human Sign-Off]
```

### Reviewer rubric

Năm chiều, mỗi chiều chấm điểm từ 0 đến 2.

| Chiều | Câu hỏi |
|-----------|----------|
| Problem fit | Thay đổi có giải quyết đúng task như đã nêu, không phải một task gần giống nó không? |
| Scope discipline | Các chỉnh sửa có bị giới hạn trong contract, hay contract đã được mở rộng một cách có chủ đích? |
| Assumptions | Mọi giả định ngầm có được ghi lại ở đâu đó để review được không? |
| Verification quality | Lệnh acceptance có thực sự chứng minh được mục tiêu, hay chỉ chứng minh một phiên bản yếu hơn? |
| Handoff readiness | Phiên làm việc tiếp theo có thể tiếp nhận sạch sẽ từ trạng thái hiện tại không? |

Tổng điểm tối đa 10. Dưới 7 là soft fail; dưới 5 là hard fail.

### Reviewer là một vai trò riêng biệt, không phải một model riêng biệt

Bạn hoàn toàn có thể chạy reviewer bằng cùng model với builder. Kỷ luật ở đây nằm ở việc tách vai trò: system prompt khác, input khác, không có quyền ghi vào diff. Sự thay đổi về tư thế (posture) chính là sự thay đổi về tín hiệu.

### Reviewer không được sửa diff

Reviewer đọc diff, state, feedback, verdict. Nó viết ra một report. Nó không patch diff. Nếu report nói "sửa cái này", thì lượt builder tiếp theo mới là người sửa; reviewer quay lại vai trò review. Trộn lẫn vai trò sẽ phá vỡ ý nghĩa của khoảng cách này.

### Reviewer rubric so với verification gate

Gate (Phase 14 · 38) kiểm tra các sự kiện tất định (deterministic): acceptance có chạy không, rules có pass không, scope có được giữ không. Reviewer đưa ra các đánh giá định tính: đây có phải công việc đúng không, nó có được ghi lại không, handoff có dùng được không. Cả hai đều cần thiết.

## Xây Dựng Nó

`code/main.py` triển khai:

- Một dataclass `ReviewerInputs` gom nhóm các artifact mà reviewer đọc.
- Một rubric scorer với một hàm cho mỗi chiều. Mỗi hàm là tất định và ở mức stub cho bài học này; triển khai thực tế sẽ gọi một LLM.
- Một writer ghi `review_report.json` với năm điểm số, tổng điểm, và một verdict (`pass`, `soft_fail`, `hard_fail`).
- Hai case demo: một thay đổi sạch và một thay đổi kiểu "test đúng, nhưng sai vấn đề".

Chạy nó:

```
python3 code/main.py
```

Output: hai review report được ghi ra đĩa và một bảng điểm theo từng chiều trên console.

## Các Mẫu Hình Trong Thực Tế

Bằng chứng cụ thể: hệ thống AI Code Review của Cloudflare vào tháng 4 năm 2026 đã chạy 131.246 lượt review trên 48.095 merge request thuộc 5.169 repo trong 30 ngày. Thời gian review trung vị hoàn thành trong 3 phút 39 giây. Tối đa bảy specialist reviewer (security, performance, code quality, docs, release management, compliance, Engineering Codex) chạy song song dưới một Review Coordinator, có nhiệm vụ loại bỏ trùng lặp các phát hiện và đánh giá mức độ nghiêm trọng. Model tier cao nhất được dành riêng cho coordinator; các specialist chạy trên tier rẻ hơn.

Bốn mẫu hình khiến điều này hoạt động được ở quy mô lớn.

**Một pool specialist, không phải một reviewer to.** Một reviewer với rubric 5 chiều phù hợp cho các repo đơn lẻ. Khi codebase đã có các bề mặt liên quan đến security-critical, performance-critical, và docs, hãy tách thành các specialist với prompt nhỏ hơn. Coordinator lo việc loại trùng lặp; các specialist không bao giờ chạy toàn bộ rubric. Việc phân tách model tier từ đó tự nhiên xuất hiện: specialist rẻ, coordinator đắt.

**Giảm thiểu bias là yêu cầu thiết kế, không phải một tối ưu hóa.** Các LLM judge thể hiện bốn loại bias đáng tin cậy (Adnan Masood, tháng 4 năm 2026): position bias (GPT-4 có khoảng ~40% không nhất quán giữa thứ tự (A,B) và (B,A)), verbosity bias (khoảng ~15% điểm số bị đẩy cao hơn với output dài hơn), self-preference (judge có xu hướng ưu ái output từ cùng một họ model), authority bias (judge đánh giá quá cao khi có tham chiếu đến các tác giả đã có tên tuổi). Cách giảm thiểu: đánh giá cả hai thứ tự và chỉ tính những kết quả thắng nhất quán; dùng thang điểm 1-4 để thưởng rõ ràng cho sự súc tích; xoay vòng judge giữa các họ model khác nhau; bỏ tên tác giả trước khi chấm điểm.

**Bộ calibration, không phải cảm tính.** Một bộ lịch sử gồm 10-20 task với verdict đúng đã biết trước. Chạy reviewer qua bộ này mỗi khi prompt thay đổi. Nếu mức đồng thuận với ghi chép lịch sử tụt xuống dưới 80%, rubric cần được sửa lại trước khi reviewer được đưa vào sản xuất. Đây là điều mọi team cuối cùng đều tự khám phá lại; tốt hơn hết là bắt đầu với nó ngay từ đầu.

**Chuẩn mực lai (hybrid) với gate.** Verification gate (Phase 14 · 38) xử lý các kiểm tra tất định (acceptance có chạy không, test có pass không, scope có được giữ không). Reviewer xử lý các kiểm tra ngữ nghĩa (đây có phải công việc đúng không, giả định có được ghi lại không, handoff có dùng được không). Hướng dẫn năm 2026 của Anthropic nói rõ về sự phân chia này: đừng bắt reviewer làm lại những gì gate đã chứng minh xong.

## Sử Dụng Nó

Các mẫu hình trong sản xuất:

- **Claude Code subagents.** Một reviewer subagent chạy sau khi builder đóng một task. Nó đăng comment lên PR kèm điểm rubric.
- **OpenAI Agents SDK handoffs.** Builder handoff sang Reviewer khi task hoàn thành. Reviewer có thể handoff ngược lại với danh sách phát hiện, hoặc đẩy lên cho con người.
- **Ghép đôi hai model.** Builder chạy trên một model nhanh hơn, rẻ hơn. Reviewer chạy trên một model mạnh hơn với context nhỏ hơn, tập trung vào phán đoán (judgment).

Reviewer là cặp mắt thứ hai mà workbench cần khi con người không thể tự review hết mọi thứ.

## Ship It

`outputs/skill-reviewer-agent.md` tạo ra một reviewer rubric riêng cho từng dự án, một reviewer agent stub được kết nối với artifact của builder, cùng một tích hợp với verification gate sao cho bước review của con người bắt đầu từ một report đã viết sẵn, thay vì từ một trang giấy trắng.

## Bài Tập

1. Thêm chiều thứ sáu dành riêng cho domain sản phẩm của bạn. Bảo vệ lý do vì sao nó không bị hấp thụ vào năm chiều đã có.
2. Chạy reviewer với hai system prompt khác nhau (ngắn gọn, dài dòng). Cái nào tạo ra report mà con người có xu hướng đọc nhiều hơn?
3. Thêm một trường `confidence` cho mỗi chiều. Từ chối ship report khi confidence ở chiều thấp nhất dưới 0,6.
4. Xây dựng một bộ calibration: 10 task lịch sử đã đóng với verdict đúng đã biết trước. Chạy reviewer qua bộ này. Nó bất đồng với ghi chép lịch sử ở đâu?
5. Thêm một tính năng "yêu cầu thêm bằng chứng": reviewer có thể yêu cầu builder chạy thêm một test cụ thể trước khi chấm điểm. Đâu là cơ chế back-off hợp lý để việc này không lặp vô hạn?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Reviewer rubric | "Checklist" | Chấm điểm 0-2 theo năm chiều, mỗi chiều có một câu hỏi được viết ra rõ ràng |
| Soft fail | "Cần chỉnh sửa" | Tổng điểm dưới 7; builder nhận phát hiện để xử lý |
| Hard fail | "Từ chối" | Tổng điểm dưới 5 hoặc có chiều nào đó bằng 0; dừng lại và báo lên cho con người |
| Role separation | "Prompt khác nhau" | Cùng một model có thể đóng cả hai vai trò; kỷ luật nằm ở input và posture |
| Confidence floor | "Đừng ship report tín hiệu thấp" | Từ chối đưa ra verdict khi rubric không chắc chắn |

## Đọc Thêm

- [OpenAI Agents SDK handoffs](https://platform.openai.com/docs/guides/agents-sdk/handoffs)
- [Anthropic Claude Code subagents](https://docs.anthropic.com/en/docs/agents-and-tools/claude-code/sub-agents)
- [Cloudflare, Orchestrating AI Code Review at Scale](https://blog.cloudflare.com/ai-code-review/) - kiến trúc 7-specialist + coordinator, 131k lượt chạy / 30 ngày
- [Agent-as-a-Judge: Evaluating Agents with Agents (OpenReview / ICLR)](https://openreview.net/forum?id=DeVm3YUnpj) - benchmark DevAI, 366 yêu cầu giải pháp phân cấp
- [Adnan Masood, Rubric-Based Evaluations and LLM-as-a-Judge: Methodologies, Biases, Empirical Validation](https://medium.com/@adnanmasood/rubric-based-evals-llm-as-a-judge-methodologies-and-empirical-validation-in-domain-context-71936b989e80) - 4 loại bias và cách giảm thiểu
- [MLflow, LLM-as-a-Judge Evaluation](https://mlflow.org/llm-as-a-judge) - công cụ sản xuất cho việc tách builder/evaluator
- [LangChain, How to Calibrate LLM-as-a-Judge with Human Corrections](https://www.langchain.com/articles/llm-as-a-judge) - quy trình bộ calibration
- [Evidently AI, LLM-as-a-judge: a complete guide](https://www.evidentlyai.com/llm-guide/llm-as-a-judge)
- [Arize, LLM as a Judge — Primer and Pre-Built Evaluators](https://arize.com/llm-as-a-judge/)
- Phase 14 · 05 - Self-Refine và CRITIC (baseline self-review một agent)
- Phase 14 · 30 - Eval-driven agent development (bộ sinh calibration set)
- Phase 14 · 38 - verification gate mà reviewer đọc
- Phase 14 · 40 - handoff packet mà review report cung cấp dữ liệu vào
</content>
