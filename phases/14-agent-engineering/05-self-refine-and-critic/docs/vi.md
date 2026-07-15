# Self-Refine and CRITIC: Cải Thiện Output Theo Vòng Lặp

> Self-Refine (Madaan et al., 2023) dùng một LLM duy nhất đóng ba vai trò, generate, feedback, refine, trong một vòng lặp. Mức cải thiện trung bình: +20 điểm tuyệt đối trên 7 task. CRITIC (Gou et al., 2023) làm chặt bước feedback bằng cách định tuyến việc verify qua các tool bên ngoài. Năm 2026, pattern này xuất hiện trong mọi framework dưới tên "evaluator-optimizer" (Anthropic) hoặc một guardrail loop (OpenAI Agents SDK).

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 01 (Agent Loop), Phase 14 · 03 (Reflexion)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Nêu tên ba prompt của Self-Refine (generate, feedback, refine) và giải thích tại sao history lại quan trọng đối với refine prompt.
- Giải thích insight cốt lõi của CRITIC: LLM không đáng tin cậy khi tự verify nếu thiếu grounding từ bên ngoài.
- Triển khai một Self-Refine loop bằng stdlib có history và một verifier bên ngoài (tùy chọn).
- Ánh xạ pattern này vào workflow "evaluator-optimizer" của Anthropic và output guardrails của OpenAI Agents SDK.

## Vấn đề

Một agent tạo ra một câu trả lời gần đúng. Có thể một dòng code bị lỗi cú pháp. Có thể một bản tóm tắt quá dài. Có thể một kế hoạch bỏ sót một edge case. Điều bạn muốn là: agent tự phê bình output của chính mình, rồi sửa nó.

Self-Refine cho thấy điều này hoạt động chỉ với một model duy nhất, không cần training data, không cần RL. Nhưng có một điểm mắc: LLM rất kém trong việc tự verify các sự kiện khó. CRITIC chỉ ra cách khắc phục, định tuyến bước verify qua các tool bên ngoài (search, code interpreter, calculator, test runner).

Cùng nhau, hai paper này định nghĩa cách làm mặc định năm 2026 cho việc cải thiện lặp lại: generate, verify (bằng nguồn bên ngoài khi có thể), refine, dừng lại khi verifier pass.

## Khái niệm

### Self-Refine (Madaan et al., NeurIPS 2023)

Một LLM, ba vai trò:

```
generate(task)            -> output_0
feedback(task, output_0)  -> critique_0
refine(task, output_0, critique_0, history) -> output_1
feedback(task, output_1)  -> critique_1
refine(task, output_1, critique_1, history) -> output_2
...
stop when feedback says "no issues" or budget exhausted.
```

Chi tiết then chốt: `refine` nhìn thấy toàn bộ history, tức tất cả output và critique trước đó, nên nó không lặp lại các lỗi cũ. Paper có làm ablation cho điều này: bỏ history đi thì chất lượng giảm mạnh.

Kết quả nổi bật: cải thiện +20 điểm tuyệt đối, tính trung bình trên 7 task (math, code, acronym, dialog), bao gồm cả GPT-4. Không cần training, không cần tool bên ngoài, chỉ một model duy nhất.

### CRITIC (Gou et al., arXiv:2305.11738, v4 Feb 2024)

Điểm yếu của Self-Refine: bước feedback là một LLM tự chấm điểm chính nó. Với các claim mang tính sự kiện, điều này không đáng tin cậy (một hallucination thường trông rất thuyết phục đối với chính model đã tạo ra nó). CRITIC thay `feedback(task, output)` bằng `verify(task, output, tools)`, trong đó `tools` bao gồm:

- Một search engine cho các claim mang tính sự kiện.
- Một code interpreter để kiểm tra tính đúng đắn của code.
- Một calculator cho các phép tính số học.
- Các verifier chuyên biệt theo domain (unit test, type checker, linter).

Verifier tạo ra một critique có cấu trúc, được grounding bởi kết quả từ tool. Bước refine sau đó điều kiện hóa theo critique này.

Kết quả nổi bật: CRITIC vượt trội hơn Self-Refine trên các task mang tính sự kiện vì critique có grounding. Với các task không có verifier bên ngoài (viết sáng tạo, định dạng), CRITIC thu gọn lại thành Self-Refine.

### Điều kiện dừng

Hai dạng phổ biến:

1. **Verifier pass.** Test bên ngoài trả về thành công. Được ưu tiên khi có sẵn (unit test, type checker, guardrail assertion).
2. **Không còn feedback nào được đưa ra.** Model nói "output này ổn rồi". Rẻ hơn nhưng không đáng tin cậy; nên kết hợp với một giới hạn số vòng lặp tối đa.

Cách làm mặc định năm 2026: kết hợp cả hai. "Dừng nếu verifier pass HOẶC model nói ổn VÀ số vòng lặp >= 2 HOẶC số vòng lặp >= max_iterations."

### Evaluator-Optimizer (Anthropic, 2024)

Bài viết tháng 12/2024 của Anthropic gọi đây là một trong năm workflow pattern. Hai vai trò:

- Evaluator: chấm điểm output và tạo ra một critique.
- Optimizer: chỉnh sửa output dựa trên critique đó.

Lặp lại cho đến khi evaluator pass. Đây chính là Self-Refine/CRITIC nhưng theo cách gọi của Anthropic. Chi tiết kỹ thuật quan trọng mà Anthropic bổ sung: prompt của evaluator và optimizer nên khác biệt đáng kể với nhau, để model không chỉ đơn giản là "đóng dấu chấp thuận" cho chính nó.

### Output guardrails của OpenAI Agents SDK

OpenAI Agents SDK triển khai pattern này dưới tên "output guardrails". Một guardrail là một validator chạy trên output cuối cùng của một agent. Nếu guardrail bị trip (raise `OutputGuardrailTripwireTriggered`), output đó bị từ chối và agent có thể thử lại. Guardrail có thể gọi tool (kiểu CRITIC) hoặc là các hàm thuần túy (kiểu Self-Refine).

### Cạm bẫy năm 2026

- **Rubber-stamp loop.** Cùng một model vừa generate vừa critique, với cùng một phong cách prompt, sẽ hội tụ về "trông ổn đấy". Hãy dùng các prompt khác biệt về cấu trúc, hoặc một model nhỏ, rẻ hơn cho bước critique.
- **Over-refinement (tinh chỉnh quá đà).** Mỗi lượt refine đều tốn thêm latency và token. Nên giới hạn ngân sách ở mức 1 đến 3 lượt; sau đó, chuyển sang human review.
- **Dùng CRITIC cho các task tầm thường.** Nếu không có verifier bên ngoài, CRITIC sẽ thoái hóa thành Self-Refine; đừng trả giá về latency cho một verifier hình thức (stub).

## Xây dựng nó

`code/main.py` triển khai Self-Refine và CRITIC trên một task đơn giản: tạo ra một danh sách bullet ngắn cho một chủ đề cho trước. Verifier kiểm tra định dạng (3 bullet, mỗi bullet dưới 60 ký tự). CRITIC bổ sung một "fact verifier" bên ngoài, phạt điểm các hallucination đã biết.

Các thành phần:

- `generate` — bộ sinh nội dung được viết sẵn (scripted).
- `feedback` — tự phê bình theo kiểu LLM.
- `verify_external` — verifier có grounding, theo kiểu CRITIC.
- `refine` — viết lại output dựa trên history.
- Điều kiện dừng — verifier pass hoặc tối đa 4 vòng lặp.

Chạy nó:

```
python3 code/main.py
```

So sánh giữa lần chạy Self-Refine và CRITIC. CRITIC bắt được một lỗi sai sự kiện mà Self-Refine đã bỏ sót, vì verifier bên ngoài có grounding mà self-critic thì không có.

## Áp dụng nó

Evaluator-optimizer của Anthropic chính là pattern này, diễn đạt theo ngôn ngữ thân thiện với Claude. Output guardrails của OpenAI Agents SDK mang hình dạng của CRITIC (guardrail có thể gọi tool). LangGraph cung cấp sẵn một reflection node đọc giống hệt Self-Refine. Gemini 2.5 Computer Use của Google bổ sung một safety evaluator theo từng bước, đây là một biến thể của CRITIC: mọi hành động đều được verify trước khi commit.

## Đóng gói nó

`outputs/skill-refine-loop.md` cấu hình một evaluator-optimizer loop dựa trên hình dạng của task, khả năng có sẵn của verifier, và ngân sách số vòng lặp. Nó sinh ra các prompt cho generator, evaluator/verifier, và optimizer, cùng với một chính sách dừng.

## Bài tập

1. Chạy bản toy với max_iterations=1. CRITIC có còn hữu ích không?
2. Thay verifier bên ngoài bằng một verifier nhiễu (30% false positive ngẫu nhiên). Vòng lặp sẽ hành xử ra sao? Đây chính là thực tế năm 2026 của phần lớn các guardrail stack.
3. Triển khai một biến thể "generator-critic khác model": model lớn generate, model nhỏ critique. Cách này có vượt trội hơn so với dùng cùng một model không?
4. Đọc Mục 3 của paper CRITIC (arXiv:2305.11738 v4). Nêu tên ba nhóm tool verification và cho một ví dụ cho mỗi nhóm.
5. Ánh xạ `output_guardrails` của OpenAI Agents SDK vào vai trò verifier của CRITIC. SDK làm sai điều gì, và làm đúng điều gì?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Self-Refine | "LLM tự sửa chính nó" | Vòng lặp generate -> feedback -> refine trong một model duy nhất, có history |
| CRITIC | "Verification có grounding từ tool" | Thay feedback bằng một verifier bên ngoài (search, code, calc, test) |
| Evaluator-Optimizer | "Workflow pattern của Anthropic" | Hai vai trò, evaluator chấm điểm, optimizer chỉnh sửa, lặp lại đến khi hội tụ |
| Output guardrail | "Kiểm tra hậu kỳ (post-hoc)" | Validator của OpenAI Agents SDK, chạy sau khi agent tạo ra output |
| Verify step | "Giai đoạn critique" | Quyết định mang tính then chốt: có grounding hay tự chấm điểm |
| Refine history | "Những gì model đã thử trước đó" | Các output và critique trước đó được prepend vào refine prompt; bỏ đi thì chất lượng sụp đổ |
| Rubber-stamp loop | "Lỗi tự đồng thuận" | Critique dùng cùng một prompt trả về "trông ổn đấy"; khắc phục bằng các prompt khác biệt về cấu trúc |
| Stop condition | "Bài test hội tụ" | Verifier pass HOẶC không còn feedback VÀ đạt giới hạn vòng lặp; không bao giờ chỉ dùng một điều kiện duy nhất |

## Đọc thêm

- [Madaan et al., Self-Refine (arXiv:2303.17651)](https://arxiv.org/abs/2303.17651), paper gốc chính thức
- [Gou et al., CRITIC (arXiv:2305.11738)](https://arxiv.org/abs/2305.11738), verification có grounding từ tool
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents), workflow pattern evaluator-optimizer
- [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/), output guardrails như các verifier theo kiểu CRITIC
