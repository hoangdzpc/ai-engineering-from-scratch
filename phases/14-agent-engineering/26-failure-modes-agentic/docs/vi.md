# Failure Modes: Vì Sao Agent Thất Bại

> MASFT (Berkeley, 2025) phân loại 14 failure mode của multi-agent thành 3 nhóm. Taxonomy của Microsoft ghi lại cách các failure của AI hiện có bị khuếch đại trong bối cảnh agentic. Dữ liệu thực tế ngành hội tụ về năm mode lặp lại thường xuyên: hallucinated actions, scope creep, cascading errors, context loss, tool misuse.

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python (stdlib)
**Kiến thức nền:** Phase 14 · 05 (Self-Refine and CRITIC), Phase 14 · 24 (Observability)
**Thời gian:** ~60 phút

## Mục Tiêu Học Tập

- Gọi tên ba nhóm failure của MASFT và ít nhất bốn mode cụ thể trong mỗi nhóm.
- Giải thích vì sao failure agentic khuếch đại các failure mode sẵn có của AI (bias, hallucination).
- Mô tả năm mode lặp lại trong ngành và cách giảm thiểu chúng.
- Triển khai một detector bằng stdlib để gắn nhãn failure-mode cho các agent trace.

## Vấn Đề

Các team ship agent hoạt động tốt trên 90% trace. 10% failure còn lại không phải nhiễu ngẫu nhiên, chúng rơi vào một số nhóm lặp lại nhất định. Một khi bạn gọi tên được chúng, bạn có thể monitor và sửa chúng.

## Khái Niệm

### MASFT (Berkeley, arXiv:2503.13657)

Multi-Agent System Failure Taxonomy. 14 failure mode được gom thành 3 nhóm. Hệ số Cohen's Kappa giữa các annotator là 0.88, cho thấy các nhóm này có thể phân biệt một cách đáng tin cậy.

Tuyên bố trung tâm: các failure là lỗi thiết kế nền tảng của multi-agent system, không phải giới hạn của LLM có thể fix bằng base model tốt hơn.

### Microsoft Taxonomy of Failure Mode in Agentic AI Systems

- Các failure sẵn có của AI (bias, hallucination, data leakage) bị khuếch đại trong bối cảnh agentic.
- Các failure mới xuất hiện từ tính autonomy: hành động ngoài ý muốn ở quy mô lớn, tool misuse, mission drift.
- Whitepaper này chính là risk register cho các sản phẩm agentic.

### Characterizing Faults in Agentic AI (arXiv:2603.06847)

- Failure phát sinh từ orchestration, sự tiến hóa của internal state, và tương tác với environment.
- Không đơn thuần là "code tệ" hay "model output tệ".

### LLM Agent Hallucinations Survey (arXiv:2509.18970)

Hai biểu hiện chính:

1. **Instruction-following Deviation** - agent không tuân theo system prompt.
2. **Long-range Contextual Misuse** - agent quên hoặc áp dụng sai context từ các turn trước.

Sub-intention errors: Omission (bỏ sót bước), Redundancy (lặp lại bước), Disorder (thực hiện bước sai thứ tự).

### Năm mode lặp lại trong ngành

Các phân tích thực địa 2024-2026 của Arize, Galileo, NimbleBrain hội tụ về:

1. **Hallucinated actions.** Agent gọi một tool không tồn tại hoặc bịa ra argument.
2. **Scope creep.** Agent mở rộng task vượt ngoài yêu cầu của user (tạo thêm PR, gửi thêm email).
3. **Cascading errors.** Một lời gọi sai kích hoạt hiệu ứng dây chuyền phía sau. Một hallucination về SKU ảo kích hoạt bốn API call, tức một sự cố liên quan nhiều hệ thống.
4. **Context loss.** Các task kéo dài nhiều bước quên mất ràng buộc từ các turn đầu.
5. **Tool misuse.** Gọi đúng tool nhưng sai argument, hoặc gọi hẳn sai tool.

Cascading là mode nguy hiểm nhất. Agent không thể phân biệt "tôi đã thất bại" với "task này bất khả thi", và thường hallucinate một thông báo thành công khi gặp lỗi 400 để khép lại vòng lặp.

### Giảm thiểu: gate ở mọi bước

Các cổng kiểm chứng (verification gate) tự động ở mọi bước của chuỗi reasoning, kiểm tra tính bám sát thực tế (factual grounding) so với environment state. Cụ thể:

- Bộ phân loại an toàn theo từng bước (Lesson 21).
- Validation argument của tool call (Lesson 06).
- Đối chiếu chéo nội dung retrieve được với các fact đã biết (Lesson 05, CRITIC).
- Phát hiện success hallucination bằng cách re-probe state (file có thực sự được tạo không?).

### Những sai lầm thường gặp khi monitor failure

- **Chỉ gắn tag cho crash.** Phần lớn failure của agent tạo ra output trông có vẻ hợp lệ. Cần kiểm tra ở mức nội dung.
- **Không có baseline.** Drift detection cần một mốc "last-known-good"; không có nó thì không thể nói "cái này đang tệ hơn".
- **Over-alerting.** Mỗi failure đều tạo ra một page. Cần cluster và rate-limit lại.

## Thực Hành

`code/main.py` triển khai một failure-mode tagger bằng stdlib:

- Một tập dữ liệu trace tổng hợp bao phủ năm mode.
- Các hàm detector cho từng mode (nhận diện pattern đặc trưng trên tool call, output, hành động lặp lại).
- Một tagger gắn nhãn cho từng trace và báo cáo phân bố các mode.

Chạy nó:

```
python3 code/main.py
```

Output: nhãn cho từng trace cộng với phân bố tổng hợp, một bản tái hiện rẻ tiền của những gì trace clustering của Phoenix cho thấy.

## Ứng Dụng Thực Tế

- **Phoenix** cho việc cluster drift trong production (Lesson 24).
- **Langfuse** cho việc replay session + annotation.
- **Custom** cho các signature đặc thù theo domain mà nền tảng observability của bạn không phát hiện được.

## Triển Khai

`outputs/skill-failure-detector.md` sinh ra các failure-mode detector phù hợp riêng cho domain của bạn, được nối vào một trace store.

## Bài Tập

1. Thêm một detector cho "success hallucination": agent trả về thành công nhưng target state không thay đổi.
2. Gắn tag cho 100 trace thực từ một sản phẩm bạn đã xây. Mode nào chiếm ưu thế? Chi phí để fix nó là bao nhiêu?
3. Triển khai một metric "cascade radius": cho một failure tại bước N, nó ảnh hưởng bao nhiêu bước phía sau?
4. Đọc 14 failure mode của MASFT. Chọn ba mode áp dụng được cho sản phẩm của bạn. Viết detector cho chúng.
5. Nối một detector vào CI job: fail build nếu >=5% trace gắn tag một mode nào đó.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| MASFT | "Multi-agent failure taxonomy" | Phân loại 14 mode của Berkeley |
| Cascading error | "Failure lan truyền" | Một sai lầm sớm lan truyền qua N bước |
| Context loss | "Quên mất ràng buộc" | Turn dài quên mất fact từ các turn đầu |
| Tool misuse | "Sai tool / sai argument" | Lời gọi hợp lệ nhưng invocation sai |
| Success hallucination | "Giả vờ hoàn thành" | Agent tuyên bố thành công khi gặp lỗi 400; state không đổi |
| Scope creep | "Vượt phạm vi" | Agent làm nhiều hơn những gì được yêu cầu |
| Instruction-following deviation | "Không tuân lệnh" | Bỏ qua system prompt hoặc ràng buộc của user |
| Sub-intention errors | "Bug trong plan" | Omission, redundancy, disorder khi thực thi plan |

## Đọc Thêm

- [Cemri và cộng sự, MASFT (arXiv:2503.13657)](https://arxiv.org/abs/2503.13657) - 14 failure mode, 3 nhóm
- [Microsoft, Taxonomy of Failure Mode in Agentic AI Systems](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/final/en-us/microsoft-brand/documents/Taxonomy-of-Failure-Mode-in-Agentic-AI-Systems-Whitepaper.pdf) - risk register
- [Arize Phoenix](https://docs.arize.com/phoenix) - drift clustering trong thực tế
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) - khi nào pattern đơn giản hơn tránh được hoàn toàn các mode này
