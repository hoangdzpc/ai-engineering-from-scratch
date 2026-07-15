# Multi-Agent Debate and Collaboration

> Du et al. (ICML 2024, "Society of Minds") cho chạy N model instance độc lập đề xuất câu trả lời, sau đó lặp qua R round để phê bình (critique) lẫn nhau cho đến khi hội tụ (converge). Cách này cải thiện tính đúng đắn về sự kiện (factuality), khả năng tuân thủ quy tắc (rule-following), và reasoning. Sparse topology (cấu trúc kết nối thưa) cho chi phí token thấp hơn full mesh mà vẫn giữ được hiệu quả.

**Loại:** Learn + Build
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần trước:** Phase 14 · 12 (Workflow Patterns), Phase 14 · 05 (Self-Refine and CRITIC)
**Thời lượng:** ~60 phút

## Learning Objectives

- Giải thích được protocol debate: N proposer, R round, hội tụ về một câu trả lời chung.
- Mô tả được lý do vì sao debate cải thiện factuality, rule-following, và reasoning.
- Giải thích được sparse topology: không phải debater nào cũng cần thấy tất cả debater khác.
- Cài đặt một debate bằng stdlib trên một scripted LLM, với hai biến thể full-mesh và sparse; đo chi phí token so với độ chính xác.

## The Problem

Self-Refine (Lesson 05) là một model tự phê bình chính mình, có rủi ro rơi vào groupthink (tư duy đám đông). CRITIC (Lesson 05) neo phần phê bình vào các tool bên ngoài, nhưng không phải lúc nào cũng có sẵn tool. Debate đưa ra một cách tiếp cận thứ ba: nhiều instance, phê bình chéo lẫn nhau, hội tụ nhờ sự bất đồng (disagreement).

## The Concept

### Society of Minds (Du et al., ICML 2024)

- N model instance độc lập đề xuất câu trả lời cho cùng một câu hỏi.
- Qua R round, mỗi model đọc đề xuất của các model khác và phê bình chúng.
- Các model cập nhật lại câu trả lời của mình dựa trên các phê bình đó.
- Sau R round, trả về câu trả lời đã hội tụ.

Thí nghiệm gốc dùng N=3, R=2 vì lý do chi phí. Độ chính xác tăng lên khi có nhiều agent hơn và nhiều round hơn trên các bài toán khó (MMLU, GSM8K, Chess Move Validity, sinh tiểu sử nhân vật).

Kết hợp cross-model cho kết quả tốt hơn debate cùng một model: ChatGPT + Bard kết hợp lại > mỗi cái đứng riêng.

### Sparse topology

"Improving Multi-Agent Debate with Sparse Communication Topology" (arXiv:2406.11776, 2024-2025) cho thấy full-mesh debate không phải lúc nào cũng là tối ưu. Các sparse topology (star, ring, hub-and-spoke) có thể đạt độ chính xác tương đương với chi phí token thấp hơn. Mỗi debater chỉ thấy một tập con (subset) các peer.

Hệ quả:

- Full mesh N=5, R=3 = 5 × 3 = 15 đề xuất, mỗi đề xuất đọc 4 peer = 60 critique op.
- Star N=5, R=3 (một hub + 4 spoke) = 15 đề xuất, các spoke chỉ đọc hub = 12 critique op.

### Khi nào debate có ích

- **Factuality.** N đề xuất độc lập, cross-check giúp giảm hallucination.
- **Rule-following.** Chess move validity, một model bỏ sót một quy tắc thì các model khác phát hiện ra.
- **Open-ended reasoning.** Nhiều cách đóng khung (framing) khác nhau giúp thu hẹp dần về câu trả lời đúng.

### Khi nào debate gây hại

- **UX nhạy cảm về latency.** N × R round tuần tự tạo ra độ trễ mà bạn có thể không có đủ dư địa để chấp nhận.
- **Quy mô nhạy cảm về chi phí.** N × R token cho mỗi câu hỏi.
- **Tra cứu sự kiện đơn giản.** Một lần tra cứu rẻ hơn năm lần debate.

### Ứng dụng thực tế năm 2026

- **Anthropic orchestrator-workers** (Lesson 12), một biến thể của debate có thêm bước tổng hợp (synthesis).
- **LangGraph supervisor** (Lesson 13), router trung tâm + các specialist agent có thể cài đặt debate như một node.
- **OpenAI Agents SDK** (Lesson 16), các agent handoff qua lại để phê bình lặp lại (iterative critique).
- **Multi-agent evals**, kết hợp debate với evaluator-optimizer để tạo tín hiệu đánh giá (eval signal).

### Những chỗ pattern này dễ đi sai

- **Convergence collapse (sụp đổ hội tụ).** Tất cả agent hội tụ về câu trả lời sai đầu tiên. Giảm thiểu bằng cách bắt buộc có round bất đồng (disagreement round).
- **Hub failure.** Trong star topology, một hub tệ sẽ làm hỏng tất cả mọi người. Nên xoay vòng (rotate) hoặc dùng nhiều hub.
- **Prompt homogenization (đồng nhất hóa prompt).** Tất cả agent dùng cùng một prompt thì sẽ ra cùng một câu trả lời. Nên dùng prompt và/hoặc model đa dạng.

## Build It

`code/main.py` cài đặt debate bằng stdlib:

- Class `Debater` (scripted LLM có độ trôi ý kiến (opinion drift) riêng cho từng debater).
- Runner `FullMeshDebate` và `SparseDebate`.
- Ba câu hỏi: một câu factual, một câu rule-based, một câu reasoning.
- Metrics: câu trả lời hội tụ, số round để hội tụ, tổng số critique op.

Chạy nó:

```
python3 code/main.py
```

Kết quả: độ chính xác và chi phí theo từng protocol; sparse cho kết quả ngang bằng full mesh trên 2/3 câu hỏi với chi phí thấp hơn.

## Use It

- **Anthropic orchestrator-workers** cho các debate đơn giản với 2-3 worker.
- **LangGraph** cho debate nhiều round có trạng thái (stateful), kèm checkpointing.
- **Custom** cho nghiên cứu hoặc các đảm bảo (guarantee) về tính đúng đắn chuyên biệt.

## Ship It

`outputs/skill-debate.md` phác thảo (scaffold) một multi-agent debate với topology, N, R có thể cấu hình, cùng một quy tắc hội tụ (convergence rule).

## Exercises

1. Cài đặt quy tắc "forced disagreement": ở round 1, mỗi debater bắt buộc phải đưa ra một đề xuất khác biệt. Đo tác động lên tốc độ hội tụ.
2. Thêm cơ chế tổng hợp có trọng số theo độ tin cậy (confidence-weighted aggregation): debater trả về (answer, confidence); aggregator tính trọng số theo confidence. Việc này có giúp ích không?
3. Đổi một "agent" thành một scripted LLM khác có quan điểm khác. Sự đa dạng (heterogeneity) có cải thiện độ chính xác không?
4. Đo chi phí token của full mesh so với sparse trên 3 câu hỏi của bạn. Vẽ đồ thị chi phí so với độ chính xác.
5. Đọc bài báo Society of Minds. Chuyển đổi (port) bản toy của bạn sang N=5, R=3. Điều gì bị hỏng? Điều gì được cải thiện?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|------------------------|
| Debate | "Multi-agent critique" | N proposer, R round phê bình chéo, hội tụ |
| Full mesh | "Everyone reads everyone" | Mỗi debater đọc mọi peer ở mỗi round |
| Sparse topology | "Limited peer view" | Debater chỉ đọc một tập con peer |
| Hub-and-spoke | "Star topology" | Một debater trung tâm, N-1 spoke chỉ đọc hub |
| Convergence | "Agreement" | Các debater hội tụ về một câu trả lời chung |
| Society of Minds | "Du et al. debate paper" | Phương pháp multi-agent debate ICML 2024 |

## Further Reading

- [Du et al., Society of Minds (arXiv:2305.14325)](https://arxiv.org/abs/2305.14325), bài báo kinh điển (canonical) về multi-agent debate
- [Sparse Communication Topology (arXiv:2406.11776)](https://arxiv.org/abs/2406.11776), kết quả về sparse topology
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents), orchestrator-workers như một biến thể của debate
- [Madaan et al., Self-Refine (arXiv:2303.17651)](https://arxiv.org/abs/2303.17651), đối trọng ở dạng single-model self-critique
