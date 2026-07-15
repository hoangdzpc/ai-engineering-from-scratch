# Workflow Patterns của Anthropic: Đơn giản thắng phức tạp

> Schluntz và Zhang (Anthropic, tháng 12/2024) phân biệt workflow (đường đi định trước) với agent (dynamic tool-use, tự quyết định bước tiếp theo). Năm workflow pattern bao quát phần lớn các trường hợp thực tế. Hãy bắt đầu bằng các lệnh gọi API trực tiếp. Chỉ thêm agent khi các bước không thể dự đoán trước được.

**Loại:** Học + Thực hành
**Ngôn ngữ:** Python (stdlib)
**Kiến thức nền:** Phase 14 · 01 (Agent Loop)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Gọi tên được năm workflow pattern của Anthropic: prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer.
- Giải thích được sự khác biệt giữa agent và workflow, cùng chi phí kỹ thuật của mỗi loại.
- Nhận biết khi nào nên chọn workflow thay vì agent (và ngược lại).
- Cài đặt cả năm pattern bằng stdlib, chạy trên một `ScriptedLLM`.

## Vấn đề

Nhiều đội ngũ tìm đến các multi-agent framework cho những bài toán chỉ cần một lệnh gọi hàm đơn giản. Cái giá phải trả là có thật: framework thêm vào các lớp làm mờ prompt, che giấu control flow, và mời gọi sự phức tạp không cần thiết ngay từ đầu. Bài viết tháng 12/2024 của Schluntz và Zhang là tiếng nói phản biện được trích dẫn nhiều nhất trong ngành: hãy bắt đầu đơn giản, chỉ thêm phức tạp khi nó thực sự xứng đáng với chi phí bỏ ra.

## Khái niệm

### Workflow và agent

- **Workflow.** LLM và tool được điều phối qua các đường code định trước. Kỹ sư sở hữu graph (đồ thị luồng xử lý).
- **Agent.** LLM tự định hướng việc dùng tool và tự quyết định các bước đi của mình. Model sở hữu graph.

Cả hai đều có chỗ đứng riêng. Workflow rẻ hơn, nhanh hơn, và dễ debug hơn. Agent mở ra khả năng giải quyết các bài toán mở, nhưng khiến các chế độ lỗi (failure mode) khó suy luận hơn.

### Augmented LLM (LLM được tăng cường)

Nền tảng cho cả năm pattern: một LLM với ba năng lực được nối vào, gồm search (retrieval, truy xuất), tools (actions, hành động), memory (persistence, lưu trữ lâu dài). Bất kỳ lệnh gọi API nào cũng có thể dùng những năng lực này.

### Năm pattern

1. **Prompt chaining.** Đầu ra của lệnh gọi 1 là đầu vào của lệnh gọi 2. Dùng khi tác vụ có thể phân rã tuyến tính rõ ràng. Có thể thêm các cổng kiểm tra bằng code (programmatic gate) giữa các bước.

2. **Routing.** Một LLM đóng vai classifier (bộ phân loại) chọn LLM hoặc tool downstream nào sẽ được gọi. Dùng khi các đầu vào khác loại nhau về bản chất cần được xử lý khác nhau (hỗ trợ tier-1 so với hoàn tiền, so với báo lỗi, so với bán hàng).

3. **Parallelization.** Chạy song song N lệnh gọi LLM, rồi tổng hợp kết quả. Có hai dạng: sectioning (chia theo từng phần khác nhau) và voting (cùng một prompt, chạy N lần, lấy đa số hoặc tổng hợp lại).

4. **Orchestrator-workers.** Một LLM đóng vai orchestrator (người điều phối) tự quyết định worker nào (cũng là LLM) sẽ chạy, rồi tổng hợp đầu ra của chúng. Tương tự agent loop, nhưng orchestrator không lặp vô hạn.

5. **Evaluator-optimizer.** Một LLM đề xuất câu trả lời, một LLM khác đánh giá câu trả lời đó. Lặp lại cho đến khi evaluator (bộ đánh giá) chấp thuận. Đây chính là Self-Refine (Bài 05) được tổng quát hóa.

### Khi nào workflow thắng agent

- **Tác vụ có thể dự đoán trước.** Nếu bạn có thể liệt kê được các bước, hãy làm vậy.
- **Tác vụ bị ràng buộc về chi phí.** Workflow có số bước bị chặn trên; agent có thể xoáy vào vòng lặp không kiểm soát được.
- **Tác vụ bị ràng buộc về tuân thủ (compliance).** Kiểm toán viên muốn đọc trực tiếp graph, chứ không phải suy luận nó từ các trajectory (quỹ đạo hành động).

### Khi nào agent thắng workflow

- **Nghiên cứu mở.** Khi bước tiếp theo phụ thuộc vào những gì bước trước trả về.
- **Tác vụ có độ dài biến đổi.** Công việc kéo dài từ vài phút đến vài giờ mà số bước không biết trước.
- **Lĩnh vực mới lạ.** Khi bạn chưa biết workflow đúng là gì, hãy khám phá trước rồi mã hóa (codify) thành workflow sau.

### Kỷ luật đi kèm: context engineering

"Effective context engineering for AI agents" (Anthropic, 2025) hình thức hóa kỷ luật liên quan: cửa sổ 200k token là một ngân sách, không phải một cái hộp chứa. Cần đưa gì vào, khi nào nên compact (nén lại), khi nào nên để context tăng lên tự nhiên. Nội dung này được trình bày chi tiết ở bài học Phase 14 về nén context (trước khi đánh số lại chương trình học, bài này từng là Bài 06 ở Phase 14).

## Thực hành

`code/main.py` cài đặt cả năm workflow pattern, chạy trên một `ScriptedLLM`:

- `prompt_chain(input, steps)` — tuần tự (sequential).
- `route(input, classifier, handlers)` — phân loại rồi phân phát (classification + dispatch).
- `parallel_vote(prompt, n, aggregator)` — chạy N lần, tổng hợp kết quả.
- `orchestrator_workers(task, workers)` — orchestrator chọn worker.
- `evaluator_optimizer(task, proposer, evaluator, max_iter)` — lặp cho đến khi đạt yêu cầu.

Chạy thử:

```
python3 code/main.py
```

Mỗi pattern in ra trace (dấu vết thực thi) của nó. Tổng số dòng code cho mỗi pattern chỉ khoảng ~10-15 dòng; trong khi chi phí của một framework được tính bằng hàng nghìn dòng.

## Áp dụng

- Ưu tiên gọi API trực tiếp cho phần lớn tác vụ.
- Chỉ dùng framework khi pattern thực sự cần trạng thái bền vững (durable state, ví dụ LangGraph), cần concurrency kiểu actor-model (ví dụ AutoGen v0.4), hoặc cần role templating (mẫu vai trò, ví dụ CrewAI).
- Dùng Claude Agent SDK khi bạn muốn có hình dạng của Claude Code harness mà không cần tự xây lại nó từ đầu.

## Sản phẩm bàn giao

`outputs/skill-workflow-picker.md` chọn ra pattern phù hợp cho một mô tả tác vụ cho trước, bao gồm cả lý do lựa chọn và đường refactor sang agent nếu workflow không còn đáp ứng được.

## Bài tập

1. Cài đặt routing với một ngưỡng độ tin cậy (confidence threshold). Dưới ngưỡng thì escalate (chuyển) lên cho con người xử lý. Ngưỡng này nên đặt ở đâu cho use case hỗ trợ tier-1?
2. Thêm timeout cho `parallel_vote`. Điều gì xảy ra khi một lệnh gọi bị treo? Bạn tổng hợp kết quả thế nào khi thiếu một số vote?
3. Biến `evaluator_optimizer` thành một bandit: giữ lại top-2 đầu ra tốt nhất qua các vòng lặp, để một kết quả tốt xuất hiện muộn không bị ghi đè bởi một kết quả xấu xuất hiện muộn hơn.
4. Kết hợp prompt chaining với routing: một router chọn một trong ba chain. Đo chi phí token so với một phương án dùng một prompt lớn duy nhất.
5. Chọn một tính năng production của bạn. Vẽ workflow graph cho nó. Đếm số bước. Ở đây dùng agent liệu có thực sự tốt hơn không?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Workflow | "Luồng xử lý định trước" | Graph các lệnh gọi LLM và tool do kỹ sư sở hữu |
| Agent | "AI tự động" | Graph do model sở hữu; tự định hướng dùng tool |
| Augmented LLM | "LLM có tool" | LLM + search + tools + memory; đơn vị cơ bản nhất |
| Prompt chaining | "Các lệnh gọi tuần tự" | Đầu ra của lệnh gọi N là đầu vào của lệnh gọi N+1 |
| Routing | "Phân phát bằng classifier" | Chọn chain/model nào sẽ xử lý đầu vào |
| Parallelization | "Chạy tỏa ra (fan out)" | N lệnh gọi song song; tổng hợp bằng sectioning hoặc voting |
| Orchestrator-workers | "Agent điều phối" | LLM orchestrator tự chọn các LLM chuyên biệt |
| Evaluator-optimizer | "Người đề xuất + giám khảo" | Lặp cho đến khi evaluator chấp thuận; Self-Refine tổng quát hóa |

## Đọc thêm

- [Anthropic, Building Effective Agents (tháng 12/2024)](https://www.anthropic.com/research/building-effective-agents) — năm workflow pattern
- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) — kỷ luật đi kèm
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) — khi nào stateful graph xứng đáng với chi phí bỏ ra
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) — pattern orchestrator-workers, được sản phẩm hóa
