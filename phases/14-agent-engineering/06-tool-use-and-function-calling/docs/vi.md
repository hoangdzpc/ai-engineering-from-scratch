# Tool Use and Function Calling

> Toolformer (Schick et al., 2023) khởi xướng việc tự gán nhãn (annotate) tool theo kiểu self-supervised. Berkeley Function Calling Leaderboard V4 (Patil et al., 2025) đặt ra chuẩn cho năm 2026: 40% agentic, 30% multi-turn, 10% live, 10% non-live, 10% hallucination. Single-turn coi như đã giải quyết xong. Memory, ra quyết định linh hoạt (dynamic decision-making), và các chuỗi tool dài hơi (long-horizon tool chains) thì chưa.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần có trước:** Phase 14 · 01 (Agent Loop), Phase 13 · 01 (Function Calling Deep Dive)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Giải thích tín hiệu huấn luyện self-supervised của Toolformer: chỉ giữ lại các annotation tool khi việc thực thi làm giảm next-token loss.
- Nêu tên năm nhóm đánh giá của BFCL V4 và mỗi nhóm đo cái gì.
- Cài đặt một tool registry bằng stdlib với schema validation, argument coercion, và execution sandboxing.
- Chẩn đoán ba vấn đề mở của năm 2026: long-horizon tool chaining, dynamic decision-making, và memory.

## Vấn đề

Tool use thời kỳ đầu chỉ đặt câu hỏi: model có dự đoán được đúng một lời gọi hàm hay không? Tool use hiện đại thì hỏi: model có thể chain các tool qua 40 bước, có memory, có tính partial observability, biết phục hồi khi tool lỗi, và không hallucinate ra những tool không hề tồn tại, hay không?

Toolformer đặt ra baseline: model có thể học khi nào nên gọi tool bằng self-supervision. BFCL V4 định nghĩa mục tiêu đánh giá cho năm 2026. Khoảng cách giữa hai cái này chính là không gian mà các production agent đang sống trong đó.

## Khái niệm

### Toolformer (Schick et al., NeurIPS 2023)

Ý tưởng: để model tự gán nhãn corpus pretraining của chính nó bằng các candidate API call. Với mỗi candidate, thực thi nó. Chỉ giữ lại annotation nếu việc đưa kết quả tool vào làm giảm loss ở token tiếp theo. Fine-tune trên corpus đã được lọc như vậy.

Các tool được đề cập: calculator, hệ thống QA, search engine, translator, calendar. Tín hiệu self-supervision này thuần túy dựa trên việc tool có giúp dự đoán text hay không, không cần nhãn từ con người.

Kết quả về scale: khả năng dùng tool xuất hiện (emerge) khi tăng scale. Các model nhỏ bị hại bởi việc thêm annotation tool; model lớn thì được lợi. Đây là lý do vì sao các frontier model năm 2026 có khả năng dùng tool tốt sẵn có, trong khi phần lớn model 7B cần fine-tune riêng cho tool-use mới đáng tin cậy.

### Berkeley Function Calling Leaderboard V4 (Patil et al., ICML 2025)

BFCL là benchmark đánh giá được coi là chuẩn de facto cho năm 2026. Thành phần của V4:

- **Agentic (40%)** — các trajectory agent đầy đủ: memory, multi-turn, ra quyết định linh hoạt.
- **Multi-Turn (30%)** — các cuộc hội thoại tương tác với chuỗi tool.
- **Live (10%)** — các prompt thực do người dùng gửi (phân bố khó hơn).
- **Non-Live (10%)** — các test case tổng hợp (synthetic).
- **Hallucination (10%)** — phát hiện khi không nên gọi tool nào cả.

V3 đưa vào state-based evaluation: sau một chuỗi gọi tool, kiểm tra trạng thái thực tế của API (ví dụ "file đã được tạo chưa?") thay vì so khớp AST của các lời gọi tool. V4 bổ sung thêm các nhóm web search, memory, và format sensitivity.

Phát hiện quan trọng năm 2026: function calling single-turn gần như đã được giải quyết. Các lỗi tập trung ở memory (mang context xuyên suốt các turn), dynamic decision-making (chọn tool dựa trên kết quả trước đó), long-horizon chains (bị trôi/lệch sau 20+ bước), và hallucination detection (từ chối gọi tool khi không có tool nào phù hợp).

### Tool schema

Mỗi provider đều có schema riêng. Chúng khác nhau ở chi tiết nhưng chung một hình dạng:

```
name: string
description: string (what it does, when to use it)
input_schema: JSON Schema (properties, required, types, enums)
```

Anthropic dùng trực tiếp `input_schema`. OpenAI dùng `function.parameters`. Cả hai đều chấp nhận JSON Schema. Description là phần mang tính load-bearing (quyết định) — model đọc description để chọn đúng tool. Description tool viết dở là nguyên nhân gốc rễ số một gây ra lỗi chọn sai tool.

### Argument validation

Đừng tin bất kỳ lời gọi tool nào. Hãy validate:

1. **Type coercion.** Model có thể trả về chuỗi "5" trong khi schema yêu cầu int. Coerce (ép kiểu) nếu không mơ hồ; từ chối nếu không rõ ràng.
2. **Enum validation.** Nếu schema nói `status in {"open", "closed"}` mà model trả ra `"in_progress"`, từ chối kèm thông báo lỗi mô tả rõ ràng.
3. **Required fields.** Thiếu field bắt buộc -> trả về ngay một error observation cho model, chứ không crash.
4. **Format validation.** Ngày tháng, email, URL, hãy validate bằng parser cụ thể, không dùng regex.

Mỗi lỗi validation nên trả về một observation có cấu trúc để model có thể retry với đúng shape.

### Parallel tool calls

Các provider hiện đại hỗ trợ gọi tool song song trong một turn của assistant. Vòng lặp diễn ra như sau:

1. Model phát ra 3 lời gọi tool với các `tool_use_id` riêng biệt.
2. Runtime thực thi chúng (song song nếu độc lập với nhau).
3. Mỗi kết quả được trả về dưới dạng một `tool_result` block, tương ứng qua `tool_use_id`.

Nguyên tắc kỹ thuật: coi correlation ID là thứ mang tính load-bearing. Đổi lẫn chúng thì sẽ dẫn đến việc định tuyến sai, kết quả bị gán nhầm cho tool.

### Sandboxing

Việc thực thi tool chính là ranh giới sandbox. Xem Lesson 09 để biết chi tiết. Tóm tắt ngắn gọn: mỗi tool nên khai báo rõ phạm vi đọc/ghi, quyền truy cập network, timeout, giới hạn bộ nhớ. `run_shell(cmd)` kiểu chung chung là một dấu hiệu cảnh báo (red flag); `git_status()` cụ thể thì an toàn hơn.

```figure
tool-routing
```

## Thực hành xây dựng

`code/main.py` cài đặt một tool registry theo hình mẫu production:

- Bộ validator cho một tập con của JSON Schema (chỉ dùng stdlib).
- Đăng ký tool với description, input schema, timeout, và executor.
- Argument coercion và enum validation.
- Dispatch tool song song với correlation ID.
- Error observation dưới dạng chuỗi có cấu trúc.

Chạy nó:

```
python3 code/main.py
```

Trace hiển thị một mini agent gọi ba tool trong một turn, trong đó có một lời gọi cố tình bị làm sai định dạng và bị từ chối kèm thông báo lỗi đủ rõ để model có thể xử lý tiếp.

## Vận dụng

Mỗi provider đều có tool schema riêng, Anthropic, OpenAI, Gemini, Bedrock. Hãy dùng một lớp chuyển đổi (translation layer) như OpenAI Agents SDK, Vercel AI SDK, hoặc LangChain tool adapter nếu bạn cần hỗ trợ đa provider. BFCL là benchmark tham chiếu, hãy chạy nó với agent của bạn trước khi ship nếu tool use là phần trung tâm của sản phẩm.

## Đưa vào sản phẩm

`outputs/skill-tool-registry.md` sinh ra một catalog tool, schema, và registry cho một domain tác vụ cho trước. Có kèm theo các kiểm tra chất lượng description (mỗi description của tool có cho model biết khi nào nên dùng nó hay không?).

## Bài tập

1. Thêm một tool "no-op" cho phép model chủ động từ chối dùng bất kỳ tool nào khác. Đo trên một bài test kiểu BFCL cho hallucination.
2. Cài đặt argument coercion cho trường hợp int-dưới-dạng-string và float-dưới-dạng-string. Ở đâu thì việc coercion bắt đầu che giấu các bug thật sự?
3. Thêm timeout cho từng tool và một circuit breaker (từ chối tool trong 60 giây sau 3 lần lỗi liên tiếp). Điều này thay đổi thế nào cách model phục hồi?
4. Đọc mô tả BFCL V4. Chọn một nhóm (ví dụ "multi-turn") và chạy 10 prompt mẫu qua agent của bạn. Báo cáo tỷ lệ pass.
5. Chuyển bộ validator stdlib sang Pydantic hoặc Zod. Pydantic/Zod bắt được lỗi nào mà bản toy đã bỏ sót?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Function calling | "Tool use" | Structured-output tool invocation với schema đã được validate |
| Toolformer | "Self-supervised tool annotation" | Schick 2023, giữ lại các tool call mà kết quả của chúng làm giảm next-token loss |
| BFCL | "Berkeley Function Calling Leaderboard" | Benchmark năm 2026: 40% agentic, 30% multi-turn, 10% live, 10% non-live, 10% hallucination |
| Tool schema | "Function signature for the model" | name, description, JSON Schema của các argument |
| tool_use_id | "Correlation ID" | Gắn một tool call với kết quả của nó; thiết yếu cho parallel dispatch |
| Hallucination detection | "Know when not to call" | Nhóm V4: từ chối gọi tool khi không có tool nào phù hợp |
| Argument coercion | "String-to-int repair" | Sửa lỗi hẹp cho các trường hợp schema-mismatch có thể đoán trước; từ chối nếu mơ hồ |
| Sandboxing | "Tool execution boundary" | Phạm vi đọc/ghi, network, timeout, giới hạn bộ nhớ cho từng tool |

## Đọc thêm

- [Schick et al., Toolformer (arXiv:2302.04761)](https://arxiv.org/abs/2302.04761), self-supervised tool annotation
- [Berkeley Function Calling Leaderboard (V4)](https://gorilla.cs.berkeley.edu/leaderboard.html), benchmark đánh giá năm 2026
- [Anthropic, Tool use documentation](https://platform.claude.com/docs/en/agent-sdk/overview), tool schema production trong Claude Agent SDK
- [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/), function tool type và Guardrails
