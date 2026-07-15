# Eval-Driven Agent Development

> Khuyến nghị của Anthropic: "bắt đầu với prompt đơn giản, tối ưu chúng bằng evaluation toàn diện, và chỉ thêm multi-step agentic system khi thực sự cần." Evaluation không phải bước cuối cùng. Nó là vòng lặp ngoài cùng, chi phối mọi lựa chọn khác trong Phase 14.

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Toàn bộ Phase 14.
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Nêu tên ba lớp evaluation, static benchmark, custom offline, online production, và công dụng của từng lớp.
- Giải thích vòng lặp chặt chẽ evaluator-optimizer.
- Mô tả best practice năm 2026: eval nằm cạnh code, chạy trong CI, chặn (gate) PR.
- Kết nối mọi bài học trong Phase 14 với eval case mà nó sinh ra.

## Vấn đề

Agent vượt qua demo dễ dàng. Chúng thất bại trong production theo những cách mà demo không thể dự đoán được. Benchmark trả lời câu hỏi "model này có năng lực tổng quát không?" chứ không trả lời "agent này có đang tạo ra đúng patch cho sản phẩm của tôi không?" Câu trả lời: evaluation ở ba lớp, chạy liên tục, với mọi guardrail và learned rule đều được ánh xạ tới một eval case.

## Khái niệm

### Ba lớp evaluation

1. **Static benchmark** — SWE-bench Verified cho code (Bài 19), WebArena/OSWorld cho browsing / desktop (Bài 20), GAIA cho generalist (Bài 19), BFCL V4 cho tool use (Bài 06). Dùng để so sánh giữa các model và chặn regression. Vấn đề contamination (rò rỉ dữ liệu) là có thật: SWE-bench+ phát hiện 32.67% lời giải bị rò rỉ. Luôn báo cáo điểm số đã qua kiểm định Verified / +-audited.

2. **Custom offline eval** — theo hình dạng riêng của sản phẩm bạn:
   - LLM-as-judge (Langfuse, Phoenix, Opik, Bài 24).
   - Execution-based (chạy patch, kiểm tra test).
   - Trajectory-based (so sánh chuỗi hành động với gold; OSWorld-Human cho thấy các agent hàng đầu dùng số bước gấp 1.4-2.7 lần so với gold).

3. **Online eval** — production:
   - Session replay (Langfuse).
   - Cảnh báo kích hoạt bởi guardrail (Bài 16, 21).
   - Theo dõi cost / latency theo từng bước (Bài 23, OTel spans).

### Evaluator-optimizer (Anthropic)

Vòng lặp chặt chẽ:

1. Proposer sinh ra output.
2. Evaluator đánh giá.
3. Tinh chỉnh (refine) cho tới khi evaluator thông qua.

Đây chính là Self-Refine (Bài 05) được tổng quát hóa. Bất kỳ agent flow nào bạn quan tâm đều có thể bọc trong evaluator-optimizer để tăng độ tin cậy.

### Best practice năm 2026

- Eval nằm cạnh code.
- Chạy trong CI ở mỗi PR.
- Chặn merge dựa trên điểm eval (ví dụ "không được regression > 5% so với main").
- Mỗi guardrail được ánh xạ tới một eval case.
- Mỗi learned rule (Reflexion, pro-workflow learn-rule) được ánh xạ tới một failure case.

### Kết nối toàn bộ Phase 14

Mỗi bài học trong Phase 14 đều sinh ra eval case:

| Bài học | Eval case sinh ra |
|--------|------------------------|
| 01 Agent Loop | Guard cho budget-exhausted, infinite-loop |
| 02 ReWOO | Planner replan đúng khi một tool thất bại |
| 03 Reflexion | Reflection đã học được áp dụng khi retry |
| 05 Self-Refine/CRITIC | Judge thông qua output đã tinh chỉnh |
| 06 Tool Use | Argument coercion hoạt động đúng; tool không xác định bị từ chối |
| 07-10 Memory | Trích dẫn retrieval khớp với nguồn; fact cũ (stale) bị vô hiệu hóa |
| 12 Workflow Patterns | Mỗi pattern cho ra output đúng |
| 13 LangGraph | Resume tái tạo lại đúng state |
| 14 AutoGen Actors | DLQ bắt được handler bị crash |
| 16 OpenAI Agents SDK | Guardrail kích hoạt đúng với input phù hợp |
| 17 Claude Agent SDK | Kết quả subagent trả về đúng cho orchestrator |
| 19-20 Benchmarks | Điểm SWE-bench Verified, tỷ lệ thành công WebArena, hiệu suất OSWorld |
| 21 Computer Use | Kiểm tra an toàn từng bước bắt được DOM bị chèn (injected) |
| 23 OTel | Span phát ra đúng các attribute bắt buộc |
| 26 Failure Modes | Detector gắn nhãn đúng các lỗi đã biết |
| 27 Prompt Injection | PVE từ chối các retrieval bị đầu độc |
| 28 Orchestration | Supervisor định tuyến đúng specialist |
| 29 Runtime Shapes | DLQ xử lý được N% lỗi |

Nếu eval suite của bạn có case cho từng mục trên, bạn đã bao phủ toàn bộ Phase 14.

### Eval-driven development thất bại ở đâu

- **Không có baseline.** Eval không có mốc last-known-good thì không thể đọc hiểu được. Hãy lưu trữ baseline.
- **LLM-judge không có grounding.** Judge cũng có thể bị hallucinate. Pattern CRITIC (Bài 05), judge dựa (ground) trên các công cụ bên ngoài.
- **Over-fitting vào eval.** Tối ưu cho eval sẽ đi chệch khỏi tính hữu ích thực tế trong production. Hãy luân phiên (rotate) các case.
- **Eval không ổn định (flaky).** Case không có tính xác định (non-deterministic) gây ra báo động giả. Hãy pin seed, snapshot state.

## Xây dựng

`code/main.py` là một eval harness dùng stdlib:

- Registry chứa các case theo category (benchmark, custom, online).
- Một agent được kịch bản hóa (scripted) để làm đối tượng kiểm thử.
- Vòng lặp evaluator-optimizer: propose, judge, refine cho tới khi pass hoặc hết số vòng tối đa.
- CI gate: tổng hợp tỷ lệ pass và so sánh regression với baseline.

Chạy nó:

```
python3 code/main.py
```

Đầu ra: pass/fail theo từng case, cờ regression, kết quả verdict của CI gate.

## Ứng dụng

- Viết eval case trong cùng repo với code agent của bạn.
- Chạy chúng ở mỗi PR thông qua CI.
- Làm build fail khi có regression.
- Theo dõi tỷ lệ pass theo thời gian.
- Gắn mỗi lỗi production với một case mới.

## Triển khai

`outputs/skill-eval-suite.md` xây dựng một eval suite ba lớp cho một agent product, có kèm CI gate và theo dõi regression.

## Bài tập

1. Lấy một lỗi production của bạn. Viết một eval case tái tạo lại lỗi đó. Agent của bạn có pass được không sau khi sửa?
2. Xây một rubric LLM-judge cho lĩnh vực của bạn với ba chiều (factual, tone, scope). Chấm điểm 50 session.
3. Kết nối eval suite vào CI. Làm build fail khi regression >=5%.
4. Thêm một metric trajectory-efficiency: agent dùng bao nhiêu bước so với gold trajectory?
5. Ánh xạ mỗi bài học trong Phase 14 tới một eval case trong suite của bạn. Có bài nào còn thiếu không? Đó chính là khoảng trống cần lấp đầy.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Static benchmark | "Eval có sẵn" | SWE-bench, GAIA, AgentBench, WebArena, OSWorld |
| Custom offline eval | "Eval theo domain" | LLM-as-judge / exec / trajectory theo hình dạng sản phẩm của bạn |
| Online eval | "Eval production" | Session replay, cảnh báo guardrail, theo dõi cost/latency |
| Evaluator-optimizer | "Propose-judge-refine" | Lặp lại cho tới khi judge thông qua |
| CI gate | "Chặn merge" | Làm build fail khi eval bị regression |
| Baseline | "Last-known-good" | Điểm số tham chiếu để phát hiện regression |
| Trajectory efficiency | "Số bước so với gold" | Số bước của agent chia cho mức tối thiểu của chuyên gia con người |

## Đọc thêm

- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents), "bắt đầu đơn giản, tối ưu bằng eval"
- [OpenAI, SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/), benchmark đã được tuyển chọn kỹ
- [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html), benchmark tool-use
- [Langfuse docs](https://langfuse.com/), eval + session replay trong thực tế
