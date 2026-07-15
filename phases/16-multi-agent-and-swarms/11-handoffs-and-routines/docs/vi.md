# Handoffs và Routines, Điều phối Stateless

> Swarm của OpenAI (tháng 10/2024) đã chắt lọc việc điều phối multi-agent xuống còn hai primitive: **routine** (instructions + tools đóng vai trò system prompt) và **handoff** (một tool trả về một Agent khác). Không có state machine, không có branching DSL, LLM tự định tuyến bằng cách gọi đúng handoff tool. OpenAI Agents SDK (tháng 3/2025) là phiên bản kế thừa dùng cho production. Bản thân Swarm vẫn là tài liệu tham khảo khái niệm sạch nhất, toàn bộ source code chỉ gói gọn trong vài trăm dòng. Pattern này lan tỏa mạnh vì bề mặt API gần như chỉ là "agent = prompt + tools; handoff = function trả về agent." Hạn chế: stateless, nên memory là vấn đề của caller.

**Loại:** Learn + Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 16 · 04 (Primitive Model)
**Thời gian:** ~60 phút

## Problem

Mỗi multi-agent framework đều muốn bạn học một DSL riêng: node và edge của LangGraph, crew và task của CrewAI, GroupChat và manager của AutoGen. Các DSL này là những abstraction thực sự hữu ích, nhưng chúng khiến mọi thứ trông nặng nề hơn mức cần thiết.

Swarm đi theo hướng ngược lại: tận dụng chính khả năng tool-calling mà model đã có sẵn. Handoff trở thành các tool call. Orchestrator chính là bất kỳ agent nào đang giữ cuộc hội thoại tại thời điểm đó. State machine được ẩn ngầm trong system prompt của các agent.

## Concept

### Hai primitive

**Routine.** Một system prompt định nghĩa vai trò của agent và các tool khả dụng. Hãy hình dung nó như một tập instructions có phạm vi hẹp: "bạn là triage agent; nếu user hỏi về refund, hãy handoff sang refund agent."

**Handoff.** Một tool mà agent có thể gọi, và tool đó trả về một Agent object mới. Swarm runtime phát hiện giá trị trả về là Agent thì sẽ chuyển active agent cho lượt tiếp theo.

Đó là toàn bộ abstraction.

```
def transfer_to_refunds():
    return refund_agent  # Swarm sees Agent return → switch active agent

triage_agent = Agent(
    name="triage",
    instructions="Route the user to the right specialist.",
    functions=[transfer_to_refunds, transfer_to_sales, transfer_to_support],
)
```

System prompt của triage agent khiến nó chọn đúng handoff dựa trên message của user. Chính khả năng tool-calling của LLM thực hiện việc định tuyến.

### Vì sao nó lan tỏa mạnh

- **API nhỏ gọn.** Chỉ hai khái niệm cần học.
- **Tận dụng những gì model đã làm sẵn.** Tool calling vốn đã đạt chất lượng production trên mọi provider.
- **Không gánh nặng state machine.** Bạn không cần mô tả graph; system prompt của các agent tự mô tả ai handoff cho ai.

### Sự đánh đổi ở tính stateless

Swarm được thiết kế stateless một cách rõ ràng giữa các lần chạy. Framework giữ message history trong suốt một run, nhưng không persist bất cứ điều gì. Memory, tính liên tục, các tác vụ chạy dài, tất cả đều là vấn đề của caller.

Trong production (OpenAI Agents SDK, tháng 3/2025), đây là một trong những điểm chính đã thay đổi: SDK bổ sung session management, guardrails, và tracing có sẵn, đồng thời vẫn giữ nguyên handoff primitive.

### Khi nào Swarm/handoffs phù hợp

- **Pattern triage.** Agent tuyến đầu định tuyến user đến chuyên gia phù hợp.
- **Handoff theo kỹ năng.** "Nếu task cần code, gọi coder; nếu cần research, gọi researcher."
- **Hội thoại ngắn, có ranh giới rõ.** Customer support, FAQ-to-ticket, các workflow đơn giản.

### Khi nào Swarm gặp khó khăn

- **Phiên làm việc dài với memory dùng chung.** Handoff reset conversation state về prompt của agent mới cộng với history. Không có state bền vững xuyên suốt các agent nếu không có memory do caller quản lý.
- **Thực thi song song.** Handoff diễn ra tuần tự từng cái một, active agent chuyển đổi lần lượt. Muốn song song, caller phải tự điều phối nhiều Swarm run.
- **Audit và replay.** Các run stateless rất khó replay chính xác; lựa chọn handoff của LLM không mang tính deterministic.

### OpenAI Agents SDK (tháng 3/2025)

Phiên bản kế thừa dùng cho production bổ sung thêm:

- **Session state.** Thread bền vững xuyên suốt các lần chạy.
- **Guardrails.** Các hook validate input/output.
- **Tracing.** Mọi tool call và handoff đều được ghi log.
- **Handoff filters.** Kiểm soát context nào được chuyển giao khi handoff.

Handoff primitive vẫn tồn tại; các yếu tố ergonomics cho production được bổ sung xung quanh nó.

### Swarm so với GroupChat

Cả hai đều dùng LLM-driven routing, nhưng khác nhau ở chỗ **ai là người chọn agent tiếp theo**:

- GroupChat: một selector (function hoặc LLM) chọn speaker tiếp theo từ bên ngoài.
- Swarm: agent hiện tại tự chọn agent kế tiếp bằng cách gọi một handoff tool.

Swarm là "agent tự quyết định bước tiếp theo"; GroupChat là "manager quyết định bước tiếp theo." Quyết định của Swarm nằm trong tool call của active agent; quyết định của GroupChat nằm trong `GroupChatManager`.

## Build It

`code/main.py` cài đặt Swarm từ đầu: một Agent dataclass, một cơ chế handoff (tool trả về Agent), và một run loop phát hiện việc chuyển đổi agent.

Demo: một triage agent định tuyến đến chuyên gia refund, sales, hoặc support. Mỗi chuyên gia có bộ tool riêng. Run loop in ra mỗi lần handoff.

Chạy:

```
python3 code/main.py
```

## Use It

`outputs/skill-handoff-designer.md` thiết kế một topology handoff cho một task cho trước: có những agent nào, mỗi agent có thể gọi những handoff nào, context nào được chuyển giao.

## Ship It

Checklist:

- **Ghi log handoff.** Mỗi handoff phải ghi một trace event gồm from-agent, to-agent, context snapshot.
- **Quy tắc chuyển giao context.** Quyết định điều gì được chuyển khi handoff: toàn bộ history (tốn kém), N message gần nhất, hoặc một bản tóm tắt.
- **Guardrail khi handoff.** Handoff sang một chuyên gia có quyền tool khác phải được xác thực, nếu không prompt injection có thể ép buộc các handoff không mong muốn.
- **Phát hiện loop.** Hai agent handoff qua lại cho nhau là một lỗi thường gặp; phát hiện bằng một last-K ring check đơn giản.
- **Agent dự phòng.** Nếu handoff target không tồn tại, rơi về một agent mặc định an toàn.

## Exercises

1. Chạy `code/main.py`, triage sang refund agent. Xác nhận active agent ở lượt thứ hai là refund.
2. Thêm một quy tắc phát hiện loop: nếu cùng hai agent handoff qua lại 3 lần liên tiếp, buộc thoát. Thiết kế cơ chế fallback.
3. Đọc tài liệu OpenAI Agents SDK về handoff filters. Cài đặt một phiên bản "summarize-on-handoff": agent đang rời đi nén context thành một bản tóm tắt dạng bullet trước khi agent tiếp nhận tiếp quản.
4. So sánh handoff của Swarm với một GroupChatManager selector. Pattern nào khiến prompt injection nguy hiểm hơn, và vì sao?
5. Đọc Swarm cookbook (https://developers.openai.com/cookbook/examples/orchestrating_agents). Xác định một quyết định thiết kế rõ ràng của Swarm mà OpenAI Agents SDK đã thay đổi hoặc giữ nguyên.

## Key Terms

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Routine | "The agent prompt" | System prompt + danh sách tool. Định nghĩa vai trò và các handoff khả dụng. |
| Handoff | "Transfer to another agent" | Một tool mà active agent có thể gọi, trả về một Agent mới. Runtime chuyển active agent. |
| Stateless | "No memory between runs" | Swarm không persist bất cứ điều gì; memory là trách nhiệm của caller. |
| Active agent | "Who's speaking now" | Agent đang giữ cuộc hội thoại hiện tại. Handoff làm thay đổi điều này. |
| Context transfer | "What moves on handoff" | Chính sách quy định incoming agent thấy được lịch sử nào: toàn bộ, N gần nhất, hoặc bản tóm tắt. |
| Handoff loop | "Agents ping-pong" | Chế độ lỗi khi hai agent liên tục handoff qua lại cho nhau. |
| OpenAI Agents SDK | "Production Swarm" | Phiên bản kế thừa tháng 3/2025; bổ sung session, guardrails, tracing trên nền handoff primitive. |
| Handoff filter | "Gate on transfer" | Tính năng SDK để kiểm tra và chỉnh sửa context tại ranh giới handoff. |

## Further Reading

- [OpenAI cookbook — Orchestrating Agents: Routines and Handoffs](https://developers.openai.com/cookbook/examples/orchestrating_agents), tài liệu tham chiếu gốc
- [OpenAI Swarm repo](https://github.com/openai/swarm), bản cài đặt gốc, được giữ lại như tài liệu tham khảo khái niệm
- [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/), phiên bản kế thừa dùng cho production với session và tracing
- [Anthropic handoff-in-Claude notes](https://docs.anthropic.com/en/docs/claude-code), cách các subagent của Claude Code sử dụng một pattern giống handoff thông qua `Task`
