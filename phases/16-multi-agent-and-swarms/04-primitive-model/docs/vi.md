# Mô hình Primitive của Multi-Agent

> Mọi multi-agent framework ra mắt trong năm 2026, từ AutoGen, LangGraph, CrewAI, OpenAI Agents SDK, đến Microsoft Agent Framework, đều chỉ là một điểm trong không gian thiết kế bốn chiều. Bốn primitive, không hơn không kém: agent, handoff, shared state, orchestrator. Bài học này xây dựng chúng từ đầu, chạy một hệ thống demo trên cả bốn primitive, sau đó ánh xạ mọi framework lớn lên cùng các trục đó để bạn có thể đọc hiểu bất kỳ bản release mới nào chỉ trong một đoạn văn.

**Loại:** Learn
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần có trước:** Phase 14 (Agent Engineering), Phase 16 · 01 (Why Multi-Agent)
**Thời gian:** ~60 phút

## Vấn đề

Cứ sáu tháng lại có một multi-agent framework mới ra đời. AutoGen năm 2023. CrewAI năm 2024. LangGraph và OpenAI Swarm năm 2024. Google ADK vào tháng 4/2025. Microsoft Agent Framework bản RC vào tháng 2/2026. Mỗi thông cáo báo chí đều tự nhận là "abstraction đúng đắn".

Nếu bạn học từng framework một, bạn sẽ kiệt sức. API trông khác nhau. Tài liệu không thống nhất về khái niệm "agent". Framework này gọi shared memory của nó là "blackboard", framework khác gọi là "message pool", framework thứ ba lại gọi là "StateGraph". Bạn bắt đầu nghi ngờ rằng cả lĩnh vực này chỉ đang xoay vòng không có tiến bộ thực sự.

Không phải vậy. Đằng sau lớp marketing, bốn primitive vẫn luôn ổn định. Học chúng một lần, đọc hiểu mọi framework mới chỉ trong một đoạn văn.

## Khái niệm

### Bốn primitive

1. **Agent** — một system prompt cộng với một danh sách tool. Stateless; mỗi lần chạy đều bắt đầu từ system prompt và lịch sử tin nhắn hiện tại.
2. **Handoff** — việc chuyển giao quyền điều khiển có cấu trúc từ agent này sang agent khác. Về mặt cơ chế, đó là một tool call trả về một agent mới, hoặc một graph edge đi theo một điều kiện nào đó.
3. **Shared state** — bất kỳ cấu trúc dữ liệu nào mà nhiều hơn một agent có thể đọc (đôi khi ghi). Có thể là message pool, blackboard, key-value store, vector memory.
4. **Orchestrator** — thực thể quyết định ai sẽ nói tiếp theo. Các lựa chọn: một graph tường minh (deterministic), một LLM speaker-selector (mềm dẻo), lời gọi handoff của người nói cuối cùng (OpenAI Swarm), hoặc một scheduler quản lý hàng đợi (swarm architecture).

Đó là toàn bộ không gian thiết kế. Mỗi framework chọn giá trị mặc định cho từng trục; phần còn lại chỉ là cú pháp bề mặt.

### Mọi framework năm 2026 ánh xạ vào đó như thế nào

| Framework | Agent | Handoff | Shared state | Orchestrator |
|-----------|-------|---------|--------------|--------------|
| OpenAI Swarm / Agents SDK | `Agent(instructions, tools)` | tool trả về Agent | do caller tự lo | lời gọi handoff tiếp theo của LLM |
| AutoGen v0.4 / AG2 | `ConversableAgent` | speaker-selector trên GroupChat | message pool | hàm selector (LLM hoặc round-robin) |
| CrewAI | `Agent(role, goal, backstory)` | `Process.Sequential / Hierarchical` | các Task output được nối chuỗi | manager LLM hoặc thứ tự cố định |
| LangGraph | node function | graph edge + condition | `StateGraph` reducer | chính graph, deterministic |
| Microsoft Agent Framework | agent + orchestration pattern | tùy theo pattern | thread / context | tùy theo pattern |
| Google ADK | agent + A2A card | A2A task | A2A artifact | host quyết định |

Khác biệt bề mặt trông rất lớn. Nhưng bên dưới: vẫn chỉ là bốn nút vặn giống nhau.

### Tại sao điều này quan trọng

Một khi đã nhìn ra các primitive, việc so sánh framework trở thành một checklist ngắn gọn:

- Orchestrator có tin tưởng LLM tự định tuyến (Swarm) hay cố định routing trong code (LangGraph)?
- Shared state là toàn bộ lịch sử (GroupChat) hay được chiếu (projected) qua một reducer (StateGraph)?
- Các agent có thể sửa prompt của nhau (CrewAI manager) hay chỉ có thể handoff (Swarm)?

Ba câu hỏi đó trả lời được 80% việc framework nào phù hợp với một bài toán cho trước. Bạn không còn phải đi tìm "framework multi-agent tốt nhất" nữa, mà bắt đầu thiết kế theo đúng trục mà bạn thực sự quan tâm.

### Nhận định về tính stateless

Mọi primitive, trừ shared state, đều stateless. Agent là một hàm của (prompt, tools). Handoff là một lời gọi hàm. Orchestrator là một scheduler. **Thứ duy nhất có state trong hệ thống là shared state.** Đó chính là nơi tập trung mọi lỗi thú vị: memory poisoning (Lesson 15), thứ tự message, versioning, write contention.

Những framework che giấu shared state (Swarm) đẩy vấn đề này sang cho caller. Những framework tập trung hóa nó (LangGraph checkpoint, AutoGen pool) giúp nó dễ kiểm tra hơn, nhưng lại chuyển chi phí điều phối sang phần triển khai shared-state.

### Giải phẫu một primitive đơn lẻ

#### Agent

```
Agent = (system_prompt, tools, model, optional_name)
```

Không có memory. Không có state. Hai agent có cùng system prompt và cùng tools thì có thể hoán đổi cho nhau. Bất cứ thứ gì trông giống như state riêng của từng agent thực ra đều nằm trong shared state hoặc trong handoff protocol.

#### Handoff

```
Handoff = (from_agent, to_agent, reason, payload)
```

Ba cách triển khai phổ biến nhất:

- **Function return** — tool trả về agent kế tiếp. Đây là pattern của OpenAI Swarm. Các agent mang thông tin routing trong tool schema của chúng.
- **Graph edge** — LangGraph. Các edge được khai báo tường minh (declarative). LLM tạo ra một giá trị; một condition sẽ chọn node kế tiếp.
- **Speaker selection** — AutoGen GroupChat. Một hàm selector (đôi khi bản thân nó cũng là một lời gọi LLM) đọc pool và chọn ai sẽ nói tiếp theo.

#### Shared state

```
SharedState = { messages: [], artifacts: {}, context: {} }
```

Ở mức tối thiểu, đó là một danh sách message. Thường thì phức tạp hơn: các artifact có cấu trúc (CrewAI Task output), context có kiểu (LangGraph reducer), external memory (MCP, vector DB).

Có hai topology: **full pool** (mọi agent đều thấy mọi message) và **projected** (agent chỉ thấy một view giới hạn theo role). Full pool đơn giản nhưng scale kém. Projected pool scale tốt hơn nhưng đòi hỏi thiết kế schema trước.

#### Orchestrator

```
Orchestrator = ({state, last_speaker}) -> next_agent
```

Bốn kiểu chính:

- **Static** — graph được cố định ngay lúc build (LangGraph deterministic, CrewAI Sequential).
- **LLM-selected** — một LLM đọc pool và chọn người nói tiếp theo (AutoGen, CrewAI Hierarchical).
- **Handoff-driven** — agent hiện tại tự quyết định bằng cách gọi một handoff tool (Swarm).
- **Queue-driven** — các worker tự lấy việc từ một hàng đợi chung; không có khái niệm next-speaker tường minh (swarm architecture, Matrix).

### Điều gì thay đổi giữa các framework

Một khi các primitive đã cố định, những quyết định thiết kế còn lại là:

- **Chiến lược memory** — ephemeral hay durable checkpointing (LangGraph checkpointer).
- **Ranh giới an toàn** — ai được phép phê duyệt một handoff (human-in-the-loop).
- **Kế toán chi phí** — ngân sách token theo từng agent.
- **Observability** — trace các handoff, lưu state để replay lại.

Tất cả đều có thể triển khai trên nền các primitive. Không có cái nào trong số đó là một primitive mới.

## Xây dựng nó

`code/main.py` triển khai bốn primitive trong khoảng 150 dòng Python stdlib. Không dùng LLM thật, mỗi agent là một policy được lập trình sẵn (scripted) để trọng tâm vẫn nằm ở cấu trúc điều phối chứ không phải chất lượng sinh văn bản.

File này export:

- `Agent` — một dataclass gồm name, system prompt, tools, policy function.
- `Handoff` — một hàm trả về agent mới.
- `SharedState` — một message pool an toàn với thread (thread-safe).
- `Orchestrator` — ba biến thể: `StaticOrchestrator`, `HandoffOrchestrator`, `LLMSelectorOrchestrator` (được mô phỏng).

Bản demo chạy cùng một pipeline ba agent (research → write → review) qua cả ba kiểu orchestrator và in ra message pool ở cuối mỗi lần chạy. Bạn có thể thấy rằng output chỉ khác nhau ở *ai được chọn tiếp theo*; các agent và shared state hoàn toàn giống nhau giữa các lần chạy.

Chạy nó:

```
python3 code/main.py
```

Kết quả mong đợi: ba lần chạy orchestrator, mỗi lần một pattern. Mỗi lần in ra message pool cuối cùng. Lần chạy handoff-driven có thể chạm tới ít agent hơn nếu researcher tự quyết định là đã xong sớm, đó chính là sự đánh đổi (tradeoff) của LLM-routing thu nhỏ lại.

## Sử dụng nó

`outputs/skill-primitive-mapper.md` là một skill đọc bất kỳ codebase hoặc tài liệu framework multi-agent nào và trả về ánh xạ bốn primitive tương ứng. Chạy nó trên một bản release framework mới để có được cái nhìn tổng quan trong một đoạn văn trước khi đọc tài liệu chi tiết.

## Đưa vào thực tế

Trước khi áp dụng một framework mới, hãy viết ra ánh xạ primitive cho nó. Nếu không làm được, nghĩa là tài liệu chưa đầy đủ, hoặc framework đó đang phát minh ra một primitive thứ năm (hiếm khi xảy ra, hãy kiểm tra xem có phải là một biến thể shared-state mà bạn chưa từng thấy hay không).

Ghim ánh xạ này trong tài liệu kiến trúc của bạn. Khi có thành viên mới gia nhập team, hãy gửi cho họ bản ánh xạ này trước cả tài liệu API. Khi phiên bản framework thay đổi, hãy so sánh (diff) bản ánh xạ, không phải changelog.

## Bài tập

1. Chạy `code/main.py` ba lần với các agent policy khác nhau. Quan sát xem lựa chọn orchestrator thay đổi việc agent nào được chạy như thế nào.
2. Triển khai một kiểu orchestrator thứ tư: kiểu queue-driven, trong đó các agent tự poll shared state để lấy việc. Có thể xảy ra deadlock kiểu nào, và làm sao để phát hiện nó?
3. Lấy LangGraph quickstart (https://docs.langchain.com/oss/python/langgraph/workflows-agents) và viết lại nó dưới dạng bốn primitive. Abstraction nào của LangGraph ánh xạ 1:1, và abstraction nào chỉ là lớp wrapper tiện dụng?
4. Đọc OpenAI Swarm cookbook (https://developers.openai.com/cookbook/examples/orchestrating_agents). Xác định primitive nào trong bốn primitive mà Swarm làm cho dễ dùng nhất, và primitive nào nó đẩy trách nhiệm sang cho caller.
5. Tìm một framework trong bảng trên che giấu hoàn toàn shared state. Giải thích điều gì sẽ hỏng khi các agent cần phối hợp qua nhiều handoff mà không đọc lại toàn bộ lịch sử.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Agent | "Một LLM có tools" | Một bộ ba `(system_prompt, tools, model)`. Stateless. |
| Handoff | "Chuyển giao quyền điều khiển" | Một lời gọi có cấu trúc chỉ định agent kế tiếp và payload tùy chọn. Ba cách triển khai: function return, graph edge, speaker selection. |
| Shared state | "Memory" / "context" | Phần duy nhất có state trong một hệ thống multi-agent. Message pool hoặc blackboard. |
| Orchestrator | "Coordinator" | Thực thể quyết định ai chạy tiếp theo. Static graph, LLM selector, handoff-driven, hoặc queue-driven. |
| Primitive | "Abstraction" | Một trong bốn trục mà mọi framework tham số hóa. Không phải là một tính năng của framework. |
| Message pool | "Lịch sử chat dùng chung" | Shared state dạng toàn bộ lịch sử. Dễ suy luận nhưng scale kém. |
| Projected state | "View giới hạn theo phạm vi" | View riêng theo từng role vào shared state. Scale tốt nhưng đòi hỏi thiết kế schema. |
| Speaker selection | "Ai nói tiếp theo" | Pattern orchestrator trong đó một hàm (thường là LLM) chọn agent kế tiếp từ một nhóm. |

## Đọc thêm

- [OpenAI cookbook: Orchestrating Agents — Routines and Handoffs](https://developers.openai.com/cookbook/examples/orchestrating_agents) — cách trình bày rõ ràng nhất về handoff-driven orchestration
- [AutoGen stable docs](https://microsoft.github.io/autogen/stable/) — GroupChat + speaker selection là tài liệu tham chiếu cho LLM-selected orchestration
- [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — graph-edge orchestration và shared state dựa trên reducer
- [CrewAI introduction](https://docs.crewai.com/en/introduction) — agent kiểu role-goal-backstory, các process Sequential / Hierarchical
- [AG2 (community AutoGen continuation)](https://github.com/ag2ai/ag2) — nhánh AutoGen v0.2 vẫn đang được duy trì sau khi Microsoft chuyển v0.4 sang chế độ bảo trì
