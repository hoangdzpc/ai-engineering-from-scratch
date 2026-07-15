# Agent Framework Tradeoffs — LangGraph vs CrewAI vs AutoGen vs Agno

> Framework nào cũng bán cùng một demo (research agent viết report) và giấu cùng một bug (state schema xung đột với orchestration layer). Hãy chọn framework có abstraction khớp với hình dạng bài toán của bạn; phần còn lại chỉ là glue code bạn sẽ phải viết đi viết lại hai lần.

**Type:** Learn
**Languages:** Python
**Prerequisites:** Phase 11 · 09 (Function Calling), Phase 11 · 16 (LangGraph)
**Time:** ~45 phút

## Vấn Đề

Bạn có một task cần nhiều hơn một lần gọi LLM. Có thể đó là một research workflow (plan, search, summarize, cite). Có thể là một pipeline code review (parse diff, critique, patch, validate). Cũng có thể là một multi-turn assistant vừa đặt vé máy bay, vừa viết email, vừa nộp báo cáo chi phí. Bạn chọn một framework.

Ba ngày sau, bạn phát hiện ra abstraction của framework bị rò rỉ (leak). CrewAI cho bạn các role nhưng lại chống lại bạn khi "researcher" cần chuyển một plan có cấu trúc cho "writer." AutoGen cho phép các agent chat với nhau nhưng không có state hạng nhất (first-class), nên checkpoint của bạn chỉ là một cái pickle của conversation log. LangGraph cho bạn một state graph nhưng bắt bạn phải đặt tên cho từng transition trước khi bạn biết agent sẽ làm gì. Agno cho bạn một abstraction single-agent nhưng lại "la làng" khi bạn cố fan-out ra ba worker chạy song song.

Cách sửa không phải là "chọn framework tốt nhất." Mà là khớp core abstraction của framework với hình dạng bài toán của bạn. Bài học này sẽ vẽ ra tấm bản đồ đó.

## Khái Niệm

![Agent framework matrix: core abstraction vs problem shape](../assets/framework-matrix.svg)

Bốn framework đang thống trị bối cảnh năm 2026. Core abstraction của chúng không hề giống nhau.

| Framework | Core abstraction | Phù hợp nhất | Không phù hợp nhất |
|-----------|------------------|----------|-----------|
| **LangGraph** | `StateGraph` — typed state, node, conditional edge, checkpointer. | Workflow có state tường minh và human-in-the-loop interrupt; production agent cần time-travel debugging. | Brainstorming lỏng lẻo, dẫn dắt theo role, khi topology chưa xác định. |
| **CrewAI** | `Crew` — role (goal, backstory), task, process (sequential hoặc hierarchical). | Workflow role-playing hoặc persona-driven với một plan tuyến tính/phân cấp ngắn. | Bất kỳ thứ gì cần stateful vượt quá lịch sử turn của crew; branching phức tạp. |
| **AutoGen** | Cặp `ConversableAgent` — hai hay nhiều agent nói chuyện theo lượt cho đến khi thỏa điều kiện thoát. | *Dialogue* multi-agent (teacher-student, proposer-critic, actor-reviewer) khi tư duy nảy sinh từ cuộc trò chuyện. | Workflow tất định với một DAG đã biết trước; bất kỳ thứ gì cần state bền vững (durable) qua các lần restart. |
| **Agno** | `Agent` — một LLM + tools + memory, có thể ghép thành team. | Xây dựng nhanh single agent và team nhẹ; đa phương thức (multi-modality) mạnh và có sẵn storage driver. | Graph phân nhánh sâu, tường minh, với custom reducer. |

### "Abstraction" thực sự nghĩa là gì

Core abstraction của một framework là thứ bạn vẽ lên bảng khi trình bày kiến trúc.

- **LangGraph** → bạn vẽ một graph. Node là các bước, edge là các transition, và state object tại mọi điểm đều được gõ kiểu (typed). Mental model là một state machine.
- **CrewAI** → bạn vẽ một sơ đồ tổ chức (org chart). Mỗi role có một bản mô tả công việc và một manager điều phối task. Mental model là một đội nhỏ gồm các chuyên gia.
- **AutoGen** → bạn vẽ một cuộc chat Slack DM. Hai agent nhắn tin cho nhau; một agent thứ ba tham gia nếu cần người điều phối (moderator). Mental model là chat.
- **Agno** → bạn vẽ một hộp duy nhất có các tool treo lên nó. Đặt các hộp cạnh nhau để tạo team. Mental model là "agent kèm pin sẵn" (agent with batteries included).

### Câu hỏi về state

State là nơi hầu hết các lựa chọn framework đổ vỡ khi lên production.

- **LangGraph.** Typed state (`TypedDict` hoặc Pydantic model), reducer cho từng field, checkpointer hạng nhất (SQLite/Postgres/Redis). Resume, interrupt, và time-travel đều có sẵn miễn phí. *(Xem Phase 11 · 16.)*
- **CrewAI.** State di chuyển dưới dạng chuỗi giữa các task qua field `context`, hoặc có cấu trúc qua `output_pydantic`. Không có store bền vững cho từng crew sẵn có; bạn phải tự gắn thêm nếu crew cần sống sót qua một lần restart.
- **AutoGen.** State chính là chat history và bất kỳ `context` nào do user định nghĩa. Transcript hội thoại được lưu lại; state workflow tùy ý thì không, trừ khi bạn tự viết adapter.
- **Agno.** Có sẵn các storage driver (SQLite, Postgres, Mongo, Redis, DynamoDB) gắn vào một `Agent` qua `storage=` — conversation session và user memory tự động được lưu lại. Không phải một graph checkpointer đầy đủ; chỉ là một session store.

### Câu hỏi về branching

Mọi agent không tầm thường đều có phân nhánh (branch). Ai là người quyết định nhánh mới là điều quan trọng.

- **LangGraph** — bạn quyết định, qua conditional edge. Routing là một hàm Python với các nhánh được đặt tên. Nhánh là hạng nhất trong compiled graph; checkpointer ghi lại nhánh nào đã được chọn.
- **CrewAI** — manager quyết định ở chế độ hierarchical; ở chế độ sequential thì bạn quyết định lúc build. Routing ngầm định nằm trong danh sách task; không có "if" hạng nhất nào bên ngoài prompt của manager.
- **AutoGen** — các agent quyết định qua chat. Branching xuất hiện tự phát (emergent) từ việc ai nói tiếp theo. `GroupChatManager` chọn speaker kế tiếp; bạn có thể tự viết `speaker_selection_method` nhưng mặc định là do LLM điều khiển.
- **Agno** — agent quyết định bằng việc gọi tool nào tiếp theo. Team có chế độ coordinator/router/collaborator; branching ngoài phạm vi đó là trách nhiệm của developer.

### Câu hỏi về observability

- **LangGraph** — OpenTelemetry qua LangSmith hoặc bất kỳ OTel exporter nào. Mỗi node transition là một trace span; checkpoint kiêm luôn vai trò trace có thể replay lại. LangSmith là lựa chọn first-party; Langfuse/Phoenix cũng có adapter.
- **CrewAI** — OpenTelemetry hạng nhất kể từ cuối 2025; tích hợp với Langfuse, Phoenix, Opik, AgentOps.
- **AutoGen** — tích hợp OpenTelemetry qua `autogen-core`; AgentOps và Opik có connector. Độ chi tiết của tracing là theo từng message của agent, không phải theo từng node.
- **Agno** — có sẵn flag `monitoring=True` cùng OpenTelemetry exporter; tích hợp chặt với Langfuse cho session trace.

### Chi phí và độ trễ

Cả bốn framework đều thêm overhead cho mỗi lần gọi (logic framework, validation, serialization). Thứ tự tăng dần overhead xấp xỉ: Agno ≈ LangGraph < CrewAI ≈ AutoGen. Sự khác biệt chủ yếu đến từ việc framework tốn bao nhiêu LLM routing thêm. Manager hierarchical của CrewAI tốn token để quyết định ai đi tiếp theo; `GroupChatManager` của AutoGen cũng vậy. LangGraph chỉ tốn token ở chỗ bạn tự viết `llm.invoke`. Đường đi single-agent của Agno rất mỏng (thin).

Khi chi phí trên mỗi lần chạy là quan trọng, hãy ưu tiên routing tường minh (LangGraph edge, `speaker_selection_method` của AutoGen) hơn là routing do LLM chọn.

### Khả năng tương tác (Interoperability)

- **LangGraph** ↔ tool, retriever, LLM của **LangChain**. Có adapter MCP hạng nhất (tool được import như MCP server).
- **CrewAI** ↔ tool kế thừa từ `BaseTool`; tool của LangChain, LlamaIndex, và MCP đều thích ứng được vào. Ủy quyền crew-to-crew qua `allow_delegation=True`.
- **AutoGen** → `FunctionTool` bọc bất kỳ Python callable nào; có adapter MCP. Gắn chặt với hệ sinh thái AG2 cho các pattern agent-to-agent.
- **Agno** → decorator `@tool` hoặc subclass của BaseTool; có adapter MCP; tool có thể được chia sẻ giữa các agent và team.

## Kỹ Năng

> Bạn có thể giải thích, trong một câu, tại sao một framework cụ thể lại phù hợp cho một bài toán agent cụ thể.

Checklist trước khi build:

1. **Vẽ hình dạng bài toán.** Đây là một graph (typed state, transition có tên)? Một role play (các chuyên gia bàn giao công việc cho nhau)? Một cuộc chat (các agent nói chuyện đến khi xong)? Một single agent với tool?
2. **Quyết định ai là người branch.** Developer quyết định branching → LangGraph. Manager-agent quyết định → CrewAI hierarchical. Branching xuất hiện tự phát từ chat → AutoGen. Quyết định bởi tool call → Agno.
3. **Kiểm tra ngân sách state.** Bạn có cần resume-from-checkpoint không? Time-travel? Human interrupt giữa chừng? Nếu có, LangGraph là lựa chọn mặc định; Agno session bao phủ state ở phạm vi conversation.
4. **Kiểm tra ngân sách chi phí.** Routing do LLM chọn tốn thêm token mỗi turn. Nếu agent chạy hàng ngàn lần mỗi ngày, hãy ưu tiên routing tường minh.
5. **Dự trù overhead của framework.** Mỗi framework là một dependency nữa. Nếu task chỉ là hai lần gọi LLM và một tool, hãy viết 30 dòng Python thuần; không có framework nào rẻ hơn việc không dùng framework.

Hãy từ chối chọn một framework trước khi bạn có thể vẽ được graph, org chart, cuộc chat, hoặc hộp agent. Hãy từ chối chọn một framework buộc bạn phải chống lại state model của nó cho đúng thứ bạn thực sự cần.

## Ma Trận Quyết Định

| Hình dạng bài toán | Framework ưu tiên | Vì sao |
|---------------|---------------------|-----|
| Workflow DAG với typed state, cần human approval, chạy dài hạn | LangGraph | State hạng nhất, checkpointer, interrupt, time-travel. |
| Pipeline research/writing với các role riêng biệt | CrewAI (sequential) hoặc LangGraph subgraph | Mỗi task một role thì diễn đạt rẻ trong CrewAI; mở rộng lên LangGraph khi branching phức tạp hơn. |
| Dialogue kiểu proposer-critic hoặc teacher-student | AutoGen | Chat hai agent chính là hình dạng gốc của nó. |
| Single agent với tool, session, memory | Agno | Setup mỏng nhất, có sẵn storage và memory. |
| Hàng ngàn fanout song song với reducer | LangGraph + `Send` | Framework duy nhất có API parallel-dispatch hạng nhất. |
| Prototype nhanh, không muốn cam kết framework nào | Python thuần + provider SDK | Không dùng framework nào là framework nhanh nhất. |

## Bài Tập

1. **Dễ.** Lấy cùng một task, "nghiên cứu trụ sở của Anthropic, viết một bản brief 200 từ, trích dẫn nguồn", rồi triển khai nó trong LangGraph (bốn node: plan, search, write, cite) và trong CrewAI (ba role: researcher, writer, editor). Báo cáo chi phí token trên mỗi lần chạy và số dòng code.
2. **Trung bình.** Xây cùng task đó trong AutoGen (chat researcher ↔ writer, editor tham gia qua `GroupChat`) và Agno (một single agent với `search_tools` và `write_tools`, cộng thêm một session store). Xếp hạng bốn cách triển khai theo (a) chi phí mỗi lần chạy, (b) khả năng resume sau crash, (c) khả năng chèn một human approval trước bước write.
3. **Khó.** Xây một script decision-tree `pick_framework.py` nhận vào một mô tả bài toán ngắn (JSON: `{has_typed_state, has_roles, has_dialogue, has_parallel_fanout, needs_resume}`) và trả về một khuyến nghị kèm lý do trong một câu. Kiểm chứng nó trên sáu case do chính bạn tự thiết kế.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Orchestration | "Cách các agent phối hợp" | Lớp quyết định node/role/agent nào chạy tiếp theo. |
| Durable state | "Resume sau khi restart" | State sống sót qua cái chết của process, gắn với một checkpoint hoặc session store. |
| LLM-selected routing | "Để model tự quyết định" | Một planner LLM chọn bước tiếp theo mỗi turn; linh hoạt nhưng tốn token cho mỗi quyết định. |
| Explicit routing | "Developer tự quyết định" | Một hàm Python hoặc edge tĩnh chọn bước tiếp theo; rẻ và dễ audit. |
| Crew | "Một team CrewAI" | Role + task + process (sequential hoặc hierarchical) gộp thành một runnable duy nhất. |
| GroupChat | "Chat multi-agent của AutoGen" | Một cuộc hội thoại được quản lý giữa N agent với một bộ chọn speaker. |
| Team (Agno) | "Agno multi-agent" | Chế độ route/coordinate/collaborate trên một tập agent. |
| StateGraph | "Graph của LangGraph" | Abstraction gồm typed-state, node, conditional-edge, checkpointer. |

## Đọc Thêm

- [Tài liệu LangGraph](https://langchain-ai.github.io/langgraph/) — StateGraph, checkpointer, interrupt, time-travel.
- [Tài liệu CrewAI](https://docs.crewai.com/) — Crew, Flow, Agent, Task, Process.
- [Tài liệu AutoGen](https://microsoft.github.io/autogen/) — ConversableAgent, GroupChat, team, tool.
- [Tài liệu Agno](https://docs.agno.com/) — Agent, Team, Workflow, storage, memory.
- [Anthropic — Building effective agents (12/2024)](https://www.anthropic.com/research/building-effective-agents) — thư viện pattern (prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer) không phụ thuộc framework.
- [Yao et al., "ReAct: Synergizing Reasoning and Acting" (ICLR 2023)](https://arxiv.org/abs/2210.03629) — cái vòng lặp mà framework nào cũng khoác áo mới cho nó.
- [Wu et al., "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (2023)](https://arxiv.org/abs/2308.08155) — bài báo thiết kế của AutoGen.
- [Park et al., "Generative Agents: Interactive Simulacra of Human Behavior" (UIST 2023)](https://arxiv.org/abs/2304.03442) — nền tảng role-play mà các persona stack kiểu CrewAI dựa trên đó để xây dựng.
- Phase 11 · 16 (LangGraph) — framework mà bài học này lấy làm chuẩn để so sánh (benchmark).
- Phase 11 · 19 (Reflexion) — một pattern khớp gọn với LangGraph nhưng lại khập khiễng với CrewAI.
- Phase 11 · 22 (Production observability) — cách instrument bất kỳ framework nào bạn chọn.
