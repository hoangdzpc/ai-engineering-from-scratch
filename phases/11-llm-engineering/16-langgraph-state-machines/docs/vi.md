# LangGraph, State Machine Cho Agent

> Một vòng lặp ReAct viết tay chỉ là một `while True`. Một vòng lặp ReAct viết bằng LangGraph là một graph mà bạn có thể checkpoint, interrupt, rẽ nhánh (branch), và time-travel xuyên qua. Agent không thay đổi. Cái thay đổi là harness bao quanh nó.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Phase 11 · 09 (Function Calling), Phase 11 · 14 (Model Context Protocol)
**Thời gian:** ~75 phút

## Vấn Đề

Bạn ship một agent có khả năng gọi function (function-calling). Nó hoạt động tốt trong ba turn, rồi có gì đó trục trặc: model thử gọi một tool trả về lỗi 500, người dùng đổi ý giữa chừng, hoặc agent quyết định hoàn tiền cho một đơn hàng mà không có con người ký duyệt. Vòng lặp `while True:` không có hook nào cả. Bạn không thể pause nó, không thể tua lại (rewind) nó, và cũng không thể rẽ nhánh để thử "nếu model chọn tool khác thì sao." Ngay khi bạn ship thứ này vượt ra khỏi một demo, agent trở thành một hộp đen (black box) hoặc chạy được hoặc không.

Bước tiếp theo là điều hiển nhiên một khi bạn nhìn ra nó. Agent vốn đã là một state machine, system prompt cộng với message history cộng với các tool call đang chờ cộng với hành động tiếp theo. Hãy biến state machine đó thành tường minh (explicit): node cho "model suy nghĩ," "tool chạy," "con người phê duyệt," và edge cho các chuyển tiếp có điều kiện (conditional transitions) giữa chúng. Một khi graph đã tường minh, harness được tặng miễn phí bốn thứ: checkpointing (lưu state giữa các bước), interrupt (tạm dừng để chờ con người), streaming (stream token và các sự kiện trung gian), và time-travel (tua lại một state trước đó và thử một nhánh khác).

LangGraph là thư viện hiện thực hóa abstraction này. Nó không phải một agent framework theo kiểu LangChain ("đây là một AgentExecutor, chúc may mắn"). Nó là một graph runtime với state, persistence, và interrupt đều là first-class citizen. Vòng lặp agent là thứ bạn vẽ ra, không phải thứ bạn viết tay.

## Khái Niệm

![LangGraph StateGraph: nodes, edges, and the checkpointer](../assets/langgraph-stategraph.svg)

Một `StateGraph` có ba thành phần.

1. **State.** Một typed dict (TypedDict hoặc Pydantic model) chảy xuyên suốt graph. Mỗi node nhận toàn bộ state và trả về một partial update, LangGraph sẽ merge các update này bằng một *reducer* cho từng field, dùng `operator.add` cho các list cần tích lũy (accumulate), mặc định là ghi đè (overwrite).
2. **Node.** Các Python function `state -> partial_state`. Mỗi node là một bước rời rạc: "gọi model," "chạy tool," "tóm tắt."
3. **Edge.** Các chuyển tiếp giữa các node. Static edge luôn đi tới một nơi cố định. Conditional edge nhận một router function `state -> next_node_name` để graph có thể rẽ nhánh dựa trên output của model.

Bạn compile graph. Compile sẽ gắn kết (bind) topology, gắn một checkpointer (không bắt buộc nhưng thiết yếu cho production), và trả về một runnable. Bạn invoke nó với một state ban đầu và một `thread_id`. Mỗi bước thực thi sẽ lưu (persist) một checkpoint, được đánh khóa (keyed) theo `(thread_id, checkpoint_id)`.

### Bốn siêu năng lực

**Checkpointing.** Mỗi lần chuyển tiếp giữa các node sẽ ghi state mới vào một store (in-memory cho test, Postgres/Redis/SQLite cho production). Resume bằng cách gọi lại graph với cùng `thread_id`. Graph sẽ tiếp tục đúng chỗ nó đã tạm dừng.

**Interrupt.** Đánh dấu một node bằng `interrupt_before=["human_review"]` và quá trình thực thi sẽ dừng lại ngay trước khi node đó chạy. State được lưu lại. API của bạn phản hồi cho người dùng "đang chờ phê duyệt." Một request sau đó tới cùng `thread_id` với `Command(resume=...)` sẽ resume quá trình thực thi.

**Streaming.** `graph.stream(state, mode="updates")` trả về (yield) các state delta ngay khi chúng xảy ra. `mode="messages"` stream các token LLM bên trong các model node. `mode="values"` trả về full snapshot. Bạn chọn thứ gì cần hiển thị lên UI.

**Time-travel.** `graph.get_state_history(thread_id)` trả về toàn bộ checkpoint log. Truyền bất kỳ `checkpoint_id` nào trước đó vào `graph.invoke` và bạn sẽ fork từ điểm đó. Rất hữu ích cho debug ("nếu model chọn tool B thay vì tool A thì sao?") và cho các regression test cần replay lại các trace từ production.

### Reducer mới là trọng tâm

Mỗi field trong state đều có một reducer. Phần lớn mặc định là ổn, giá trị mới ghi đè giá trị cũ. Nhưng message list thì cần `operator.add` để message mới được append thay vì thay thế. Các parallel edge merge update của chúng thông qua reducer. Nếu hai node cùng update `messages` mà bạn quên `Annotated[list, add_messages]`, node thứ hai sẽ âm thầm thắng và bạn mất nửa turn. Reducer là thứ duy nhất tinh vi (subtle) trong thư viện này, làm đúng nó thì phần còn lại sẽ tự ghép lại (compose) trơn tru.

### Graph ReAct trong bốn node

Một agent ReAct chạy production chỉ gồm bốn node và hai edge:

1. `agent`, gọi LLM với message history hiện tại. Trả về assistant message (có thể chứa tool_calls).
2. `tools`, thực thi bất kỳ tool_calls nào trong assistant message cuối cùng, append kết quả tool dưới dạng tool message.
3. Một conditional edge từ `agent`, định tuyến tới `tools` nếu message cuối có tool_calls, ngược lại tới `END`.
4. Một static edge từ `tools` quay lại `agent`.

Vậy là xong. Bạn có được toàn bộ vòng lặp ReAct (Thought → Action → Observation → Thought → …) cùng với checkpointing, interrupt, và streaming, chỉ trong khoảng 40 dòng code.

### StateGraph so với Send (fanout)

`Send(node_name, state)` cho phép một node dispatch các subgraph song song. Ví dụ: agent quyết định truy vấn ba retriever cùng lúc. Mỗi `Send` sinh ra một lần thực thi song song của node đích; output của chúng được merge lại thông qua state reducer. Đây là cách LangGraph hiện thực hóa pattern orchestrator-workers mà không cần các threading primitive.

### Subgraph

Một graph đã compile có thể trở thành một node trong graph khác. Graph bên ngoài chỉ thấy một node duy nhất; graph bên trong có state và checkpoint riêng của nó. Đây là cách các team xây dựng agent kiểu supervisor-worker: graph supervisor định tuyến ý định (intent) của người dùng tới một subgraph worker theo từng domain.

## Xây Dựng

### Bước 1: state và node

```python
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def agent_node(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: State) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END

tool_node = ToolNode(tools=[search_web, read_file])

graph = StateGraph(State)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

app = graph.compile(checkpointer=MemorySaver())
```

`add_messages` là reducer khiến message list tích lũy (accumulate) thay vì ghi đè. Quên nó là lỗi phổ biến nhất khi dùng LangGraph.

### Bước 2: chạy với một thread

```python
config = {"configurable": {"thread_id": "user-42"}}
for event in app.stream(
    {"messages": [HumanMessage("find the Anthropic headquarters address")]},
    config,
    stream_mode="updates",
):
    print(event)
```

Mỗi update là một dict `{node_name: state_delta}`. Frontend của bạn có thể stream các update này lên UI để người dùng thấy "agent đang suy nghĩ... đang gọi search_web... đã có kết quả... đang trả lời."

### Bước 3: thêm một interrupt kiểu human-in-the-loop

Đánh dấu một node để quá trình thực thi tạm dừng trước khi node đó chạy.

```python
app = graph.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["tools"],  # tạm dừng trước mỗi tool call
)

state = app.invoke({"messages": [HumanMessage("delete the production database")]}, config)
# state["__interrupt__"] đã được set. Kiểm tra các tool call được đề xuất.
# Nếu được phê duyệt:
from langgraph.types import Command
app.invoke(Command(resume=True), config)
# Nếu bị từ chối: viết một rejection message rồi resume
app.update_state(config, {"messages": [AIMessage("Blocked by human reviewer.")]})
```

State, checkpoint, và thread đều được lưu lại (persist) xuyên suốt interrupt. Không có gì nằm trong memory ngoại trừ lúc đang thực thi.

### Bước 4: time-travel để debug

```python
history = list(app.get_state_history(config))
for snapshot in history:
    print(snapshot.values["messages"][-1].content[:80], snapshot.config)

# Fork từ một checkpoint trước đó
target = history[3].config  # lùi ba bước
for event in app.stream(None, target, stream_mode="values"):
    pass  # replay từ điểm đó trở đi
```

Truyền `None` làm input sẽ replay từ checkpoint đã cho; truyền một giá trị sẽ append nó như một update vào state của checkpoint đó trước khi resume. Đây là cách bạn tái tạo lại (reproduce) một lần chạy agent bị lỗi mà không cần chạy lại toàn bộ cuộc hội thoại.

### Bước 5: thay checkpointer cho production

```python
from langgraph.checkpoint.postgres import PostgresSaver

with PostgresSaver.from_conn_string("postgresql://...") as checkpointer:
    checkpointer.setup()
    app = graph.compile(checkpointer=checkpointer)
```

SQLite, Redis, và Postgres đều đã được hỗ trợ sẵn (shipped). `MemorySaver` chỉ dành cho test. Bất cứ thứ gì cần sống sót qua các lần restart đều cần một store thật sự.

## Kỹ Năng

> Bạn xây dựng agent như những graph, không phải như các vòng lặp `while True`.

Trước khi dùng đến LangGraph, hãy thiết kế nhanh trong 60 giây:

1. **Đặt tên cho các node.** Mỗi quyết định rời rạc hoặc hành động có side-effect đều là một node. "Agent suy nghĩ," "tool chạy," "reviewer phê duyệt," "response stream ra." Nếu bạn không liệt kê được chúng, tác vụ này chưa có hình dạng của một agent.
2. **Khai báo state.** Một TypedDict tối giản, có reducer cho mỗi list field. Đừng nhồi nhét mọi thứ vào `messages`; hãy đưa các field đặc thù cho task (một `plan` đang thực thi, một `budget` counter, một list `retrieved_docs`) lên cấp cao nhất (top level).
3. **Vẽ các edge.** Static trừ khi bước tiếp theo phụ thuộc vào output của model. Mỗi conditional edge cần một router function với các nhánh được đặt tên rõ ràng.
4. **Chọn checkpointer ngay từ đầu.** `MemorySaver` cho test, Postgres/Redis/SQLite cho mọi trường hợp còn lại. Đừng ship mà thiếu nó, không có checkpointer nghĩa là không có resume, không có interrupt, không có time-travel.
5. **Quyết định interrupt trước khi tool chạy, không phải sau đó.** Approval nên đặt trên edge đi vào một node có side-effect để bạn có thể hủy trước khi gây hại; validation nên đặt trên edge đi ra khỏi model để bạn có thể từ chối các lệnh gọi tồi với chi phí thấp.
6. **Mặc định luôn stream.** `mode="updates"` cho UI, `mode="messages"` cho streaming cấp độ token bên trong các model node, `mode="values"` cho full snapshot khi eval.

Từ chối ship một agent LangGraph không có checkpointer. Từ chối ship một agent interrupt *sau khi* side effect đã xảy ra. Từ chối ship một field `messages` không có `add_messages` làm reducer.

## Bài Tập

1. **Dễ.** Hiện thực graph ReAct bốn node ở trên với một tool calculator và một tool web-search. Xác nhận rằng `list(app.get_state_history(config))` trả về ít nhất bốn checkpoint cho một cuộc hội thoại hai turn.
2. **Trung bình.** Thêm một node `planner` chạy trước `agent` và ghi một `plan: list[str]` có cấu trúc vào state. Cho `agent` đánh dấu các bước trong plan là đã hoàn thành. Test fail nếu `plan` bị mất qua một lần resume checkpoint (do reducer sai).
3. **Khó.** Xây dựng một supervisor graph định tuyến giữa ba subgraph (`researcher`, `writer`, `reviewer`) bằng `Send`. Mỗi subgraph có state và checkpointer riêng. Thêm `interrupt_before=["writer"]` trên graph ngoài để con người có thể phê duyệt bản research brief. Xác nhận rằng time-travel từ một checkpoint trước đó chỉ chạy lại nhánh đã fork.

## Thuật Ngữ Chính

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| StateGraph | "Cái graph của LangGraph" | Builder object mà bạn thêm node và edge vào trước khi compile. |
| Reducer | "Cách field đó merge" | Một function `(old, new) -> merged` được áp dụng khi một node trả về update cho field đó; mặc định là ghi đè, `add_messages` thì append. |
| Thread | "ID của một cuộc hội thoại" | Một chuỗi `thread_id` giới hạn phạm vi (scope) tất cả checkpoint cho một session. |
| Checkpoint | "Một state đang tạm dừng" | Một snapshot đã được lưu lại của toàn bộ state graph sau một lần chuyển tiếp node, được đánh khóa theo `(thread_id, checkpoint_id)`. |
| Interrupt | "Tạm dừng để chờ con người" | `interrupt_before` / `interrupt_after` dừng thực thi tại ranh giới của một node; resume bằng `Command(resume=...)`. |
| Time-travel | "Fork từ một bước trước đó" | `graph.invoke(None, config_with_old_checkpoint_id)` replay từ checkpoint đó trở đi. |
| Send | "Dispatch subgraph song song" | Một constructor mà một node có thể trả về để sinh ra N lần thực thi song song của một node đích. |
| Subgraph | "Một graph đã compile đóng vai trò một node" | Một StateGraph đã compile được dùng làm node trong graph khác; giữ nguyên phạm vi state riêng của nó. |

## Đọc Thêm

- [LangGraph documentation](https://langchain-ai.github.io/langgraph/), tài liệu tham chiếu chuẩn cho StateGraph, reducer, checkpointer, và interrupt.
- [LangGraph concepts: state, reducers, checkpointers](https://langchain-ai.github.io/langgraph/concepts/low_level/), mental model mà bài học này sử dụng, lấy trực tiếp từ nguồn gốc.
- [LangGraph Persistence and Checkpoints](https://langchain-ai.github.io/langgraph/concepts/persistence/), chi tiết về các store Postgres/SQLite/Redis, checkpoint namespace, và thread ID.
- [LangGraph Human-in-the-loop](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/), `interrupt_before`, `interrupt_after`, `Command(resume=...)`, và pattern edit-state.
- [Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (ICLR 2023)](https://arxiv.org/abs/2210.03629), pattern mà mọi agent LangGraph đều hiện thực hóa; đọc bài này để hiểu rationale đằng sau reasoning trace.
- [Anthropic, Building effective agents (Dec 2024)](https://www.anthropic.com/research/building-effective-agents), nên ưu tiên graph shape nào (chain, router, orchestrator-workers, evaluator-optimizer) và khi nào.
- Phase 11 · 09 (Function Calling), primitive tool-call mà mọi node agent LangGraph đều tái sử dụng.
- Phase 11 · 14 (Model Context Protocol), cơ chế khám phá tool bên ngoài (external tool discovery) cắm vào một `ToolNode` của LangGraph thông qua MCP adapter.
- Phase 11 · 17 (Agent framework tradeoffs), khi nào nên chọn LangGraph thay vì CrewAI, AutoGen, hoặc Agno.
