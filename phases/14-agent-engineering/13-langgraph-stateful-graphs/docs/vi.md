# LangGraph: Stateful Graphs và Durable Execution

> LangGraph là tài liệu tham chiếu năm 2026 cho việc điều phối stateful ở mức thấp (low-level). Agent là một state machine, node là các function, edge là các transition, state là immutable và được checkpoint sau mỗi bước. Có thể resume từ bất kỳ điểm lỗi nào, đúng ngay chỗ đã dừng lại.

**Loại:** Học + Thực hành (Learn + Build)
**Ngôn ngữ:** Python (stdlib)
**Kiến thức nền:** Phase 14 · 01 (Agent Loop), Phase 14 · 12 (Workflow Patterns)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Mô tả mô hình cốt lõi của LangGraph: state machine với state immutable, function node, conditional edge, và checkpoint sau mỗi bước.
- Nêu tên bốn năng lực mà tài liệu chính thức nhấn mạnh: durable execution, streaming, human-in-the-loop, comprehensive memory.
- Giải thích ba topology điều phối mà LangGraph hỗ trợ: supervisor, peer-to-peer (swarm), hierarchical (nested subgraph).
- Triển khai một state graph bằng stdlib với state immutable, conditional edge, và chu trình checkpoint/resume.

## Vấn đề

Agent và workflow đều gặp chung một vấn đề: khi một lượt chạy 40 bước bị lỗi ở bước 38, bạn muốn resume từ bước 38, chứ không phải chạy lại từ đầu. Những mô hình state hạng hai (second-class) khiến operator phải tự chế retry xoay quanh một thư viện vốn mặc định mỗi lần chạy đều là một run mới hoàn toàn.

Câu trả lời thiết kế của LangGraph: state là một typed object hạng nhất (first-class), các mutation được thực hiện một cách tường minh (explicit), và checkpoint được lưu lại sau mỗi node. Resume chỉ đơn giản là một lệnh gọi `load_state(session_id)`.

## Khái niệm

### Graph

Một graph được định nghĩa bởi:

- **State type.** Một typed dict (hoặc Pydantic model) mà mọi node đều đọc và mutate.
- **Node.** Các pure function `(state) -> state_update`. Update được merge vào state sau khi node trả về.
- **Edge.** Các transition có điều kiện (conditional) hoặc trực tiếp giữa các node.
- **Entry và exit.** Node đặc biệt (sentinel) `START` và `END` đánh dấu ranh giới.

Ví dụ: một agent với các node `classify`, `refund`, `bug`, `sales`, `done`, tức là một routing workflow được biểu diễn dưới dạng graph.

### Durable execution

Sau khi mỗi node trả về, runtime sẽ serialize state và ghi vào một checkpointer (SQLite, Postgres, Redis, hoặc custom). Khi xảy ra lỗi ở bước N, runtime có thể gọi `resume(session_id)` và tiếp tục từ bước N+1 với đúng state đã có.

Tài liệu của LangGraph nêu rõ các production user tiêu biểu cho thấy điều này thực sự quan trọng: Klarna, Uber, J.P. Morgan. Điểm mấu chốt không nằm ở hình dạng của graph, mà ở chỗ hình dạng graph kết hợp với checkpointing giúp việc khôi phục (recovery) trở nên rẻ và đơn giản.

### Streaming

Mỗi node đều có thể yield partial output. Graph sẽ stream các sự kiện delta theo từng node tới phía gọi, nhờ đó UI có thể cập nhật liên tục trong khi graph đang chạy.

### Human-in-the-loop

Cho phép kiểm tra và chỉnh sửa state giữa các node. Cách triển khai: tạm dừng trước một node quan trọng, hiển thị state cho con người xem, chấp nhận các chỉnh sửa, rồi resume. Checkpointer khiến việc này trở nên dễ dàng vì state đã được serialize sẵn.

### Memory

Có bộ nhớ ngắn hạn (short-term, trong phạm vi một lượt chạy, ví dụ lịch sử hội thoại nằm trong state) và bộ nhớ dài hạn (long-term, xuyên suốt nhiều lượt chạy, được lưu bền thông qua checkpointer cộng thêm một long-term store riêng). LangGraph tích hợp với các hệ thống memory bên ngoài (Mem0, custom) thông qua tool.

### Ba topology

1. **Supervisor.** Một LLM đóng vai trò router trung tâm, điều phối tới các subagent chuyên biệt. `create_supervisor()` trong `langgraph-supervisor` (mặc dù đội LangChain vào năm 2026 khuyến nghị nên thực hiện điều này trực tiếp qua tool call để kiểm soát context tốt hơn).
2. **Swarm / peer-to-peer.** Các agent chuyển giao (hand off) trực tiếp cho nhau qua một bề mặt tool dùng chung. Không có router trung tâm.
3. **Hierarchical.** Các supervisor quản lý các sub-supervisor, được triển khai dưới dạng nested subgraph.

### Những chỗ pattern này dễ đi sai hướng

- **Checkpoint quá nhỏ.** Nếu chỉ checkpoint các lượt hội thoại (conversation turn) thì tool state và các thao tác ghi memory sẽ không thể khôi phục được. Toàn bộ state phải được serialize.
- **Node không xác định (non-deterministic).** Resume giả định rằng cùng một input của node sẽ tạo ra cùng một state update. Các yếu tố như random seed, đồng hồ thực (wall-clock), hay external API cần phải được ghi lại (capture) đầy đủ.
- **Lạm dụng conditional edge.** Một graph mà mọi edge đều là conditional thì trở thành một state machine không thể suy luận (reason about) được. Nên ưu tiên các chuỗi tuyến tính (linear chain) và chỉ thỉnh thoảng mới rẽ nhánh.

## Thực hành

`code/main.py` triển khai một stateful graph bằng stdlib:

- `State` — một typed dict gồm `messages`, `step`, `route`, `output`, `human_approval`.
- `Node` — một callable nhận state và trả về một update dict.
- `StateGraph` — gồm node + edge + conditional edge + chạy (run) + resume.
- `SQLiteCheckpointer` (bản giả lập in-memory) — serialize state sau mỗi node; `load(session_id)` để khôi phục.
- Một graph demo: classify -> branch(refund / bug / sales) -> human gate -> send.

Chạy nó:

```
python3 code/main.py
```

Trace sẽ cho thấy lượt chạy đầu tiên bị lỗi tại human gate, sau đó là bước lưu trạng thái (persistence), rồi resume để tạo ra output cuối cùng.

## Ứng dụng thực tế

- **LangGraph** — tài liệu tham chiếu, sẵn sàng cho production. Dùng `create_react_agent`, `create_supervisor`, hoặc tự xây graph riêng.
- **AutoGen v0.4** (Lesson 14) — lựa chọn thay thế theo actor model, phù hợp cho các kịch bản concurrency cao.
- **Claude Agent SDK** (Lesson 17) — harness được quản lý sẵn (managed) với session store tích hợp.
- **Custom** — khi bạn cần kiểm soát chính xác hình dạng state hoặc backend của checkpointer.

## Triển khai

`outputs/skill-state-graph.md` sinh ra một state graph theo phong cách LangGraph trên bất kỳ runtime đích nào, có sẵn checkpointing và cơ chế resume.

## Bài tập

1. Thêm một conditional edge từ `classify` tới `end` khi độ tin cậy (confidence) của việc phân loại dưới một ngưỡng nhất định. Resume lượt chạy sau khi con người tự đặt `route` thủ công.
2. Thay bản giả lập kiểu SQLite bằng một checkpointer SQLite thật. Đo overhead serialization ở mỗi bước.
3. Triển khai các edge chạy song song: hai node chạy đồng thời, rồi merge bằng một reducer tùy chỉnh. Ở đây, state immutable mang lại lợi ích gì?
4. Đọc tài liệu tham chiếu của `langgraph-supervisor`. Port bản demo sang dùng `create_supervisor`. So sánh hình dạng của các trace.
5. Thêm streaming: mỗi node yield partial state trong khi đang chạy. In ra các delta ngay khi chúng xuất hiện.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| State graph | "Agent như một state machine" | Typed state + node + edge + reducer |
| Checkpointer | "Backend lưu trữ bền vững (persistence)" | Serialize state sau mỗi node; cho phép resume |
| Reducer | "Bộ hợp nhất state" | Function kết hợp state hiện tại với update của một node |
| Conditional edge | "Nhánh rẽ (branch)" | Edge được chọn bởi một function dựa trên state |
| Subgraph | "Graph lồng nhau (nested)" | Một graph được dùng như một node bên trong graph khác |
| Durable execution | "Resume sau khi lỗi" | Khởi động lại tại node thành công gần nhất với đúng state đã có |
| Supervisor | "LLM đóng vai router" | Bộ điều phối trung tâm cho các subagent chuyên biệt |
| Swarm | "Agent kiểu P2P" | Các agent chuyển giao cho nhau qua tool dùng chung; không có router trung tâm |

## Đọc thêm

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) — tài liệu tham chiếu chính thức
- [langgraph-supervisor reference](https://reference.langchain.com/python/langgraph/supervisor/) — API của pattern supervisor
- [AutoGen v0.4, Microsoft Research](https://www.microsoft.com/en-us/research/articles/autogen-v0-4-reimagining-the-foundation-of-agentic-ai-for-scale-extensibility-and-robustness/) — lựa chọn thay thế theo actor-model
- [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview) — session store và subagent
