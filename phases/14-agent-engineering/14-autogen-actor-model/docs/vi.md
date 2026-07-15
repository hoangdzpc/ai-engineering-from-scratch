# AutoGen v0.4: Actor Model và Agent Framework

> AutoGen v0.4 (Microsoft Research, tháng 1/2025) đã thiết kế lại cách điều phối agent dựa trên actor model. Trao đổi message bất đồng bộ (async), agent hướng sự kiện (event-driven), cô lập lỗi (fault isolation), và concurrency tự nhiên. Framework này hiện đang ở chế độ bảo trì (maintenance mode) khi Microsoft Agent Framework (public preview tháng 10/2025) dần trở thành người kế nhiệm.

**Loại:** Học + Thực hành (Learn + Build)
**Ngôn ngữ:** Python (thư viện chuẩn)
**Kiến thức nền:** Phase 14 · 01 (Agent Loop), Phase 14 · 12 (Workflow Patterns)
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Mô tả actor model: agent là các actor, message là kênh giao tiếp liên tiến trình (IPC) duy nhất, mỗi actor có lỗi được cô lập riêng.
- Nêu tên ba lớp API của AutoGen v0.4, Core, AgentChat, Extensions, và mục đích của từng lớp.
- Giải thích vì sao việc tách rời (decoupling) khâu gửi message khỏi khâu xử lý message lại mang đến khả năng cô lập lỗi và concurrency tự nhiên.
- Cài đặt một actor runtime bằng Python thư viện chuẩn (stdlib) và chuyển đổi một luồng review code hai agent sang chạy trên runtime này.

## Vấn đề

Phần lớn agent framework hoạt động theo kiểu đồng bộ (synchronous): một agent tạo ra kết quả, một agent khác tiêu thụ kết quả đó, tất cả nằm trong cùng một call stack. Khi có lỗi, cả stack sụp đổ. Concurrency phải được gắn thêm vào sau (bolted on). Muốn phân tán (distribution) thì phải viết lại từ đầu.

Câu trả lời của AutoGen v0.4 là actor model. Mỗi agent là một actor có hộp thư đến (inbox) riêng. Message là hình thức tương tác duy nhất. Runtime tách rời việc gửi message khỏi việc xử lý message. Lỗi chỉ khoanh vùng trong một actor. Concurrency là tính chất có sẵn. Việc phân tán chỉ đơn giản là đổi phương thức truyền tải (transport) khác.

## Khái niệm cốt lõi

### Actor

Một actor bao gồm:

- Một trạng thái riêng (private state), không bao giờ bị tác động trực tiếp từ bên ngoài.
- Một hộp thư đến (inbox), tức hàng đợi message.
- Một handler: `receive(message) -> effects`, trong đó effects có thể là "trả lời" (reply), "gửi cho actor khác," "sinh ra actor mới" (spawn), "cập nhật trạng thái," hoặc "tự dừng."

Hai actor không thể chia sẻ vùng nhớ với nhau. Chúng chỉ có thể gửi message cho nhau.

### Ba lớp API trong AutoGen v0.4

1. **Core.** Framework actor ở tầng thấp. Gồm `AgentRuntime`, `Agent`, `Message`, `Topic`. Trao đổi message bất đồng bộ, hướng sự kiện.
2. **AgentChat.** API cấp cao, hướng theo tác vụ (task-driven), thay thế cho `ConversableAgent` của v0.2. Gồm `AssistantAgent`, `UserProxyAgent`, `RoundRobinGroupChat`, `SelectorGroupChat`.
3. **Extensions.** Các tích hợp, ví dụ OpenAI, Anthropic, Azure, tools, memory.

### Vì sao việc tách rời lại quan trọng

Trong mô hình v0.2, gọi `agent_a.chat(agent_b)` sẽ chặn (block) agent_a một cách đồng bộ cho đến khi agent_b trả về kết quả. Trong v0.4, `send(agent_b, msg)` chỉ đưa message vào inbox của agent_b rồi trả về ngay. Runtime sẽ giao message đó sau. Điều này dẫn đến ba hệ quả:

- **Cô lập lỗi (fault isolation).** Agent B bị crash không làm crash Agent A, vì runtime bắt lỗi ngay trong handler của B và tự quyết định cách xử lý (ghi log, retry, đưa vào dead-letter).
- **Concurrency tự nhiên.** Nhiều message có thể đang "bay" cùng lúc; các actor xử lý inbox của mình song song với nhau.
- **Sẵn sàng cho phân tán.** Cặp inbox + transport là cùng một abstraction dù actor chạy trong cùng tiến trình hay trên một host khác.

### Các cấu trúc điều phối (topology)

- **RoundRobinGroupChat.** Các agent lần lượt thay phiên nhau theo một vòng quay cố định.
- **SelectorGroupChat.** Một agent chọn lựa (selector) sẽ quyết định ai đi tiếp theo dựa trên ngữ cảnh hội thoại.
- **Magentic-One.** Đội multi-agent tham chiếu (reference) cho duyệt web, chạy code, xử lý file. Được xây dựng trên nền AgentChat.

### Khả năng quan sát (observability)

AutoGen tích hợp sẵn hỗ trợ OpenTelemetry. Mỗi message phát ra một span; các lệnh gọi tool mang theo thuộc tính `gen_ai.*` theo đúng quy ước ngữ nghĩa OTel GenAI năm 2026 (Bài học 23).

### Tình trạng: chế độ bảo trì

Đầu năm 2026: AutoGen v0.7.x đã ổn định cho nghiên cứu và làm prototype. Microsoft đã chuyển trọng tâm phát triển sang Microsoft Agent Framework (public preview từ ngày 1/10/2025; dự kiến GA bản 1.0 vào cuối Q1 2026). Các pattern của AutoGen chuyển đổi sang framework mới khá suôn sẻ, vì actor model chính là ý tưởng cốt lõi bền vững.

## Thực hành

`code/main.py` cài đặt một actor runtime bằng thư viện chuẩn:

- `Message`, payload có kiểu (typed), gồm `sender`, `recipient`, `topic`, `body`.
- `Actor`, lớp trừu tượng với `receive(message, runtime)`.
- `Runtime`, vòng lặp sự kiện (event loop) dùng chung một hàng đợi, đảm nhiệm việc giao message và cô lập lỗi.
- Một demo hai actor: `ReviewerAgent` review code, `ChecklistAgent` chạy checklist; hai actor trao đổi message với nhau cho đến khi đạt được đồng thuận.

Chạy thử:

```
python3 code/main.py
```

Trace hiển thị quá trình giao message, một lỗi giả lập (simulated failure) ở một actor mà không làm sập actor còn lại, và cuối cùng hội tụ về một kết luận chung.

## Ứng dụng thực tế

- **AutoGen v0.4/v0.7** (bảo trì), ổn định cho nghiên cứu, làm prototype, và các pattern multi-agent.
- **Microsoft Agent Framework** (public preview), hướng đi tương lai, vẫn giữ tinh thần actor model nhưng trong một API được làm mới.
- **LangGraph swarm topology** (Bài học 13), pattern tương tự thông qua cơ chế handoff dùng tool chung.
- **Actor runtime tự viết** khi cần một phương thức truyền tải cụ thể (NATS, RabbitMQ, gRPC).

## Triển khai

`outputs/skill-actor-runtime.md` sinh ra một actor runtime tối giản kèm một team template (RoundRobin hoặc Selector) cho một tác vụ multi-agent cụ thể.

## Bài tập

1. Thêm một dead-letter queue: khi handler ném lỗi (raise), giữ lại message bị lỗi để con người kiểm tra sau. Trong bài toán ví dụ của bạn, DLQ bị kích hoạt thường xuyên đến mức nào?
2. Cài đặt `SelectorGroupChat`: một actor đóng vai selector chọn ai sẽ xử lý message tiếp theo dựa trên trạng thái hội thoại.
3. Thêm transport phân tán: thay hàng đợi trong cùng tiến trình bằng một server JSON-over-HTTP để các actor có thể chạy ở các tiến trình riêng biệt.
4. Gắn một OTel span cho mỗi message (hoặc một bản giả lập no-op). Phát ra `gen_ai.agent.name`, `gen_ai.operation.name` theo Bài học 23.
5. Đọc bài viết kiến trúc của AutoGen v0.4. Chuyển bài tập của bạn sang API `autogen_core` thật. Bạn đã bỏ qua điều gì mà thực tế lại quan trọng trong môi trường production?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Actor | "Agent" | Trạng thái riêng + inbox + handler; không chia sẻ vùng nhớ |
| Message | "Event" | Payload có kiểu; cách duy nhất để các actor tương tác |
| Inbox | "Mailbox" | Hàng đợi message đang chờ xử lý của từng actor |
| Runtime | "Agent host" | Vòng lặp sự kiện định tuyến message và cô lập lỗi |
| Topic | "Channel" | Tuyến publish-subscribe có tên giữa các actor |
| Fault isolation | "Let it crash" | Một actor lỗi không làm sập các actor khác |
| RoundRobinGroupChat | "Đội quay vòng cố định" | Các agent lần lượt thay phiên theo thứ tự |
| SelectorGroupChat | "Đội định tuyến theo ngữ cảnh" | Selector chọn ai đi tiếp theo |
| Magentic-One | "Đội tham chiếu" | Đội multi-agent cho web + code + file |

## Đọc thêm

- [AutoGen v0.4, Microsoft Research](https://www.microsoft.com/en-us/research/articles/autogen-v0-4-reimagining-the-foundation-of-agentic-ai-for-scale-extensibility-and-robustness/), bài viết về thiết kế lại
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview), phương án thay thế theo hướng đồ thị (graph)
- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), các span mà AutoGen phát ra mặc định
