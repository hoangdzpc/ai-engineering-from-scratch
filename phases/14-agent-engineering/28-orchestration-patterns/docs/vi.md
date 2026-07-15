# Các Mẫu Điều Phối (Orchestration Patterns): Supervisor, Swarm, Hierarchical

> Bốn mẫu orchestration lặp lại xuyên suốt các framework năm 2026: supervisor-worker, swarm / peer-to-peer, hierarchical, debate. Hướng dẫn của Anthropic: "Thành công không nằm ở việc xây dựng hệ thống tinh vi nhất, mà là xây dựng đúng hệ thống cho nhu cầu của bạn." Hãy bắt đầu đơn giản; chỉ thêm topology khi một agent đơn cùng năm workflow pattern là chưa đủ.

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python (thư viện chuẩn)
**Yêu cầu trước:** Phase 14 · 12 (Workflow Patterns), Phase 14 · 25 (Multi-Agent Debate)
**Thời gian:** ~60 phút

## Mục Tiêu Học Tập

- Gọi tên được bốn mẫu orchestration lặp lại và biết khi nào mỗi mẫu phù hợp.
- Mô tả khuyến nghị của LangChain năm 2026: supervision dựa trên tool-call so với các thư viện supervisor.
- Giải thích nguyên tắc "xây dựng đúng hệ thống" của Anthropic và cách nó quyết định việc chọn topology.
- Triển khai cả bốn mẫu bằng stdlib, chạy trên cùng một scripted LLM.

## Vấn Đề

Nhiều đội ngũ tìm đến "multi-agent" trước khi thực sự cần đến nó. Bốn mẫu lặp lại xuyên suốt các framework; một khi bạn gọi tên được chúng, bạn có thể chọn đúng mẫu, hoặc bỏ qua topology hoàn toàn.

## Khái Niệm

### Supervisor-worker

- Một LLM định tuyến trung tâm (routing LLM) điều phối công việc đến các agent chuyên biệt.
- Quyết định: quay lại chính nó, chuyển giao (hand off) cho specialist, hoặc kết thúc.
- Các specialist không nói chuyện trực tiếp với nhau; mọi việc định tuyến đều đi qua supervisor.

Framework: LangGraph `create_supervisor`, Anthropic orchestrator-workers, CrewAI Hierarchical Process.

**Khuyến nghị của LangChain năm 2026:** nên thực hiện supervision thông qua tool call trực tiếp thay vì dùng `create_supervisor`. Cách này cho khả năng kiểm soát context engineering tinh vi hơn, bạn quyết định chính xác từng specialist sẽ thấy gì.

### Swarm / peer-to-peer

- Các agent chuyển giao trực tiếp cho nhau qua một bề mặt tool dùng chung.
- Không có bộ định tuyến trung tâm.
- Độ trễ (latency) thấp hơn supervisor (ít bước trung gian hơn).
- Khó suy luận (reason) hơn vì không có một điểm kiểm soát duy nhất.

Framework: LangGraph swarm topology, OpenAI Agents SDK handoffs (khi mọi agent đều có thể chuyển giao cho mọi agent khác).

### Hierarchical

- Các supervisor quản lý các sub-supervisor, các sub-supervisor này lại quản lý worker.
- Được triển khai dưới dạng subgraph lồng nhau (nested subgraphs) trong LangGraph; hoặc crew lồng nhau trong CrewAI.
- Mở rộng tốt cho số lượng agent lớn, đổi lại là độ phức tạp vận hành tăng lên.

Khi nào cần dùng: khi ngân sách context (context budget) của một supervisor duy nhất không đủ để chứa mô tả của tất cả các specialist.

### Debate

- Nhiều proposer chạy song song cùng vòng lặp cross-critique (phản biện chéo) lặp đi lặp lại (Bài 25).
- Không hẳn là orchestration, thiên về verification (kiểm chứng) hơn, nhưng vẫn xuất hiện như một lựa chọn topology trong các framework.

### CrewAI Crew so với Flow

CrewAI hình thức hóa hai chế độ triển khai:

- **Flow** dành cho tự động hóa dựa trên sự kiện (event-driven), có tính xác định (deterministic) (điểm khởi đầu được khuyến nghị cho production).
- **Crew** dành cho cộng tác tự chủ dựa trên vai trò (role-based).

Điều này độc lập (orthogonal) với bốn mẫu ở trên nhưng vẫn ánh xạ sang topology: Flow thường là supervisor hoặc hierarchical; Crew thường là supervisor với một LLM router.

### Hướng dẫn của Anthropic

"Thành công trong không gian LLM không nằm ở việc xây dựng hệ thống tinh vi nhất. Đó là xây dựng đúng hệ thống cho nhu cầu của bạn."

Thứ tự ra quyết định:

1. Agent đơn + workflow pattern (Bài 12), hãy bắt đầu từ đây.
2. Supervisor-worker, khi bạn có 2-4 specialist.
3. Swarm, khi độ trễ quan trọng hơn tính rõ ràng trong suy luận.
4. Hierarchical, chỉ khi ngân sách context của supervisor không còn đủ.
5. Debate, khi độ chính xác quan trọng hơn chi phí.

### Những sai lầm thường gặp với mẫu này

- **Tư duy topology-first.** "Chúng ta cần multi-agent" trước khi xác định rõ multi-agent giải quyết vấn đề gì.
- **Handoff dội qua dội lại trong swarm.** A -> B -> A -> B. Hãy dùng bộ đếm số lần chuyển giao (hop counter).
- **Hierarchy giả tạo.** Ba tầng chỉ vì "cho ra dáng enterprise", trong khi thực tế chỉ có hai đội thật sự. Hãy gộp lại (collapse).

## Xây Dựng

`code/main.py` triển khai cả bốn mẫu bằng stdlib, chạy trên một scripted LLM:

- `Supervisor`, bộ định tuyến trung tâm.
- `Swarm`, peer-to-peer với handoff trực tiếp.
- `Hierarchical`, các supervisor của supervisor.
- `Debate`, nhiều proposer song song cùng critique.

Mỗi mẫu xử lý cùng một tác vụ ba-intent (refund / bug / sales). Hình dạng trace (trace shape) sẽ khác nhau.

Chạy nó:

```
python3 code/main.py
```

Output: trace cho từng mẫu cùng số lượng op. Supervisor cho trace gọn gàng nhất; swarm ngắn nhất; hierarchical sâu nhất; debate tốn kém nhất.

## Sử Dụng

- **LangGraph** cho supervisor và hierarchical (subgraph lồng nhau).
- **OpenAI Agents SDK** cho handoffs-as-tools (dạng supervisor).
- **CrewAI Flow** cho production có tính xác định.
- **Custom** cho debate hoặc khi bạn muốn kiểm soát chính xác.

## Sản Phẩm Cần Nộp

`outputs/skill-orchestration-picker.md` chọn một topology và triển khai nó.

## Bài Tập

1. Chuyển một hệ supervisor-worker thành swarm bằng cách bỏ router đi. Cái gì hỏng? Cái gì tốt hơn?
2. Thêm bộ đếm hop vào swarm: từ chối sau 3 lần handoff. Nó có bắt được kiểu dội qua dội lại A->B->A không?
3. Xây dựng một hệ hierarchical hai tầng cho một domain có 12 specialist. Ngân sách context sẽ thất bại ở đâu nếu không lồng (nesting)?
4. Đo hiệu năng (profile) cả bốn mẫu trên một workload có hình dạng giống production. Mẫu nào thắng ở tiêu chí nào (latency, cost, accuracy, khả năng debug)?
5. Đọc bài "Building Effective Agents" của Anthropic. Ánh xạ từng flow production của bạn vào một trong bốn mẫu. Có flow nào không ánh xạ gọn gàng không?

## Thuật Ngữ Chính

| Thuật ngữ | Mọi người thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Supervisor-worker | "Router + các specialist" | LLM trung tâm điều phối đến các specialist; chúng không nói chuyện trực tiếp với nhau |
| Swarm | "Peer-to-peer" | Handoff trực tiếp qua tool dùng chung; không có router trung tâm |
| Hierarchical | "Supervisor của các supervisor" | Subgraph lồng nhau cho số lượng agent lớn |
| Debate | "Proposer + critique" | Nhiều proposer song song, cross-critique (Bài 25) |
| Tool-call-based supervision | "Supervisor không cần thư viện" | Triển khai supervisor bằng tool call trực tiếp để kiểm soát context |
| Crew | "Đội tự chủ" | Chế độ cộng tác dựa trên vai trò của CrewAI |
| Flow | "Workflow có tính xác định" | Chế độ production dựa trên sự kiện của CrewAI |

## Đọc Thêm

- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents), năm mẫu + agent so với workflow
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview), supervisor, swarm, hierarchical
- [CrewAI docs](https://docs.crewai.com/en/introduction), Crew so với Flow
- [Du et al., Society of Minds (arXiv:2305.14325)](https://arxiv.org/abs/2305.14325), mẫu debate
