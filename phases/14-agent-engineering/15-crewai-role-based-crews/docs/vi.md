# CrewAI: Crews Dựa Trên Vai Trò và Flows

> CrewAI là framework multi-agent dựa trên vai trò (role-based) của năm 2026. Có bốn primitive: Agent, Task, Crew, Process. Có hai hình thái cấp cao nhất: Crews (cộng tác tự chủ, dựa trên vai trò) và Flows (hướng sự kiện, tất định). Tài liệu chính thức nói thẳng: "với bất kỳ ứng dụng nào sẵn sàng cho production, hãy bắt đầu bằng một Flow."

**Loại:** Học + Thực hành
**Ngôn ngữ:** Python (thư viện chuẩn)
**Điều kiện tiên quyết:** Phase 14 · 12 (Workflow Patterns), Phase 14 · 14 (Actor Model)
**Thời gian:** ~75 phút

## Mục Tiêu Học Tập

- Gọi tên được bốn primitive của CrewAI (Agent, Task, Crew, Process) và vai trò của từng cái.
- Phân biệt được Process Sequential, Hierarchical, và Consensus (đang trong kế hoạch); chọn đúng loại cho từng workload.
- Phân biệt được Crews (tự chủ, dựa trên vai trò) với Flows (hướng sự kiện, tất định), và giải thích được khuyến nghị của tài liệu chính thức cho môi trường production.
- Kết nối tool bằng decorator `@tool` và bằng cách kế thừa `BaseTool`; suy luận được về structured output so với văn bản tự do.
- Gọi tên được bốn loại memory của CrewAI và khi nào mỗi loại thực sự đáng dùng.
- Cài đặt một crew ba agent (researcher, writer, editor) bằng thư viện chuẩn để tạo ra một bản brief.
- Nhận diện được ba failure mode của CrewAI: prompt-bloat, chi phí manager-LLM, và handoff dễ vỡ.

## Vấn Đề

Các team áp dụng framework multi-agent thường đâm vào cùng một bức tường. "Cộng tác tự chủ" nghe rất hay trong demo. Nhưng rồi một khách hàng report bug và bạn cần replay lại y hệt (deterministic replay). Hoặc phòng tài chính hỏi một lần chạy crew điều hướng bằng LLM tốn bao nhiêu tiền. Hoặc người trực on-call cần biết agent nào bị kẹt lúc 3 giờ sáng.

Các crew điều hướng bằng LLM theo kiểu tự do không trả lời được câu nào trong số đó một cách rõ ràng. Các DAG thuần thì trả lời được hết, nhưng lại đánh mất hình thái khám phá (exploratory) mà một agent brainstorming cần có.

Cách chia của CrewAI thẳng thắn thừa nhận sự đánh đổi này. Crews dành cho công việc cộng tác, dựa trên vai trò, mang tính khám phá. Flows dành cho production hướng sự kiện, do code làm chủ, có thể audit. Cùng một framework, hai hình thái, chọn theo từng bề mặt sử dụng (surface).

## Khái Niệm

### Bốn primitive

Bề mặt của CrewAI khá nhỏ gọn. Nhớ được phần này thì phần còn lại chỉ là cấu hình.

- **Agent.** `role + goal + backstory + tools + (tuỳ chọn) llm`. Backstory (bối cảnh nhân vật) là phần cốt lõi, có tác động thực sự. Nó định hình giọng điệu, khả năng phán đoán, và thời điểm agent dừng lại. Tools là các hàm mà agent có thể gọi (nói kỹ hơn ở phần dưới).
- **Task.** `description + expected_output + agent + (tuỳ chọn) context + (tuỳ chọn) output_pydantic`. Đây là một đơn vị công việc có thể tái sử dụng. `expected_output` chính là hợp đồng (contract). `context` liệt kê các task phía trước mà output của chúng sẽ được truyền vào. `output_pydantic` ép output phải theo một cấu trúc nhất định.
- **Crew.** Là container. Sở hữu danh sách `agents`, danh sách `tasks`, `process`, và các cấu hình tuỳ chọn `memory` + `verbose` + `manager_llm`.
- **Process.** Chiến lược thực thi. Gồm Sequential, Hierarchical, Consensus (đang trong kế hoạch). Quyết định hình thái của lần chạy.

Các agent không nhìn thấy nhau trực tiếp. Task tham chiếu tới agent. Crew sắp xếp trình tự các task. Process quyết định ai được chọn task tiếp theo. Đó là toàn bộ mô hình tư duy cần nắm.

> **Đã kiểm chứng với** CrewAI 0.86 (2026-05). Các phiên bản mới hơn có thể đổi tên hoặc gộp các loại process lại; hãy kiểm tra [tài liệu CrewAI Processes](https://docs.crewai.com/concepts/processes) trước khi dựa vào một hình thái cụ thể nào đó.

### Sequential so với Hierarchical so với Consensus

- **Sequential.** Các task chạy theo đúng thứ tự khai báo. Output của task N được truyền vào làm `context` cho task N+1. Chi phí thấp nhất. Dự đoán được nhiều nhất. Dùng khi thứ tự là cố định.
- **Hierarchical.** Một Agent manager (một lệnh gọi LLM riêng) điều hướng giữa các specialist. CrewAI sinh ra manager này từ cấu hình `manager_llm` của bạn hoặc từ giá trị mặc định. Manager chọn task tiếp theo mỗi vòng và có thể từ chối hoặc điều hướng lại. Dùng khi bạn có từ bốn specialist trở lên và thứ tự thực sự phụ thuộc vào output trước đó.
- **Consensus.** Đang trong kế hoạch, hiện chưa được cài đặt trong public API. Tài liệu để dành tên gọi này cho một process dựa trên bỏ phiếu (voting) trong tương lai. Đừng dựa vào nó ở thời điểm hiện tại.

Hierarchical thêm một lệnh gọi LLM mỗi vòng (của manager) chồng lên mỗi lệnh gọi specialist. Chi phí token có thể tăng gấp ba lần trên một lần chạy năm bước. Chỉ trả giá cho nó khi bạn thực sự cần khả năng điều hướng.

### Crews so với Flows

Đây là cách đóng khung mà tài liệu năm 2026 mở đầu.

- **Crew.** Tính tự chủ do LLM điều khiển. Framework tự chọn hình thái lúc runtime. Phù hợp cho: nghiên cứu, brainstorming, bản nháp đầu tiên, bất cứ đâu mà con đường đi cũng là một phần của câu trả lời. Khó replay. Khó test. Chi phí thấp để prototype.
- **Flow.** Đồ thị hướng sự kiện mà bạn làm chủ. `@start` đánh dấu điểm bắt đầu. `@listen(topic)` đánh dấu một bước sẽ kích hoạt khi một bước khác phát ra topic đó. Mỗi bước là Python thuần (có thể gọi một Crew bên trong). Phù hợp cho: production. Có thể quan sát (observable). Có thể test. Tất định.

Khuyến nghị production năm 2026 của tài liệu: bắt đầu bằng một Flow. Gộp Crews vào như các lệnh gọi `Crew.kickoff()` từ bên trong các bước của Flow khi tính tự chủ đáng giá với chi phí bỏ ra. Flow cho bạn đường mòn audit (audit trail), Crew cho bạn khả năng khám phá. Kết hợp lại, đừng chỉ chọn một trong hai.

### Tích hợp tool

Có ba cách để cấp tool cho một Agent. Chọn cách đơn giản nhất phù hợp với nhu cầu.

1. **Decorator `@tool`.** Các hàm thuần trở thành tool. Signature chính là schema; docstring là mô tả mà LLM sẽ thấy. Tốt nhất cho các helper dùng một lần.

   ```python
   from crewai.tools import tool

   @tool("Search the web")
   def search(query: str) -> str:
       """Return top results for the query."""
       return run_search(query)
   ```

2. **Kế thừa `BaseTool`.** Tool dựa trên class, có args schema tường minh, hỗ trợ async, có retry. Dùng khi tool có trạng thái (một client, một cache) hoặc cần args có cấu trúc.

   ```python
   from crewai.tools import BaseTool
   from pydantic import BaseModel

   class SearchArgs(BaseModel):
       query: str
       limit: int = 10

   class SearchTool(BaseTool):
       name = "web_search"
       description = "Search the web and return top results."
       args_schema = SearchArgs

       def _run(self, query: str, limit: int = 10) -> str:
           return self.client.search(query, limit=limit)
   ```

3. **Bộ toolkit dựng sẵn.** CrewAI đi kèm các adapter chính chủ: `SerperDevTool`, `FileReadTool`, `DirectoryReadTool`, `CodeInterpreterTool`, `RagTool`, `WebsiteSearchTool`. Kết nối chỉ với một dòng import.

Structured output dùng Pydantic. Truyền `output_pydantic=MyModel` vào Task. CrewAI sẽ kiểm tra (validate) phản hồi của LLM theo model đó và hoặc ép kiểu (coerce) hoặc thử lại (retry). Kết hợp cách này với một chuỗi `expected_output` chặt chẽ. Output dạng văn bản tự do là ổn cho bản nháp; output có cấu trúc mới là thứ mà các Flow phía sau có thể tiêu thụ được.

### Các loại memory

CrewAI đi kèm sẵn bốn loại memory. Chúng có thể kết hợp với nhau: một Crew có thể bật cả bốn cùng lúc.

> **Đã kiểm chứng với** CrewAI 0.86 (2026-05). Các bản phát hành gần đây định tuyến mọi thứ qua một hệ thống `Memory` hợp nhất, bọc quanh bốn kho lưu trữ này. Mô hình khái niệm bên dưới vẫn đúng, nhưng bề mặt class công khai có thể thu gọn thành một điểm truy cập `Memory` duy nhất trong các phiên bản mới hơn; hãy kiểm tra [tài liệu memory của CrewAI](https://docs.crewai.com/concepts/memory) để biết API hiện hành.

- **Short-term (ngắn hạn).** Buffer hội thoại trong một lần chạy duy nhất. Bị xoá khi kết thúc.
- **Long-term (dài hạn).** Được lưu trữ qua nhiều lần chạy. Lưu trong một vector DB (mặc định là Chroma, có thể thay thế). Được truy xuất theo độ tương đồng với task hiện tại.
- **Entity (theo thực thể).** Các sự kiện gắn với từng thực thể. Ví dụ "Khách hàng X đang dùng gói enterprise." Được truy xuất theo key là entity, không phải theo độ tương đồng. Tồn tại qua nhiều lần chạy.
- **Contextual (theo ngữ cảnh).** Truy xuất tại thời điểm lắp ráp (assembly-time). Kéo memory liên quan đúng vào lúc Agent cần đến, không nạp sẵn trước.

Bật trên Crew bằng `memory=True` hoặc cấu hình theo từng loại. Được hỗ trợ bởi một nhà cung cấp embedding mà bạn cấu hình (mặc định là OpenAI, có thể đổi sang local). Memory là một trong những nơi CrewAI thực sự chứng minh giá trị của mình so với các framework mỏng hơn; LangGraph thuần đòi hỏi bạn phải tự kết nối từng loại này.

### Khi nào CrewAI phù hợp

- Ba đến sáu agent với vai trò được đặt tên rõ ràng và một workflow mang tính cộng tác. Soạn thảo, review, lập kế hoạch, brainstorming.
- Điều hướng mà khả năng phán đoán của LLM về bước tiếp theo chính là một phần giá trị (Hierarchical).
- Bất cứ đâu mà cả team thấy dễ chịu hơn khi đọc `role + goal + backstory` thay vì đọc một định nghĩa đồ thị.

### Khi nào CrewAI không phù hợp

- Các DAG tất định với thứ tự nghiêm ngặt. Dùng LangGraph (Bài 13). Hình thái đồ thị mới là abstraction đúng; cách đóng khung theo vai trò của CrewAI chỉ tạo ma sát.
- Ngân sách độ trễ dưới một giây. Hierarchical thêm các round trip. Ngay cả Sequential cũng phải tuần tự hoá các prompt bao gồm backstory và output trước đó.
- Vòng lặp một agent duy nhất. Bỏ qua framework; một agent loop (Bài 1) cộng với một tool registry là gọn hơn nhiều.

Bài 17 (Đánh Đổi Giữa Các Agent Framework) trình bày điều này dưới dạng ma trận. Tóm lại: CrewAI nằm ở góc "cộng tác dựa trên vai trò".

### Hình dạng dependency

Độc lập với LangChain. Python 3.10 đến 3.13. Dùng `uv`. Số lượng star: xem [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI) (snapshot tại thời điểm 2026-05). Tích hợp AWS Bedrock đã được tài liệu hoá; các benchmark từ nhà cung cấp báo cáo tốc độ tăng đáng kể so với LangGraph trên các workload QA, nhưng phương pháp luận (dataset, phần cứng, chỉ số đánh giá) không được công bố, nên hãy coi các con số từ nhà cung cấp framework chỉ mang tính tham khảo định hướng.

### Những chỗ pattern này dễ đi sai

- **Prompt-bloat từ backstory.** Một backstory 2000 từ cho mỗi agent, cộng với một crew năm agent, sẽ đốt hết ngân sách context trước cả lệnh gọi tool đầu tiên. Giữ backstory dưới 200 từ. Tái sử dụng các cụm từ giữa các agent; đừng lặp lại phong cách công ty đến năm lần.
- **Chi phí token của manager-LLM.** Process Hierarchical thêm một lệnh gọi LLM của manager trước mỗi lệnh gọi specialist. Trên một crew năm task, đó là sáu lệnh gọi LLM thay vì năm, và lệnh gọi của manager mang theo toàn bộ danh sách task cộng với output trước đó. Chuyển sang Sequential trừ khi việc điều hướng thực sự phụ thuộc vào output.
- **Handoff dễ vỡ.** `expected_output` của task N là "một outline". Task N+1 đọc nó như `context` và cố gắng parse ba phần. Nhưng LLM lại tạo ra bốn phần. Agent phía sau phải ứng biến tuỳ hứng. Khắc phục bằng cách gắn `output_pydantic` cho task N để task N+1 đọc một object có kiểu, thay vì văn bản tự do.
- **Crew-làm-production.** Một Crew tự do được đưa lên production mà không có lớp bọc Flow. Độ biến thiên của output cao; không thể replay; người trực on-call không thể so sánh một lần chạy tệ với một lần chạy tốt. Hãy bọc nó bằng một Flow.

## Thực Hành

`code/main.py` cài đặt phiên bản dùng thư viện chuẩn cho cả hai hình thái, cộng với một crew ba agent.

Hình dạng:

- Các dataclass `Agent`, `Task` khớp với bề mặt của CrewAI.
- `SequentialCrew.kickoff(inputs)` chạy các task theo thứ tự khai báo, xâu chuỗi output làm `context`.
- `HierarchicalCrew.kickoff(topic)` thêm một Agent manager chọn specialist tiếp theo mỗi vòng, dừng lại khi thấy "done".
- `Flow` với decorator `@start` và `@listen(topic)`, một event loop nhỏ, và một trace.
- Decorator `tool(name)` phản chiếu hình dạng `@tool` của CrewAI.
- `Memory` với các kho `short_term`, `long_term`, `entity`; độ tương đồng được mô phỏng (mocked) bằng numpy.
- Các phản hồi LLM giả (mock) là các chuỗi cứng, được key theo role cộng với tiền tố input. Không có mạng. Tất định.

Demo cụ thể: crew researcher, writer, editor tạo ra một bản brief về "agent engineering 2026". Researcher kéo về các nguồn (giả lập). Writer viết bản nháp. Editor chỉnh sửa gọn lại. Cùng một crew đó chạy qua một Flow để minh hoạ hình thái tất định.

Chạy nó:

```bash
python3 code/main.py
```

Trace bao gồm: crew sequential xâu chuỗi output qua `context`, crew hierarchical với các lựa chọn của manager (researcher, writer, editor, rồi đến "done"), flow chạy cùng ba bước đó với các topic tường minh (`researched`, `drafted`, `edited`), các lệnh gọi tool được định tuyến qua `@tool`, và long-term memory tồn tại qua hai lần kickoff.

Trace của Crew mang tính linh động; về nguyên tắc manager có thể sắp xếp lại thứ tự. Trace của Flow là cố định. Sự lựa chọn đó chính là bài học ở đây.

## Áp Dụng

- **CrewAI Flow** cho production. Kể cả khi Flow chỉ có một bước duy nhất gọi `Crew.kickoff()`. Flow cho bạn ranh giới audit.
- **CrewAI Crew (Sequential)** cho công việc cộng tác có thứ tự rõ ràng, đặc biệt là bản nháp đầu tiên và các vòng review.
- **CrewAI Crew (Hierarchical)** khi việc điều hướng phụ thuộc vào output và bạn có từ bốn specialist trở lên.
- **LangGraph** (Bài 13) cho các máy trạng thái tường minh, resume bền vững, thứ tự nghiêm ngặt.
- **AutoGen v0.4** (Bài 14) cho concurrency theo actor model và cô lập lỗi.
- **OpenAI Agents SDK** (Bài 16) cho các sản phẩm ưu tiên OpenAI với handoff và guardrail.
- **Claude Agent SDK** (Bài 17) cho các sản phẩm ưu tiên Claude với subagent và session store.

## Sản Phẩm Bàn Giao

`outputs/skill-crew-or-flow.md` chọn giữa Crew và Flow cho một task, rồi dựng khung phần cài đặt tối thiểu. Từ chối cứng (hard reject) với: Crew không có backstory, Flow không có topic tường minh, Hierarchical với dưới ba specialist.

## Cạm Bẫy

- **Backstory chỉ là gia vị.** Nó thực sự định hình output. Hãy test ba biến thể cho mỗi agent; độ biến thiên là có thật. Chọn một, rồi giữ cố định.
- **Bỏ qua `expected_output`.** Không có hợp đồng cho mỗi task, các task phía sau sẽ nhận bất cứ thứ gì LLM tạo ra. Crew vẫn chạy được; nhưng audit sẽ thất bại.
- **Memory luôn bật.** Long-term ghi ở mỗi lần chạy. Vector DB phình to. Việc truy xuất trở nên nhiễu. Hãy giới hạn phạm vi ghi vào các task mà sự kiện đó thực sự cần tồn tại lâu dài.
- **Prompt của manager trôi dạt.** Prompt của manager trong Hierarchical là ngầm định (implicit). Nếu việc điều hướng trở nên kỳ lạ, hãy bật verbose mode để xuất ra và đọc.
- **Tác dụng phụ của tool trong Crews.** Một Crew có thể gọi một tool nhiều lần hơn dự kiến. Các thao tác POST, DELETE, thanh toán nên nằm trong một bước của Flow, không bao giờ nằm trong một tool của Crew.

## Bài Tập

1. Chuyển crew Sequential thành một Flow. Đếm số điểm chạm mà tại đó độ biến thiên giảm xuống. Ghi chú lại chỗ nào độ dễ đọc bị giảm đi.
2. Thêm entity memory vào crew: các sự kiện về một khách hàng tồn tại qua nhiều lần kickoff. Kiểm chứng rằng việc truy xuất kéo đúng entity.
3. Cài đặt một process Hierarchical trong đó manager từ chối điều hướng tới editor cho đến khi output của writer có ít nhất ba đoạn văn. Trace lại quá trình thử lại.
4. Kết nối một class kế thừa `BaseTool` cho một web search (giả lập). So sánh hình dạng trace với phiên bản dùng decorator `@tool`.
5. Thêm `output_pydantic=Brief` vào task của editor, trong đó `Brief` có `title`, `summary`, `sections`. Cho task của writer tạo ra JSON sai định dạng một lần; kiểm chứng hành vi retry của CrewAI trong trace.
6. Đọc phần giới thiệu tài liệu của CrewAI. Chuyển bản thu nhỏ (toy) sang API `crewai` thật. Phiên bản thư viện chuẩn đã bỏ qua những đảm bảo (guarantee) nào?
7. Kết nối AgentOps hoặc Langfuse (Bài 24) vào một lần chạy thật. Bạn đã bỏ lỡ những trace nào trong phiên bản thư viện chuẩn?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Agent | "Nhân vật (persona)" | Vai trò + mục tiêu + bối cảnh nhân vật + tool |
| Task | "Đơn vị công việc" | Mô tả + output kỳ vọng + người thực hiện + output có cấu trúc (tuỳ chọn) |
| Crew | "Đội agent" | Container chứa Agent + Task + Process |
| Process | "Chiến lược thực thi" | Sequential / Hierarchical / Consensus (đang trong kế hoạch) |
| Flow | "Workflow tất định" | Hướng sự kiện, do code làm chủ, có thể test |
| Backstory | "Prompt nhân vật" | Yếu tố định hình giọng điệu và khả năng phán đoán của Agent |
| `@tool` | "Tool dạng hàm" | Decorator biến một hàm thành tool mà Agent có thể gọi |
| `BaseTool` | "Tool dạng class" | Tool dựa trên class với args schema, retry, hỗ trợ async |
| Entity memory | "Sự kiện theo thực thể" | Memory giới hạn phạm vi theo khách hàng / tài khoản / issue |
| Long-term memory | "Memory xuyên lần chạy" | Memory dựa trên vector, tồn tại qua nhiều lần kickoff |
| Contextual memory | "Truy xuất tức thời" | Memory được kéo về đúng thời điểm Agent cần đến |
| Manager LLM | "Agent điều hướng" | LLM phụ trong process Hierarchical, chọn task tiếp theo |
| `expected_output` | "Hợp đồng của task" | Chuỗi cho biết Agent (và audit) nên trả về theo cấu trúc nào |

## Đọc Thêm

- [Giới thiệu tài liệu CrewAI](https://docs.crewai.com/en/introduction): các khái niệm và lộ trình production được khuyến nghị
- [Hướng dẫn CrewAI Flows](https://docs.crewai.com/en/concepts/flows): hình thái hướng sự kiện, `@start`, `@listen`
- [Tài liệu tham khảo tool của CrewAI](https://docs.crewai.com/en/concepts/tools): `@tool`, `BaseTool`, các toolkit dựng sẵn
- [Memory của CrewAI](https://docs.crewai.com/en/concepts/memory): short-term, long-term, entity, contextual
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents): khi nào multi-agent hữu ích và khi nào không
- [Tổng quan LangGraph](https://docs.langchain.com/oss/python/langgraph/overview): giải pháp thay thế theo hướng máy trạng thái
