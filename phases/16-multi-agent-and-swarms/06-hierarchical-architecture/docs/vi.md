# Kiến trúc Hierarchical và Failure Mode của nó

> Hierarchical là supervisor lồng nhau. Manager agent nằm trên sub-manager, sub-manager nằm trên worker. `Process.hierarchical` của CrewAI là phiên bản kinh điển: một `manager_llm` chủ động phân công task và validate output. Tương đương bên LangGraph là `create_supervisor(create_supervisor(...))`. Đây là pattern tự nhiên khi task thực sự có dạng sơ đồ tổ chức (org chart). Nhưng đây cũng là pattern dễ sụp đổ thành managerial looping nhất, khi manager agent phân công việc kém, hiểu sai output của cấp dưới, hoặc không đạt được đồng thuận. Sequential thường vượt trội hơn.

**Loại:** Learn + Build
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần có trước:** Phase 16 · 05 (Supervisor Pattern)
**Thời gian:** ~60 phút

## Vấn đề

Khi đã nắm được supervisor pattern, bước tiếp theo tự nhiên là "nếu bản thân các worker cũng là supervisor thì sao?" Team có sub-team; công ty có phòng ban của phòng ban. Kiến trúc hierarchical phản chiếu đúng cấu trúc đó.

Vấn đề nằm ở chỗ: LLM manager không giống human manager. Một human manager có prior ổn định về việc nhân viên của mình biết gì. Một LLM manager thì mỗi lượt lại tái suy luận (re-reason) toàn bộ sơ đồ tổ chức từ bất cứ thứ gì đang có trong context. Chỉ một chút trôi dạt (drift) nhỏ trong context đó, cả cây phân cấp sẽ phân công sai việc.

## Khái niệm

### Hình dạng

```
                 Manager
                 ┌─────┐
                 └──┬──┘
           ┌────────┴────────┐
           ▼                 ▼
       Sub-Mgr A         Sub-Mgr B
       ┌─────┐           ┌─────┐
       └──┬──┘           └──┬──┘
         ┌┴──┬──┐          ┌┴──┐
         ▼   ▼  ▼          ▼   ▼
       W1  W2  W3         W4  W5
```

Mọi node nội bộ đều lập kế hoạch, phân công, và tổng hợp (synthesize). Chỉ có lá (leaf) mới thực sự làm việc.

### Nơi nó tỏa sáng

- **Ánh xạ tổ chức rõ ràng.** Nếu task thực sự mang tính phòng ban ("legal review tài liệu, finance review tài liệu, engineering review tài liệu, sau đó tóm tắt cho ban giám đốc"), thì hierarchy là tường minh.
- **Tóm tắt cục bộ (local summarization).** Mỗi sub-manager tổng hợp output của team mình trước khi top manager nhìn thấy. Top manager chỉ thấy ba bản tóm tắt của sub-manager, chứ không phải mười lăm output của worker.

### Nơi nó vỡ

Ba failure mode mà các cuộc post-mortem năm 2026 liên tục phát hiện:

1. **Lỗi phân công task (task assignment error).** Manager đọc goal, hallucinate ra một cách phân rã (decomposition), và phân công cho sai sub-manager. Vì sub-manager cứ vậy làm theo những gì được giao, lỗi chỉ lộ ra ở bước tổng hợp trên cùng, tức là cách xa một bậc so với nơi mà con người lẽ ra đã bắt được lỗi.
2. **Hiểu sai output (output misinterpretation).** Sub-manager trả về "không thể xác minh claim X." Top manager tóm tắt lại thành "claim X chưa được xác nhận." Ý nghĩa bị trôi dạt (drift) ở từng cấp.
3. **Vòng lặp đồng thuận (consensus loop).** Hai sub-manager bất đồng; top manager yêu cầu họ dung hòa; họ lại re-delegate xuống dưới; worker chạy lại; sub-manager trả về câu trả lời hơi khác một chút; lặp lại. `Process.hierarchical` của CrewAI phòng ngừa việc này bằng giới hạn số bước (step limit), nhưng bản thân giới hạn đó giờ lại trở thành một hyperparameter.

### Câu hỏi quyết định

Sequential (pipeline tuyến tính) so với hierarchical: task của bạn có thực sự có các sub-team độc lập, hay chỉ là một luồng tuyến tính đang giả vờ là một cây phân cấp? Nếu là vế sau, hãy dùng sequential. Nếu là vế trước, hãy dùng hierarchical nhưng cần dự trù rõ ràng các quy tắc dung hòa (reconciliation rules).

### Cách CrewAI triển khai

`Process.hierarchical` đấu nối một manager LLM lên trên các crew chuyên biệt. Manager sẽ:

- nhận task ở cấp cao nhất,
- phân công subtask cho các crew,
- đánh giá output của các crew,
- quyết định chấp nhận, phân công lại (re-delegate), hay lặp lại.

Tài liệu: https://docs.crewai.com/en/introduction (tìm mục "Hierarchical Process" trong phần Core Concepts).

### Cách LangGraph triển khai

LangGraph dùng các lời gọi `create_supervisor` lồng nhau. Supervisor bên trong có graph riêng của nó; supervisor bên ngoài coi graph bên trong như một node mờ (opaque node). Cách này sạch hơn CrewAI khi debug (bạn có thể step qua từng graph riêng biệt) nhưng khó biểu đạt việc tái định hình động (dynamic reshaping) của cây phân cấp hơn.

Tham khảo: https://reference.langchain.com/python/langgraph-supervisor.

## Xây dựng nó

`code/main.py` chạy một hierarchy 3 cấp:

- top manager: chia task thành nhánh "engineering" và "legal",
- engineering sub-manager: chia thành worker "frontend" và "backend",
- legal sub-manager: một worker duy nhất.

Bản demo đối chiếu happy path (mọi người đều đồng thuận) với một **perturbed path** (đường bị nhiễu), trong đó cách phân rã của top manager gán nhãn sai "legal" thành "finance," rồi quan sát lỗi này lan truyền theo tầng, sub-manager cứ thế làm việc finance, top synthesizer báo cáo kết quả finance, còn câu hỏi legal gốc thì không bao giờ được trả lời.

Chạy nó:

```
python3 code/main.py
```

Output cho thấy cả hai path, đối chiếu song song rõ ràng giữa "cái gì được yêu cầu" và "cái gì được giao."

## Sử dụng nó

`outputs/skill-hierarchy-fitness.md` đánh giá xem một task cho trước nên dùng hierarchical, sequential, hay flat supervisor. Input: mô tả task, cấu trúc tổ chức, ngân sách dung hòa (reconciliation budget). Output: khuyến nghị pattern kèm theo các failure mode cụ thể cần đề phòng.

## Đưa vào thực tế

Nếu bạn triển khai hierarchical trong thực tế:

- **Giới hạn độ sâu cây (tree depth) tối đa là 2.** Ba cấp trở lên đã đủ để che giấu phần lớn lỗi khỏi observability.
- **Ngân sách dung hòa tường minh.** Đặt số vòng tối đa trước khi top manager buộc phải chốt quyết định. Thường là 2.
- **Provenance ở mỗi bước tổng hợp.** Bản tóm tắt của mỗi node phải trích dẫn output của những leaf nào đã tạo ra nó.
- **Cảnh báo khi decomposition trôi dạt.** Log lại cách phân rã của manager ở từng bước; diff nó với câu hỏi gốc của user. Nếu cách phân rã không còn bao phủ đủ câu hỏi, hãy bắn cảnh báo.

## Bài tập

1. Chạy `code/main.py` và so sánh happy path với perturbed path. Cần bao nhiêu cấp hand-off giữa các manager thì output ở trên cùng mới phân kỳ hoàn toàn khỏi câu hỏi của user?
2. Thêm một cấp thứ ba (top → sub → sub-sub → worker). Đo xem perturbed path tự sửa lỗi bao nhiêu lần so với việc phân kỳ hoàn toàn khi độ sâu tăng lên.
3. Triển khai một worker "canary" ở mỗi sub-manager, luôn được hỏi đúng câu hỏi gốc của user, không thay đổi. Dùng câu trả lời của canary để phát hiện decomposition drift. Manager nên phản ứng thế nào khi canary bất đồng với câu trả lời đã tổng hợp?
4. Đọc tài liệu `Process.hierarchical` của CrewAI. Xác định một guardrail cụ thể mà CrewAI áp dụng (step limit, ràng buộc `manager_llm`) và mô tả nó nhắm vào failure mode nào.
5. So sánh nested supervisor của LangGraph với hierarchical của CrewAI. Cách nào giúp phát hiện vòng lặp dung hòa (reconciliation loop) rẻ hơn?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Hierarchical | "Pattern sơ đồ tổ chức" | Supervisor chồng lên supervisor; chỉ có leaf mới thực sự làm việc. |
| Manager LLM | "Sếp" | LLM chịu trách nhiệm phân rã, phân công, và validate ở một node nội bộ. |
| Decomposition drift | "Sếp mất phương hướng" | Cách chia của top manager không còn bao phủ đủ câu hỏi gốc. |
| Reconciliation loop | "Họp hành bất tận" | Sub-manager bất đồng; top re-delegate; worker chạy lại; lặp cho đến khi hết ngân sách. |
| Depth-2 ceiling | "Đừng đi sâu quá 2 cấp" | Guardrail rút ra từ thực nghiệm: từ 3 cấp trở lên, observability sụp đổ. |
| Canary question | "Ground truth ở mọi cấp" | Một worker luôn được hỏi đúng câu hỏi gốc, không đổi, để phát hiện drift. |
| Provenance chain | "Ai nói cái gì" | Trace ngược từ mỗi bước tổng hợp về các output leaf đã tạo ra nó. |

## Đọc thêm

- [CrewAI introduction — Process.hierarchical](https://docs.crewai.com/en/introduction) — hierarchical kinh điển với một manager LLM
- [LangGraph supervisor reference](https://reference.langchain.com/python/langgraph-supervisor) — nested supervisor qua `create_supervisor`
- [Anthropic engineering — Research system](https://www.anthropic.com/engineering/multi-agent-research-system) — lý do Anthropic chủ động chọn flat supervisor thay vì hierarchical
- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — MAST taxonomy; phần về coordination failure ghi nhận hiện tượng decomposition drift
