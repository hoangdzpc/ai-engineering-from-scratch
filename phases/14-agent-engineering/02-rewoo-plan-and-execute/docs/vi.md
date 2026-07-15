# ReWOO và Plan-and-Execute: Tách Rời Việc Lập Kế Hoạch

> ReAct đan xen thought (suy nghĩ) và action (hành động) trong cùng một luồng. ReWOO tách chúng ra riêng biệt: lập một kế hoạch lớn ngay từ đầu, rồi mới thực thi. Kết quả là tiết kiệm token gấp 5 lần, tăng +4% độ chính xác trên HotpotQA, và bạn có thể distill (chưng cất) planner thành một model 7B. Plan-and-Execute đã tổng quát hóa ý tưởng này, còn Plan-and-Act mở rộng nó cho các tác vụ điều hướng web.

**Loại:** Build
**Ngôn ngữ:** Python (thư viện chuẩn)
**Yêu cầu trước:** Phase 14 · 01 (Agent Loop)
**Thời gian:** ~60 phút

## Mục Tiêu Học Tập

- Giải thích tại sao cách chia tách Planner / Worker / Solver của ReWOO giúp tiết kiệm token và tăng độ ổn định (robustness) so với vòng lặp đan xen của ReAct.
- Triển khai một plan DAG, một executor thực thi theo thứ tự phụ thuộc, và một solver tổng hợp kết quả từ các worker, tất cả chỉ dùng thư viện chuẩn (stdlib).
- Quyết định khi nào một tác vụ nên chạy theo kiểu plan-then-execute (lập kế hoạch rồi thực thi) thay vì ReAct đan xen, dựa theo khung "năm mẫu hình workflow" năm 2026 của Anthropic.
- Nhận biết khi nào cần dữ liệu plan tổng hợp (synthetic) của Plan-and-Act cho các tác vụ web hoặc mobile kéo dài nhiều bước.

## Vấn Đề

Vòng lặp đan xen thought-action-observation của ReAct thì đơn giản và linh hoạt, nhưng mỗi lần gọi tool phải mang theo toàn bộ ngữ cảnh trước đó, bao gồm cả mọi thought trước. Lượng token sử dụng tăng theo cấp số nhân (quadratically) theo độ sâu. Tệ hơn: khi một tool thất bại giữa chừng, model phải suy luận lại toàn bộ kế hoạch chỉ từ observation lỗi đó.

ReWOO (Xu và cộng sự, arXiv:2305.18323, tháng 5/2023) nhận ra vấn đề này và đưa ra một cách đặt cược: lập kế hoạch cho toàn bộ tác vụ ngay từ đầu, thu thập bằng chứng (evidence) song song, rồi tổng hợp câu trả lời ở cuối. Một lần gọi LLM để lập kế hoạch, N lần gọi tool để thu thập bằng chứng (có thể song song), và một lần gọi LLM để giải quyết. Đánh đổi là kém linh hoạt hơn (kế hoạch là tĩnh) để đổi lấy hiệu quả token tốt hơn nhiều và các chế độ thất bại (failure mode) rõ ràng hơn.

## Khái Niệm

### Ba vai trò

```
Planner:  user_question -> [plan_dag]
Workers:  [plan_dag]     -> [evidence]        (tool calls, possibly parallel)
Solver:   user_question, plan_dag, evidence -> final_answer
```

Planner tạo ra một DAG (đồ thị có hướng không chu trình). Mỗi node đặt tên cho một tool, các tham số của nó, và nó phụ thuộc vào những node nào trước đó (thông qua các tham chiếu như `#E1`, `#E2`). Worker thực thi các node theo thứ tự topo (topological order). Solver ghép mọi thứ lại với nhau.

### Tại sao tiết kiệm gấp 5 lần token

ReAct làm độ dài prompt tăng tuyến tính theo số bước. Ở bước 10, prompt chứa thought 1 cộng action 1 cộng observation 1 cộng thought 2 cộng action 2 cộng observation 2, và cứ thế tiếp tục. Mỗi bước trung gian còn lặp lại luôn cả prompt gốc ban đầu.

ReWOO chỉ tốn một prompt planner (lớn), N prompt worker nhỏ (mỗi prompt chỉ chứa lệnh gọi tool, không có chuỗi lặp lại), và một prompt solver. Trên HotpotQA, bài báo đo được mức tiết kiệm khoảng 5 lần số token trong khi độ chính xác tăng thêm 4 điểm phần trăm tuyệt đối.

### Tại sao nó ổn định hơn

Nếu worker số 3 thất bại trong ReAct, vòng lặp phải suy luận thoát khỏi lỗi ngay giữa dòng xử lý. Trong ReWOO, worker 3 chỉ trả về một chuỗi lỗi (error string); solver nhìn thấy lỗi đó trong ngữ cảnh cùng với kế hoạch gốc và có thể xử lý một cách nhẹ nhàng (degrade gracefully). Việc khoanh vùng lỗi (failure localization) diễn ra theo từng node, chứ không theo từng bước.

### Chưng cất Planner (Planner distillation)

Kết quả thứ hai của bài báo: vì planner không nhìn thấy observation, bạn có thể fine-tune một model 7B trên các output của planner được sinh ra từ một teacher model 175B. Model nhỏ đảm nhận việc lập kế hoạch; model lớn không cần thiết ở giai đoạn inference. Cách làm này giờ đã trở thành chuẩn mực, nhiều agent sản xuất năm 2026 dùng một planner nhỏ kết hợp với một executor lớn, hoặc ngược lại.

### Plan-and-Execute (LangChain, 2023)

Bài viết tháng 8/2023 của đội LangChain đã tổng quát hóa ReWOO thành một mẫu hình có tên riêng: Plan-and-Execute. Planner lập kế hoạch trước, sinh ra một danh sách các bước (step list), executor thực thi từng bước, và một replanner tùy chọn có thể điều chỉnh lại kế hoạch sau khi quan sát kết quả. Cách này gần với ReAct hơn ReWOO (vì replanner đưa observation quay trở lại vào quá trình lập kế hoạch), nhưng vẫn giữ được lợi ích tiết kiệm token.

### Plan-and-Act (Erdogan và cộng sự, arXiv:2503.09572, ICML 2025)

Plan-and-Act mở rộng mẫu hình này cho các agent web và mobile hoạt động dài hạn (long-horizon). Đóng góp cốt lõi là dữ liệu plan tổng hợp (synthetic plan data): một bộ sinh quỹ đạo (trajectory) có gán nhãn tạo ra dữ liệu huấn luyện trong đó kế hoạch được thể hiện tường minh. Dữ liệu này được dùng để fine-tune các model planner có thể duy trì hoạt động qua 30-50 bước trên các tác vụ kiểu WebArena, nơi mà một quỹ đạo ReAct đơn lẻ sẽ mất tính mạch lạc.

### Khi nào nên chọn mẫu hình nào

| Mẫu hình | Khi nào dùng |
|---------|------|
| ReAct | Tác vụ ngắn, môi trường chưa biết trước, cần xử lý ngoại lệ theo kiểu phản ứng (reactive) |
| ReWOO | Tác vụ có cấu trúc rõ ràng với tool đã biết trước, nhạy cảm về token, bằng chứng có thể song song hóa |
| Plan-and-Execute | Giống ReWOO nhưng có lập lại kế hoạch (replanning) sau khi thực thi một phần |
| Plan-and-Act | Hoạt động dài hạn (>30 bước), web/mobile/computer-use |
| Tree of Thoughts | Khi việc tìm kiếm (search) đáng để trả giá (Lesson 04) |

Hướng dẫn tháng 12/2024 của Anthropic: hãy bắt đầu với cách đơn giản nhất. Nếu tác vụ chỉ là một lần gọi tool cộng với một bản tóm tắt, đừng xây dựng ReWOO làm gì. Nếu tác vụ là một nhiệm vụ nghiên cứu 40 bước, đừng chỉ dùng ReAct đơn thuần.

## Thực Hành

`code/main.py` triển khai một phiên bản ReWOO thu nhỏ (toy):

- `Planner`, một chính sách được viết kịch bản sẵn (scripted policy) tạo ra một plan DAG từ một prompt.
- `Worker`, điều phối lệnh gọi tool của mỗi node thông qua registry.
- `Solver`, thành phần tổng hợp được viết kịch bản sẵn, đọc evidence và tạo ra câu trả lời cuối cùng.
- Giải quyết phụ thuộc (dependency resolution), các tham chiếu như `#E1` được thay thế bằng output của worker trước đó.

Bản demo trả lời câu hỏi "Dân số của thủ đô nước Pháp là bao nhiêu, làm tròn đến triệu?" bằng một kế hoạch hai bước: (1) tra cứu tên thủ đô, (2) tra cứu dân số, rồi giải quyết.

Chạy nó:

```
python3 code/main.py
```

Trace hiển thị toàn bộ kế hoạch trước, sau đó là kết quả của các worker, rồi đến phần tổng hợp của solver. So sánh số lượng token (chúng ta in ra một con số ước tính theo số ký tự) với một lượt chạy kiểu ReAct đan xen, ReWOO sẽ thắng thế với dạng tác vụ có cấu trúc như thế này.

## Ứng Dụng Thực Tế

LangGraph cung cấp Plan-and-Execute như một công thức có sẵn (`create_react_agent` cho ReAct, các graph tùy chỉnh cho plan-execute). Flows của CrewAI mã hóa trực tiếp mẫu hình này: bạn định nghĩa các task trước, và Flow DAG sẽ thực thi chúng. Cách tiếp cận dữ liệu tổng hợp của Plan-and-Act phần lớn vẫn còn nằm ở mức nghiên cứu, nhưng mẫu hình runtime (plan DAG tường minh) đã được đưa vào sản xuất thông qua LangGraph và CrewAI Flows.

## Sản Phẩm

`outputs/skill-rewoo-planner.md` sinh ra một plan DAG kiểu ReWOO từ một yêu cầu của người dùng, dựa trên một danh mục tool cho trước. Nó xác thực kế hoạch (không có chu trình, mọi tham chiếu đều được giải quyết, mọi tool đều tồn tại) trước khi bàn giao cho một executor.

## Bài Tập

1. Song song hóa việc thực thi worker cho các plan node độc lập. Điều này mang lại lợi ích gì trên một DAG 6 node có 2 nhóm song song?
2. Thêm một replanner node được kích hoạt khi có bất kỳ worker nào trả về lỗi. Thay đổi nhỏ nhất nào biến ReWOO thành Plan-and-Execute?
3. Thay `Planner` bằng một model nhỏ (cỡ 7B) và giữ `Solver` trên một model frontier. So sánh chất lượng đầu cuối, chỗ nào cách chia tách này thất bại?
4. Đọc Phần 4 của bài báo ReWOO về chưng cất planner. Tái hiện lại về mặt khái niệm kết quả 175B -> 7B: bạn cần dữ liệu huấn luyện nào, và làm sao để chấm điểm chất lượng của kế hoạch?
5. Chuyển bản thu nhỏ (toy) sang hình dạng quỹ đạo của Plan-and-Act: kế hoạch là một chuỗi tuần tự, không phải một DAG. Những đánh đổi nào sẽ thay đổi?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| ReWOO | "Reasoning without observations" (suy luận không cần observation) | Lập kế hoạch, rồi thu thập bằng chứng song song, rồi giải quyết, không có observation nào trong prompt lập kế hoạch |
| Plan-and-Execute | "Mẫu hình plan-execute của LangChain" | ReWOO cộng thêm một replanner node tùy chọn sau khi thực thi |
| Plan-and-Act | "Plan-execute được mở rộng quy mô" | Chia tách planner/executor tường minh cùng dữ liệu huấn luyện plan tổng hợp cho các tác vụ dài hạn |
| Evidence reference (tham chiếu bằng chứng) | "#E1, #E2, ..." | Placeholder ở plan-node được thay thế bằng output của worker trước đó tại thời điểm dispatch |
| Planner distillation (chưng cất planner) | "Planner nhỏ, executor lớn" | Fine-tune một model nhỏ trên các trace của planner sinh ra từ một teacher model lớn |
| Token efficiency (hiệu quả token) | "Ít lượt gọi qua lại hơn" | Tiết kiệm gấp 5 lần token trên HotpotQA so với ReAct trong bài báo |
| DAG executor | "Bộ điều phối theo topo" | Thực thi các plan node theo thứ tự phụ thuộc, song song ở mỗi tầng |

## Đọc Thêm

- [Xu và cộng sự, ReWOO: Decoupling Reasoning from Observations (arXiv:2305.18323)](https://arxiv.org/abs/2305.18323), bài báo gốc chuẩn mực
- [Erdogan và cộng sự, Plan-and-Act (arXiv:2503.09572)](https://arxiv.org/abs/2503.09572), phiên bản planner-executor mở rộng quy mô với plan tổng hợp
- [LangGraph Plan-and-Execute tutorial](https://docs.langchain.com/oss/python/langgraph/overview), công thức của framework
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents), chọn mẫu hình đơn giản nhất có hiệu quả
