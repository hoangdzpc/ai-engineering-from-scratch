# Reflexion: Verbal Reinforcement Learning

> RL dựa trên gradient cần hàng ngàn lần thử và một cụm GPU chỉ để sửa một failure mode. Reflexion (Shinn et al., NeurIPS 2023) làm điều đó bằng ngôn ngữ tự nhiên: sau mỗi lần trial thất bại, agent viết ra một reflection, lưu vào episodic memory, và điều kiện hóa trial tiếp theo dựa trên memory đó. Đây chính là pattern đứng sau sleep-time compute của Letta, cơ chế học từ CLAUDE.md của Claude Code, và learn-rule của pro-workflow.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 01 (Agent Loop), Phase 14 · 02 (ReWOO)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Nêu tên ba thành phần của Reflexion (Actor, Evaluator, Self-Reflector) và vai trò của episodic memory.
- Triển khai một Reflexion loop bằng stdlib với binary evaluator, reflection buffer, và các lần re-attempt hoàn toàn mới.
- Chọn giữa các nguồn feedback dạng scalar, heuristic, và self-evaluated cho một task cụ thể.
- Giải thích tại sao verbal reinforcement bắt được những lỗi mà RL dựa trên gradient cần hàng ngàn lần thử mới sửa được.

## Vấn đề

Một agent thất bại ở một task. Trong RL truyền thống, bạn sẽ phải chạy thêm hàng ngàn trial, tính gradient, cập nhật weight. Tốn kém, chậm, và hầu hết agent trong production không có ngân sách training cho mỗi lần thất bại.

Reflexion (Shinn et al., arXiv:2303.11366) đặt ra một câu hỏi khác: nếu agent chỉ đơn giản là suy nghĩ về lý do tại sao nó thất bại rồi thử lại với suy nghĩ đó nằm trong prompt thì sao? Không cập nhật weight. Không gradient. Chỉ là ngôn ngữ tự nhiên được lưu lại giữa các trial.

Kết quả: trên ALFWorld nó vượt qua ReAct và các baseline không fine-tune khác. Trên HotpotQA nó cải thiện so với ReAct. Trên code generation (HumanEval/MBPP) nó đạt state of the art tại thời điểm đó. Tất cả mà không cần một bước gradient nào.

## Khái niệm

### Ba thành phần

```
Actor         : sinh ra một trajectory (ReAct-style loop)
Evaluator     : chấm điểm trajectory — binary, heuristic, hoặc self-eval
Self-Reflector: viết một reflection bằng ngôn ngữ tự nhiên về thất bại đó
```

Cộng thêm một cấu trúc dữ liệu:

```
Episodic memory: danh sách các reflection trước đó, được prepend vào prompt của trial tiếp theo
```

Một trial chạy Actor. Evaluator chấm điểm nó. Nếu điểm thấp, Self-Reflector sinh ra một reflection ("Tôi chọn sai tool vì tôi đọc nhầm câu hỏi là hỏi về X trong khi nó hỏi về Y"). Reflection đó được đưa vào episodic memory. Trial tiếp theo bắt đầu hoàn toàn mới nhưng sẽ nhìn thấy reflection này.

### Ba loại evaluator

1. **Scalar** — một tín hiệu binary từ bên ngoài. ALFWorld thành công hoặc thất bại. Test của HumanEval pass hoặc fail. Đơn giản nhất, tín hiệu mạnh nhất.
2. **Heuristic** — các dấu hiệu thất bại được định nghĩa trước. "Nếu agent thực hiện cùng một action hai lần liên tiếp, đánh dấu là bị kẹt (stuck)." "Nếu trajectory vượt quá 50 bước, đánh dấu là không hiệu quả."
3. **Self-evaluated** — LLM tự chấm điểm trajectory của chính nó. Cần dùng khi không có ground truth. Tín hiệu yếu hơn; kết hợp tốt với tool-grounded verification (Bài 05, CRITIC).

Cách làm mặc định năm 2026 là kết hợp cả ba: dùng scalar khi có thể, self-eval khi không có, và heuristics như một lớp bảo vệ an toàn.

### Vì sao pattern này áp dụng được rộng rãi

Reflexion không hẳn là một thuật toán mới mà giống một pattern được đặt tên hơn. Gần như mọi agent "tự chữa lành" (self-healing) trong production đều chạy một biến thể nào đó của nó:

- Sleep-time compute của Letta (Bài 08): một agent riêng biệt suy ngẫm lại các cuộc hội thoại trước đó và ghi vào memory blocks.
- Pattern `CLAUDE.md` / "save memory" của Claude Code: các reflection được ghi lại như những bài học (learnings), rồi prepend vào các phiên làm việc sau này.
- Lệnh `/learn-rule` của pro-workflow: các điều chỉnh được ghi lại thành các rule tường minh.
- Reflection node của LangGraph: một node chấm điểm output và điều hướng sang refine nếu cần.

Tất cả đều xuất phát từ cùng một insight: ngôn ngữ tự nhiên là một phương tiện đủ giàu thông tin để mang theo "những gì tôi học được từ thất bại" giữa các lần chạy.

### Khi nào nó hiệu quả và khi nào không

Reflexion hiệu quả khi:

- Có một tín hiệu thất bại rõ ràng (test fail, tool error, câu trả lời sai).
- Nhóm task có thể lặp lại được (cùng một loại câu hỏi có thể được hỏi lại).
- Reflection còn dư địa để cải thiện trajectory (đủ ngân sách hành động, action budget).

Reflexion không giúp ích khi:

- Agent đã thành công ngay từ lần thử đầu tiên.
- Thất bại đến từ bên ngoài (mạng down, tool bị hỏng), reflection kiểu "mạng bị down" không giúp ích gì cho những lần chạy sau.
- Reflection biến thành mê tín, tức là lưu lại một câu chuyện về một lần chạy lỗi ngẫu nhiên, chỉ xảy ra một lần.

Cạm bẫy năm 2026: memory rot (ký ức mục nát). Các reflection tích tụ dần; một số trở nên lỗi thời hoặc sai; các lần chạy lại chậm dần khi episodic buffer phình to. Cách giảm thiểu: nén định kỳ (Bài 06, compaction), đặt TTL cho reflection, hoặc dùng một agent dọn dẹp riêng chạy vào lúc rảnh (sleep-time cleanup agent, như Letta).

```figure
react-trace
```

## Xây dựng nó

`code/main.py` triển khai Reflexion trên một câu đố (puzzle) đơn giản: tạo ra một list gồm 3 phần tử có tổng bằng một target cho trước. Actor sinh ra các list ứng viên; Evaluator kiểm tra tổng; Self-Reflector viết ra một dòng mô tả điều gì đã sai. Reflection đó được đưa vào episodic memory cho trial tiếp theo.

Các thành phần:

- `Actor` — một policy được viết sẵn (scripted), cải thiện dần khi nhìn thấy các reflection.
- `Evaluator.binary()` — pass/fail dựa trên tổng target.
- `SelfReflector` — sinh ra một chẩn đoán ngắn gọn (một dòng) về thất bại.
- `EpisodicMemory` — một danh sách có giới hạn (bounded) với cơ chế TTL.

Chạy nó:

```
python3 code/main.py
```

Trace cho thấy ba trial. Trial 1 thất bại, một reflection được lưu lại, trial 2 nhìn thấy reflection này và cải thiện nhưng vẫn thất bại, trial 3 thành công. So sánh với một lần chạy baseline (không có reflection), nó cứ giậm chân tại chỗ với đáp án của trial 1.

## Áp dụng nó

LangGraph cung cấp sẵn reflection dưới dạng một node pattern. Lệnh `/memory` của Claude Code và `/learn-rule` của pro-workflow đưa episodic buffer ra ngoài thành một file markdown. Sleep-time compute của Letta chạy Self-Reflector vào lúc rảnh (downtime) để agent chính vẫn giữ được độ trễ (latency) thấp. OpenAI Agents SDK không cung cấp sẵn Reflexion; bạn phải tự xây dựng nó bằng một Guardrail tùy chỉnh để loại bỏ các trajectory theo điểm số, cùng với một `Session` bộ nhớ tồn tại xuyên suốt các lần chạy.

## Đóng gói nó

`outputs/skill-reflexion-buffer.md` tạo và duy trì một episodic buffer với khả năng ghi nhận reflection, TTL, và loại bỏ trùng lặp (deduplication). Cho một nhóm task và một thất bại cụ thể, nó sinh ra một reflection thực sự hữu ích cho trial tiếp theo (chứ không phải một câu chung chung kiểu "hãy cẩn thận hơn").

## Bài tập

1. Chuyển từ binary evaluator sang scalar evaluator trả về một chỉ số khoảng cách (khoảng cách so với target). Nó có hội tụ nhanh hơn không?
2. Thêm TTL là 10 trial cho các reflection. Các reflection cũ có gây hại hay giúp ích sau mốc đó không?
3. Triển khai heuristic evaluator: đánh dấu trial là bị kẹt (stuck) nếu cùng một action lặp lại. Điều này tương tác với Self-Reflector như thế nào?
4. Chạy Reflexion với một Actor mang tính đối kháng (adversarial), phớt lờ các reflection. Cần thiết kế prompt reflection tối thiểu ở mức nào để buộc Actor phải chú ý đến chúng?
5. Đọc Mục 4 của paper Reflexion về AlfWorld. Tái hiện lại về mặt khái niệm mức cải thiện 130% tỷ lệ thành công: điểm khác biệt then chốt so với ReAct nguyên bản là gì?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Reflexion | "Tự sửa lỗi (self-correction)" | Shinn et al. 2023, gồm Actor, Evaluator, Self-Reflector cộng với episodic memory |
| Verbal reinforcement | "Học mà không cần gradient" | Reflection bằng ngôn ngữ tự nhiên được prepend vào prompt của trial tiếp theo |
| Episodic memory | "Reflection theo từng task" | Buffer có giới hạn chứa các reflection trước đó cho một nhóm task |
| Scalar evaluator | "Tín hiệu thành công dạng binary" | Pass/fail hoặc điểm số dạng numeric từ ground truth |
| Heuristic evaluator | "Bộ phát hiện dựa trên pattern" | Các dấu hiệu thất bại được định nghĩa trước (ví dụ: vòng lặp bị kẹt, quá nhiều bước) |
| Self-evaluator | "LLM tự làm giám khảo cho trace của chính nó" | Phương án dự phòng với tín hiệu yếu hơn khi không có ground truth, kết hợp với tool-grounded verification |
| Memory rot | "Reflection lỗi thời" | Episodic buffer bị lấp đầy bởi các entry đã lỗi thời; khắc phục bằng compaction/TTL |
| Sleep-time reflection | "Tự phản tư bất đồng bộ (async self-reflection)" | Chạy Self-Reflector ngoài hot path để agent chính vẫn nhanh |

## Đọc thêm

- [Shinn et al., Reflexion: Language Agents with Verbal Reinforcement Learning (arXiv:2303.11366)](https://arxiv.org/abs/2303.11366), paper gốc chính thức
- [Letta, Sleep-time Compute](https://www.letta.com/blog/sleep-time-compute), reflection bất đồng bộ trong production
- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), quản lý episodic buffer như một phần của context
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview), pattern reflection node
