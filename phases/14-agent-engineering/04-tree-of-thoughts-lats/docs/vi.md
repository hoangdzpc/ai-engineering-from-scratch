# Tree of Thoughts and LATS: Deliberate Search

> Một trajectory chain-of-thought đơn lẻ không có chỗ để quay lui (backtrack). ToT (Yao et al., 2023) biến reasoning thành một cây (tree) với self-evaluation ở từng node. LATS (Zhou et al., 2024) hợp nhất ToT với ReAct và Reflexion dưới khung Monte Carlo Tree Search. Game of 24 tăng từ 4% (CoT) lên 74% (ToT); LATS đạt 92.7% pass@1 trên HumanEval.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần trước:** Phase 14 · 01 (Agent Loop), Phase 14 · 03 (Reflexion)
**Thời lượng:** ~75 phút

## Learning Objectives

- Coi reasoning như một bài toán search: node là các "thought", cạnh (edge) là các "expansion", value là "mức độ hứa hẹn" (how promising).
- Cài đặt một ToT-style BFS tree search bằng stdlib, có self-evaluation scoring.
- Mở rộng thành một toy LATS MCTS loop với select / expand / simulate / backpropagate.
- Quyết định khi nào search đáng giá với chi phí nhân token tăng thêm (Game of 24, sinh code) và khi nào một trajectory đơn lẻ là đủ (Q&A đơn giản).

## The Problem

Chain-of-thought là một bước đi tuyến tính (linear walk). Nếu bước đầu tiên sai, mọi bước tiếp theo đều dựa trên một tiền đề (premise) sai. Trên Game of 24 (dùng bốn chữ số với + − × ÷ để tạo ra 24), GPT-4 chạy CoT chỉ đạt 4% accuracy. Model chọn sai subexpression ngay từ đầu và không thể phục hồi.

Điều mà reasoning thực sự cần là khả năng đề xuất nhiều candidate, đánh giá chúng, chọn ra những candidate hứa hẹn nhất, và quay lui (backtrack) khi gặp ngõ cụt (dead end). Đó chính là search. Tree of Thoughts và LATS là hai cách hình thức hóa (formulation) kinh điển cho ý tưởng này.

## The Concept

### Tree of Thoughts (Yao et al., NeurIPS 2023)

Mỗi node là một bước trung gian mạch lạc (coherent), gọi là "một thought". Mỗi node có thể mở rộng (expand) thành K thought con. LLM tự đánh giá (self-evaluate) từng node bằng một scoring prompt. Search khám phá cây theo BFS, DFS, hoặc beam.

```
                     (root: "find 24 from 4 6 4 1")
                    /               |            \
           ("6 - 4 = 2")    ("4 + 1 = 5")    ("4 * 6 = 24")  <- Score: HIGH
              /   \              |                  |
          ...    ...          ...                finish
```

Self-evaluation là phần chịu tải chính (load-bearing) của toàn bộ phương pháp. Bài báo trình bày ba biến thể: phân loại `sure / likely / impossible`, điểm số dạng `1..10`, và vote giữa các candidate. Cả ba cách đều vượt trội hẳn CoT trên Game of 24 (4% -> 74% với GPT-4).

### LATS (Zhou et al., ICML 2024)

LATS hợp nhất ToT, ReAct, và Reflexion dưới khung MCTS. LLM đóng ba vai trò:

- **Policy**: đề xuất các action tiếp theo có thể (ReAct-style).
- **Value function**: chấm điểm một trajectory chưa hoàn chỉnh (partial) (kiểu self-eval của ToT).
- **Self-reflector**: khi thất bại, viết ra một reflection bằng ngôn ngữ tự nhiên (kiểu Reflexion) và dùng nó để "gieo lại" (reseed) cho các rollout sau.

Feedback từ môi trường (observation) được trộn vào value function, để search được dẫn dắt bởi kết quả tool thực tế, chứ không chỉ dựa trên ý kiến của model. Kết quả tại thời điểm bài báo công bố: HumanEval pass@1 đạt 92.7% với GPT-4 (SOTA), WebShop trung bình đạt 75.9 với GPT-3.5 (gần tiệm cận fine-tuning dựa trên gradient).

### MCTS, minimally

Bốn giai đoạn (phase) trong mỗi iteration:

1. **Select**, đi từ root đến một leaf bằng UCT (upper confidence bound for trees).
2. **Expand**, sinh ra K child thông qua policy.
3. **Simulate**, rollout từ một child bằng policy, chấm điểm leaf bằng value function (hoặc environment reward).
4. **Backpropagate**, cập nhật visit count và value estimate ngược lên theo đường đi (path).

Công thức UCT: `Q(s, a) + c * sqrt(ln N(s) / N(s, a))`. Số hạng đầu là exploitation; số hạng sau là exploration. Điều chỉnh `c` tùy theo task.

### The cost reality

Search làm bùng nổ số lượng token. ToT trên Game of 24 dùng gấp 100-1000 lần số token so với CoT. LATS cũng tương tự. Đây không phải thứ miễn phí; chỉ nên dùng search cho:

- Các task mà một trajectory đơn lẻ rõ ràng là không đủ (Game of 24, code phức tạp).
- Các task mà wall-clock (thời gian thực chạy) không quan trọng bằng độ chính xác (correctness).
- Các task có một value function rẻ và đáng tin cậy (unit test cho code, target tường minh cho toán học).

Nếu task của bạn chỉ có một đáp án đúng duy nhất và evaluator lại nhiễu (noisy), search thường làm mọi thứ tệ hơn, vì nó sẽ tìm ra một đáp án sai nhưng "được chấm điểm cao".

### 2026 positioning

Phần lớn agent chạy trong production không dùng LATS. Chúng chạy ReAct kèm verification dựa trên tool (tool-grounded) (CRITIC, Lesson 05). Search chỉ xuất hiện ở các ngách chuyên biệt:

- Coding agent dùng test làm value function (kiểu HumanEval).
- Deep-research agent khám phá nhiều query path khác nhau.
- Workflow nặng về planning bên trong các LangGraph subgraph.

AlphaEvolve (Lesson 11) là ví dụ cực đoan của năm 2025: evolutionary search trên code, với fitness có thể kiểm tra bằng máy (machine-checkable), mang lại những cải tiến ở tầm frontier (lần cải tiến đầu tiên cho phép nhân ma trận 4x4 trong 56 năm).

## Build It

`code/main.py` cài đặt:

- Một ToT BFS thu nhỏ trên một task cách điệu hóa "chọn phép toán số học" (pick arithmetic ops).
- Một toy LATS MCTS loop trên cùng task đó (Select / Expand / Simulate / Backpropagate) với UCT selection.
- Một value function kết hợp một điểm số symbolic và một điểm số self-eval.

Chạy nó:

```
python3 code/main.py
```

Trace cho thấy ToT mở rộng ba candidate mỗi node theo BFS, so với LATS hội tụ (converge) về rollout tốt nhất thông qua MCTS. Số lượng token được in ra cho cả hai.

## Use It

LangGraph cung cấp sẵn kiểu khám phá (exploration) theo ToT dưới dạng các subgraph pattern; bài blog của team LangChain về LATS (tháng 5/2024) là tutorial tham khảo chuẩn. LlamaIndex cung cấp sẵn một agent `TreeOfThoughts`. Với phần lớn agent production năm 2026, pattern này nằm sau một gate kiểu `if task_complexity > threshold: use_search()`, xem thêm evaluator-optimizer pattern ở Lesson 05.

## Ship It

`outputs/skill-search-policy.md` chọn giữa linear ReAct, ToT, LATS, và evolutionary search dựa trên hình dạng (shape) của task, ngân sách (budget), và độ tin cậy (fidelity) của evaluator.

## Exercises

1. Chạy toy LATS với UCT c=0.1 so với c=2.0. Điều gì thay đổi trong trace?
2. Thay value function bằng một scorer nhiễu hơn (thêm random jitter). MCTS có còn tìm ra leaf tốt nhất không? Tỷ lệ signal-to-noise tối thiểu mà nó còn chịu được là bao nhiêu?
3. Cài đặt beam-search ToT (giữ lại top-k ở mỗi level) và so sánh với BFS. Cách nào tốt hơn khi ngân sách token eo hẹp?
4. Đọc mục 5.1 của bài báo LATS. Tái hiện lại số lượng trajectory trên HumanEval: cần bao nhiêu rollout để đạt được pass@1 như đã báo cáo?
5. Đọc phần thảo luận trong bài báo LATS về "khi nào LATS ít hữu ích hơn". Viết một đoạn ngắn nêu quy tắc quyết định ánh xạ từ hình dạng task sang chiến lược search.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|------------------------|
| Tree of Thoughts | "CoT có nhánh (branching)" | Yao et al., cây các thought node với self-evaluation |
| LATS | "MCTS cho LLM" | Zhou et al., hợp nhất ToT + ReAct + Reflexion dưới MCTS |
| UCT | "Upper confidence bound" | Công thức select cân bằng giữa exploitation (Q) và exploration (ln N / n) |
| Value function | "Trạng thái này tốt đến đâu" | Điểm số do LLM chấm qua prompt hoặc environment reward; nạp vào backprop |
| Policy | "Bộ đề xuất action" | Generator kiểu ReAct; sinh ra các thought/action tiếp theo có thể |
| Rollout | "Trajectory mô phỏng" | Đi từ một node đến một leaf bằng policy, chấm điểm bằng value |
| Backpropagate | "Cập nhật tổ tiên (ancestor)" | Đẩy reward của leaf ngược lên theo path, cập nhật visit count và Q |
| Search cost | "Bùng nổ token" | Gấp 100-1000 lần CoT trên Game of 24; cần tính ngân sách trước khi áp dụng |

## Further Reading

- [Yao et al., Tree of Thoughts (arXiv:2305.10601)](https://arxiv.org/abs/2305.10601), bài báo kinh điển (canonical)
- [Zhou et al., LATS (arXiv:2310.04406)](https://arxiv.org/abs/2310.04406), MCTS kết hợp feedback kiểu Reflexion
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview), các subgraph pattern cho search
- [AlphaEvolve (arXiv:2506.13131)](https://arxiv.org/abs/2506.13131), evolutionary search với evaluator lập trình được (programmatic)
