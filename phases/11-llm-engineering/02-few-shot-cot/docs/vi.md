# Few-Shot, Chain-of-Thought, Tree-of-Thought

> Bảo model phải làm gì là prompting. Chỉ cho nó cách suy nghĩ là engineering. Khoảng cách giữa 78% và 91% accuracy trên cùng một model, cùng task, cùng data không đến từ một model tốt hơn. Nó đến từ một chiến lược reasoning tốt hơn.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Lesson 11.01 (Prompt Engineering)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Triển khai few-shot prompting bằng cách chọn và định dạng các ví dụ minh họa (example demonstrations) giúp tối đa hóa độ chính xác của task
- Áp dụng chain-of-thought (CoT) reasoning để cải thiện độ chính xác trên các bài toán nhiều bước như bài toán đố (math word problems)
- Xây dựng một prompt tree-of-thought khám phá nhiều đường reasoning khác nhau và chọn ra đường tốt nhất
- Đo lường mức cải thiện độ chính xác từ zero-shot so với few-shot so với CoT trên một benchmark chuẩn

## Vấn đề

Bạn xây dựng một ứng dụng gia sư toán học. Prompt của bạn ghi: "Solve this word problem." GPT-5 làm đúng 94% thời gian trên GSM8K, benchmark toán tiểu học chuẩn. Bạn nghĩ mình đã đạt đỉnh rồi. Không đâu, chain-of-thought vẫn cộng thêm 3-4 điểm.

Thêm năm chữ -- "Let's think step by step" -- và độ chính xác nhảy lên 91%. Thêm vài ví dụ đã giải sẵn (worked examples) và nó đạt tới 95%. Vẫn cùng model. Cùng temperature. Cùng chi phí API. Khác biệt duy nhất là bạn đã đưa cho model một tờ giấy nháp.

Đây không phải một mẹo vặt (hack). Đây là cách reasoning vận hành. Con người không giải các bài toán nhiều bước trong một bước nhảy tư duy duy nhất. Transformer cũng vậy. Khi bạn buộc model sinh ra các token trung gian, những token đó trở thành một phần context cho token tiếp theo. Mỗi bước reasoning nuôi dưỡng bước tiếp theo. Model thực sự tính toán từng bước để đi đến câu trả lời.

Nhưng "think step by step" chỉ mới là khởi đầu, không phải điểm kết. Điều gì sẽ xảy ra nếu bạn lấy mẫu (sample) năm đường reasoning khác nhau rồi bỏ phiếu theo đa số? Điều gì sẽ xảy ra nếu bạn để model khám phá một cây các khả năng, đánh giá và cắt tỉa (prune) các nhánh? Điều gì sẽ xảy ra nếu bạn đan xen reasoning với việc dùng tool? Đây không phải là giả thuyết. Đây là những kỹ thuật đã được công bố với mức cải thiện đã được đo lường, và bạn sẽ xây dựng tất cả chúng trong bài học này.

## Khái niệm

### Zero-Shot so với Few-Shot: Khi nào ví dụ thắng hướng dẫn

Zero-shot prompting đưa cho model một task và không gì khác. Few-shot prompting đưa cho nó các ví dụ trước.

Wei et al. (2022) đã đo lường điều này trên 8 benchmark. Với các task đơn giản như phân loại cảm xúc (sentiment classification), zero-shot và few-shot có hiệu năng chênh nhau chỉ trong khoảng 2%. Với các task phức tạp như số học nhiều bước và symbolic reasoning, few-shot cải thiện độ chính xác thêm 10-25%.

Trực giác ở đây: ví dụ là các hướng dẫn đã được nén lại. Thay vì mô tả định dạng đầu ra, bạn cho model thấy nó. Thay vì giải thích quá trình reasoning, bạn minh họa nó. Model pattern-match trên các ví dụ đáng tin cậy hơn so với việc nó diễn giải các hướng dẫn trừu tượng.

```mermaid
graph TD
    subgraph Comparison["Zero-Shot vs Few-Shot"]
        direction LR
        Z["Zero-Shot\n'Classify this review'\nModel guesses format\n78% on GSM8K"]
        F["Few-Shot\n'Here are 3 examples...\nNow classify this review'\nModel matches pattern\n85% on GSM8K"]
    end

    Z ~~~ F

    style Z fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#51cf66,color:#fff
```

**Khi nào few-shot thắng:** các task nhạy cảm với định dạng (format-sensitive), classification, structured extraction, thuật ngữ chuyên ngành (domain-specific jargon), bất kỳ task nào mà model cần khớp một pattern cụ thể.

**Khi nào zero-shot thắng:** các câu hỏi thực tế đơn giản, các task sáng tạo mà ví dụ sẽ giới hạn tính sáng tạo, các task mà việc tìm ví dụ tốt khó hơn việc viết hướng dẫn tốt.

### Chọn ví dụ: Tương đồng thắng ngẫu nhiên

Không phải mọi ví dụ đều bình đẳng. Việc chọn các ví dụ tương đồng với input mục tiêu vượt trội hơn so với chọn ngẫu nhiên từ 5-15% trên các task classification (Liu et al., 2022). Ba nguyên tắc:

1. **Semantic similarity (tương đồng ngữ nghĩa)**: chọn các ví dụ gần nhất với input trong không gian embedding
2. **Label diversity (đa dạng nhãn)**: bao phủ tất cả các danh mục đầu ra trong các ví dụ của bạn
3. **Difficulty matching (khớp độ khó)**: khớp mức độ phức tạp của bài toán mục tiêu

Số lượng ví dụ tối ưu cho hầu hết các task là 3-5. Dưới 3, model không có đủ tín hiệu để trích xuất pattern. Trên 5, bạn gặp hiện tượng lợi ích giảm dần (diminishing returns) và lãng phí token trong context window. Với classification có nhiều nhãn, hãy dùng một ví dụ cho mỗi nhãn.

### Chain-of-Thought: Đưa cho model giấy nháp

Chain-of-Thought (CoT) prompting được giới thiệu bởi Wei et al. (2022) tại Google Brain. Ý tưởng đơn giản: thay vì chỉ yêu cầu model đưa ra câu trả lời, hãy yêu cầu nó trình bày các bước reasoning trước.

```mermaid
graph LR
    subgraph Standard["Standard Prompting"]
        Q1["Q: Roger has 5 balls.\nHe buys 2 cans of 3.\nHow many balls?"] --> A1["A: 11"]
    end

    subgraph CoT["Chain-of-Thought Prompting"]
        Q2["Q: Roger has 5 balls.\nHe buys 2 cans of 3.\nHow many balls?"] --> R2["Roger starts with 5.\n2 cans of 3 = 6.\n5 + 6 = 11."] --> A2["A: 11"]
    end

    style Q1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style A1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style Q2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style R2 fill:#1a1a2e,stroke:#ffa500,color:#fff
    style A2 fill:#1a1a2e,stroke:#51cf66,color:#fff
```

Tại sao điều này lại hiệu quả xét về mặt cơ chế? Mỗi token mà transformer sinh ra trở thành context cho token tiếp theo. Không có CoT, model phải nén toàn bộ reasoning vào hidden state của một lượt forward pass duy nhất. Với CoT, model đưa các phép tính trung gian ra ngoài dưới dạng token. Mỗi token reasoning kéo dài độ sâu tính toán hiệu dụng (effective computation depth).

**Benchmark GSM8K (toán tiểu học, 8.5K bài toán):**

| Model | Zero-Shot | Zero-Shot CoT | Few-Shot CoT |
|-------|-----------|---------------|--------------|
| GPT-4o | 78% | 91% | 95% |
| GPT-5 | 94% | 97% | 98% |
| o4-mini (reasoning) | 97% | — | — |
| Claude Opus 4.7 | 93% | 97% | 98% |
| Gemini 3 Pro | 92% | 96% | 98% |
| Llama 4 70B | 80% | 89% | 94% |
| DeepSeek-V3.1 | 89% | 94% | 96% |

**Lưu ý về reasoning model.** Các model như dòng o-series của OpenAI (o3, o4-mini) và DeepSeek-R1 chạy chain-of-thought nội bộ trước khi phát ra câu trả lời. Việc thêm "Let's think step by step" vào một reasoning model là thừa và đôi khi phản tác dụng, vì chúng đã tự làm điều đó rồi.

Hai biến thể của CoT:

**Zero-shot CoT**: thêm "Let's think step by step" vào prompt. Không cần ví dụ. Kojima et al. (2022) đã chỉ ra rằng chỉ một câu này đã cải thiện độ chính xác trên các task số học, commonsense, và symbolic reasoning.

**Few-shot CoT**: cung cấp các ví dụ có bao gồm các bước reasoning. Hiệu quả hơn zero-shot CoT vì model nhìn thấy đúng định dạng reasoning mà bạn mong muốn.

**Khi nào CoT gây hại**: khi cần nhớ lại sự kiện đơn giản ("Thủ đô của Pháp là gì?"), classification một bước, các task mà tốc độ quan trọng hơn độ chính xác. CoT thêm 50-200 token overhead reasoning trên mỗi query. Với các task throughput cao, độ phức tạp thấp, đó là chi phí lãng phí.

### Self-Consistency: Lấy mẫu nhiều lần, bỏ phiếu một lần

Wang et al. (2023) giới thiệu self-consistency. Cái nhìn sâu sắc ở đây: một đường CoT duy nhất có thể chứa lỗi reasoning. Nhưng nếu bạn lấy mẫu N đường reasoning độc lập (dùng temperature > 0) và bỏ phiếu theo đa số cho câu trả lời cuối cùng, các lỗi sẽ triệt tiêu lẫn nhau.

```mermaid
graph TD
    P["Problem: 'A store has 48 apples.\nThey sell 1/3 on Monday\nand 1/4 of the rest on Tuesday.\nHow many are left?'"]

    P --> Path1["Path 1: 48 - 16 = 32\n32 - 8 = 24\nAnswer: 24"]
    P --> Path2["Path 2: 1/3 of 48 = 16\nRemaining: 32\n1/4 of 32 = 8\n32 - 8 = 24\nAnswer: 24"]
    P --> Path3["Path 3: 48/3 = 16 sold\n48 - 16 = 32\n32/4 = 8 sold\n32 - 8 = 24\nAnswer: 24"]
    P --> Path4["Path 4: Sell 1/3: 48 - 12 = 36\nSell 1/4: 36 - 9 = 27\nAnswer: 27"]
    P --> Path5["Path 5: Monday: 48 * 2/3 = 32\nTuesday: 32 * 3/4 = 24\nAnswer: 24"]

    Path1 --> V["Majority Vote\n24: 4 votes\n27: 1 vote\nFinal: 24"]
    Path2 --> V
    Path3 --> V
    Path4 --> V
    Path5 --> V

    style P fill:#1a1a2e,stroke:#ffa500,color:#fff
    style Path1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Path2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Path3 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Path4 fill:#1a1a2e,stroke:#e94560,color:#fff
    style Path5 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style V fill:#1a1a2e,stroke:#51cf66,color:#fff
```

Self-consistency đã cải thiện độ chính xác GSM8K từ 56.5% (single CoT) lên 74.4% với N=40 trong các thí nghiệm gốc trên PaLM 540B. Trên GPT-5, mức cải thiện là nhỏ (97% lên 98%) vì độ chính xác cơ sở đã bão hòa. Kỹ thuật này tỏa sáng nhất trên các model có độ chính xác CoT cơ sở trong khoảng 60-85% -- điểm ngọt (sweet spot) nơi các lỗi single-path xảy ra thường xuyên nhưng không mang tính hệ thống. Với các reasoning model (dòng o-series, R1), self-consistency đã bị chồng lấp (subsumed) bởi cơ chế lấy mẫu nội bộ tích hợp sẵn.

Đánh đổi ở đây: N mẫu nghĩa là chi phí API và độ trễ tăng gấp N lần. Trong thực tế, N=5 nắm bắt được phần lớn lợi ích. N=3 là mức tối thiểu để có một cuộc bỏ phiếu có ý nghĩa. N > 10 mang lại lợi ích giảm dần với hầu hết các task.

### Tree-of-Thought: Khám phá phân nhánh

Yao et al. (2023) giới thiệu Tree-of-Thought (ToT). Trong khi CoT đi theo một đường reasoning tuyến tính duy nhất, ToT khám phá nhiều nhánh và đánh giá xem nhánh nào hứa hẹn nhất trước khi tiếp tục.

```mermaid
graph TD
    Root["Problem"] --> B1["Thought 1a"]
    Root --> B2["Thought 1b"]
    Root --> B3["Thought 1c"]

    B1 --> E1["Eval: 0.8"]
    B2 --> E2["Eval: 0.3"]
    B3 --> E3["Eval: 0.9"]

    E1 -->|Continue| B1a["Thought 2a"]
    E1 -->|Continue| B1b["Thought 2b"]
    E3 -->|Continue| B3a["Thought 2a"]
    E3 -->|Continue| B3b["Thought 2b"]

    E2 -->|Prune| X["X"]

    B1a --> E4["Eval: 0.7"]
    B3a --> E5["Eval: 0.95"]

    E5 -->|Best path| Final["Solution"]

    style Root fill:#1a1a2e,stroke:#ffa500,color:#fff
    style E2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style X fill:#1a1a2e,stroke:#e94560,color:#fff
    style E5 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Final fill:#1a1a2e,stroke:#51cf66,color:#fff
    style B1 fill:#1a1a2e,stroke:#808080,color:#fff
    style B2 fill:#1a1a2e,stroke:#808080,color:#fff
    style B3 fill:#1a1a2e,stroke:#808080,color:#fff
    style B1a fill:#1a1a2e,stroke:#808080,color:#fff
    style B1b fill:#1a1a2e,stroke:#808080,color:#fff
    style B3a fill:#1a1a2e,stroke:#808080,color:#fff
    style B3b fill:#1a1a2e,stroke:#808080,color:#fff
    style E1 fill:#1a1a2e,stroke:#808080,color:#fff
    style E3 fill:#1a1a2e,stroke:#808080,color:#fff
    style E4 fill:#1a1a2e,stroke:#808080,color:#fff
```

ToT có ba thành phần:

1. **Thought generation (sinh ý tưởng)**: sinh ra nhiều bước tiếp theo (candidate next-steps) khác nhau
2. **State evaluation (đánh giá trạng thái)**: chấm điểm mỗi ứng viên (có thể dùng chính LLM làm evaluator)
3. **Search algorithm (thuật toán tìm kiếm)**: BFS hoặc DFS trên cây, cắt tỉa (pruning) các nhánh điểm thấp

Trên task Game of 24 (kết hợp 4 con số bằng phép toán số học để ra 24), GPT-4 với standard prompting giải được 7.3% số bài toán. Với CoT, con số là 4.0% (CoT thực ra gây hại ở đây vì không gian tìm kiếm quá rộng). Với ToT, con số là 74%.

ToT tốn kém. Mỗi node trong cây đòi hỏi một lệnh gọi LLM. Một cây với branching factor là 3 và độ sâu là 3 cần tới 39 lệnh gọi LLM. Chỉ nên dùng nó cho các bài toán mà không gian tìm kiếm lớn nhưng có thể đánh giá được, ví dụ như lập kế hoạch (planning), giải đố (puzzle solving), giải quyết vấn đề sáng tạo có ràng buộc.

### ReAct: Vừa nghĩ vừa làm

Yao et al. (2022) kết hợp các dấu vết reasoning (reasoning traces) với hành động (actions). Model luân phiên giữa việc nghĩ (sinh ra reasoning) và hành động (gọi tool, tìm kiếm, tính toán).

```mermaid
graph LR
    Q["Question:\nWhat is the\npopulation of the\ncountry where\nthe Eiffel Tower\nis located?"]
    T1["Thought: I need to\nfind which country\nhas the Eiffel Tower"]
    A1["Action: search\n'Eiffel Tower location'"]
    O1["Observation:\nParis, France"]
    T2["Thought: Now I need\nFrance's population"]
    A2["Action: search\n'France population 2024'"]
    O2["Observation:\n68.4 million"]
    T3["Thought: I have\nthe answer"]
    F["Answer:\n68.4 million"]

    Q --> T1 --> A1 --> O1 --> T2 --> A2 --> O2 --> T3 --> F

    style Q fill:#1a1a2e,stroke:#ffa500,color:#fff
    style T1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style A1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O1 fill:#1a1a2e,stroke:#808080,color:#fff
    style T2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style A2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O2 fill:#1a1a2e,stroke:#808080,color:#fff
    style T3 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style F fill:#1a1a2e,stroke:#51cf66,color:#fff
```

ReAct vượt trội hơn CoT thuần túy trên các task đòi hỏi nhiều kiến thức (knowledge-intensive) vì nó có thể neo (ground) reasoning của mình vào dữ liệu thực. Trên HotpotQA (multi-hop question answering), ReAct với GPT-4 đạt 35.1% exact match so với 29.4% của CoT thuần túy. Sức mạnh thực sự nằm ở chỗ các lỗi reasoning được sửa nhờ các observation, model có thể cập nhật kế hoạch của mình giữa chừng thực thi.

ReAct là nền tảng của các AI agent hiện đại. Mọi agent framework (LangChain, CrewAI, AutoGen) đều triển khai một biến thể nào đó của vòng lặp Thought-Action-Observation. Bạn sẽ xây dựng các agent hoàn chỉnh ở Phase 14. Bài học này chỉ đề cập đến pattern prompting.

### Structured Prompting: XML Tag, Delimiter, Header

Khi prompt trở nên phức tạp hơn, cấu trúc (structure) giúp ngăn model nhầm lẫn giữa các phần. Ba cách tiếp cận:

**XML tag** (hiệu quả nhất với Claude, ổn định ở mọi nơi):
```
<context>
You are reviewing a pull request.
The codebase uses TypeScript and React.
</context>

<task>
Review the following diff for bugs, security issues, and style violations.
</task>

<diff>
{diff_content}
</diff>

<output_format>
List each issue with: file, line, severity (critical/warning/info), description.
</output_format>
```

**Markdown header** (phổ quát):
```
## Role
Senior security engineer at a fintech company.

## Task
Analyze this API endpoint for vulnerabilities.

## Input
{api_code}

## Rules
- Focus on OWASP Top 10
- Rate each finding: critical, high, medium, low
- Include remediation steps
```

**Delimiter** (tối giản nhưng hiệu quả):
```
---INPUT---
{user_text}
---END INPUT---

---INSTRUCTIONS---
Summarize the above in 3 bullet points.
---END INSTRUCTIONS---
```

### Prompt Chaining: Phân rã tuần tự

Một số task quá phức tạp cho một prompt duy nhất. Prompt chaining chia nhỏ chúng thành các bước, trong đó đầu ra của một prompt trở thành đầu vào của prompt tiếp theo.

```mermaid
graph LR
    I["Raw Input"] --> P1["Prompt 1:\nExtract\nkey facts"]
    P1 --> O1["Facts"]
    O1 --> P2["Prompt 2:\nAnalyze\nfacts"]
    P2 --> O2["Analysis"]
    O2 --> P3["Prompt 3:\nGenerate\nrecommendation"]
    P3 --> F["Final Output"]

    style I fill:#1a1a2e,stroke:#808080,color:#fff
    style P1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O1 fill:#1a1a2e,stroke:#ffa500,color:#fff
    style P2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O2 fill:#1a1a2e,stroke:#ffa500,color:#fff
    style P3 fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#51cf66,color:#fff
```

Chaining thắng single-prompt vì ba lý do:

1. **Mỗi bước đơn giản hơn**: model xử lý một task tập trung duy nhất thay vì phải xử lý mọi thứ cùng lúc
2. **Đầu ra trung gian có thể kiểm tra được**: bạn có thể validate và sửa lỗi giữa các bước
3. **Các bước khác nhau có thể dùng model khác nhau**: dùng một model rẻ cho việc trích xuất, một model đắt hơn cho việc reasoning

### So sánh hiệu năng

| Kỹ thuật | Phù hợp nhất cho | Độ chính xác GSM8K (GPT-5) | Số lệnh gọi API | Token Overhead | Độ phức tạp |
|-----------|----------|------------------------|-----------|----------------|------------|
| Zero-Shot | Task đơn giản | 94% | 1 | Không có | Tầm thường |
| Few-Shot | Khớp định dạng | 96% | 1 | 200-500 token | Thấp |
| Zero-Shot CoT | Tăng nhanh khả năng reasoning | 97% | 1 | 50-200 token | Tầm thường |
| Few-Shot CoT | Độ chính xác tối đa cho một lệnh gọi | 98% | 1 | 300-600 token | Thấp |
| Self-Consistency (N=5) | Reasoning có mức độ rủi ro cao | 98.5% | 5 | Gấp 5 lần chi phí token | Trung bình |
| Reasoning model (o4-mini) | Thay thế trực tiếp cho CoT | 97% | 1 | ẩn (gấp 2-10 lần nội bộ) | Tầm thường |
| Tree-of-Thought | Bài toán tìm kiếm/lập kế hoạch | N/A (74% trên Game of 24) | 10-40+ | Gấp 10-40 lần chi phí token | Cao |
| ReAct | Reasoning neo vào kiến thức | N/A (35.1% trên HotpotQA) | 3-10+ | Biến thiên | Cao |
| Prompt Chaining | Task nhiều bước phức tạp | 96% (pipeline) | 2-5 | Gấp 2-5 lần chi phí token | Trung bình |

Kỹ thuật phù hợp phụ thuộc vào ba yếu tố: yêu cầu độ chính xác, ngân sách độ trễ, và mức độ chấp nhận chi phí. Với hầu hết các hệ thống production, few-shot CoT kèm cơ chế dự phòng (fallback) self-consistency với 3 mẫu bao phủ 90% các trường hợp sử dụng.

## Thực hành xây dựng

Chúng ta sẽ xây dựng một bộ giải bài toán (math problem solver) kết hợp few-shot prompting, chain-of-thought reasoning, và self-consistency voting thành một pipeline duy nhất. Sau đó chúng ta sẽ thêm tree-of-thought cho các bài toán khó.

Toàn bộ phần triển khai nằm trong `code/advanced_prompting.py`. Dưới đây là các thành phần chính.

### Bước 1: Kho ví dụ Few-Shot

Thành phần đầu tiên quản lý các ví dụ few-shot và chọn ra những ví dụ liên quan nhất cho một bài toán cho trước.

```python
GSM8K_EXAMPLES = [
    {
        "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells every egg at the farmers' market for $2. How much does she make every day at the farmers' market?",
        "reasoning": "Janet's ducks lay 16 eggs per day. She eats 3 and bakes 4, using 3 + 4 = 7 eggs. So she has 16 - 7 = 9 eggs left. She sells each for $2, so she makes 9 * 2 = $18 per day.",
        "answer": "18"
    },
    ...
]
```

Mỗi ví dụ có ba phần: câu hỏi, chuỗi reasoning, và câu trả lời cuối cùng. Chuỗi reasoning chính là thứ biến một ví dụ few-shot thông thường thành một ví dụ few-shot CoT.

### Bước 2: Bộ xây dựng Prompt Chain-of-Thought

Bộ xây dựng prompt (prompt builder) ghép một system message, các ví dụ few-shot kèm chuỗi reasoning, và câu hỏi mục tiêu thành một prompt duy nhất.

```python
def build_cot_prompt(question, examples, num_examples=3):
    system = (
        "You are a math problem solver. "
        "For each problem, show your step-by-step reasoning, "
        "then give the final numerical answer on the last line "
        "in the format: 'The answer is [number]'."
    )

    example_text = ""
    for ex in examples[:num_examples]:
        example_text += f"Q: {ex['question']}\n"
        example_text += f"A: {ex['reasoning']} The answer is {ex['answer']}.\n\n"

    user = f"{example_text}Q: {question}\nA:"
    return system, user
```

Ràng buộc định dạng ("The answer is [number]") mang tính then chốt. Nếu không có nó, self-consistency sẽ không thể trích xuất và so sánh các câu trả lời giữa các mẫu.

### Bước 3: Bỏ phiếu Self-Consistency

Lấy mẫu N đường reasoning và chọn câu trả lời theo đa số.

```python
def self_consistency_solve(question, examples, client, model, n_samples=5):
    system, user = build_cot_prompt(question, examples)

    answers = []
    reasonings = []
    for _ in range(n_samples):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            temperature=0.7
        )
        text = response.choices[0].message.content
        reasonings.append(text)
        answer = extract_answer(text)
        if answer is not None:
            answers.append(answer)

    vote_counts = Counter(answers)
    best_answer = vote_counts.most_common(1)[0][0] if vote_counts else None
    confidence = vote_counts[best_answer] / len(answers) if best_answer else 0

    return best_answer, confidence, reasonings, vote_counts
```

Temperature 0.7 rất quan trọng. Ở temperature 0.0, cả N mẫu sẽ giống hệt nhau, làm mất đi mục đích của kỹ thuật này. Bạn cần đủ tính ngẫu nhiên để có các đường reasoning đa dạng, nhưng không quá nhiều đến mức model sinh ra những thứ vô nghĩa.

### Bước 4: Bộ giải Tree-of-Thought

Với các bài toán mà reasoning tuyến tính thất bại, ToT khám phá nhiều cách tiếp cận và đánh giá xem hướng nào hứa hẹn nhất.

```python
def tree_of_thought_solve(question, client, model, breadth=3, depth=3):
    thoughts = generate_initial_thoughts(question, client, model, breadth)
    scored = [(t, evaluate_thought(t, question, client, model)) for t in thoughts]
    scored.sort(key=lambda x: x[1], reverse=True)

    for current_depth in range(1, depth):
        next_thoughts = []
        for thought, score in scored[:2]:
            extensions = extend_thought(thought, question, client, model, breadth)
            for ext in extensions:
                ext_score = evaluate_thought(ext, question, client, model)
                next_thoughts.append((ext, ext_score))
        scored = sorted(next_thoughts, key=lambda x: x[1], reverse=True)

    best_thought = scored[0][0] if scored else ""
    return extract_answer(best_thought), best_thought
```

Bản thân bộ đánh giá (evaluator) cũng là một lệnh gọi LLM. Bạn hỏi model: "Trên thang điểm từ 0.0 đến 1.0, đường reasoning này hứa hẹn đến mức nào cho việc giải bài toán?" Đây chính là điểm mấu chốt của ToT, model tự đánh giá các lời giải một phần của chính nó.

### Bước 5: Pipeline hoàn chỉnh

Pipeline này kết hợp tất cả các kỹ thuật với một chiến lược leo thang (escalation strategy).

```python
def solve_with_escalation(question, examples, client, model):
    system, user = build_cot_prompt(question, examples)
    single_response = call_llm(client, model, system, user, temperature=0.0)
    single_answer = extract_answer(single_response)

    sc_answer, confidence, _, _ = self_consistency_solve(
        question, examples, client, model, n_samples=5
    )

    if confidence >= 0.8:
        return sc_answer, "self_consistency", confidence

    tot_answer, _ = tree_of_thought_solve(question, client, model)
    return tot_answer, "tree_of_thought", None
```

Logic leo thang: thử phương án rẻ (single CoT) trước. Nếu độ tin cậy (confidence) của self-consistency dưới 0.8 (ít hơn 4 trong số 5 mẫu đồng thuận), leo thang lên ToT. Điều này cân bằng giữa chi phí và độ chính xác, hầu hết các bài toán được giải với chi phí rẻ, các bài toán khó nhận được nhiều compute hơn.

## Sử dụng nó

### Với LangChain

LangChain cung cấp hỗ trợ sẵn có cho prompt template và output parsing giúp đơn giản hóa các pattern few-shot và CoT:

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI

example_prompt = PromptTemplate(
    input_variables=["question", "reasoning", "answer"],
    template="Q: {question}\nA: {reasoning} The answer is {answer}."
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="Q: {input}\nA: Let's think step by step.",
    input_variables=["input"]
)

llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
chain = few_shot_prompt | llm
result = chain.invoke({"input": "If a train travels 120 km in 2 hours..."})
```

LangChain cũng có các class `ExampleSelector` để chọn ví dụ theo tương đồng ngữ nghĩa:

```python
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_openai import OpenAIEmbeddings

selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    OpenAIEmbeddings(),
    k=3
)
```

### Với DSPy

DSPy coi các chiến lược prompting như các module có thể tối ưu hóa. Thay vì tự tay chế tác prompt CoT, bạn định nghĩa một signature và để DSPy tối ưu hóa prompt:

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-4o", temperature=0.7))

class MathSolver(dspy.Module):
    def __init__(self):
        self.solve = dspy.ChainOfThought("question -> answer")

    def forward(self, question):
        return self.solve(question=question)

solver = MathSolver()
result = solver(question="Janet's ducks lay 16 eggs per day...")
```

`ChainOfThought` của DSPy tự động thêm các dấu vết reasoning (reasoning traces). `dspy.majority` triển khai self-consistency:

```python
result = dspy.majority(
    [solver(question=q) for _ in range(5)],
    field="answer"
)
```

### So sánh: Tự xây dựng từ đầu so với Framework

| Tính năng | Tự xây dựng từ đầu (bài học này) | LangChain | DSPy |
|---------|--------------------------|-----------|------|
| Kiểm soát định dạng prompt | Toàn quyền | Dựa trên template | Tự động |
| Self-consistency | Bỏ phiếu thủ công | Thủ công | Có sẵn (`dspy.majority`) |
| Chọn ví dụ | Logic tùy chỉnh | `ExampleSelector` | `dspy.BootstrapFewShot` |
| Tree-of-Thought | Tìm kiếm cây tùy chỉnh | Chain của cộng đồng | Không có sẵn |
| Tối ưu hóa prompt | Lặp thủ công | Thủ công | Tự động biên dịch |
| Phù hợp nhất cho | Học tập, pipeline tùy chỉnh | Workflow tiêu chuẩn | Nghiên cứu, tối ưu hóa |

## Đưa vào sử dụng thực tế

Bài học này tạo ra hai sản phẩm đầu ra (artifact).

**1. Reasoning Chain Prompt** (`outputs/prompt-reasoning-chain.md`): một prompt template sẵn sàng cho production dành cho few-shot CoT kèm self-consistency. Chỉ cần đưa vào các ví dụ và lĩnh vực bài toán của bạn.

**2. CoT Pattern Selection Skill** (`outputs/skill-cot-patterns.md`): một khung quyết định (decision framework) để chọn đúng kỹ thuật reasoning dựa trên loại task, yêu cầu độ chính xác, và ràng buộc chi phí.

## Bài tập

1. **Đo lường khoảng cách**: Lấy 10 bài toán GSM8K. Giải mỗi bài với zero-shot, few-shot, zero-shot CoT, và few-shot CoT. Ghi lại độ chính xác cho từng cách. Kỹ thuật nào mang lại mức tăng lớn nhất trên model của bạn?

2. **Thí nghiệm chọn ví dụ**: Với cùng 10 bài toán đó, so sánh việc chọn ví dụ ngẫu nhiên với việc chọn tay các ví dụ tương đồng. Đo sự khác biệt về độ chính xác. Đến điểm nào thì chất lượng ví dụ quan trọng hơn số lượng ví dụ?

3. **Đường cong chi phí của self-consistency**: Chạy self-consistency với N=1, 3, 5, 7, 10 trên 20 bài toán GSM8K. Vẽ đồ thị độ chính xác so với chi phí (tổng số token). Điểm gấp khúc (knee) của đường cong nằm ở đâu với model của bạn?

4. **Xây dựng một vòng lặp ReAct**: Mở rộng pipeline với một tool máy tính (calculator tool). Khi model sinh ra một biểu thức toán học, thực thi nó bằng `eval()` của Python (trong một sandbox) và đưa kết quả trở lại. Đo xem reasoning được neo vào tool (tool-grounded reasoning) có vượt trội hơn CoT thuần túy hay không.

5. **ToT cho các task sáng tạo**: Điều chỉnh bộ giải Tree-of-Thought cho một task viết sáng tạo: "Viết một câu chuyện 6 từ vừa hài hước vừa buồn." Dùng LLM làm evaluator. Việc khám phá theo nhánh có tạo ra đầu ra sáng tạo tốt hơn so với sinh single-shot hay không?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Few-shot prompting | "Cho nó vài ví dụ" | Đưa các minh họa input-output vào trong prompt để neo định dạng đầu ra và hành vi của model |
| Chain-of-Thought | "Bắt nó nghĩ từng bước một" | Gợi ra các token reasoning trung gian giúp kéo dài khả năng tính toán hiệu dụng của model trước khi đưa ra câu trả lời cuối cùng |
| Self-Consistency | "Chạy nó nhiều lần" | Lấy mẫu N đường reasoning đa dạng ở temperature > 0 và chọn câu trả lời cuối cùng xuất hiện nhiều nhất theo đa số phiếu |
| Tree-of-Thought | "Để nó khám phá các lựa chọn" | Tìm kiếm có cấu trúc trên các nhánh reasoning, trong đó mỗi lời giải một phần được đánh giá và chỉ những đường hứa hẹn mới được mở rộng |
| ReAct | "Vừa nghĩ vừa dùng tool" | Đan xen các dấu vết reasoning với các hành động bên ngoài (tìm kiếm, tính toán, gọi API) trong một vòng lặp Thought-Action-Observation |
| Prompt chaining | "Chia nó thành từng bước" | Phân rã một task phức tạp thành các prompt tuần tự, trong đó mỗi đầu ra nuôi dưỡng đầu vào tiếp theo |
| Zero-shot CoT | "Chỉ cần thêm 'think step by step'" | Thêm một cụm từ kích hoạt reasoning vào prompt mà không cần bất kỳ ví dụ nào, dựa vào khả năng reasoning tiềm ẩn của model |

## Đọc thêm

- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) -- Wei et al. 2022. Bài báo CoT gốc từ Google Brain. Đọc phần 2-3 để nắm các kết quả cốt lõi.
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) -- Wang et al. 2023. Bài báo về self-consistency. Bảng 1 có đầy đủ các con số bạn cần.
- [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) -- Yao et al. 2023. Bài báo về ToT. Kết quả Game of 24 trong phần 4 là điểm nhấn.
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) -- Yao et al. 2022. Nền tảng của các AI agent hiện đại. Phần 3 giải thích vòng lặp Thought-Action-Observation.
- [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916) -- Kojima et al. 2022. Bài báo về "Let's think step by step". Hiệu quả đáng ngạc nhiên so với sự đơn giản của nó.
- [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714) -- Khattab et al. 2023. Coi prompting như một bài toán biên dịch (compilation). Đọc nếu bạn muốn vượt ra ngoài prompt engineering thủ công.
- [OpenAI, Reasoning models guide](https://platform.openai.com/docs/guides/reasoning) -- hướng dẫn từ nhà cung cấp về thời điểm chain-of-thought trở thành một chế độ "reasoning" nội bộ, tính phí theo token, thay vì một mẹo ở tầng prompt.
- [Lightman et al., "Let's Verify Step by Step" (2023)](https://arxiv.org/abs/2305.20050) -- process reward model (PRM) chấm điểm từng bước của một chuỗi, tín hiệu giám sát reasoning vượt trội hơn các phần thưởng chỉ dựa trên kết quả (outcome-only rewards).
- [Snell et al., "Scaling LLM Test-Time Compute Optimally" (2024)](https://arxiv.org/abs/2408.03314) -- nghiên cứu có hệ thống về độ dài CoT, lấy mẫu self-consistency, và MCTS, nơi "think step by step" hướng tới khi độ chính xác quan trọng hơn độ trễ.
