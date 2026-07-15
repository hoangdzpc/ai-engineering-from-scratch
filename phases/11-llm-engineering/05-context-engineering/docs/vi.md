# Context Engineering: Cửa Sổ, Ngân Sách, Bộ Nhớ và Truy Xuất

> Prompt engineering chỉ là một tập con. Context engineering mới là toàn bộ cuộc chơi. Prompt là một chuỗi ký tự bạn gõ vào. Context là tất cả mọi thứ đưa vào window của model: system instructions, tài liệu được truy xuất, định nghĩa tool, lịch sử hội thoại, few-shot examples, và cả prompt hiện tại. Những AI engineer giỏi nhất năm 2026 là những context engineer. Họ quyết định cái gì được đưa vào, cái gì bị loại ra, và theo thứ tự nào.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 10 (LLMs from Scratch), Phase 11 Lesson 01-02
**Thời gian:** ~90 phút
**Liên quan:** Phase 11 · 15 (Prompt Caching), cách bố trí thân thiện với cache là một phần mở rộng của context engineering. Phase 5 · 28 (Long-Context Evaluation) để biết cách đo lường hiện tượng lost-in-the-middle bằng NIAH/RULER.

## Mục Tiêu Học Tập

- Tính toán token budget trên toàn bộ các thành phần của context window (system prompt, tools, history, tài liệu truy xuất, generation headroom)
- Triển khai các chiến lược quản lý context window: truncation, summarization, và sliding window cho lịch sử hội thoại
- Ưu tiên và sắp xếp thứ tự các thành phần context để tối đa hóa sự chú ý (attention) của model vào thông tin liên quan nhất
- Xây dựng một context assembler có khả năng phân bổ token động dựa trên loại query và không gian window còn trống

## Vấn Đề

Claude Opus 4.7 có context window 200K token (1M trong bản beta). GPT-5 có 400K. Gemini 3 Pro có 2M. Llama 4 tuyên bố 10M. Những con số này nghe có vẻ khổng lồ cho đến khi bạn lấp đầy chúng.

Đây là một ví dụ thực tế cho một coding assistant. System prompt: 500 token. Định nghĩa tool cho 50 tool: 8.000 token. Tài liệu được truy xuất: 4.000 token. Lịch sử hội thoại (10 lượt): 6.000 token. Câu hỏi hiện tại của người dùng: 200 token. Ngân sách sinh output (max output): 4.000 token. Tổng: 22.700 token. Con số này chỉ chiếm 18% của một window 128K.

Nhưng attention không mở rộng tuyến tính theo độ dài context. Một model với 128K token context phải trả chi phí attention bậc hai (O(n^2) trong transformer vanilla, dù hầu hết các model production hiện nay dùng các biến thể efficient attention). Quan trọng hơn, độ chính xác truy xuất bị suy giảm. Bài test "Needle in a Haystack" cho thấy các model gặp khó khăn khi tìm thông tin nằm ở giữa các context dài. Nghiên cứu của Liu et al. (2023) cho thấy LLM truy xuất thông tin ở đầu và cuối context dài với độ chính xác gần như hoàn hảo, nhưng độ chính xác giảm 10-20% với thông tin nằm ở giữa (vị trí 40-70% của context). Hiệu ứng "lost-in-the-middle" này thay đổi tùy theo model nhưng ảnh hưởng đến tất cả các kiến trúc hiện tại.

Bài học thực tiễn: có sẵn 200K token không có nghĩa là dùng hết 200K token là hiệu quả. Một context 10K token được chọn lọc kỹ càng thường vượt trội hơn một context 100K token bị nhồi nhét bừa bãi. Context engineering là kỷ luật tối đa hóa tỷ lệ tín hiệu trên nhiễu (signal-to-noise ratio) trong context window.

Mỗi token bạn đưa vào window sẽ đẩy ra một token khác có thể mang thông tin liên quan hơn. Mỗi định nghĩa tool không liên quan, mỗi lượt hội thoại cũ đã lỗi thời, mỗi đoạn text truy xuất không trả lời được câu hỏi, tất cả đều khiến model làm việc kém hiệu quả hơn một chút.

## Khái Niệm

### Context Window Là Một Tài Nguyên Khan Hiếm

Hãy nghĩ context window như RAM, không phải disk. Nó nhanh và truy cập trực tiếp, nhưng có giới hạn. Bạn không thể nhét mọi thứ vào. Bạn phải lựa chọn.

```mermaid
graph TD
    subgraph Window["Context Window (128K tokens)"]
        direction TB
        S["System Prompt\n~500 tokens"] --> T["Tool Definitions\n~2K-8K tokens"]
        T --> R["Retrieved Context\n~2K-10K tokens"]
        R --> H["Conversation History\n~2K-20K tokens"]
        H --> F["Few-shot Examples\n~1K-3K tokens"]
        F --> Q["User Query\n~100-500 tokens"]
        Q --> G["Generation Budget\n~2K-8K tokens"]
    end

    style S fill:#1a1a2e,stroke:#e94560,color:#fff
    style T fill:#1a1a2e,stroke:#0f3460,color:#fff
    style R fill:#1a1a2e,stroke:#ffa500,color:#fff
    style H fill:#1a1a2e,stroke:#51cf66,color:#fff
    style F fill:#1a1a2e,stroke:#9b59b6,color:#fff
    style Q fill:#1a1a2e,stroke:#e94560,color:#fff
    style G fill:#1a1a2e,stroke:#0f3460,color:#fff
```

Mỗi thành phần đều cạnh tranh không gian với nhau. Thêm nhiều định nghĩa tool đồng nghĩa với ít chỗ hơn cho lịch sử hội thoại. Thêm nhiều context truy xuất đồng nghĩa với ít chỗ hơn cho few-shot examples. Context engineering là nghệ thuật phân bổ ngân sách này để tối đa hóa hiệu năng của task.

### Lost-in-the-Middle

Đây là phát hiện thực nghiệm quan trọng nhất trong context engineering. Model chú ý (attend) tốt hơn đến thông tin ở đầu và cuối context. Thông tin ở giữa nhận được điểm attention thấp hơn và dễ bị bỏ qua hơn.

Liu et al. (2023) đã kiểm chứng điều này một cách hệ thống. Họ đặt một tài liệu liên quan giữa 20 tài liệu không liên quan ở các vị trí khác nhau và đo độ chính xác câu trả lời. Khi tài liệu liên quan nằm ở đầu hoặc cuối, độ chính xác đạt 85-90%. Khi nó nằm ở giữa (vị trí 10 trong 20), độ chính xác giảm xuống còn 60-70%.

Điều này có những hàm ý kỹ thuật trực tiếp:

- Đặt thông tin quan trọng nhất lên đầu (system prompt, các chỉ dẫn then chốt)
- Đặt câu hỏi hiện tại và context liên quan nhất ở cuối (recency bias có lợi)
- Coi phần giữa của context là vùng ưu tiên thấp nhất
- Nếu buộc phải đặt thông tin ở giữa, hãy lặp lại điểm mấu chốt ở cuối

```mermaid
graph LR
    subgraph Attention["Attention Distribution Across Context"]
        direction LR
        P1["Position 0-20%\nHIGH attention\n(system prompt)"]
        P2["Position 20-40%\nMODERATE"]
        P3["Position 40-70%\nLOW attention\n(lost in middle)"]
        P4["Position 70-90%\nMODERATE"]
        P5["Position 90-100%\nHIGH attention\n(current query)"]
    end

    style P1 fill:#51cf66,color:#000
    style P2 fill:#ffa500,color:#000
    style P3 fill:#ff6b6b,color:#fff
    style P4 fill:#ffa500,color:#000
    style P5 fill:#51cf66,color:#000
```

### Các Thành Phần Của Context

**System prompt**: thiết lập persona, ràng buộc, và các quy tắc hành vi. Thành phần này đứng đầu tiên và giữ nguyên không đổi qua các lượt. Claude Code dùng khoảng 6.000 token cho system prompt của nó bao gồm cả định nghĩa tool và chỉ dẫn hành vi. Hãy giữ nó gọn gàng. Mỗi từ trong system prompt bị lặp lại trên mỗi lần gọi API.

**Định nghĩa tool**: mỗi tool thêm vào 50-200 token (tên, mô tả, schema tham số). 50 tool với 150 token mỗi tool là 7.500 token trước khi hội thoại nào diễn ra. Dynamic tool selection, chỉ đưa vào những tool liên quan đến query hiện tại, có thể giảm con số này xuống 60-80%.

**Context truy xuất**: tài liệu từ vector database, kết quả tìm kiếm, nội dung file. Chất lượng của việc truy xuất quyết định trực tiếp chất lượng của phản hồi. Truy xuất tồi còn tệ hơn không truy xuất, nó lấp đầy window bằng nhiễu và tích cực dẫn dắt model sai hướng.

**Lịch sử hội thoại**: mọi tin nhắn của người dùng và phản hồi của assistant trước đó. Tăng tuyến tính theo độ dài hội thoại. Một hội thoại 50 lượt với 200 token mỗi lượt là 10.000 token lịch sử. Phần lớn trong số đó không liên quan đến query hiện tại.

**Few-shot examples**: các cặp input/output minh họa hành vi mong muốn. Hai đến ba ví dụ được chọn lọc kỹ thường cải thiện chất lượng output nhiều hơn hàng ngàn token chỉ dẫn. Nhưng chúng tốn không gian.

**Generation budget**: số token dành riêng cho phản hồi của model. Nếu bạn lấp đầy window đến mức tối đa, model sẽ không còn chỗ để trả lời. Hãy dành ít nhất 2.000-4.000 token cho generation.

### Các Chiến Lược Nén Context

**History summarization**: thay vì giữ nguyên văn tất cả các lượt trước, hãy định kỳ tóm tắt hội thoại. "Chúng ta đã bàn về X, quyết định Y, và người dùng muốn Z" trong 100 token có thể thay thế 10 lượt vốn tốn 2.000 token. Chạy summarization khi lịch sử vượt một ngưỡng nhất định (ví dụ 5.000 token).

**Relevance filtering**: chấm điểm mỗi tài liệu truy xuất so với query hiện tại và loại bỏ những tài liệu dưới ngưỡng. Nếu bạn truy xuất 10 chunk nhưng chỉ 3 chunk liên quan, hãy loại bỏ 7 chunk còn lại. Có 3 chunk liên quan cao vẫn tốt hơn 10 chunk tầm thường.

**Tool pruning**: phân loại ý định (intent) của query người dùng và chỉ đưa vào những tool liên quan đến ý định đó. Một câu hỏi về code không cần tool calendar. Một câu hỏi về lịch trình không cần tool file system. Cách này có thể giảm định nghĩa tool từ 8.000 token xuống còn 1.000 token.

**Recursive summarization**: đối với các tài liệu rất dài, hãy tóm tắt theo từng giai đoạn. Đầu tiên tóm tắt từng phần, sau đó tóm tắt các bản tóm tắt đó. Một tài liệu 50 trang trở thành một bản digest 500 token nắm bắt được các điểm chính.

### Các Hệ Thống Bộ Nhớ

Context engineering trải rộng trên ba khung thời gian.

**Short-term memory (bộ nhớ ngắn hạn)**: hội thoại hiện tại. Được lưu trực tiếp trong context window. Tăng dần theo mỗi lượt. Được quản lý bằng summarization và truncation.

**Long-term memory (bộ nhớ dài hạn)**: các sự kiện và sở thích tồn tại xuyên suốt các hội thoại. "Người dùng thích TypeScript." "Dự án dùng PostgreSQL." Được lưu trong database, truy xuất khi bắt đầu session. Claude Code lưu thông tin này trong các file CLAUDE.md. ChatGPT lưu nó trong tính năng memory của mình.

**Episodic memory (bộ nhớ theo sự kiện)**: các tương tác cụ thể trong quá khứ có thể liên quan. "Thứ Ba tuần trước, chúng ta đã debug một vấn đề tương tự trong module auth." Được lưu dưới dạng embeddings, truy xuất khi hội thoại hiện tại khớp với một episode trong quá khứ.

```mermaid
graph TD
    subgraph Memory["Memory Architecture"]
        direction TB
        STM["Short-term Memory\n(current conversation)\nDirect in context window"]
        LTM["Long-term Memory\n(facts, preferences)\nDB -> retrieved on session start"]
        EM["Episodic Memory\n(past interactions)\nEmbeddings -> retrieved on similarity"]
    end

    Q["Current Query"] --> STM
    Q --> LTM
    Q --> EM

    STM --> CW["Context Window"]
    LTM --> CW
    EM --> CW

    style STM fill:#1a1a2e,stroke:#51cf66,color:#fff
    style LTM fill:#1a1a2e,stroke:#0f3460,color:#fff
    style EM fill:#1a1a2e,stroke:#e94560,color:#fff
    style CW fill:#1a1a2e,stroke:#ffa500,color:#fff
```

### Dynamic Context Assembly

Điểm mấu chốt: các query khác nhau cần context khác nhau. Một system prompt tĩnh cộng với tools tĩnh cộng với history tĩnh là lãng phí. Những hệ thống tốt nhất lắp ráp context động theo từng query.

1. Phân loại ý định (intent) của query
2. Chọn các tool liên quan (không phải tất cả tool)
3. Truy xuất các tài liệu liên quan (không phải một tập cố định)
4. Đưa vào những lượt lịch sử liên quan (không phải toàn bộ lịch sử)
5. Thêm few-shot examples khớp với loại task
6. Sắp xếp mọi thứ theo mức độ quan trọng: cái then chốt lên đầu, cái quan trọng ở cuối, cái tùy chọn ở giữa

Đây chính là điều phân biệt một AI application tốt với một AI application xuất sắc. Model vẫn là model đó. Context mới là yếu tố tạo nên sự khác biệt.

## Thực Hành

### Bước 1: Bộ Đếm Token

Bạn không thể quản lý ngân sách cho thứ mà bạn không đo được. Hãy xây dựng một bộ đếm token đơn giản (xấp xỉ bằng cách tách theo khoảng trắng, vì số lượng chính xác phụ thuộc vào tokenizer).

```python
import json
import numpy as np
from collections import OrderedDict

def count_tokens(text):
    if not text:
        return 0
    return int(len(text.split()) * 1.3)

def count_tokens_json(obj):
    return count_tokens(json.dumps(obj))
```

### Bước 2: Context Budget Manager

Đây là abstraction cốt lõi. Một budget manager theo dõi số token mỗi thành phần sử dụng và áp đặt các giới hạn.

```python
class ContextBudget:
    def __init__(self, max_tokens=128000, generation_reserve=4000):
        self.max_tokens = max_tokens
        self.generation_reserve = generation_reserve
        self.available = max_tokens - generation_reserve
        self.allocations = OrderedDict()

    def allocate(self, component, content, max_tokens=None):
        tokens = count_tokens(content)
        if max_tokens and tokens > max_tokens:
            words = content.split()
            target_words = int(max_tokens / 1.3)
            content = " ".join(words[:target_words])
            tokens = count_tokens(content)

        used = sum(self.allocations.values())
        if used + tokens > self.available:
            allowed = self.available - used
            if allowed <= 0:
                return None, 0
            words = content.split()
            target_words = int(allowed / 1.3)
            content = " ".join(words[:target_words])
            tokens = count_tokens(content)

        self.allocations[component] = tokens
        return content, tokens

    def remaining(self):
        used = sum(self.allocations.values())
        return self.available - used

    def utilization(self):
        used = sum(self.allocations.values())
        return used / self.max_tokens

    def report(self):
        total_used = sum(self.allocations.values())
        lines = []
        lines.append(f"Context Budget Report ({self.max_tokens:,} token window)")
        lines.append("-" * 50)
        for component, tokens in self.allocations.items():
            pct = tokens / self.max_tokens * 100
            bar = "#" * int(pct / 2)
            lines.append(f"  {component:<25} {tokens:>6} tokens ({pct:>5.1f}%) {bar}")
        lines.append("-" * 50)
        lines.append(f"  {'Used':<25} {total_used:>6} tokens ({total_used/self.max_tokens*100:.1f}%)")
        lines.append(f"  {'Generation reserve':<25} {self.generation_reserve:>6} tokens")
        lines.append(f"  {'Remaining':<25} {self.remaining():>6} tokens")
        return "\n".join(lines)
```

### Bước 3: Sắp Xếp Lại Theo Lost-in-the-Middle

Triển khai chiến lược sắp xếp lại: các mục quan trọng nhất được đưa lên đầu và cuối, các mục ít quan trọng nhất được đưa vào giữa.

```python
def reorder_lost_in_middle(items, scores):
    paired = sorted(zip(scores, items), reverse=True)
    sorted_items = [item for _, item in paired]

    if len(sorted_items) <= 2:
        return sorted_items

    first_half = sorted_items[::2]
    second_half = sorted_items[1::2]
    second_half.reverse()

    return first_half + second_half

def score_relevance(query, documents):
    query_words = set(query.lower().split())
    scores = []
    for doc in documents:
        doc_words = set(doc.lower().split())
        if not query_words:
            scores.append(0.0)
            continue
        overlap = len(query_words & doc_words) / len(query_words)
        scores.append(round(overlap, 3))
    return scores
```

### Bước 4: Bộ Nén Lịch Sử Hội Thoại

Tóm tắt các lượt hội thoại cũ để lấy lại ngân sách token.

```python
class ConversationManager:
    def __init__(self, max_history_tokens=5000):
        self.turns = []
        self.summaries = []
        self.max_history_tokens = max_history_tokens

    def add_turn(self, role, content):
        self.turns.append({"role": role, "content": content})
        self._compress_if_needed()

    def _compress_if_needed(self):
        total = sum(count_tokens(t["content"]) for t in self.turns)
        if total <= self.max_history_tokens:
            return

        while total > self.max_history_tokens and len(self.turns) > 4:
            old_turns = self.turns[:2]
            summary = self._summarize_turns(old_turns)
            self.summaries.append(summary)
            self.turns = self.turns[2:]
            total = sum(count_tokens(t["content"]) for t in self.turns)

    def _summarize_turns(self, turns):
        parts = []
        for t in turns:
            content = t["content"]
            if len(content) > 100:
                content = content[:100] + "..."
            parts.append(f"{t['role']}: {content}")
        return "Previous: " + " | ".join(parts)

    def get_context(self):
        parts = []
        if self.summaries:
            parts.append("[Conversation Summary]")
            for s in self.summaries:
                parts.append(s)
        parts.append("[Recent Conversation]")
        for t in self.turns:
            parts.append(f"{t['role']}: {t['content']}")
        return "\n".join(parts)

    def token_count(self):
        return count_tokens(self.get_context())
```

### Bước 5: Bộ Chọn Tool Động

Chỉ đưa vào những tool liên quan đến query hiện tại. Phân loại ý định (intent), sau đó lọc.

```python
TOOL_REGISTRY = {
    "read_file": {
        "description": "Read contents of a file",
        "tokens": 120,
        "categories": ["code", "files"],
    },
    "write_file": {
        "description": "Write content to a file",
        "tokens": 150,
        "categories": ["code", "files"],
    },
    "search_code": {
        "description": "Search for patterns in codebase",
        "tokens": 130,
        "categories": ["code"],
    },
    "run_command": {
        "description": "Execute a shell command",
        "tokens": 140,
        "categories": ["code", "system"],
    },
    "create_calendar_event": {
        "description": "Create a new calendar event",
        "tokens": 180,
        "categories": ["calendar"],
    },
    "list_emails": {
        "description": "List recent emails",
        "tokens": 160,
        "categories": ["email"],
    },
    "send_email": {
        "description": "Send an email message",
        "tokens": 200,
        "categories": ["email"],
    },
    "web_search": {
        "description": "Search the web for information",
        "tokens": 140,
        "categories": ["research"],
    },
    "query_database": {
        "description": "Run a SQL query on the database",
        "tokens": 170,
        "categories": ["code", "data"],
    },
    "generate_chart": {
        "description": "Generate a chart from data",
        "tokens": 190,
        "categories": ["data", "visualization"],
    },
}

def classify_intent(query):
    query_lower = query.lower()

    intent_keywords = {
        "code": ["code", "function", "bug", "error", "file", "implement", "refactor", "debug", "test"],
        "calendar": ["meeting", "schedule", "calendar", "appointment", "event"],
        "email": ["email", "mail", "send", "inbox", "message"],
        "research": ["search", "find", "what is", "how does", "explain", "look up"],
        "data": ["data", "query", "database", "chart", "graph", "analytics", "sql"],
    }

    scores = {}
    for intent, keywords in intent_keywords.items():
        score = sum(1 for kw in keywords if kw in query_lower)
        if score > 0:
            scores[intent] = score

    if not scores:
        return ["code"]

    max_score = max(scores.values())
    return [intent for intent, score in scores.items() if score >= max_score * 0.5]

def select_tools(query, token_budget=2000):
    intents = classify_intent(query)
    relevant = {}
    total_tokens = 0

    for name, tool in TOOL_REGISTRY.items():
        if any(cat in intents for cat in tool["categories"]):
            if total_tokens + tool["tokens"] <= token_budget:
                relevant[name] = tool
                total_tokens += tool["tokens"]

    return relevant, total_tokens
```

### Bước 6: Pipeline Lắp Ráp Context Hoàn Chỉnh

Kết nối tất cả lại với nhau. Với một query cho trước, lắp ráp động context tối ưu.

```python
class ContextEngine:
    def __init__(self, max_tokens=128000, generation_reserve=4000):
        self.budget = ContextBudget(max_tokens, generation_reserve)
        self.conversation = ConversationManager(max_history_tokens=5000)
        self.system_prompt = (
            "You are a helpful AI assistant. You have access to tools for "
            "code editing, file management, web search, and data analysis. "
            "Use the appropriate tools for each task. Be concise and accurate."
        )
        self.knowledge_base = [
            "Python 3.12 introduced type parameter syntax for generic classes using bracket notation.",
            "The project uses PostgreSQL 16 with pgvector for embedding storage.",
            "Authentication is handled by Supabase Auth with JWT tokens.",
            "The frontend is built with Next.js 15 using the App Router.",
            "API rate limits are set to 100 requests per minute per user.",
            "The deployment pipeline uses GitHub Actions with Docker multi-stage builds.",
            "Test coverage must be above 80% for all new modules.",
            "The codebase follows the repository pattern for data access.",
        ]

    def assemble(self, query):
        self.budget = ContextBudget(self.budget.max_tokens, self.budget.generation_reserve)

        system_content, _ = self.budget.allocate("system_prompt", self.system_prompt, max_tokens=1000)

        tools, tool_tokens = select_tools(query, token_budget=2000)
        tool_text = json.dumps(list(tools.keys()))
        tool_content, _ = self.budget.allocate("tools", tool_text, max_tokens=2000)

        relevance = score_relevance(query, self.knowledge_base)
        threshold = 0.1
        relevant_docs = [
            doc for doc, score in zip(self.knowledge_base, relevance)
            if score >= threshold
        ]

        if relevant_docs:
            doc_scores = [s for s in relevance if s >= threshold]
            reordered = reorder_lost_in_middle(relevant_docs, doc_scores)
            doc_text = "\n".join(reordered)
            doc_content, _ = self.budget.allocate("retrieved_context", doc_text, max_tokens=3000)

        history_text = self.conversation.get_context()
        if history_text.strip():
            history_content, _ = self.budget.allocate("conversation_history", history_text, max_tokens=5000)

        query_content, _ = self.budget.allocate("user_query", query, max_tokens=500)

        return self.budget

    def chat(self, query):
        self.conversation.add_turn("user", query)
        budget = self.assemble(query)
        response = f"[Response to: {query[:50]}...]"
        self.conversation.add_turn("assistant", response)
        return budget


def run_demo():
    print("=" * 60)
    print("  Context Engineering Pipeline Demo")
    print("=" * 60)

    engine = ContextEngine(max_tokens=128000, generation_reserve=4000)

    print("\n--- Query 1: Code task ---")
    budget = engine.chat("Fix the bug in the authentication module where JWT tokens expire too early")
    print(budget.report())

    print("\n--- Query 2: Research task ---")
    budget = engine.chat("What is the best approach for implementing vector search in PostgreSQL?")
    print(budget.report())

    print("\n--- Query 3: After conversation history builds up ---")
    for i in range(8):
        engine.conversation.add_turn("user", f"Follow-up question number {i+1} about the implementation details of the system")
        engine.conversation.add_turn("assistant", f"Here is the response to follow-up {i+1} with technical details about the architecture")

    budget = engine.chat("Now implement the changes we discussed")
    print(budget.report())

    print("\n--- Tool Selection Examples ---")
    test_queries = [
        "Fix the bug in auth.py",
        "Schedule a meeting with the team for Tuesday",
        "Show me the database query performance stats",
        "Search for best practices on error handling",
    ]

    for q in test_queries:
        tools, tokens = select_tools(q)
        intents = classify_intent(q)
        print(f"\n  Query: {q}")
        print(f"  Intents: {intents}")
        print(f"  Tools: {list(tools.keys())} ({tokens} tokens)")

    print("\n--- Lost-in-the-Middle Reordering ---")
    docs = ["Doc A (most relevant)", "Doc B (somewhat relevant)", "Doc C (least relevant)",
            "Doc D (relevant)", "Doc E (moderately relevant)"]
    scores = [0.95, 0.60, 0.20, 0.80, 0.50]
    reordered = reorder_lost_in_middle(docs, scores)
    print(f"  Original order: {docs}")
    print(f"  Scores:         {scores}")
    print(f"  Reordered:      {reordered}")
    print(f"  (Most relevant at start and end, least relevant in middle)")
```

## Ứng Dụng Thực Tế

### Chiến Lược Context Của Claude Code

Claude Code quản lý context bằng một cách tiếp cận theo lớp (layered). System prompt bao gồm các quy tắc hành vi và định nghĩa tool (~6K token). Khi bạn mở một file, nội dung của nó được đưa vào làm context. Khi bạn tìm kiếm, kết quả được thêm vào. Các lượt hội thoại cũ được tóm tắt. CLAUDE.md cung cấp bộ nhớ dài hạn tồn tại xuyên suốt các session.

Quyết định kỹ thuật then chốt: Claude Code không nhồi toàn bộ codebase của bạn vào context. Nó truy xuất các file liên quan theo yêu cầu (on demand). Đây chính là context engineering trong thực tế.

### Dynamic Context Loading Của Cursor

Cursor lập chỉ mục (index) toàn bộ codebase của bạn thành embeddings. Khi bạn gõ một query, nó truy xuất các file và code block liên quan nhất bằng vector similarity. Chỉ những phần đó mới được đưa vào context window. Một codebase 500K dòng được nén lại thành 5-10 code block liên quan nhất.

Đây chính là pattern: embed mọi thứ, truy xuất theo yêu cầu, chỉ đưa vào những gì thực sự quan trọng.

### Bộ Nhớ Của ChatGPT

ChatGPT lưu các sở thích và sự kiện của người dùng dưới dạng bộ nhớ dài hạn. Ở mỗi lần bắt đầu hội thoại, các bộ nhớ liên quan được truy xuất và đưa vào system prompt. "Người dùng thích Python" tốn 5 token nhưng tiết kiệm được hàng trăm token chỉ dẫn lặp lại xuyên suốt các hội thoại.

### RAG Như Một Hình Thức Context Engineering

Retrieval-Augmented Generation chính là context engineering được hình thức hóa. Thay vì nhồi nhét kiến thức vào trọng số của model (training) hay vào system prompt (context tĩnh), bạn truy xuất các tài liệu liên quan tại thời điểm query và đưa chúng vào context window. Toàn bộ pipeline RAG, chunking, embedding, retrieval, reranking, tồn tại để giải quyết đúng một vấn đề: đưa đúng thông tin vào context window.

## Triển Khai

Bài học này tạo ra `outputs/prompt-context-optimizer.md`, một prompt có thể tái sử dụng để kiểm toán một chiến lược lắp ráp context và đề xuất các tối ưu hóa. Đưa vào đó system prompt, số lượng tool, độ dài lịch sử trung bình, và chiến lược truy xuất của bạn, nó sẽ xác định các điểm lãng phí token và đề xuất cải tiến.

Nó cũng tạo ra `outputs/skill-context-engineering.md`, một khung quyết định (decision framework) để thiết kế các pipeline lắp ráp context dựa trên loại task, kích thước context window, và ngân sách độ trễ (latency budget).

## Bài Tập

1. Thêm một "bộ phát hiện lãng phí token" (token waste detector) vào class ContextBudget. Nó cần đánh dấu các thành phần sử dụng hơn 30% ngân sách và đề xuất các chiến lược nén phù hợp với từng loại thành phần (tóm tắt history, cắt tỉa tools, xếp hạng lại tài liệu).

2. Triển khai semantic deduplication cho context được truy xuất. Nếu hai tài liệu truy xuất giống nhau hơn 80% (theo word overlap hoặc cosine similarity của embeddings của chúng), chỉ giữ lại tài liệu có điểm cao hơn. Đo xem chiến lược này lấy lại được bao nhiêu ngân sách token.

3. Xây dựng một công cụ "context replay". Với một transcript hội thoại cho trước, phát lại nó qua ContextEngine và trực quan hóa cách phân bổ ngân sách thay đổi qua từng lượt. Vẽ biểu đồ mức sử dụng token theo từng thành phần theo thời gian. Xác định lượt mà tại đó context bắt đầu bị nén.

4. Triển khai một bộ chọn tool dựa trên ưu tiên (priority-based). Thay vì chỉ bao gồm/loại trừ nhị phân, hãy gán cho mỗi tool một điểm liên quan (relevance score) so với query hiện tại. Đưa các tool vào theo thứ tự điểm giảm dần cho đến khi hết ngân sách tool. So sánh hiệu năng task với 5, 10, 20, và 50 tool được đưa vào.

5. Xây dựng một bộ nén context đa chiến lược. Triển khai ba chiến lược nén (truncation, summarization, trích xuất câu then chốt) và benchmark chúng trên một tập 20 tài liệu. Đo sự đánh đổi giữa tỷ lệ nén và mức độ giữ lại thông tin (phiên bản đã nén còn chứa câu trả lời cho query hay không?).

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Context window | "Model đọc được bao nhiêu" | Số lượng token tối đa (input + output) mà model xử lý trong một lượt forward pass, 400K cho GPT-5, 200K (1M beta) cho Claude Opus 4.7, 2M cho Gemini 3 Pro |
| Context engineering | "Prompt engineering nâng cao" | Kỷ luật quyết định cái gì được đưa vào context window, theo thứ tự nào, và với mức ưu tiên nào, bao trùm cả retrieval, compression, tool selection, và quản lý bộ nhớ |
| Lost-in-the-middle | "Model quên mất thứ ở giữa" | Phát hiện thực nghiệm cho thấy LLM chú ý tốt hơn đến phần đầu và cuối context, với độ chính xác giảm 10-20% đối với thông tin nằm ở giữa |
| Token budget | "Bạn còn lại bao nhiêu token" | Một sự phân bổ tường minh dung lượng context window trên các thành phần (system prompt, tools, history, retrieval, generation) với giới hạn riêng cho từng thành phần |
| Dynamic context | "Tải dữ liệu theo kiểu on-the-fly" | Lắp ráp context window khác nhau cho mỗi query dựa trên phân loại ý định (intent classification), chọn tool liên quan, và kết quả truy xuất |
| History summarization | "Nén hội thoại lại" | Thay thế các lượt hội thoại cũ nguyên văn bằng một bản tóm tắt cô đọng, giảm chi phí token trong khi vẫn giữ lại thông tin then chốt |
| Tool pruning | "Chỉ đưa vào những tool liên quan" | Phân loại ý định của query và chỉ đưa vào những định nghĩa tool phù hợp, giảm chi phí token của tool đi 60-80% |
| Long-term memory | "Ghi nhớ xuyên suốt các session" | Các sự kiện và sở thích được lưu trong database và truy xuất khi bắt đầu session, CLAUDE.md, ChatGPT Memory, và các hệ thống tương tự |
| Episodic memory | "Ghi nhớ những sự kiện cụ thể trong quá khứ" | Các tương tác trong quá khứ được lưu dưới dạng embeddings và truy xuất khi query hiện tại tương đồng với một hội thoại trong quá khứ |
| Generation budget | "Chỗ trống cho câu trả lời" | Số token dành riêng cho output của model, nếu context lấp đầy toàn bộ window, model sẽ không còn chỗ để phản hồi |

## Đọc Thêm

- [Liu et al., 2023, "Lost in the Middle: How Language Models Use Long Contexts"](https://arxiv.org/abs/2307.03172), nghiên cứu định hình về attention phụ thuộc vị trí, cho thấy các model gặp khó khăn với thông tin nằm ở giữa các context dài
- [Bài blog Contextual Retrieval của Anthropic](https://www.anthropic.com/news/contextual-retrieval), cách Anthropic tiếp cận việc truy xuất chunk có nhận biết context (context-aware), giảm 49% tỷ lệ thất bại truy xuất
- ["Context Engineering" của Simon Willison](https://simonwillison.net/2025/Jun/27/context-engineering/), bài blog đã đặt tên cho kỷ luật này và phân biệt nó với prompt engineering
- [Tài liệu LangChain về RAG](https://python.langchain.com/docs/tutorials/rag/), triển khai thực tế của retrieval-augmented generation như một pattern context engineering
- [Bài test Needle in a Haystack của Greg Kamradt](https://github.com/gkamradt/LLMTest_NeedleInAHaystack), benchmark đã phát hiện ra các thất bại truy xuất phụ thuộc vị trí trên tất cả các model lớn
- [Pope et al., "Efficiently Scaling Transformer Inference" (2022)](https://arxiv.org/abs/2211.05102), lý do vì sao độ dài context ảnh hưởng đến bộ nhớ và độ trễ, và cách KV cache, MQA, và GQA thay đổi cách tính ngân sách
- [Agrawal et al., "SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills" (2023)](https://arxiv.org/abs/2308.16369), hai giai đoạn của inference khiến các prompt dài tốn kém về TTFT nhưng rẻ về TPOT, đây là căn nguyên đằng sau các đánh đổi khi đóng gói context
- [Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (EMNLP 2023)](https://arxiv.org/abs/2305.13245), bài báo về grouped-query attention đã cắt giảm bộ nhớ KV đi 8 lần trong các decoder production mà không làm giảm chất lượng
