# Tại sao lại là Multi-Agent?

> Một agent duy nhất sẽ đâm vào tường. Nước đi khôn ngoan không phải là xây một agent to hơn, mà là dùng nhiều agent hơn.

**Loại:** Learn
**Ngôn ngữ:** TypeScript
**Yêu cầu trước:** Phase 14 (Agent Engineering)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Xác định giới hạn của single-agent (context overflow, chuyên môn lẫn lộn, nghẽn cổ chai tuần tự) và giải thích khi nào nên tách thành nhiều agent
- So sánh các pattern orchestration (pipeline, parallel fan-out, supervisor, hierarchical) và chọn đúng pattern cho từng cấu trúc task
- Thiết kế một hệ multi-agent với ranh giới vai trò rõ ràng, shared state, và một hợp đồng giao tiếp (communication contract)
- Phân tích đánh đổi giữa độ phức tạp của multi-agent (latency, chi phí, khó debug) so với sự đơn giản của single-agent

## Vấn đề

Bạn đã xây một single agent ở Phase 14. Nó hoạt động tốt. Nó có thể đọc file, chạy lệnh, gọi API, và suy luận về kết quả. Rồi bạn cho nó xử lý một codebase thực tế: 200 file, ba ngôn ngữ, các test phụ thuộc vào infrastructure, và yêu cầu phải research API bên ngoài trước khi viết code.

Agent bị nghẹt. Không phải vì LLM ngu, mà vì task này vượt quá những gì một agent loop có thể xử lý. Context window bị lấp đầy bởi nội dung file. Agent quên mất những gì nó đã đọc 40 tool call trước đó. Nó cố vừa làm researcher, vừa làm coder, vừa làm reviewer cùng lúc, và làm cả ba việc đều tệ.

Đây chính là single-agent ceiling (giới hạn của single-agent). Bạn sẽ chạm vào nó mỗi khi task đòi hỏi:

- **Nhiều context hơn mức một window chứa được** - đọc 50 file sẽ vượt quá 200k token
- **Chuyên môn khác nhau ở các giai đoạn khác nhau** - research cần cách prompt khác với code generation
- **Công việc có thể chạy song song** - tại sao phải đọc ba file tuần tự khi bạn có thể đọc chúng đồng thời?

## Khái niệm

### Single-Agent Ceiling

Một single agent là một loop, một context window, một system prompt. Hình dung như sau:

```
┌─────────────────────────────────────────┐
│            SINGLE AGENT                 │
│                                         │
│  ┌───────────────────────────────────┐  │
│  │         Context Window            │  │
│  │                                   │  │
│  │  research notes                   │  │
│  │  + code files                     │  │
│  │  + test output                    │  │
│  │  + review feedback                │  │
│  │  + API docs                       │  │
│  │  + ...                            │  │
│  │                                   │  │
│  │  ██████████████████████ FULL ███  │  │
│  └───────────────────────────────────┘  │
│                                         │
│  One system prompt tries to cover       │
│  research + coding + review + testing   │
│                                         │
│  Result: mediocre at everything         │
└─────────────────────────────────────────┘
```

Ba thứ sẽ vỡ:

1. **Context saturation (bão hòa context)** - kết quả tool chồng chất lên nhau. Đến turn thứ 30, agent đã tiêu thụ 150k token nội dung file, output của command, và các suy luận trước đó. Những chi tiết quan trọng từ turn 5 bị mất.

2. **Role confusion (nhầm lẫn vai trò)** - một system prompt nói "bạn là researcher, coder, reviewer, và tester" sẽ tạo ra một agent research nửa vời, code nửa vời, và không bao giờ review xong.

3. **Sequential bottleneck (nghẽn cổ chai tuần tự)** - agent đọc file A, rồi file B, rồi file C. Ba lệnh gọi LLM tuần tự. Ba lần thực thi tool tuần tự. Không có tính song song.

### Giải pháp Multi-Agent

Chia nhỏ công việc ra. Cho mỗi agent một nhiệm vụ, một context window, và một system prompt được tinh chỉnh riêng cho nhiệm vụ đó:

```
┌──────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR                          │
│                                                          │
│  "Build a REST API for user management"                  │
│                                                          │
│         ┌──────────┬──────────┬──────────┐               │
│         │          │          │          │               │
│         ▼          ▼          ▼          ▼               │
│   ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│   │RESEARCHER│ │  CODER   │ │ REVIEWER │ │  TESTER  │  │
│   │          │ │          │ │          │ │          │  │
│   │ Reads    │ │ Writes   │ │ Checks   │ │ Runs     │  │
│   │ docs,    │ │ code     │ │ code     │ │ tests,   │  │
│   │ finds    │ │ based on │ │ quality, │ │ reports  │  │
│   │ patterns │ │ research │ │ finds    │ │ results  │  │
│   │          │ │ + spec   │ │ bugs     │ │          │  │
│   └─────┬────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘  │
│         │           │            │             │         │
│         └───────────┴────────────┴─────────────┘         │
│                          │                               │
│                     Merge results                        │
└──────────────────────────────────────────────────────────┘
```

Mỗi agent có:
- Một system prompt tập trung ("Bạn là code reviewer. Nhiệm vụ duy nhất là tìm bug.")
- Context window riêng (không bị pha tạp bởi công việc của agent khác)
- Một hợp đồng input/output rõ ràng (nhận research notes, xuất ra code)

### Các hệ thống thực tế làm điều này

**Claude Code subagents** - khi Claude Code spawn một subagent bằng `Task`, nó tạo ra một child agent với nhiệm vụ được giới hạn phạm vi. Parent giữ context của mình sạch sẽ. Child làm việc tập trung rồi trả về một bản tóm tắt.

**Devin** - chạy một planner agent, một coder agent, và một browser agent. Planner chia công việc thành các bước. Coder viết code. Browser research tài liệu. Mỗi agent có context riêng biệt.

**Multi-agent coding teams (SWE-bench)** - các hệ thống đứng đầu bảng SWE-bench dùng một researcher đọc codebase, một planner thiết kế giải pháp, và một coder triển khai nó. Các hệ thống single-agent đạt điểm thấp hơn.

**ChatGPT Deep Research** - spawn nhiều search agent chạy song song, mỗi agent khai thác một góc độ khác nhau, rồi tổng hợp kết quả.

### Dải phổ (Spectrum)

Multi-agent không phải là nhị phân. Nó là một dải phổ:

```
SIMPLE ──────────────────────────────────────────── COMPLEX

 Single        Sub-         Pipeline      Team         Swarm
 Agent         agents

 ┌───┐       ┌───┐        ┌───┐───┐    ┌───┐───┐    ┌─┐┌─┐┌─┐
 │ A │       │ A │        │ A │ B │    │ A │ B │    │ ││ ││ │
 └───┘       └─┬─┘        └───┘─┬─┘    └─┬─┘─┬─┘    └┬┘└┬┘└┬┘
               │                │        │   │       ┌┴──┴──┴┐
             ┌─┴─┐          ┌───┘───┐    │   │       │shared │
             │ a │          │ C │ D │  ┌─┴───┴─┐    │ state │
             └───┘          └───┘───┘  │  msg   │    └───────┘
                                       │  bus   │
 1 loop      Parent +      Stage by    │       │    N peers,
 1 context   child tasks   stage       └───────┘    emergent
                                       Explicit      behavior
                                       roles
```

**Single agent** - một loop, một prompt. Phù hợp cho các task đơn giản.

**Subagents** - một parent spawn ra các child cho các subtask tập trung. Parent duy trì kế hoạch tổng thể. Child báo cáo kết quả về. Đây là cách Claude Code hoạt động.

**Pipeline** - các agent chạy tuần tự. Output của Agent A trở thành input của Agent B. Phù hợp cho các workflow có giai đoạn: research -> code -> review -> test.

**Team** - các agent chạy song song với một message bus chung. Mỗi agent có một vai trò. Một orchestrator điều phối. Phù hợp khi cần nhiều kỹ năng khác nhau cùng lúc.

**Swarm** - nhiều agent giống hệt hoặc gần giống nhau, dùng shared state. Không có orchestrator cố định. Các agent tự lấy việc từ một queue. Phù hợp cho các task song song với throughput cao.

### Bốn pattern Multi-Agent

#### Pattern 1: Pipeline

```
Input ──▶ Agent A ──▶ Agent B ──▶ Agent C ──▶ Output
          (research)  (code)      (review)
```

Mỗi agent biến đổi dữ liệu rồi chuyển tiếp. Dễ suy luận. Lỗi ở một giai đoạn sẽ chặn đứng các giai đoạn còn lại.

#### Pattern 2: Fan-out / Fan-in

```
                ┌──▶ Agent A ──┐
                │              │
Input ──▶ Split ├──▶ Agent B ──├──▶ Merge ──▶ Output
                │              │
                └──▶ Agent C ──┘
```

Chia công việc cho các agent chạy song song, rồi gộp kết quả lại. Phù hợp cho các task có thể phân rã thành các subtask độc lập.

#### Pattern 3: Orchestrator-Worker

```
                    ┌──────────┐
                    │  Orch.   │
                    └──┬───┬───┘
                  task │   │ task
                 ┌─────┘   └─────┐
                 ▼               ▼
           ┌──────────┐   ┌──────────┐
           │ Worker A │   │ Worker B │
           └──────────┘   └──────────┘
```

Một orchestrator thông minh quyết định phải làm gì, giao việc cho worker, và tổng hợp kết quả. Bản thân orchestrator cũng là một agent, có tool để spawn worker.

#### Pattern 4: Peer Swarm

```
         ┌───┐ ◄──── msg ────▶ ┌───┐
         │ A │                  │ B │
         └─┬─┘                  └─┬─┘
           │                      │
      msg  │    ┌───────────┐     │ msg
           └───▶│  Shared   │◄────┘
                │  State    │
           ┌───▶│  / Queue  │◄────┐
           │    └───────────┘     │
      msg  │                      │ msg
         ┌─┴─┐                  ┌─┴─┐
         │ C │ ◄──── msg ────▶ │ D │
         └───┘                  └───┘
```

Không có orchestrator trung tâm. Các agent giao tiếp peer-to-peer. Quyết định nảy sinh từ tương tác giữa chúng. Khó debug hơn, nhưng scale tốt với số lượng agent lớn.

### Khi nào KHÔNG nên dùng Multi-Agent

Multi-agent làm tăng độ phức tạp. Mỗi message giữa các agent là một điểm có thể lỗi. Việc debug đi từ "đọc một cuộc hội thoại" thành "truy vết message qua năm agent".

**Cứ dùng single-agent khi:**
- Task vừa trong một context window (dưới ~100k token dữ liệu làm việc)
- Bạn không cần system prompt khác nhau cho từng giai đoạn
- Thực thi tuần tự đã đủ nhanh
- Task đủ đơn giản đến mức việc chia nhỏ tốn overhead nhiều hơn giá trị mang lại

**Chi phí của độ phức tạp:**
- Mỗi ranh giới giữa các agent là một bước nén mất mát (lossy compression): context đầy đủ của agent A bị tóm tắt lại thành một message cho agent B
- Logic điều phối (ai làm gì, khi nào, theo thứ tự nào) tự nó là một nguồn gây bug
- Latency tăng lên: N agent nghĩa là tối thiểu N lệnh gọi LLM tuần tự, thậm chí nhiều hơn nếu chúng cần trao đổi qua lại
- Chi phí nhân lên: mỗi agent tiêu tốn token một cách độc lập

Quy tắc nhanh: nếu một task tốn ít hơn 20 tool call và vừa trong 100k token, cứ giữ nó là single-agent.

```figure
swarm-messages
```

## Xây dựng

### Bước 1: Single Agent bị quá tải

Đây là một single agent cố làm mọi thứ. Nó có một system prompt khổng lồ và một context window chứa cả research, code, và review:

```typescript
type AgentResult = {
  content: string;
  tokensUsed: number;
  toolCalls: number;
};

async function singleAgentApproach(task: string): Promise<AgentResult> {
  const systemPrompt = `You are a full-stack developer. You must:
1. Research the requirements
2. Write the code
3. Review the code for bugs
4. Write tests
Do ALL of these in a single conversation.`;

  const contextWindow: string[] = [];
  let totalTokens = 0;
  let totalToolCalls = 0;

  const research = await fakeLLMCall(systemPrompt, `Research: ${task}`);
  contextWindow.push(research.output);
  totalTokens += research.tokens;
  totalToolCalls += research.calls;

  const code = await fakeLLMCall(
    systemPrompt,
    `Given this research:\n${contextWindow.join("\n")}\n\nNow write code for: ${task}`
  );
  contextWindow.push(code.output);
  totalTokens += code.tokens;
  totalToolCalls += code.calls;

  const review = await fakeLLMCall(
    systemPrompt,
    `Given all previous context:\n${contextWindow.join("\n")}\n\nReview the code.`
  );
  contextWindow.push(review.output);
  totalTokens += review.tokens;
  totalToolCalls += review.calls;

  return {
    content: contextWindow.join("\n---\n"),
    tokensUsed: totalTokens,
    toolCalls: totalToolCalls,
  };
}
```

Vấn đề của cách tiếp cận này:
- Context window lớn dần theo từng giai đoạn. Đến bước review, nó chứa cả research notes VÀ code VÀ các suy luận trước đó.
- System prompt quá chung chung. Không thể tinh chỉnh riêng cho từng giai đoạn.
- Không có gì chạy song song.

### Bước 2: Specialist Agents

Bây giờ hãy chia nhỏ. Mỗi agent nhận một nhiệm vụ:

```typescript
type SpecialistAgent = {
  name: string;
  systemPrompt: string;
  run: (input: string) => Promise<AgentResult>;
};

function createSpecialist(name: string, systemPrompt: string): SpecialistAgent {
  return {
    name,
    systemPrompt,
    run: async (input: string) => {
      const result = await fakeLLMCall(systemPrompt, input);
      return {
        content: result.output,
        tokensUsed: result.tokens,
        toolCalls: result.calls,
      };
    },
  };
}

const researcher = createSpecialist(
  "researcher",
  "You are a technical researcher. Read documentation, find patterns, and summarize findings. Output only the facts needed for implementation."
);

const coder = createSpecialist(
  "coder",
  "You are a senior TypeScript developer. Given requirements and research notes, write clean, tested code. Nothing else."
);

const reviewer = createSpecialist(
  "reviewer",
  "You are a code reviewer. Find bugs, security issues, and logic errors. Be specific. Cite line numbers."
);
```

Mỗi specialist có một prompt tập trung. Mỗi specialist nhận một context window sạch, chỉ chứa đúng input mà nó cần.

### Bước 3: Điều phối qua Messages

Kết nối các specialist lại bằng cơ chế truyền message tường minh (explicit message passing):

```typescript
type AgentMessage = {
  from: string;
  to: string;
  content: string;
  timestamp: number;
};

async function multiAgentApproach(task: string): Promise<AgentResult> {
  const messages: AgentMessage[] = [];
  let totalTokens = 0;
  let totalToolCalls = 0;

  const researchResult = await researcher.run(task);
  messages.push({
    from: "researcher",
    to: "coder",
    content: researchResult.content,
    timestamp: Date.now(),
  });
  totalTokens += researchResult.tokensUsed;
  totalToolCalls += researchResult.toolCalls;

  const coderInput = messages
    .filter((m) => m.to === "coder")
    .map((m) => `[From ${m.from}]: ${m.content}`)
    .join("\n");

  const codeResult = await coder.run(coderInput);
  messages.push({
    from: "coder",
    to: "reviewer",
    content: codeResult.content,
    timestamp: Date.now(),
  });
  totalTokens += codeResult.tokensUsed;
  totalToolCalls += codeResult.toolCalls;

  const reviewerInput = messages
    .filter((m) => m.to === "reviewer")
    .map((m) => `[From ${m.from}]: ${m.content}`)
    .join("\n");

  const reviewResult = await reviewer.run(reviewerInput);
  messages.push({
    from: "reviewer",
    to: "orchestrator",
    content: reviewResult.content,
    timestamp: Date.now(),
  });
  totalTokens += reviewResult.tokensUsed;
  totalToolCalls += reviewResult.toolCalls;

  return {
    content: messages.map((m) => `[${m.from} -> ${m.to}]: ${m.content}`).join("\n\n"),
    tokensUsed: totalTokens,
    toolCalls: totalToolCalls,
  };
}
```

Mỗi agent chỉ nhận những message được gửi đích danh cho nó. Không bị pha tạp context. 50k token đọc tài liệu của researcher không bao giờ lọt vào context của reviewer.

### Bước 4: So sánh

```typescript
async function compare() {
  const task = "Build a rate limiter middleware for an Express.js API";

  console.log("=== Single Agent ===");
  const single = await singleAgentApproach(task);
  console.log(`Tokens: ${single.tokensUsed}`);
  console.log(`Tool calls: ${single.toolCalls}`);

  console.log("\n=== Multi-Agent ===");
  const multi = await multiAgentApproach(task);
  console.log(`Tokens: ${multi.tokensUsed}`);
  console.log(`Tool calls: ${multi.toolCalls}`);
}
```

Phiên bản multi-agent dùng tổng số token nhiều hơn (ba agent, ba lệnh gọi LLM riêng biệt) nhưng context của mỗi agent luôn sạch. Chất lượng của từng giai đoạn được cải thiện vì system prompt đã được chuyên biệt hóa.

## Vận dụng

Bài học này cho ra một prompt tái sử dụng được để quyết định khi nào nên chuyển sang multi-agent. Xem `outputs/prompt-multi-agent-decision.md`.

## Bài tập

1. Thêm một specialist thứ tư: một agent "tester" nhận code từ coder và feedback review từ reviewer, rồi viết test
2. Sửa pipeline để reviewer có thể gửi feedback ngược lại cho coder cho một vòng chỉnh sửa (revision loop) (tối đa 2 vòng)
3. Chuyển pipeline tuần tự thành fan-out: chạy researcher và một agent "requirements analyzer" song song, rồi gộp output của chúng trước khi chuyển cho coder

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Swarm | "Một tổ ong của các AI agent" | Một tập hợp các agent ngang hàng (peer) dùng shared state, không có leader cố định. Hành vi nảy sinh từ các tương tác cục bộ. |
| Orchestrator | "Agent sếp" | Một agent có tool bao gồm việc spawn và quản lý các agent khác. Nó lập kế hoạch và giao việc nhưng có thể không tự làm việc thực tế. |
| Coordinator | "Cảnh sát giao thông" | Một thành phần không phải agent (thường chỉ là code, không phải LLM) định tuyến message giữa các agent dựa trên quy tắc. |
| Consensus | "Các agent đồng thuận" | Một protocol yêu cầu nhiều agent phải đạt được sự đồng thuận trước khi tiếp tục. Dùng khi cần giải quyết các output mâu thuẫn nhau. |
| Emergent behavior | "Các agent tự tìm ra cách" | Các pattern ở cấp hệ thống nảy sinh từ tương tác giữa các agent nhưng không được lập trình tường minh. Có thể hữu ích hoặc có hại. |
| Fan-out / fan-in | "Map-reduce cho agent" | Chia một task ra cho các agent chạy song song (fan-out), rồi gộp kết quả của chúng lại (fan-in). |
| Message passing | "Các agent nói chuyện với nhau" | Cơ chế giao tiếp giữa các agent: dữ liệu có cấu trúc được gửi từ agent này sang agent khác, thay thế cho việc dùng chung context window. |

## Đọc thêm

- [The Landscape of Emerging AI Agent Architectures](https://arxiv.org/abs/2409.02977) - khảo sát các pattern multi-agent
- [AutoGen: Enabling Next-Gen LLM Applications](https://arxiv.org/abs/2308.08155) - framework hội thoại multi-agent của Microsoft
- [Claude Code subagents documentation](https://docs.anthropic.com/en/docs/claude-code) - cách Claude Code giao việc bằng Task
- [CrewAI documentation](https://docs.crewai.com/) - framework multi-agent theo vai trò (role-based)
