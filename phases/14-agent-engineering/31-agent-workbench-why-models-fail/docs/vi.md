# Agent Workbench Engineering: Vì sao model đủ mạnh vẫn thất bại

> Một model đủ mạnh là chưa đủ. Agent đáng tin cậy cần một workbench: instructions, state, scope, feedback, verification, review, và handoff. Bỏ những thứ đó đi, ngay cả một frontier model cũng cho ra sản phẩm không an toàn để ship.

**Loại:** Learn + Build
**Ngôn ngữ:** Python (stdlib)
**Kiến thức nền:** Phase 14 · 01 (Agent Loop), Phase 14 · 26 (Failure Modes)
**Thời lượng:** ~45 phút

## Mục tiêu học tập

- Tách bạch năng lực của model khỏi độ tin cậy khi thực thi.
- Gọi tên bảy surface của workbench, quyết định một agent có ship được hay không.
- So sánh một lượt chạy chỉ dùng prompt với một lượt chạy có workbench dẫn dắt, trên cùng một task nhỏ trong repo.
- Tạo ra một failure-mode report ánh xạ mỗi surface bị bỏ sót với triệu chứng mà nó gây ra.

## Vấn đề

Bạn thả một frontier model vào một repo thật và yêu cầu nó thêm input validation. Nó mở bốn file, viết code nghe có vẻ hợp lý, tuyên bố hoàn thành, rồi dừng lại. Bạn chạy test. Hai test fail. Một file thứ ba bị đụng vào dù chẳng liên quan gì đến validation. Không có bản ghi nào về việc agent đã giả định điều gì, đã thử gì trước tiên, hay còn gì chưa xong.

Model không sai về Python. Nó sai về công việc. Nó không biết thế nào là "xong", nó được phép ghi vào đâu, test nào là authoritative, hay session tiếp theo phải tiếp nối như thế nào.

Đây không phải bug của model. Đây là bug của workbench. Cái surface bao quanh agent đang thiếu những phần biến một lần sinh văn bản (one-shot generation) thành công việc kỹ thuật đáng tin cậy và có thể tiếp nối (resumable).

## Khái niệm

Workbench là môi trường vận hành bao quanh model trong suốt một task. Nó có bảy surface:

| Surface | Mang theo cái gì | Thất bại khi thiếu |
|---------|-----------------|----------------------|
| Instructions | Quy tắc khởi động, hành động bị cấm, định nghĩa của "xong" | Agent tự đoán "ship" nghĩa là gì |
| State | Task hiện tại, file đã đụng vào, điểm nghẽn, hành động kế tiếp | Mỗi session lại bắt đầu lại từ đầu |
| Scope | File được phép, file bị cấm, tiêu chí nghiệm thu | Edit rò rỉ sang code không liên quan |
| Feedback | Output thật của command được ghi lại vào trong loop | Agent tuyên bố thành công dù trả về lỗi 400 |
| Verification | Test, lint, smoke run, kiểm tra scope | "Trông ổn" vẫn lọt vào main |
| Review | Một lượt xem xét thứ hai với vai trò khác | Người xây tự chấm bài của chính mình |
| Handoff | Cái gì đã đổi, vì sao, còn lại gì | Session sau phải tự khám phá lại mọi thứ |

Workbench độc lập với model. Bạn có thể đổi model mà vẫn giữ nguyên các surface. Nhưng bạn không thể bỏ các surface mà vẫn giữ được độ tin cậy.

```mermaid
flowchart LR
  Task[Task] --> Scope[Scope Contract]
  Scope --> State[Repo Memory]
  State --> Agent[Agent Loop]
  Agent --> Feedback[Runtime Feedback]
  Feedback --> Verify[Verification Gate]
  Verify --> Review[Reviewer]
  Review --> Handoff[Handoff]
  Handoff --> State
```

Vòng lặp khép lại tại state file, không phải tại lịch sử chat. Chat là thứ dễ mất (volatile). Repo mới là system of record.

### Workbench so với prompt engineering

Prompting nói cho model biết bạn muốn gì trong lượt này. Workbench nói cho model biết cách làm việc xuyên suốt nhiều lượt và nhiều session. Phần lớn các câu chuyện thất bại của agent thực chất là thất bại của workbench, chỉ đang khoác áo prompt engineering.

### Workbench so với framework

Một framework cho bạn một runtime (LangGraph, AutoGen, Agents SDK). Một workbench cho agent một nơi để làm việc bên trong runtime đó. Bạn cần cả hai. Mini-track này nói về cái thứ hai.

### Lập luận từ primitives, không phải từ cách phân loại của từng vendor

Hiện có rất nhiều bài viết về "harness engineering". Addy Osmani, OpenAI, Anthropic, LangChain, Martin Fowler, MongoDB, HumanLayer, Augment Code, Thoughtworks, danh sách awesome của walkinglabs, và một dòng chảy đều đặn các bài trên Medium và Hacker News, tất cả đều đang bàn về nó. Họ bất đồng về ranh giới của harness là gì, cái gì nằm trong phạm vi, và dùng từ vựng nào. Ta không cần chọn phe. Bảy surface là một lớp UX; bên dưới mọi workbench đều là cùng một tập hợp các primitive của distributed systems vốn đã nâng đỡ mọi backend đáng tin cậy từ trước đến nay.

Bóc cái nhãn "agent" ra một lúc. Một agent run là một phép tính (computation) trải dài qua thời gian, qua nhiều process, qua nhiều máy. Để làm cho nó đáng tin cậy, bạn cần đúng những primitive mà bất kỳ hệ thống production nào cũng cần.

| Primitive | Nó là gì | Nó mang theo gì cho một agent |
|-----------|------------|------------------------------|
| Function | Handler có kiểu (typed). Thuần (pure) nếu có thể. Sở hữu input và output của chính nó. | Một tool call, một rule check, một bước verification, một lần gọi model |
| Worker | Process sống lâu, sở hữu một hoặc nhiều function và một lifecycle | Builder, reviewer, verifier, một MCP server |
| Trigger | Nguồn sự kiện gọi một function | Một tick của agent loop, HTTP request, message trong queue, cron, thay đổi file, hook |
| Runtime | Ranh giới quyết định cái gì chạy ở đâu, với timeout và resource nào | Process của Claude Code, runtime của LangGraph, một worker container |
| HTTP / RPC | Đường dây giữa caller và worker | Tool-call protocol, MCP request, model API |
| Queue | Bộ đệm bền vững (durable) giữa trigger và worker; back-pressure, retry, idempotency | Task board, feedback log, review inbox |
| Session persistence | State sống sót qua crash, restart, đổi model | `agent_state.json`, checkpoint, KV store, chính bản thân repo |
| Authorization policy | Ai được gọi function nào với scope nào | File được phép/bị cấm, ranh giới phê duyệt, danh sách năng lực (capability) của MCP |

Bây giờ ánh xạ bảy surface của workbench lên các primitive đó.

- **Instructions** , chính sách (policy) + metadata của function. Rule là các check (function). Router (`AGENTS.md`) là policy gắn vào lúc khởi động của runtime.
- **State** , session persistence. Một keyed store mà runtime đọc ở mỗi bước. File, KV, hay DB đều được; cái quan trọng là ngữ nghĩa của persistence, không phải backend lưu trữ.
- **Scope** , authorization policy cho từng task. Glob được phép/bị cấm chính là một ACL. Yêu cầu phê duyệt chính là một permission lattice.
- **Feedback** , một invocation log được ghi vào một queue. Mỗi shell call là một bản ghi, bền vững, có thể replay lại.
- **Verification** , một function. Deterministic theo input. Được trigger khi đóng task. Fail closed.
- **Review** , một worker riêng biệt, có quyền đọc (read-only authz) trên artifact của builder và quyền ghi (write-only authz) trên review report.
- **Handoff** , một bản ghi bền vững được phát ra bởi một trigger cuối session. Trigger khởi động của session kế tiếp sẽ đọc nó.

Bản thân agent loop là một worker tiêu thụ event (user message, tool result, timer tick), gọi function (model, rồi các tool mà model chọn), ghi lại record (state, feedback), và phát ra trigger (verify, review, handoff). Không có gì bí ẩn; nó có cùng hình dạng với một job processor.

### Các pattern đang lưu hành, diễn dịch về primitives

Mọi pattern harness phổ biến đều quy về tám primitive. Bảng diễn dịch dưới đây.

| Pattern của vendor hoặc cộng đồng | Bản chất thực sự là gì |
|------------------------------|--------------------|
| Ralph Loop (Claude Code, Codex, sách agentic_harness), tiêm lại ý định ban đầu vào một context window mới khi agent định dừng sớm | Một trigger requeue lại task với một context sạch; session persistence mang goal đi tiếp |
| Plan / Execute / Verify (PEV) | Ba worker, mỗi worker một vai trò, giao tiếp qua state và một queue giữa các phase |
| Harness-compute separation (OpenAI Agents SDK, tháng 4 năm 2026), tách control plane khỏi execution plane | Chỉ là diễn đạt lại control-plane / data-plane. Có từ trước cả cái nhãn "agent" hàng chục năm |
| Open Agent Passport (OAP, tháng 3 năm 2026), ký và audit mọi tool call theo một policy khai báo trước khi thực thi | Một authorization policy được thực thi bởi một worker chạy trước hành động, cùng một queue audit đã ký |
| Guides và Sensors (Birgitta Böckeler / Thoughtworks), rule feedforward + observability feedback | Authorization policy + verification function + observability trace |
| Progressive compaction, 5 giai đoạn (reverse engineering Claude Code, tháng 4 năm 2026) | Một worker quản lý state chạy kiểu cron trên session persistence để giữ nó trong ngân sách (budget) |
| Hooks / middleware (LangChain, Claude Code), chặn các lời gọi model và tool | Trigger + function bọc quanh đường gọi (invocation path) của runtime |
| Skills viết bằng Markdown với progressive disclosure (Anthropic, Flue) | Một function registry mà metadata của function được nạp vào context đúng lúc cần (just-in-time) |
| Sandbox agent (Codex, Sandcastle, Vercel Sandbox) | Compute plane: một runtime có filesystem, network, lifecycle cô lập |
| MCP server | Worker phơi bày function qua một RPC ổn định, với danh sách năng lực (capability) đóng vai trò authorization |

Mỗi mục trong bảng đó là cộng đồng agent đang đi đến một primitive vốn đã có tên trong distributed systems từ trước, rồi đặt cho nó một cái tên mới. Là nhãn hữu ích cho marketing; không phải từ vựng kỹ thuật hữu ích.

### Bằng chứng thực tế nói gì

Tuyên bố "harness quan trọng hơn model" giờ đã có số liệu đi kèm. Đáng biết, vì đây cũng là lập luận trung thực duy nhất chống lại quan điểm "cứ chờ model thông minh hơn".

- Terminal Bench 2.0 , cùng một model, chỉ đổi harness đã đưa một coding agent từ ngoài top 30 lên hạng năm (LangChain, *Anatomy of an Agent Harness*).
- Vercel , xóa 80% tool của agent; tỷ lệ thành công nhảy từ 80% lên 100% (MongoDB).
- Harvey , các agent pháp lý tăng độ chính xác hơn gấp đôi chỉ nhờ tối ưu harness (MongoDB).
- 88% dự án AI agent doanh nghiệp không lên được production. Các thất bại tập trung quanh runtime, không phải reasoning (preprints.org, *Harness Engineering for Language Agents*, tháng 3 năm 2026).
- Một nghiên cứu benchmark năm 2025 trên ba framework mã nguồn mở phổ biến báo cáo tỷ lệ hoàn thành task khoảng 50%; long-context WebAgent sụp từ 40 đến 50% xuống dưới 10% trong điều kiện long-context, phần lớn do vòng lặp vô hạn và mất mục tiêu (được nhiều bài viết đầu 2026 đưa tin).

Kết luận rút ra không phải là "harness luôn thắng". Model rồi cũng sẽ hấp thụ dần các mẹo harness theo thời gian. Kết luận là hiện tại, phần công việc kỹ thuật mang tính chịu tải (load-bearing) nằm quanh model, không phải bên trong nó, và các primitive gánh phần tải đó chính là những thứ mọi hệ thống production đã luôn cần.

### Những chỗ bài viết của vendor dừng lại quá sớm

Đây là phần bạn không cần phải giữ lịch sự.

- *Anatomy of an Agent Harness* của LangChain liệt kê mười một thành phần, prompt, tool, hook, sandbox, orchestration, memory, skill, subagent, và một "dumb loop" runtime. Nó không gọi tên queue, worker như một đơn vị triển khai (deployment unit), ngữ nghĩa của trigger, session persistence như một mối quan tâm riêng biệt, hay authorization policy. Nó coi harness là một object bạn cấu hình, không phải một hệ thống bạn triển khai.
- Bài *Agent Harness Engineering* của Addy Osmani đưa ra khung `Agent = Model + Harness` và pattern ratchet, nhưng dừng lại trước khi nói harness được xây từ cái gì. Nó đọc như một lập trường (stance), không phải một spec.
- Anthropic và OpenAI đi sâu nhất về các surface nhưng vẫn ở trong runtime của riêng mình. Thông báo "harness-compute separation" trong Agents SDK tháng 4 năm 2026 là bài viết vendor đầu tiên công khai ủng hộ việc tách control-plane / data-plane. Đó là một ý tưởng primitive, không phải một ý tưởng mới.
- Sách agentic_harness coi harness như một config object (Jaymin West, *Agentic Engineering*, chương 6) và câu mạnh nhất trong đó là "harness là ranh giới bảo mật chính (primary security boundary) trong một hệ thống agentic". Đó chỉ đơn giản là authorization policy, diễn đạt lại.
- Các thread Hacker News cứ liên tục đi đến cùng một điểm. Thread tháng 4 năm 2026 *The agent harness belongs outside the sandbox* lập luận rằng harness nên nằm "giống như một hypervisor nằm bên ngoài mọi thứ và cấp quyền truy cập dựa trên context và user". Đó, một lần nữa, là authorization policy như một plane riêng biệt.

Bạn không cần bất đồng với bất kỳ bài viết nào ở trên để nhận ra khoảng trống. Họ đang viết mô tả UX của một hệ thống vốn đã tồn tại. Chúng ta đang xây hệ thống đó. Khi hệ thống được xây đúng, bảy surface tự nhiên rơi ra từ các primitive. Khi xây sai, không lượng đánh bóng `AGENTS.md` nào sửa được cái queue còn thiếu.

Vậy nên khi nghe "harness engineering" ở đâu đó, hãy dịch nó về primitive. Prompt và rule là policy và function. Scaffolding là runtime. Guardrail là authorization + verification. Hook là trigger. Memory là session persistence. Ralph Loop là requeue. Subagent là worker. Sandbox là compute plane. Từ vựng thay đổi; kỹ thuật thì không. Workbench là lớp UX hướng đến agent; harness, theo nghĩa sống sót qua lần vendor tái định khung tiếp theo, chính là function, worker, trigger, runtime, queue, persistence, và policy được nối với nhau đúng cách.

## Xây dựng nó

`code/main.py` chạy một task nhỏ trên repo hai lần. Lần đầu chỉ dùng prompt, lần sau có gắn đủ bảy surface. Cùng một model, cùng một task. Script đếm những surface nào bị thiếu ở lượt chạy thất bại và in ra một failure-mode report.

Task trên repo cố tình được chọn nhỏ: thêm input validation vào một handler kiểu FastAPI trong một file, và viết một test pass.

Chạy nó:

```
python3 code/main.py
```

Output: một log so sánh song song hai lượt chạy, một file `failure_modes.json` tóm tắt lượt chạy chỉ dùng prompt, và một dòng verdict cho lượt chạy có workbench.

Agent ở đây chỉ là một stub rule-based nhỏ; điểm mấu chốt là các surface, không phải model. Xuyên suốt phần còn lại của mini-track này, bạn sẽ xây lại từng surface thành một artifact thật, có thể tái sử dụng.

## Dùng nó

Ba nơi mà các surface của workbench đã tồn tại sẵn ngoài đời, dù không ai gọi tên chúng như vậy:

- **Claude Code, Codex, Cursor.** `AGENTS.md` và `CLAUDE.md` là surface instructions. Slash command là scope. Hook là verification.
- **LangGraph, OpenAI Agents SDK.** Checkpoint và session store là surface state. Handoff là surface handoff.
- **CI trên một repo thật.** Test, lint, và type-check là verification. PR template là handoff. CODEOWNERS là review.

Workbench engineering là kỷ luật biến các surface đó thành tường minh và tái sử dụng được, thay vì để mỗi team tự khám phá lại chúng.

## Ship nó

`outputs/skill-workbench-audit.md` là một skill có thể mang đi được, dùng để audit một repo đã có sẵn theo bảy surface của workbench và báo cáo surface nào thiếu, surface nào chỉ có một phần, surface nào lành mạnh. Đặt nó cạnh bất kỳ setup agent nào; nó sẽ cho bạn biết cần sửa gì trước tiên.

## Bài tập

1. Chọn một repo mà bạn đang chạy agent. Chấm điểm bảy surface từ 0 (thiếu) đến 2 (lành mạnh). Surface yếu nhất của bạn là gì?
2. Mở rộng `main.py` để lượt chạy chỉ dùng prompt cũng tạo ra một tuyên bố "thành công" giả. Kiểm chứng xem verification gate có bắt được nó không.
3. Thêm một surface thứ tám cho sản phẩm của riêng bạn. Giải thích vì sao nó không thể quy về một trong bảy surface hiện có.
4. Chạy lại script với một stub agent khác, cái hallucinate ra một lần ghi file thừa. Surface nào bắt được nó đầu tiên?
5. Ánh xạ năm failure mode lặp lại phổ biến trong ngành từ Phase 14 · 26 lên bảy surface. Mỗi surface được thiết kế để hấp thụ mode nào?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Workbench | "Cái setup" | Các surface được kỹ thuật hóa quanh model, giúp công việc đáng tin cậy |
| Surface | "Một tài liệu" hay "một script" | Một input được đặt tên, đọc được bằng máy, mà agent đọc hoặc ghi ở mỗi lượt |
| System of record | "Ghi chú" | File mà agent coi là sự thật khi lịch sử chat đã mất |
| Definition of done | "Nghiệm thu" | Một checklist khách quan, dựa trên file, mà agent không thể giả mạo |
| Workbench audit | "Kiểm tra độ sẵn sàng của repo" | Một lượt rà soát bảy surface để gắn cờ những phần thiếu trước khi bắt đầu công việc |

## Đọc thêm

Đọc những cái này như các data point, không phải như các nguồn có thẩm quyền tuyệt đối. Mỗi cái chỉ là một cách phân loại (taxonomy) không đầy đủ. Hãy dịch mọi khái niệm về lại một primitive (function, worker, trigger, runtime, HTTP/RPC, queue, persistence, policy) trước khi quyết định có áp dụng nó hay không.

Khung nhìn của vendor:

- [Addy Osmani, Agent Harness Engineering](https://addyosmani.com/blog/agent-harness-engineering/) , `Agent = Model + Harness` và pattern ratchet; mỏng về hạ tầng
- [LangChain, The Anatomy of an Agent Harness](https://blog.langchain.com/the-anatomy-of-an-agent-harness/) , mười một thành phần: prompt, tool, hook, orchestration, sandbox, memory, skill, subagent, runtime; bỏ sót queue, deployment, authz
- [OpenAI, Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/) , góc nhìn của team Codex về các surface quanh runtime của họ
- [OpenAI, Unrolling the Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/) , agent loop được quy về một `while` lặp qua các lần gọi function
- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) , các surface cho long-horizon bên trong một runtime cụ thể
- [Anthropic, Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps) , ghi chú thiết kế ứng dụng thực tế
- [LangChain Deep Agents harness capabilities](https://docs.langchain.com/oss/python/deepagents/harness) , surface cấu hình runtime

Các bài viết của practitioner có chi tiết dùng được:

- [Martin Fowler / Birgitta Böckeler, Harness engineering for coding agent users](https://martinfowler.com/articles/harness-engineering.html) , guides (feedforward) + sensors (feedback); khung control-theory sạch nhất
- [HumanLayer, Skill Issue: Harness Engineering for Coding Agents](https://www.humanlayer.dev/blog/skill-issue-harness-engineering-for-coding-agents) , "đây không phải vấn đề của model, mà là vấn đề cấu hình"
- [MongoDB, The Agent Harness: Why the LLM Is the Smallest Part of Your Agent System](https://www.mongodb.com/company/blog/technical/agent-harness-why-llm-is-smallest-part-of-your-agent-system) , bằng chứng: Vercel từ 80% lên 100%, Harvey tăng gấp đôi độ chính xác, Terminal Bench từ Top 30 lên Top 5
- [Augment Code, Harness Engineering for AI Coding Agents](https://www.augmentcode.com/guides/harness-engineering-ai-coding-agents) , đi từ ràng buộc (constraint-first)
- [Sequoia podcast, Harrison Chase on Context Engineering Long-Horizon Agents](https://sequoiacap.com/podcast/context-engineering-our-way-to-long-horizon-agents-langchains-harrison-chase/) , mối quan tâm về runtime đặt trên mối quan tâm về model

Sách, paper, và các cài đặt tham chiếu:

- [Jaymin West, Agentic Engineering , Chapter 6: Harnesses](https://www.jayminwest.com/agentic-engineering-book/6-harnesses) , trình bày dài hơi ở dạng sách, coi harness là ranh giới bảo mật chính
- [preprints.org, Harness Engineering for Language Agents (March 2026)](https://www.preprints.org/manuscript/202603.1756) , khung học thuật theo control / agency / runtime
- [walkinglabs/awesome-harness-engineering](https://github.com/walkinglabs/awesome-harness-engineering) , danh sách đọc được tuyển chọn, trải khắp context, evaluation, observability, orchestration
- [ai-boost/awesome-harness-engineering](https://github.com/ai-boost/awesome-harness-engineering) , danh sách tuyển chọn khác (tool, eval, memory, MCP, permission)
- [andrewgarst/agentic_harness](https://github.com/andrewgarst/agentic_harness) , cài đặt tham chiếu sẵn sàng cho production, dùng memory backed bởi Redis và một eval suite
- [HKUDS/OpenHarness](https://github.com/HKUDS/OpenHarness) , open agent harness kèm personal agent tích hợp sẵn

Các thread Hacker News đáng đọc vì sự bất đồng, không phải vì sự đồng thuận:

- [HN: Effective harnesses for long-running agents](https://news.ycombinator.com/item?id=46081704)
- [HN: Improving 15 LLMs at Coding in One Afternoon. Only the Harness Changed](https://news.ycombinator.com/item?id=46988596)
- [HN: The agent harness belongs outside the sandbox](https://news.ycombinator.com/item?id=47990675) , lập luận cho authorization như một plane riêng biệt

Tham chiếu chéo trong chương trình học này:

- Phase 14 · 23 , OpenTelemetry GenAI conventions: lớp observability mà tài liệu về sensors đang nhắm tới
- Phase 14 · 26 , Failure modes catalog mà bảy surface được thiết kế để hấp thụ
- Phase 14 · 27 , Các phòng thủ chống prompt injection nằm ở primitive authorization-policy
- Phase 14 · 29 , Production runtimes (queue, event, cron): nơi các primitive trong bài này sống trong triển khai thực tế
