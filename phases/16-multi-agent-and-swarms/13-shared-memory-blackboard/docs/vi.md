# Shared Memory và Blackboard Patterns

> Hai cách tiếp cận cùng tồn tại trong các hệ multi-agent năm 2026: **message pool** (mọi agent đều thấy message của nhau, như trong AutoGen GroupChat hay MetaGPT) và **blackboard with subscription** (các agent subscribe vào những event liên quan, như trong Context-Aware MCP hay framework Matrix). Cả hai đều là phần stateful duy nhất của một hệ multi-agent, nghĩa là cả hai đều là nơi những bug thú vị nhất xuất hiện. Failure mode tham chiếu là **memory poisoning**: một agent hallucinate ra một "sự thật", các agent khác coi đó là đã được xác thực, và độ chính xác suy giảm dần theo cách khó debug hơn nhiều so với một crash tức thời. Bài học này xây dựng cả hai cấu trúc bằng stdlib, tiêm vào một cuộc tấn công poisoning, và trình bày ba biện pháp giảm thiểu thực sự hiệu quả trong production.

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python (stdlib, `threading`)
**Điều kiện tiên quyết:** Phase 16 · 04 (Primitive Model), Phase 16 · 09 (Parallel Swarm Networks)
**Thời gian:** ~75 phút

## Vấn đề

Các hệ multi-agent cần một nơi để các agent chia sẻ facts với nhau. Một lựa chọn hiển nhiên là "truyền mọi thứ qua message" nhưng cách này chỉ là phát minh lại shared state với việc sao chép dữ liệu thừa thãi. Một lựa chọn khác là "cho tất cả cùng dùng chung một global log" nhưng global log lớn dần không giới hạn và rất dễ bị poison. Lựa chọn thứ ba là "chiếu (project) một view riêng cho mỗi agent" có thể scale tốt nhưng lại nặng về schema.

Khi một trong các agent hallucinate và ghi hallucination đó vào shared state, mọi agent downstream đọc state đó sẽ coi hallucination là sự thật. Đến lúc con người nhận ra thì reasoning chain đã sâu năm bước và root cause nằm ở message thứ ba từng được ghi. Debug sự suy giảm độ chính xác của multi-agent khó hơn nhiều so với debug một crash.

Đây chính là memory poisoning. Nó là failure family được ghi nhận nhiều thứ hai trong MAST taxonomy (Cemri et al., arXiv:2503.13657) và mang tính cấu trúc: bất kỳ thiết kế shared-memory nào thiếu provenance và thiếu một verifier không thể ghi đều sẽ sớm muộn gặp phải nó.

## Khái niệm

### Hai topology chính

**Full message pool.** Mọi agent đều đọc mọi message. AutoGen GroupChat và MetaGPT dùng cách này. Đơn giản, minh bạch, dễ inspect, nhưng không scale quá khoảng 10 agent vì context của mỗi agent sẽ bị lấp đầy bởi công việc của các agent khác.

```
agent-A ──write──▶ ┌────────────────┐ ◀──read── agent-D
                   │ message pool   │
agent-B ──write──▶ │                │ ◀──read── agent-E
                   │ (global log)   │
agent-C ──write──▶ └────────────────┘ ◀──read── agent-F
```

**Blackboard with subscription.** Các agent khai báo mối quan tâm tới các topic; substrate chỉ route những message liên quan. CA-MCP (arXiv:2601.11595) và framework phi tập trung Matrix (arXiv:2511.21686) dùng cách này. Scale xa hơn, nhưng đòi hỏi thiết kế schema từ trước để việc subscribe có ý nghĩa.

```
                   ┌─ topic: prices ──┐
agent-A ──pub────▶ │                  │ ──▶ agent-D (subscribed)
                   ├─ topic: orders ──┤
agent-B ──pub────▶ │                  │ ──▶ agent-E (subscribed)
                   ├─ topic: alerts ──┤
agent-C ──pub────▶ │                  │ ──▶ agent-F (subscribed)
                   └──────────────────┘
```

### Khi nào cách nào thắng thế

- **Full pool** thắng thế khi số agent ít (< 10), đa dạng về vai trò, và cuộc hội thoại có horizon ngắn. Việc suy luận ai đã nói gì trở nên hiển nhiên khi mọi người đều thấy mọi thứ.
- **Blackboard** thắng thế khi số agent nhiều, đồng nhất về vai trò nhưng đông về số lượng instance (swarms), và cuộc hội thoại chạy dài. Routing giúp tiết kiệm chi phí token và giảm ô nhiễm context.

Các hệ thống production thường kết hợp cả hai: một full pool nhỏ ở lớp trên cùng (lớp planning), các blackboard ở dưới (lớp worker).

### Memory poisoning, qua một kịch bản

Ba agent cùng làm một tác vụ nghiên cứu. Agent A là retrieval agent. Agent B là summarizer. Agent C là analyst.

1. A fetch một trang và ghi một message vào shared state: "Nghiên cứu báo cáo mức cải thiện độ chính xác 42%."
2. Trang được fetch thực ra nói "cải thiện 4.2%." A đã hallucinate sai một dấu thập phân.
3. B, đọc shared state, ghi: "Mức tăng độ chính xác lớn 42% được báo cáo (nguồn: A)."
4. C, đọc shared state, ghi: "Khuyến nghị áp dụng, mức tăng 42% là mang tính đột phá."
5. Báo cáo cuối cùng trích dẫn con số 42% chưa từng tồn tại.

Không agent nào bị crash. Không test nào fail. Hệ thống "hoạt động bình thường." Hallucination đã đi từ context của một agent sang reasoning của mọi agent downstream thông qua shared state.

### Tại sao đây là vấn đề mang tính cấu trúc

Nếu không có shared state, hallucination của agent A chỉ ở lại trong context của A. Các agent downstream sẽ phải re-fetch hoặc tự suy ra lại và có thể phát hiện lỗi. Với shared state theo kiểu naive, context của A trở thành context của tất cả mọi người, và hallucination bị "rửa sạch" thành sự thật.

Vấn đề không nằm ở shared state tự thân, mà nằm ở shared state **thiếu provenance và thiếu một verifier độc lập**. Ba biện pháp giảm thiểu giải quyết điều này:

1. **Gắn provenance cho mỗi lần ghi.** Mỗi entry trong shared state ghi lại ai đã viết, khi nào, dưới prompt nào, và (nếu có) agent đã trích dẫn nguồn nào. Các agent downstream đọc với thái độ hoài nghi dựa trên provenance.
2. **Version hóa các lần ghi; coi chúng là append-only.** Một correction là một entry mới thay thế entry cũ, không phải một update tại chỗ. Audit trail được bảo toàn.
3. **Giữ ít nhất một agent không thể ghi vào shared state.** Một verifier agent chỉ đọc (read-only) lấy mẫu các entry, re-fetch nguồn, và gắn cờ những chỗ không nhất quán. Vì nó không thể ghi vào pool, nó không thể bị pool đầu độc ngược lại.

### Tiền lệ của Blackboard (Hayes-Roth, 1985)

Blackboard pattern có trước LLM agent bốn thập kỷ. Hayes-Roth (1985, "A Blackboard Architecture for Control") mô tả các Knowledge Source chuyên biệt quan sát một blackboard toàn cục, đóng góp các giải pháp từng phần, và kích hoạt các Knowledge Source khác. Blackboard năm 2026 (CA-MCP, Matrix) chính là cùng một pattern đó, với LLM agent đóng vai Knowledge Source và JSON blob đóng vai giải pháp từng phần. Literature cũ đã ghi nhận sẵn các giải pháp cho write contention, opportunistic control, và consistency mà các hệ thống hiện đại đang tái khám phá lại.

### Projection so với full view

Một blackboard thuần túy cho mọi subscriber cùng một projection (giới hạn theo topic). Một thiết kế mạnh mẽ hơn là **per-agent projection**: mỗi agent nhận một view được tùy biến theo vai trò của nó. State reducer của LangGraph là implementation kinh điển năm 2026, hàm reducer gấp global state lại thành một slice riêng theo vai trò.

Per-agent projection scale xa hơn nhưng cần một schema. Nếu không có schema, bạn sẽ phải tự xây dựng lại projection ad-hoc trong prompt của từng agent.

### Các pattern write-contention

Nhiều agent ghi đồng thời là một vấn đề concurrency, không chỉ là vấn đề của LLM. Ba pattern hiệu quả:

- **Sequential writer (single producer).** Mọi lần ghi đi qua một coordinator agent duy nhất để serialize hóa. Đơn giản, nhưng là một bottleneck.
- **Optimistic concurrency with versioning.** Mỗi entry có một version; writer fail khi version không khớp và retry lại. Kỹ thuật database kinh điển.
- **Topic partitioning.** Các agent khác nhau sở hữu các topic khác nhau. Không có contention chéo topic. Đòi hỏi phải thiết kế ranh giới partition từ trước.

Phần lớn các framework năm 2026 mặc định dùng sequential writer vì LLM call đủ chậm khiến contention hiếm khi xảy ra và bottleneck không gây hại nhiều.

### Verifier không thể ghi

Biện pháp giảm thiểu quan trọng nhất là verifier read-only. Các quy tắc implementation:

- Verifier chia sẻ state với cả team (đọc blackboard hoặc pool).
- Verifier không có write handle vào shared state, chỉ có write handle vào một kênh verification riêng biệt.
- Verifier tự mình fetch độc lập các nguồn được trích dẫn trong các lần ghi. Gắn cờ khi có bất đồng.
- Output của verifier được route tới con người hoặc một decision agent riêng biệt, không bao giờ được đưa ngược lại vào pool.

Nếu thiếu sự tách biệt này, output của verifier sẽ trở thành entry mới trong pool, nghĩa là một pool đã bị poison sẽ poison ngược lại verifier, khiến các verification của nó cũng bị poison theo.

## Xây dựng

`code/main.py` implement cả hai topology bằng stdlib Python, cộng với một cuộc tấn công poisoning làm ví dụ và ba biện pháp giảm thiểu.

- `MessagePool` — log append-only thread-safe với khả năng đọc ra toàn bộ.
- `Blackboard` — pub/sub theo topic-key với subscription riêng cho từng agent.
- `ProvenanceEntry` — mỗi lần ghi ghi lại (writer, timestamp, prompt_hash, source_uri).
- `PoisoningScenario` — chạy một tác vụ nghiên cứu ba agent trong đó agent A hallucinate sai một dấu thập phân. In ra báo cáo cuối cùng.
- `Verifier` — một agent read-only re-fetch các nguồn và gắn cờ những chỗ không nhất quán. Chạy cùng kịch bản đó nhưng có sự hiện diện của verifier.

Chạy:

```
python3 code/main.py
```

Output kỳ vọng:
- Lần chạy 1 (không có verifier): con số 42% bị hallucinate lan truyền vào báo cáo cuối cùng.
- Lần chạy 2 (có verifier): verifier gắn cờ chỗ không nhất quán, pool được gắn nhãn "flagged", báo cáo cuối cùng có kèm bản đính chính.

## Áp dụng

`outputs/skill-memory-auditor.md` là một skill audit thiết kế shared-memory của bất kỳ hệ multi-agent nào về provenance, versioning, và sự tách biệt của verifier. Chạy skill này trên các kiến trúc multi-agent mới trước khi đưa vào production.

## Triển khai

Với bất kỳ thiết kế shared-memory nào:

- Ghi lại provenance cho mỗi lần ghi: `(writer, timestamp, prompt_hash, tool_calls_cited, source_uri)`.
- Làm cho log là append-only. Các correction là entry mới tham chiếu tới entry đã bị thay thế.
- Triển khai ít nhất một verifier agent read-only với quyền truy cập nguồn độc lập.
- Route output của verifier sang một kênh riêng biệt, không đưa ngược lại vào shared pool.
- Log lại tỷ lệ các lần ghi là supersession (thay thế), tỷ lệ này tăng lên là bằng chứng sớm của các pattern hallucination.

## Bài tập

1. Chạy `code/main.py`. Xác nhận lần chạy 1 lan truyền hallucination còn lần chạy 2 bắt được nó.
2. Thêm một hallucination thứ hai: agent B bịa ra kích thước một dataset. Verifier nên bắt được cả hai lỗi mà không cần được tinh chỉnh riêng cho từng loại.
3. Chuyển từ full pool sang blackboard với các topic partition (`prices`, `summaries`, `analyses`). Topic partitioning khiến những kịch bản poisoning nào khó thực hiện hơn, và với những kịch bản nào thì nó không giúp ích gì?
4. Đọc Hayes-Roth (1985, "A Blackboard Architecture for Control"). Xác định hai control pattern từ bài báo mà bài học này chưa đề cập, và các hệ thống năm 2026 sẽ được lợi từ chúng.
5. Đọc CA-MCP (arXiv:2601.11595). Ánh xạ Shared Context Store của nó vào class `MessagePool` hoặc `Blackboard` trong `code/main.py`. CA-MCP bổ sung thêm những primitive nào lên trên?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Message pool | "Lịch sử chat được chia sẻ" | Log append-only mà mọi agent đều đọc. Minh bạch hoàn toàn, scale kém. |
| Blackboard | "Không gian làm việc chung" | Pub/sub theo topic-key. Các agent subscribe vào những topic liên quan. Scale xa hơn. |
| Provenance | "Ai đã viết gì" | Metadata trên mỗi lần ghi: writer, timestamp, prompt, nguồn. |
| Memory poisoning | "Hallucination lan truyền" | Lỗi của một agent đi vào shared state, các agent downstream coi đó là sự thật. |
| Append-only | "Không update tại chỗ" | Các correction là entry mới thay thế entry cũ. Bảo toàn audit trail. |
| Unwritable verifier | "Kiểm toán viên độc lập" | Agent read-only re-fetch nguồn và gắn cờ những chỗ không nhất quán. |
| Projection | "View có phạm vi giới hạn" | View riêng cho từng agent, được tính từ global state. Reducer của LangGraph là trường hợp kinh điển. |
| Knowledge Source | "Agent chuyên biệt" | Thuật ngữ năm 1985 của Hayes-Roth chỉ một participant trong blackboard. |

## Đọc thêm

- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — MAST taxonomy; memory poisoning là một sub-family của coordination failure
- [CA-MCP — Context-Aware Multi-Server MCP](https://arxiv.org/abs/2601.11595) — Shared Context Store cho các MCP server phối hợp
- [Matrix — decentralized multi-agent framework](https://arxiv.org/abs/2511.21686) — blackboard dựa trên message-queue không cần orchestrator trung tâm
- [LangGraph state and reducers](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — pattern per-agent projection trong production
- [Anthropic — How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — ghi chú về provenance và verification từ một triển khai production
