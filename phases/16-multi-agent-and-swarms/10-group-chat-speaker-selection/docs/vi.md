# Group Chat và Speaker Selection

> AutoGen GroupChat và AG2 GroupChat cùng chia sẻ một cuộc hội thoại giữa N agent; một selector function (LLM, round-robin, hoặc custom) sẽ chọn ai là người nói tiếp theo. Đây chính là nguyên mẫu (archetype) của emergent multi-agent conversation, các agent không biết trước vai trò của mình trong một graph tĩnh, chúng chỉ phản ứng lại với shared pool. Ngữ nghĩa GroupChat của AutoGen v0.2 được bảo tồn trong bản fork AG2, còn AutoGen v0.4 đã viết lại toàn bộ theo mô hình event-driven actor. Microsoft đã đưa AutoGen vào chế độ maintenance mode từ tháng 2 năm 2026 và hợp nhất nó với Semantic Kernel thành Microsoft Agent Framework (RC tháng 2 năm 2026). Primitive GroupChat vẫn tồn tại ở cả hai nhánh AG2 và Microsoft Agent Framework, học một lần, dùng ở mọi nơi.

**Loại:** Learn + Build
**Ngôn ngữ:** Python (stdlib)
**Yêu cầu trước:** Phase 16 · 04 (Primitive Model)
**Thời gian:** ~60 phút

## Vấn đề

Các graph tĩnh (LangGraph) rất phù hợp khi workflow đã được biết trước. Nhưng các cuộc hội thoại thực tế thì không tĩnh như vậy: đôi khi coder hỏi reviewer, đôi khi hỏi researcher, đôi khi hỏi writer. Nếu hardcode mọi khả năng handoff có thể xảy ra thì số lượng edge sẽ bùng nổ. Điều bạn thực sự muốn là *các agent phản ứng với một shared pool*, với một function nào đó quyết định ai sẽ nói tiếp theo.

Đó chính xác là những gì AutoGen GroupChat làm.

## Khái niệm

### Hình dạng tổng quan

```
              ┌─── shared pool ────┐
              │   m1  m2  m3  ...  │
              └─────────┬──────────┘
                        │ (everyone reads all)
      ┌───────┬─────────┼─────────┬───────┐
      ▼       ▼         ▼         ▼       ▼
    Agent A  Agent B  Agent C  Agent D  Selector
                                           │
                                           ▼
                                  "next speaker = C"
```

Mọi agent đều nhìn thấy mọi message. Một selector function được gọi ở mỗi turn để chọn ai sẽ nói tiếp theo.

### Ba dạng selector

**Round-robin.** Chu kỳ cố định. Có tính deterministic. Mở rộng tuyến tính theo N nhưng bỏ qua ngữ cảnh, coder vẫn được đến lượt kể cả khi chủ đề đang là legal review.

**LLM-selected.** Một lệnh gọi LLM đọc pool gần nhất và trả về speaker tiếp theo phù hợp nhất. Có nhận biết ngữ cảnh (context-aware) nhưng chậm, mỗi turn lại tốn thêm một lệnh gọi LLM. Đây là mặc định của AutoGen.

**Custom.** Một Python function với bất kỳ logic nào bạn muốn. Điển hình: LLM-selected kết hợp với fallback rule (ví dụ: "luôn nhường lượt cho verifier ngay sau coder").

### API ConversableAgent

```
agent = ConversableAgent(
    name="coder",
    system_message="You write Python.",
    llm_config={...},
)
chat = GroupChat(agents=[coder, reviewer, tester], messages=[])
manager = GroupChatManager(groupchat=chat, llm_config={...})
```

`GroupChatManager` nắm giữ selector. Khi một agent hoàn thành lượt của mình, manager gọi selector, selector trả về agent tiếp theo. Vòng lặp tiếp tục cho đến khi gặp điều kiện dừng (termination condition).

### Điều kiện dừng (Termination)

Ba mẫu phổ biến:

- **Giới hạn số round tối đa.** Đặt cap cứng cho tổng số turn.
- **Token "TERMINATE".** Agent có thể phát ra một message sentinel; manager dừng lại khi nó xuất hiện.
- **Kiểm tra đã đạt mục tiêu (goal-reached check).** Một verifier nhẹ chạy ở mỗi turn và dừng chat khi hoàn tất.

### Sự phân tách AutoGen → AG2 và cuộc hợp nhất Microsoft Agent Framework

Đầu năm 2025, Microsoft bắt đầu viết lại AutoGen (v0.4) theo mô hình event-driven actor. Cộng đồng đã fork ngữ nghĩa GroupChat của AutoGen v0.2 thành AG2, giữ nguyên API mà những người dùng sớm đã tích hợp.

Vào tháng 2 năm 2026, Microsoft thông báo AutoGen sẽ chuyển sang chế độ maintenance mode, với mô hình event-driven actor được hợp nhất vào **Microsoft Agent Framework** (RC tháng 2 năm 2026, hiện đã hợp nhất cùng Semantic Kernel). Khái niệm GroupChat vẫn tồn tại ở cả hai nhánh, chỉ khác nhau ở chi tiết triển khai. AG2 là upstream được ưu tiên cho code tương thích với v0.2.

### Khi nào GroupChat phù hợp

- **Các cuộc hội thoại mang tính emergent.** Bạn không muốn phải nối dây (pre-wire) sẵn mọi khả năng ai sẽ nói tiếp theo.
- **Các tác vụ pha trộn vai trò (role-mixing).** Coder hỏi researcher, researcher hỏi archivist, archivist lại hỏi ngược lại coder. Luồng đi không phải là một DAG.
- **Giải quyết vấn đề mang tính khám phá.** Hãy nghĩ tới "buổi họp brainstorm" chứ không phải "dây chuyền lắp ráp".

### Khi nào nó thất bại

- **Yêu cầu tính deterministic nghiêm ngặt.** Selector dùng LLM có thể không nhất quán. Cùng một prompt, chạy khác lần, ra speaker tiếp theo khác nhau.
- **Hiệu ứng sycophancy dây chuyền.** Các agent có xu hướng nhường theo bất kỳ ai nói với giọng tự tin nhất. Cần counter-prompt một cách rõ ràng.
- **Context bị phình to (context bloat).** Mỗi agent đều đọc mọi message; sau 10 turn thì context đã trở nên rất lớn. Hãy dùng projection (Lesson 15) để giới hạn phạm vi view.
- **Hot speaker.** Một agent chiếm ưu thế trong cuộc hội thoại vì selector thiên vị các sở trường của nó. Hãy đưa speaker balance vào làm một tính năng của selector.

### Group chat so với supervisor

Cùng những primitive, nhưng khác nhau ở mặc định:

- Supervisor: một agent lên kế hoạch, các agent khác thực thi. Selector là "hỏi planner phải làm gì".
- Group chat: mọi agent đều ngang hàng (peer); selector là một function trên shared pool.

Cả hai đều dùng bốn primitive từ Lesson 04. Group chat mặc định dùng LLM-selected orchestration và full-pool shared state.

## Xây Dựng Nó

`code/main.py` triển khai một GroupChat từ đầu bằng stdlib. Ba agent (coder, reviewer, manager), có biến thể round-robin và LLM-selected, cùng cơ chế dừng dựa trên token `TERMINATE`.

Bản demo in ra transcript của cuộc hội thoại kèm theo dấu vết quyết định (decision trace) của selector cho cả hai biến thể.

Chạy:

```
python3 code/main.py
```

## Sử Dụng Nó

`outputs/skill-groupchat-selector.md` cấu hình một GroupChat selector cho một tác vụ cụ thể, so sánh round-robin với LLM-selected với custom, và những input nào selector nên dùng (message gần nhất, sở trường của agent, số lượt đã nói).

## Đưa Nó Vào Sản Xuất

Checklist:

- **Giới hạn số round tối đa.** Luôn luôn áp dụng. 10-20 cho các tác vụ điển hình.
- **Chỉ số cân bằng speaker (speaker-balance metric).** Theo dõi số lượt nói của mỗi agent; cảnh báo khi độ mất cân bằng vượt ngưỡng.
- **Termination token.** `TERMINATE` hoặc một verifier agent chuyên trách.
- **Projection hoặc scoped memory.** Sau khoảng 10 message, nên cân nhắc chỉ cho mỗi agent một view giới hạn phạm vi để tránh context bloat.
- **Ghi log selector.** Với các biến thể LLM-selected, hãy log cả input lẫn lựa chọn của selector. Nếu không thì việc debug gần như bất khả thi.

## Bài Tập

1. Chạy `code/main.py`. So sánh cuộc hội thoại giữa round-robin và LLM-selected. Agent nào chiếm ưu thế ở mỗi kiểu?
2. Thêm quy tắc "max-speaks-per-agent" vào selector. Nó ảnh hưởng thế nào đến transcript?
3. Triển khai cơ chế dừng goal-reached: dừng khi reviewer trả về "approved". Nó kích hoạt bao nhiêu lần trước khi chạm giới hạn round?
4. Đọc tài liệu stable của AutoGen về GroupChat (https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/design-patterns/group-chat.html). Xác định selector mặc định mà `GroupChatManager` sử dụng.
5. Đọc repo AG2 (https://github.com/ag2ai/ag2) và so sánh GroupChat v0.2 của nó với phiên bản event-driven v0.4. Thuộc tính cụ thể nào (throughput, fault-tolerance, composability) mà v0.4 bổ sung thêm?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| GroupChat | "Các agent trong một phòng chat" | Shared message pool cộng với selector function. Primitive của AutoGen / AG2. |
| Speaker selection | "Ai nói tiếp theo" | Function chọn ra agent tiếp theo. Round-robin, LLM-selected, hoặc custom. |
| GroupChatManager | "Người chủ trì cuộc họp" | Thành phần của AutoGen nắm giữ selector và lặp qua các turn. |
| ConversableAgent | "Agent cơ bản" | Base class của AutoGen; một agent có thể gửi và nhận message. |
| Termination token | "Từ khóa 'dừng'" | Chuỗi sentinel (thường là `TERMINATE`) kết thúc cuộc chat. |
| Hot speaker | "Một agent chiếm ưu thế" | Failure mode xảy ra khi selector liên tục chọn cùng một agent. |
| Context bloat | "Pool tăng trưởng không giới hạn" | Mỗi agent đều đọc mọi message trước đó; context lớn dần theo số turn. |
| Projection | "View giới hạn phạm vi" | View riêng theo vai trò vào shared pool để tránh context bloat. |

## Đọc Thêm

- [Tài liệu group chat của AutoGen](https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/design-patterns/group-chat.html), triển khai tham chiếu
- [Repo AG2](https://github.com/ag2ai/ag2), bản tiếp nối cộng đồng của AutoGen v0.2
- [Tài liệu Microsoft Agent Framework](https://microsoft.github.io/agent-framework/), phiên bản kế thừa đã hợp nhất, RC tháng 2 năm 2026
- [Release notes AutoGen v0.4](https://microsoft.github.io/autogen/stable/), chi tiết về việc viết lại theo mô hình event-driven actor
