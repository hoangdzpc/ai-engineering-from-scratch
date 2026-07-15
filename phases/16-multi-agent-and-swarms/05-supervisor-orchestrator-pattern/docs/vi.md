# Supervisor / Orchestrator-Worker Pattern

> Một lead agent lập kế hoạch và phân công công việc; các worker chuyên biệt thực thi song song trong các context riêng và báo cáo kết quả về. Đây chính là pattern đứng sau hệ thống Research của Anthropic (Claude Opus 4 làm lead, Sonnet 4 làm subagent), được đo đạc cho kết quả cải thiện +90.2% so với Opus 4 chạy đơn agent trên các bộ eval nghiên cứu nội bộ. Bài viết engineering của Anthropic cho biết 80% phương sai (variance) trên BrowseComp được giải thích chỉ bằng lượng token sử dụng, tức là multi-agent thắng phần lớn nhờ mỗi subagent được cấp một context window hoàn toàn mới. Bài học này xây dựng supervisor pattern từ các thành phần nguyên thủy (primitives) và trình bày các bài học engineering năm 2026 rút ra từ các triển khai thực tế (production).

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python (stdlib, `threading`)
**Điều kiện tiên quyết:** Phase 16 · 04 (Primitive Model)
**Thời lượng:** ~75 phút

## Vấn đề

Research là dạng task điển hình mà các hệ thống single-agent thường thất bại. Bạn hỏi "điều gì đã thay đổi trong các hệ thống multi-agent giữa năm 2023 và 2026?" Một single agent sẽ đọc lần lượt năm bài báo, lấp đầy nửa context bằng nội dung của chúng, rồi sau đó phải suy luận trên tất cả cùng lúc. Nó sẽ quên bài báo đầu tiên khi đọc đến bài thứ năm. Nó không thể xử lý song song.

Supervisor pattern giải quyết vấn đề này: một lead agent lập kế hoạch tìm kiếm, phân công từng câu hỏi con (sub-question) cho một worker, rồi tổng hợp lại. Mỗi worker có context window 200k token riêng cho một câu hỏi hẹp. Lead không bao giờ nhìn thấy nội dung bài báo gốc, chỉ thấy bản tóm tắt từ các worker.

Hệ thống Research production của Anthropic ghi nhận mức cải thiện +90.2% trên các bộ eval nghiên cứu nội bộ so với Opus 4 chạy đơn agent. Cũng bài viết đó cho biết 80% phương sai trên BrowseComp được giải thích chỉ bằng *lượng token sử dụng*. Context mới (fresh context) cho mỗi subagent là cơ chế chính đứng sau kết quả này.

## Khái niệm

### Pattern

```
                 ┌──────────────┐
                 │   Lead       │  plans, decomposes,
                 │  (Opus 4)    │  synthesizes
                 └──┬────┬───┬──┘
                    │    │   │
            ┌───────┘    │   └───────┐
            ▼            ▼           ▼
      ┌─────────┐  ┌─────────┐  ┌─────────┐
      │ Worker1 │  │ Worker2 │  │ Worker3 │
      │(Sonnet) │  │(Sonnet) │  │(Sonnet) │
      └─────────┘  └─────────┘  └─────────┘
         fresh       fresh        fresh
         context     context      context
```

Lead không bao giờ đọc tài liệu gốc. Các worker không thấy công việc của nhau cho đến khi lead tổng hợp. Mỗi mũi tên là một lượt bàn giao (handoff) với một artifact hẹp.

### Vì sao pattern này hiệu quả

Có ba cơ chế chính:

1. **Fresh context cho mỗi subagent.** Một worker đang tìm hiểu "nguồn gốc của FIPA-ACL" không phải mang theo 40k token mà lead đã tốn để lập kế hoạch. Nó được cấp một window 200k token cho đúng một câu hỏi.
2. **Chuyên biệt hóa qua prompt.** Prompt của lead là "phân rã và tổng hợp" (decompose and synthesize), chứ không phải "nghiên cứu" (research). Prompt của mỗi worker thì hẹp: "tìm hiểu điều gì đã thay đổi ở X." Prompt tập trung sẽ tạo ra output tập trung.
3. **Song song hóa (parallelism).** Các worker chạy đồng thời. Thời gian thực tế (wall-clock time) xấp xỉ `max(worker_times) + plan + synthesis`, chứ không phải `sum(worker_times)`.

### Các bài học engineering (Anthropic 2025)

Bài viết của Anthropic liệt kê một số bài học production vẫn còn phù hợp trong 2026:

- **Điều chỉnh mức độ nỗ lực theo độ phức tạp của query.** Query đơn giản: một agent, 3-10 lần gọi tool. Query phức tạp: 10+ agent. Việc ước lượng này phải do lead thực hiện, không phải do bên gọi (caller).
- **Rộng trước, hẹp sau (broad then narrow).** Phân rã thành các câu hỏi con rộng trước, sau đó sinh thêm worker cho từng câu hỏi con nếu câu trả lời đòi hỏi phải đào sâu hơn.
- **Rainbow deployment.** Các agent chạy dài hạn và có trạng thái (stateful). Mô hình blue-green truyền thống không phù hợp. Anthropic dùng rainbow: rollout dần các phiên bản mới trong khi các phiên bản cũ rút lui từ từ (drain).
- **Lượng token chi phối chi phí.** Multi-agent tiêu tốn khoảng 15 lần lượng token so với single-agent. Chỉ nên chạy khi giá trị của task xứng đáng với chi phí đó.

### Bước ngoặt của LangGraph

Ban đầu LangGraph cung cấp thư viện `langgraph-supervisor` với helper cấp cao `create_supervisor`. Đến năm 2025, LangChain chuyển khuyến nghị sang việc triển khai supervisor pattern trực tiếp qua tool-calling, vì tool call cho phép kiểm soát tốt hơn *những gì supervisor nhìn thấy* (context engineering). Thư viện cũ vẫn hoạt động; tài liệu hiện nay khuyến nghị dùng dạng tool-calling.

### Các chế độ thất bại (failure mode)

- **Lead ảo giác (hallucinate) kế hoạch.** Nếu lead sinh ra các câu hỏi con không thực sự phân rã đúng câu hỏi gốc, các worker sẽ nghiên cứu rất chính xác nhưng lại nhắm sai mục tiêu.
- **Worker khám phá quá đà (over-explore).** Nếu không có ranh giới phạm vi (scope boundary) rõ ràng, worker sẽ trôi ra ngoài câu hỏi con được giao và làm nhiễu bước tổng hợp.
- **Xung đột khi tổng hợp (synthesis conflict).** Hai worker trả về các dữ kiện mâu thuẫn nhau. Lead phải hoặc hỏi lại (thêm một vòng), hoặc ghi nhận rõ sự bất đồng đó. Việc âm thầm chọn một bên là kiểu thất bại tệ nhất, vì người dùng sẽ không bao giờ biết có sự bất đồng xảy ra.

### Khi nào supervisor không phù hợp

- **Task tuần tự.** Nếu bước 2 thực sự cần output của bước 1, song song hóa không mang lại lợi ích gì. Hãy dùng pipeline (CrewAI Sequential, LangGraph linear graph).
- **Query đơn giản.** Single-agent xử lý nhanh hơn và rẻ hơn. Hãy dùng bước kiểm tra "điều chỉnh mức độ nỗ lực" của lead trước khi sinh worker.
- **Yêu cầu tính xác định nghiêm ngặt (strict determinism).** Supervisor dùng cơ chế phân công do LLM lựa chọn. Static graph phù hợp hơn khi việc audit/replay quan trọng hơn khả năng thích ứng.

```figure
supervisor-hierarchy
```

## Thực hành xây dựng

`code/main.py` triển khai một supervisor điều phối ba worker chạy song song bằng `threading`. Lead phân rã một query thành các câu hỏi con, các worker chạy đồng thời trên từng câu hỏi con, rồi lead tổng hợp lại. Không có LLM thật, các worker chỉ được viết theo kịch bản (scripted) để mô phỏng việc fetch-and-summarize.

Cấu trúc chính:

- `Lead.plan(query)` tách một query thành 3 câu hỏi con.
- `Worker.run(sub_q)` trả về một bản tóm tắt giả (trong production có thể thay bằng bất kỳ agent nào có dùng tool).
- `Lead.run(query)` khởi chạy các worker trong các thread, join lại rồi tổng hợp.

Chạy:

```
python3 code/main.py
```

Output hiển thị kế hoạch, các trace song song của worker kèm timestamp bắt đầu/kết thúc, và bản tổng hợp cuối cùng. Bạn có thể thấy lợi ích về wall-clock: ba worker mất 0.3 giây mỗi cái nhưng chạy song song chỉ mất khoảng 0.35 giây, thay vì 0.9 giây.

## Ứng dụng thực tế

`outputs/skill-supervisor-designer.md` nhận một query từ người dùng và tạo ra một thiết kế theo supervisor pattern: system prompt của lead, vai trò của các worker, quy tắc phân rã câu hỏi con, và template cho bước tổng hợp. Hãy dùng file này trước khi xây dựng một hệ thống agent kiểu nghiên cứu (research-style) mới.

## Triển khai thực tế

Checklist trước khi triển khai (deploy) một supervisor pattern:

- **Ghép model (model pairing).** Lead dùng model ở tier reasoning (nhóm Opus, nhóm `o3`). Worker dùng model nhanh hơn, rẻ hơn (Sonnet, `o4-mini`).
- **Timeout cho worker.** Bất kỳ worker nào chạy quá 2 lần thời gian chạy trung vị (median runtime) sẽ bị kill; lead sẽ hoặc sinh lại (re-spawn) với phạm vi hẹp hơn, hoặc tiếp tục mà không cần worker đó.
- **Giới hạn token cho mỗi worker.** Đặt một giới hạn cứng (chẳng hạn 10 lần input dự kiến của bước tổng hợp) để tránh một worker chạy loạn (runaway) làm vượt ngân sách.
- **Khả năng quan sát (observability).** Trace lại kế hoạch của lead, các lần gọi tool của từng worker, và bước tổng hợp. Đây là cơ sở cho mọi việc debug về sau.
- **Rainbow rollout.** Các agent chạy dài hạn có trạng thái cần chuyển đổi phiên bản dần dần, chứ không phải hot swap.

## Bài tập

1. Chạy `code/main.py`, sau đó chỉnh lead để sinh 5 worker thay vì 3. Quan sát ảnh hưởng lên wall-clock. Với số lượng worker bao nhiêu thì chi phí sinh worker (spawn overhead) vượt qua lợi ích của việc chạy song song trong demo này?
2. Triển khai timeout cho worker: kill bất kỳ worker nào chạy lâu hơn 0.5 giây và để lead tổng hợp các kết quả còn lại. Bạn cần khả năng quan sát nào để biết một worker đã bị cắt?
3. Thêm bước phát hiện xung đột vào phần tổng hợp của lead: nếu hai worker trả về câu trả lời mâu thuẫn nhau, lead sẽ ghi nhận sự bất đồng thay vì chọn một bên. Làm sao để phát hiện mâu thuẫn mà không cần gọi LLM?
4. Đọc bài viết engineering về hệ thống Research của Anthropic. Liệt kê ba thực hành mà demo đơn giản này cần áp dụng thêm để có thể chạy trong production.
5. So sánh `create_supervisor` (legacy) của LangGraph với khuyến nghị mới dùng tool-calling. Cách nào cho bạn khả năng kiểm soát tốt hơn về những gì supervisor nhìn thấy? Vì sao Anthropic chỉ truyền các câu trả lời con (sub-answer) vào bước tổng hợp mà không truyền toàn bộ context gốc của worker?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Supervisor | "Lead agent" | Một orchestrator agent lập kế hoạch, phân công, và tổng hợp. Bản thân nó không trực tiếp làm công việc. |
| Worker | "Subagent" | Một agent tập trung, được supervisor gọi với phạm vi hẹp và có context window riêng. |
| Orchestrator-worker | "Supervisor pattern" | Cùng một khái niệm, chỉ khác tên gọi. Tài liệu 2026 dùng cả hai cách gọi. |
| Fresh context | "Clean window" | Context của một worker bắt đầu từ system prompt và câu hỏi được giao, không kế thừa lịch sử của lead. |
| Rainbow deployment | "Gradual rollout" | Các agent chạy dài hạn có trạng thái cần rút lui và thay thế theo phiên bản (versioned drain-and-replace), không phải blue-green. |
| Token dominance | "Context is the variable" | 80% phương sai của các eval nghiên cứu đến từ tổng lượng token dùng, không phải từ việc chọn model, theo Anthropic. |
| Scale effort | "Match agent count to complexity" | Lead ước lượng độ khó của query, từ đó sinh 1 hoặc 10+ worker tương ứng. |
| Synthesis conflict | "Workers disagree" | Hai worker trả về dữ kiện mâu thuẫn nhau; lead phải nêu rõ sự bất đồng, không được âm thầm chọn một bên. |

## Đọc thêm

- [Anthropic engineering — How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) - tài liệu tham chiếu production cho supervisor pattern
- [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) - tool-calling supervisor hiện là dạng được khuyến nghị
- [LangGraph supervisor reference](https://reference.langchain.com/python/langgraph-supervisor) - helper cũ, vẫn được dùng trong production năm 2026
- [OpenAI cookbook — Orchestrating Agents: Routines and Handoffs](https://developers.openai.com/cookbook/examples/orchestrating_agents) - biến thể supervisor dựa trên handoff
