# Parallel Tool Calls và Streaming với Tools

> Ba lượt tra cứu thời tiết độc lập mà chạy tuần tự thì tốn ba round trip. Chạy song song, tổng thời gian rút gọn về đúng bằng lượt gọi chậm nhất. Mọi provider hàng đầu hiện nay đều có thể phát ra nhiều tool call trong cùng một turn. Lợi ích là có thật, nhưng phần "ống dẫn" đằng sau lại khá tinh vi. Bài học này đi qua cả hai nửa: fan-out song song và việc ráp lại argument được streaming, với trọng tâm đặt vào cái bẫy correlation theo id.

**Loại:** Build
**Ngôn ngữ:** Python (thư viện chuẩn, thread pool + streaming harness)
**Kiến thức cần trước:** Phase 13 · 02 (function calling deep dive)
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Giải thích tại sao `parallel_tool_calls: true` tồn tại và khi nào nên tắt nó.
- Correlate (khớp) các chunk argument được stream với đúng tool-call id trong lúc fan-out song song.
- Ráp lại các chuỗi `arguments` chưa hoàn chỉnh thành JSON đầy đủ mà không parse quá sớm.
- Chạy một benchmark tra cứu thời tiết ba thành phố để chứng minh chênh lệch độ trễ giữa tuần tự và song song.

## Vấn đề

Nếu không có parallel calls, một agent trả lời câu "thời tiết ở Bengaluru, Tokyo, và Zurich thế nào" sẽ làm như sau:

```
user -> LLM
LLM -> call get_weather(Bengaluru)
host -> run executor, reply with result
LLM -> call get_weather(Tokyo)
host -> run executor, reply with result
LLM -> call get_weather(Zurich)
host -> run executor, reply with result
LLM -> final text answer
```

Ba round trip LLM, mỗi round trip còn phải cộng thêm độ trễ của executor. Tổng thời gian thực tế xấp xỉ gấp 4 lần thời gian lý tưởng.

Với parallel calls:

```
user -> LLM
LLM -> call get_weather(Bengaluru); call get_weather(Tokyo); call get_weather(Zurich)
host -> run all three executors concurrently, reply with three results
LLM -> final text answer
```

Chỉ một round trip LLM. Thời gian executor bằng giá trị lớn nhất trong ba, chứ không phải tổng của ba. Các benchmark thực tế trên OpenAI, Anthropic, và Gemini cho thấy mức giảm 60 đến 70 phần trăm wall-clock time trên các workload dạng fan-out.

Cái giá phải trả là độ phức tạp trong việc correlation. Khi ba lượt gọi hoàn tất không theo thứ tự, kết quả trả về của bạn phải mang đúng `tool_call_id` tương ứng để model có thể ghép nối chính xác. Khi kết quả được streaming, bạn phải ráp các mảnh argument rời rạc thành JSON hoàn chỉnh trước khi thực thi. Gemini 3 bổ sung id duy nhất một phần cũng vì lý do thực tế: hai lượt gọi song song đến cùng một tool trước đây không thể phân biệt được với nhau.

## Khái niệm

### Bật chế độ parallel

- **OpenAI.** `parallel_tool_calls: true` mặc định bật. Đặt `false` để buộc chạy tuần tự.
- **Anthropic.** Chạy song song qua `disable_parallel_tool_use: false` (mặc định bật từ Claude 3.5 trở lên). Đặt `true` để chạy tuần tự.
- **Gemini.** Luôn có khả năng chạy song song; `tool_config.function_calling_config.mode = "AUTO"` cho phép model tự quyết định.

Nên tắt chế độ song song khi các tool có phụ thuộc thứ tự (`create_file` rồi mới `write_file`), khi output của một lượt gọi làm input cho lượt khác, hoặc khi rate limiter không chịu nổi việc fan-out.

### Correlation theo id

Mỗi lượt gọi mà model phát ra đều có một `id`. Mỗi kết quả mà host trả về phải chứa đúng id đó. Thiếu điều này, kết quả sẽ trở nên mơ hồ, không rõ thuộc về lượt gọi nào.

- **OpenAI.** `tool_call_id` trên mỗi message role tool.
- **Anthropic.** `tool_use_id` trên mỗi block `tool_result`.
- **Gemini.** `id` trên mỗi `functionResponse` (từ Gemini 3 trở lên; Gemini 2 khớp theo name, dẫn đến lỗi khi có nhiều lượt gọi song song cùng tên).

### Chạy các lượt gọi đồng thời

Host chạy executor của từng lượt gọi trên một thread, coroutine, hoặc remote worker riêng. Harness đơn giản nhất dùng thread pool; môi trường production thường dùng asyncio với `asyncio.gather` hoặc structured concurrency. Thứ tự hoàn tất là không thể đoán trước, id chính là thứ để định danh.

Một lỗi thường gặp: trả kết quả theo đúng thứ tự trong danh sách lượt gọi thay vì theo thứ tự hoàn tất thực tế. Cách này thường vẫn chạy được vì model chỉ quan tâm đến `tool_call_id`, nhưng nếu một kết quả bị rớt hoặc bị lặp, việc gửi sai thứ tự sẽ khiến việc debug khó khăn hơn nhiều. Nên ưu tiên trả kết quả theo thứ tự hoàn tất, kèm id rõ ràng.

### Streaming tool calls

Khi model streaming, `arguments` đến theo từng mảnh nhỏ. Ba luồng chunk riêng biệt của ba lượt gọi song song sẽ đan xen nhau trên cùng một kênh truyền. Bạn cần một accumulator (bộ tích lũy) riêng cho mỗi id.

Hình dạng dữ liệu theo từng provider:

- **OpenAI.** Mỗi chunk là `choices[0].delta.tool_calls[i].function.arguments` (một chuỗi chưa hoàn chỉnh). Chunk mang theo `index` (vị trí trong danh sách lượt gọi). Bạn tích lũy theo từng index, đọc `id` khi nó xuất hiện lần đầu, và parse JSON khi `finish_reason = "tool_calls"`.
- **Anthropic.** Các stream event gồm `message_start`, sau đó là một `content_block_start` cho mỗi block có type `tool_use` (chứa id, name, input rỗng). Các event `content_block_delta` mang theo chunk `input_json_delta`. `content_block_stop` đóng từng block lại.
- **Gemini.** `streamFunctionCallArguments` (từ Gemini 3 trở lên) phát ra các chunk kèm `functionCallId` để các lượt gọi có thể đan xen mà vẫn tách bạch được. Trước Gemini 3, streaming chỉ trả về mỗi lần một lượt gọi hoàn chỉnh.

### JSON chưa hoàn chỉnh và cái bẫy parse quá sớm

Bạn không thể parse `arguments` cho đến khi nó hoàn chỉnh. Một JSON chưa hoàn chỉnh như `{"city": "Beng` không hợp lệ và sẽ gây lỗi. Điều kiện chốt đúng đắn là tín hiệu kết thúc lượt gọi của provider: `finish_reason = "tool_calls"` của OpenAI, `content_block_stop` của Anthropic, hoặc sự kiện kết thúc stream của Gemini. Chỉ khi đó mới thử `json.loads`. Một cách tiếp cận chắc chắn hơn là dùng một incremental JSON parser, phát ra event ngay khi cấu trúc hoàn tất; tài liệu streaming của OpenAI khuyến nghị cách này để tạo UX hiển thị chỉ báo "đang suy nghĩ" theo thời gian thực. Đếm số ngoặc nhọn (brace-counting) không đáng tin cậy như một phép kiểm tra tính hoàn chỉnh (dấu ngoặc nhọn nằm trong chuỗi có dấu ngoặc kép hoặc nội dung escape có thể gây false positive) và chỉ nên dùng như một cách heuristic để debug không chính thức.

### Hoàn tất không theo thứ tự

```
call_A: fast API, returns first
call_B: slow API, returns second
call_C: median API, returns third
```

Reply từ host vẫn phải trích dẫn đúng id:

```
[{role: "tool", tool_call_id: "call_A", content: ...},
 {role: "tool", tool_call_id: "call_B", content: ...},
 {role: "tool", tool_call_id: "call_C", content: ...}]
```

Thứ tự trong reply không ảnh hưởng đến tính đúng đắn trên OpenAI hay Anthropic. Gemini cũng chấp nhận bất kỳ thứ tự nào miễn là id khớp.

### Benchmark: tuần tự so với song song

Harness trong `code/main.py` mô phỏng ba executor với độ trễ 400, 600, và 800 ms. Chạy tuần tự mất tổng cộng 1800 ms. Chạy song song mất max(400, 600, 800) = 800 ms. Chênh lệch này là một hằng số, không tỷ lệ thuận, nên mức tiết kiệm càng lớn khi số lượng tool càng nhiều.

Lưu ý thực tế: các lượt gọi song song gây áp lực lên các API downstream. Một fan-out 10 chiều đến một service bị giới hạn rate limit sẽ thất bại. Phase 13 · 17 sẽ nói về backpressure ở tầng gateway; retry semantics được dự kiến đưa vào một phase trong tương lai.

### Wall-clock của streaming fan-out

Nếu bản thân model streaming, bạn có thể bắt đầu thực thi ngay khi arguments của một lượt gọi hoàn tất, thay vì chờ tất cả các lượt gọi kết thúc. Đây là một tối ưu hóa mà OpenAI có tài liệu mô tả nhưng không phải SDK nào cũng expose ra. Harness trong bài học này thực hiện đúng điều đó: ngay khi luồng stream mô phỏng cho ra một argument object hoàn chỉnh, host lập tức kích hoạt lượt gọi đó.

## Thực hành

`code/main.py` gồm hai nửa. Nửa đầu chạy ba lượt gọi thời tiết mô phỏng theo cả kiểu tuần tự lẫn song song bằng `concurrent.futures.ThreadPoolExecutor` và in ra wall-clock time. Nửa sau phát lại một response streaming giả, gồm các chunk `arguments` của ba lượt gọi song song đan xen trên một luồng, rồi ráp lại theo từng id bằng `StreamAccumulator`. Không có LLM, không có network, chỉ thuần logic ráp nối.

Những điểm cần chú ý:

- Bộ đếm giờ tuần tự cho ra 1.8 giây. Bộ đếm giờ song song cho ra 0.8 giây với cùng độ trễ giả lập.
- Accumulator xử lý được các chunk đến không theo thứ tự bằng cách buffer theo từng id và chỉ parse khi JSON của lượt gọi đó đã hoàn chỉnh.
- Executor được kích hoạt ngay khi arguments của một id hoàn tất, chứ không phải đợi tất cả các stream kết thúc.

## Ship It

Bài học này tạo ra `outputs/skill-parallel-call-safety-check.md`. Với một tool registry cho trước, skill này rà soát xem tool nào an toàn để chạy song song, tool nào có phụ thuộc thứ tự, và tool nào có thể làm quá tải rate limit downstream, sau đó trả về một registry đã cập nhật với cờ `parallel_safe` cho từng tool.

## Bài tập

1. Chạy `code/main.py` và thay đổi các độ trễ mô phỏng. Xác nhận rằng tỉ lệ song song trên tuần tự xấp xỉ `max/sum` (các lần chạy thực tế có thể lệch nhẹ so với lý tưởng do lịch trình của thread, quá trình serialization, và overhead của harness). Với phân bố độ trễ nào thì chạy song song không còn ý nghĩa nữa?

2. Mở rộng accumulator để xử lý trường hợp "lượt gọi bị hủy giữa chừng khi đang stream" bằng cách xóa buffer của nó và phát ra một event `cancelled`. Provider nào có tài liệu mô tả rõ ràng trường hợp này? Kiểm tra ngữ nghĩa của `content_block_stop` bên Anthropic và hành vi `finish_reason: "length"` bên OpenAI.

3. Thay thread pool bằng `asyncio.gather`. Benchmark cả hai cách. Bạn sẽ thấy asyncio có lợi thế nhỏ nhờ chi phí context-switch thấp hơn, nhưng chỉ khi các executor thực sự thực hiện I/O.

4. Chọn hai tool không nên chạy song song (ví dụ `create_file` rồi mới `write_file`). Thêm một đồ thị `ordering_dependency` vào registry và dùng đồ thị đó để chặn việc fan-out song song. Đây là cơ chế tối thiểu cho việc lập lịch có nhận biết phụ thuộc (dependency-aware scheduling), thứ mà một phase agent-engineering trong tương lai sẽ chính thức hóa.

5. Đọc phần parallel-function-calling của OpenAI và tài liệu `disable_parallel_tool_use` của Anthropic. Xác định loại tool thực tế duy nhất mà Anthropic khuyến nghị nên tắt chế độ song song. (Gợi ý: các thay đổi có hệ quả (consequential mutations) trên cùng một resource.)

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Parallel tool calls | "Fan-out trong một turn" | Model phát ra nhiều tool call trong cùng một assistant message |
| `parallel_tool_calls` | "Cờ của OpenAI" | Bật hoặc tắt việc phát ra nhiều lượt gọi cùng lúc |
| `disable_parallel_tool_use` | "Cờ nghịch đảo của Anthropic" | Cờ opt-out; mặc định chạy song song đã được bật |
| Tool call id | "Handle để correlation" | Định danh riêng cho từng lượt gọi mà message kết quả phải lặp lại |
| Accumulator | "Bộ đệm stream" | Bộ đệm chuỗi theo từng id cho các chunk `arguments` chưa hoàn chỉnh |
| Out-of-order completion | "Ai xong trước thì tính trước" | Các lượt gọi song song hoàn tất theo thứ tự không thể đoán trước; id là thứ kết nối chúng lại |
| Dependency graph | "Ràng buộc thứ tự" | Các tool mà output của tool này là input của tool khác; không thể chạy song song |
| Parse-early trap | "JSON.parse nổ tung" | Việc cố parse một chuỗi `arguments` chưa hoàn chỉnh |
| `streamFunctionCallArguments` | "Tính năng của Gemini 3" | Các chunk argument được stream, mỗi lượt gọi có id riêng |
| Completion-order reply | "Không cần chờ hết" | Trả kết quả ngay khi chúng đến, gắn kèm id tương ứng |

## Đọc thêm

- [OpenAI, Parallel function calling](https://platform.openai.com/docs/guides/function-calling#parallel-function-calling), hành vi mặc định và cờ opt-out
- [Anthropic, Tool use: implementing tool use](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/implementing-tool-use), `disable_parallel_tool_use` và cách gộp kết quả
- [Google, Gemini function calling parallel section](https://ai.google.dev/gemini-api/docs/function-calling), các lượt gọi song song correlation theo id từ Gemini 3
- [OpenAI, Streaming responses with tools](https://platform.openai.com/docs/api-reference/responses-streaming), ráp lại argument theo từng chunk cho streaming của OpenAI
- [Anthropic, Streaming messages](https://docs.anthropic.com/en/api/messages-streaming), `content_block_delta` với `input_json_delta`
