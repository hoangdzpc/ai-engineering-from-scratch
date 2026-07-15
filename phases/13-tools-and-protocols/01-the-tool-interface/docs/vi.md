# Tool Interface, Vì Sao Agent Cần Structured I/O

> Một language model tạo ra token. Một chương trình thực hiện hành động. Khoảng cách giữa hai thứ đó chính là tool interface: một hợp đồng (contract) cho phép model yêu cầu một hành động và host thực thi nó. Mọi stack năm 2026, từ function calling trên OpenAI, Anthropic và Gemini, `tools/call` của MCP, cho đến task parts của A2A, đều chỉ là một cách encode khác nhau của cùng một four-step loop. Bài học này gọi tên loop đó và trình bày bộ máy tối thiểu để chạy nó.

**Loại:** Learn
**Ngôn ngữ:** Python (stdlib, không dùng LLM)
**Kiến thức cần có trước:** Phase 11 (LLM completion APIs)
**Thời gian:** ~45 phút

## Mục Tiêu Học Tập

- Giải thích vì sao một LLM chỉ có khả năng generate text thì không thể, tự thân nó, thực hiện hành động tác động lên thế giới thực.
- Vẽ ra four-step tool-call loop (describe → decide → execute → observe) và chỉ rõ ai phụ trách từng bước.
- Viết một tool description gồm ba phần: name, JSON Schema input, và một executor function tất định (deterministic).
- Phân biệt pure tool và side-effecting tool, đồng thời nêu rõ vì sao việc phân tách này quan trọng đối với an toàn (safety).

## Vấn Đề

Một LLM chỉ emit ra một phân phối xác suất (probability distribution) cho token tiếp theo. Đó là toàn bộ output surface của nó. Nếu bạn hỏi một chat model "thời tiết ở Bengaluru bây giờ thế nào", nó có thể viết ra một câu nghe có vẻ hợp lý, nhưng nó không thể tự gọi vào một weather API. Câu trả lời đó có thể đúng do trùng hợp, hoặc đã cũ ba ngày.

Thu hẹp khoảng cách đó chính là mục đích của tool interface. Chương trình host, có thể là agent runtime của bạn, Claude Desktop, ChatGPT, Cursor, hoặc một script tùy chỉnh, sẽ quảng bá (advertise) cho model một danh sách các tool có thể gọi được. Khi model quyết định cần thực hiện một hành động, nó sẽ emit ra một structured payload nêu tên tool và các argument của nó. Host parse payload đó, chạy tool thật sự, rồi đưa kết quả trở lại. Loop này tiếp tục cho đến khi model quyết định không cần gọi thêm nữa.

Phiên bản đầu tiên của contract này được ra mắt vào tháng 6/2023 dưới dạng parameter "functions" của OpenAI. Anthropic theo sau với các block `tool_use` trong Claude 2.1. Gemini bổ sung `functionDeclarations` vài tháng sau đó. Hiện tại mọi provider đều expose cùng một hình dạng: đầu vào là một tool list được type theo JSON Schema, đầu ra là một tool call dạng JSON payload. Model Context Protocol (tháng 11/2024) tổng quát hóa contract này để một tool registry duy nhất có thể phục vụ mọi model. A2A (tháng 4/2026, v1.0) xếp chồng cùng một primitive đó cho việc delegation giữa các agent với nhau.

Four-step loop chính là bất biến (invariant) nằm bên dưới tất cả những thứ đó. Mọi thứ khác trong Phase 13 chỉ là phần khai triển chi tiết thêm của nó.

## Khái Niệm

### Bước 1: describe

Host khai báo mỗi tool bằng ba field.

- **Name.** Một định danh ổn định, máy có thể đọc được. `get_weather`, chứ không phải "weather thing".
- **Description.** Một đoạn brief ngắn bằng ngôn ngữ tự nhiên. "Dùng khi user hỏi về điều kiện hiện tại của một thành phố cụ thể. Không dùng cho dữ liệu lịch sử."
- **Input schema.** Một JSON Schema object (draft 2020-12) mô tả các argument của tool.

Model nhận được danh sách này. Các provider hiện đại serialize các declaration này vào system prompt bằng một template riêng của từng provider, nên với vai trò caller, bạn chỉ cần làm việc với dạng structured của nó.

### Bước 2: decide

Với message của user và danh sách tool khả dụng, model chọn một trong ba hành vi sau.

1. **Trả lời trực tiếp** bằng text. Không có tool call.
2. **Gọi một hoặc nhiều tool.** Emit ra các structured call object. Với `parallel_tool_calls: true` (mặc định bật trên OpenAI và Gemini, cần opt-in trên Anthropic), model có thể emit nhiều call trong cùng một turn.
3. **Từ chối.** Structured output ở strict mode có thể tạo ra một block `refusal` có kiểu (typed) thay vì một call.

Một tool call payload có ba field ổn định: một `id` của call, một `name` của tool, và một object `arguments` dạng JSON. Trường id tồn tại để host có thể đối chiếu (correlate) kết quả trả về sau này với đúng call cụ thể, điều này quan trọng khi các parallel call trả về không theo đúng thứ tự.

### Bước 3: execute

Host nhận call, validate argument theo schema đã khai báo, rồi chạy executor. Argument không hợp lệ nghĩa là model đã hallucinate ra một field hoặc dùng sai type, đây là một failure mode rất phổ biến ở các model yếu. Các host production thường xử lý argument không hợp lệ theo một trong ba cách: fail fast và trả lỗi ngay cho model, sửa lại JSON bằng một constrained parser, hoặc retry model với thông báo lỗi validation được đưa kèm vào prompt.

Bản thân executor chỉ là code thông thường. Python, TypeScript, một shell command, một database query. Nó tạo ra một result, thường là một string nhưng cũng có thể là bất kỳ JSON value nào hoặc một structured content block (text, image, hoặc resource reference trong MCP). Result này phải serialize được.

### Bước 4: observe

Host append tool result vào conversation (dưới dạng một message có role `tool` với `id` khớp) rồi gọi lại model. Lúc này model đã có tool output nằm trong context và có thể đưa ra câu trả lời cuối cùng hoặc yêu cầu gọi thêm. Quá trình này tiếp tục cho đến khi model ngừng emit call, hoặc host chạm giới hạn an toàn về số vòng lặp (iteration count).

### Phân tách theo mức độ tin cậy

Tool có hai loại quan trọng đối với vấn đề an toàn.

- **Pure.** Chỉ đọc (read-only), tất định (deterministic), không side effect. `get_weather`, `search_docs`, `get_current_time`. An toàn để gọi một cách "phòng hờ" (speculatively).
- **Consequential.** Thay đổi state, tiêu tiền, đụng vào dữ liệu người dùng. `send_email`, `delete_file`, `execute_trade`. Bắt buộc phải có gate kiểm soát.

"Rule of Two" năm 2026 của Meta cho agent security quy định rằng một turn chỉ được kết hợp tối đa hai trong số ba yếu tố: untrusted input, sensitive data, consequential action. Tool interface chính là nơi bạn thực thi quy tắc đó, bằng cách reject call, yêu cầu user xác nhận, hoặc escalate scope. Xem Phase 13 · 15 để biết đầy đủ chương về security, và Phase 14 · 09 cho các chính sách permission ở cấp agent.

### Loop này nằm ở đâu

| Context | Ai describe | Ai decide | Ai execute |
|---------|---------------|-------------|--------------|
| Function calling một lượt (OpenAI/Anthropic/Gemini) | App developer | LLM | App developer |
| MCP | MCP server | LLM thông qua MCP client | MCP server |
| A2A | Bên publish Agent Card | Agent gọi | Agent được gọi |
| Trình duyệt web (function-calling agent) | Browser extension / WebMCP | LLM | Browser runtime |

Ở đâu cũng vậy, luôn là bốn bước như nhau. Tên cột có thể thay đổi, nhưng cấu trúc thì không.

### Vì sao không chỉ prompt model để nó emit JSON?

"Yêu cầu model trả lời bằng JSON" từng là pattern phổ biến trước khi có function calling. Cách này thất bại khoảng 5 đến 15 phần trăm số lần trên các model frontier, và tệ hơn nhiều trên các model nhỏ hơn. Các kiểu lỗi thường gặp gồm thiếu dấu ngoặc nhọn, dư dấu phẩy ở cuối, field bị hallucinate, và sai type. Khi đó bạn cần thêm một bước sửa JSON, một lần retry, hoặc một constrained decoder.

Native function calling tốt hơn vì ba lý do. Thứ nhất, provider huấn luyện model end-to-end đúng theo hình dạng call cụ thể, nên tỷ lệ JSON hợp lệ tăng lên 98 đến 99 phần trăm ở strict mode. Thứ hai, call payload nằm ở một protocol slot riêng, không nằm lẫn trong free-text, nên tool call không bao giờ bị lọt vào phần reply mà user nhìn thấy. Thứ ba, các provider enforce việc tuân thủ schema bằng constrained decoding (strict mode của OpenAI, `tool_use` của Anthropic, `responseSchema` của Gemini). Output được đảm bảo sẽ validate được.

Phase 13 · 02 trình bày song song ba API của ba provider. Phase 13 · 04 đi sâu vào structured output.

### Circuit breaker

Loop kết thúc khi model ngừng emit call, hoặc host chạm đến số turn tối đa. Các host production thường đặt giới hạn này trong khoảng 5 đến 20 turn. Vượt qua ngưỡng đó, gần như chắc chắn bạn đang mắc kẹt trong một loop mà model không thể tự thoát ra. Claude Code mặc định là 20; OpenAI Assistants là 10; agent mode của Cursor là 25.

Giải pháp thay thế, tức là loop không giới hạn, cứ mỗi sáu tháng lại xuất hiện dưới dạng một bài post-mortem kiểu "agent tiêu hết 400 đô tiền API call qua một đêm". Đừng ship khi chưa có giới hạn.

Phase 14 · 12 trình bày chi tiết về error recovery và self-healing; Phase 17 trình bày về rate limit trong production.

### Phase 13 sẽ đi tiếp đến đâu

- Bài 02 đến 05 hoàn thiện bề mặt tool-call ở cấp provider.
- Bài 06 đến 14 tổng quát hóa loop này thành MCP.
- Bài 15 đến 18 bảo vệ loop này trước các server độc hại, user có ý đồ tấn công, và các bề mặt remote auth chưa được xác thực.
- Bài 19 đến 22 mở rộng pattern này sang việc cộng tác agent-to-agent, observability, routing, và packaging.
- Bài 23 ship ra một hệ sinh thái hoàn chỉnh sử dụng mọi primitive.

Mọi bài học còn lại đều chỉ là phần khai triển thêm của four-step loop này. Hãy luôn ghi nhớ nó như một bất biến.

## Thực Hành

`code/main.py` chạy four-step loop mà không cần LLM. Một hàm "decider" giả lập model bằng cách pattern-match trên message của user; còn executor, schema validator, và harness cho observe-step đều là thật. Chạy nó để xem toàn bộ vũ điệu request/response với các trạng thái trung gian có thể in ra, sau đó bạn có thể thay decider giả này bằng một provider thật ở bài học sau.

Những điểm cần chú ý:

- Tool registry lưu ba field cho mỗi tool: name, description, schema, và một executor reference.
- Validator là một tập con tối giản của JSON Schema (types, required, enum, min/max), được viết chỉ bằng stdlib. Phase 13 · 04 sẽ ship một bản đầy đủ hơn.
- Loop giới hạn số vòng lặp ở mức năm. Agent production cần chính xác loại circuit breaker này.

## Sản Phẩm Đầu Ra

Bài học này tạo ra `outputs/skill-tool-interface-reviewer.md`. Với một tool definition nháp cho trước (name + description + schema + executor outline), skill này sẽ audit xem nó có "vừa vặn" với loop hay không: name có ổn định để máy đọc không, description có phải là một bản brief sử dụng đầy đủ không, schema có dùng đúng JSON Schema 2020-12 không, và việc phân loại pure-vs-consequential có được nêu rõ ràng không.

## Bài Tập

1. Thêm một tool thứ tư vào `code/main.py` tên là `get_stock_price(ticker)`. Viết description của nó là "Dùng khi user hỏi giá cổ phiếu hiện tại theo ticker. Không dùng cho giá lịch sử hoặc tóm tắt thị trường." Chạy harness và xác nhận rằng fake decider route đúng các query có nhắc đến ticker sang tool mới này.

2. Thử phá schema validator. Truyền vào một call mà object `arguments` của nó thiếu một field bắt buộc, và xác nhận rằng host reject nó trước khi execute. Sau đó truyền một call có thêm một field lạ không xác định. Hãy quyết định: host nên reject hay bỏ qua field đó? Biện luận cho lựa chọn của bạn bằng một lập luận về an toàn.

3. Phân loại từng tool trong harness thành pure hoặc consequential. Thêm flag `consequential: true` vào các entry của registry cần đến nó, và sửa loop để in ra một dòng "would confirm with user" mỗi khi một consequential tool được chọn. Đây chính là hình dạng của confirmation gate mà mọi host production đều cần.

4. Vẽ four-step loop ra giấy, điền đầy đủ bảng theo cột provider ở trên cho client bạn thích nhất (Claude Desktop, Cursor, ChatGPT, hoặc một stack tùy chỉnh). Đối chiếu chéo với biến thể riêng cho MCP ở Phase 13 · 06.

5. Đọc trọn vẹn function-calling guide của OpenAI, từ đầu đến cuối. Xác định field nào nằm trong request nhưng không nằm trong four-step loop được trình bày ở đây. Giải thích nó bổ sung thêm điều gì và vì sao nó chỉ là tiện lợi chứ không thiết yếu.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Tool | "Cái mà model có thể gọi" | Một bộ ba gồm name + input được type theo JSON Schema + executor function |
| Function calling | "Native tool use" | Hỗ trợ API ở cấp provider để emit structured tool call thay vì văn xuôi |
| Tool call | "Yêu cầu hành động của model" | Một JSON payload gồm `id`, `name`, `arguments` do model emit ra |
| Tool result | "Cái mà tool trả về" | Output của executor, được bọc trong một message có role `tool` với id khớp |
| Parallel tool calls | "Nhiều call cùng lúc" | Nhiều call object trong cùng một turn của model, độc lập với nhau và có thể sắp thứ tự theo id |
| Strict mode | "JSON được đảm bảo" | Constrained decoding buộc output của model phải validate đúng theo schema đã khai báo |
| Pure tool | "Tool chỉ đọc" | Không side effect; an toàn để chạy lại |
| Consequential tool | "Tool hành động" | Thay đổi state bên ngoài; cần gate, audit, hoặc xác nhận từ user |
| Four-step loop | "Chu trình tool-call" | describe → decide → execute → observe |
| Host | "Agent runtime" | Chương trình nắm giữ tool registry, gọi model, và chạy executor |

## Đọc Thêm

- [OpenAI - Function calling guide](https://platform.openai.com/docs/guides/function-calling) - tài liệu tham chiếu chuẩn cho tool declaration và call shape kiểu OpenAI
- [Anthropic - Tool use overview](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/overview) - định dạng block `tool_use` / `tool_result` của Claude
- [Google - Gemini function calling](https://ai.google.dev/gemini-api/docs/function-calling) - `functionDeclarations` và ngữ nghĩa parallel-call trong Gemini
- [Model Context Protocol - Specification 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25) - bản tổng quát hóa tool interface theo hướng độc lập provider
- [JSON Schema - 2020-12 release notes](https://json-schema.org/draft/2020-12/release-notes) - dialect schema mà mọi tool API hiện đại đều sử dụng
