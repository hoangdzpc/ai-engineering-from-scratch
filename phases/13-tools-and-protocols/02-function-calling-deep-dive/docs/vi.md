# Function Calling Deep Dive, OpenAI, Anthropic, Gemini

> Ba nhà cung cấp hàng đầu đã hội tụ về cùng một tool-call loop vào năm 2024, rồi sau đó lại phân kỳ ở mọi thứ khác. OpenAI dùng `tools` và `tool_calls`. Anthropic dùng các block `tool_use` và `tool_result`. Gemini dùng `functionDeclarations` và cơ chế correlation bằng unique-id. Bài học này đối chiếu song song ba hệ thống để code chạy được trên một provider không bị vỡ khi bạn chuyển sang provider khác.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, schema translators)
**Kiến thức cần có trước:** Phase 13 · 01 (tool interface)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Nêu được ba khác biệt về hình dạng (shape) giữa payload function-calling của OpenAI, Anthropic, và Gemini (declaration, call, result).
- Chuyển đổi một tool declaration sang cả ba định dạng provider và dự đoán được nơi các ràng buộc strict-mode sẽ khác nhau.
- Dùng `tool_choice` ở mỗi provider để ép buộc, cấm, hoặc để model tự chọn tool call.
- Nắm được các giới hạn cứng theo từng provider (số lượng tool, độ sâu schema, độ dài argument) và các dạng lỗi mà mỗi provider phát ra khi vi phạm giới hạn.

## Vấn đề

Hình dạng của một request function-calling khác nhau theo từng provider. Ba ví dụ cụ thể từ các production stack năm 2026:

**OpenAI Chat Completions / Responses API.** Bạn truyền `tools: [{type: "function", function: {name, description, parameters, strict}}]`. Response của model chứa `choices[0].message.tool_calls: [{id, type: "function", function: {name, arguments}}]`, trong đó `arguments` là một chuỗi JSON mà bạn phải tự parse. Strict mode (`strict: true`) buộc phải tuân thủ schema thông qua constrained decoding.

**Anthropic Messages API.** Bạn truyền `tools: [{name, description, input_schema}]`. Response trả về dưới dạng `content: [{type: "text"}, {type: "tool_use", id, name, input}]`. `input` đã được parse sẵn (là một object, không phải chuỗi). Bạn phản hồi bằng một message `user` mới chứa block `{type: "tool_result", tool_use_id, content}`.

**Google Gemini API.** Bạn truyền `tools: [{functionDeclarations: [{name, description, parameters}]}]` (lồng bên trong `functionDeclarations`). Response trả về dưới dạng `candidates[0].content.parts: [{functionCall: {name, args, id}}]`, trong đó `id` là duy nhất kể từ Gemini 3 trở lên để phục vụ correlation cho các call song song. Bạn phản hồi bằng `{functionResponse: {name, id, response}}`.

Cùng một loop, nhưng tên field khác nhau, cách lồng khác nhau, quy ước string-vs-object khác nhau, cơ chế correlation khác nhau. Một team viết một weather agent trên OpenAI phải trả giá hai ngày để port sang Anthropic, và thêm một ngày nữa để port sang Gemini, chỉ riêng cho phần "plumbing" (kết nối kỹ thuật) này.

Bài học này xây dựng một translator hợp nhất ba định dạng thành một tool declaration chuẩn (canonical) duy nhất và định tuyến (route) ở phần biên (edge). Phase 13 · 17 tổng quát hóa cùng pattern này thành một LLM gateway.

## Khái niệm

### Cấu trúc chung

Mọi provider đều cần năm thứ sau:

1. **Tool list.** Với mỗi tool: name, description, và input schema.
2. **Tool choice.** Ép buộc một tool cụ thể, cấm dùng tool, hoặc để model tự quyết định.
3. **Call emission.** Structured output nêu tên tool và các argument.
4. **Call id.** Đối chiếu (correlate) response với đúng call (quan trọng khi chạy song song).
5. **Result injection.** Một message hoặc block gắn kết result với call tương ứng.

### Khác biệt về shape, theo từng field

| Khía cạnh | OpenAI | Anthropic | Gemini |
|--------|--------|-----------|--------|
| Envelope của declaration | `{type: "function", function: {...}}` | `{name, description, input_schema}` | `{functionDeclarations: [{...}]}` |
| Field schema | `parameters` | `input_schema` | `parameters` |
| Container của response | `tool_calls[]` trên assistant message | `content[]` kiểu `tool_use` | `parts[]` kiểu `functionCall` |
| Kiểu dữ liệu arguments | JSON dạng chuỗi | object đã parse | object đã parse |
| Định dạng Id | `call_...` (OpenAI tự sinh) | `toolu_...` (Anthropic) | UUID (Gemini 3+) |
| Result block | role `tool`, `tool_call_id` | `user` kèm `tool_result`, `tool_use_id` | `functionResponse` với `id` khớp |
| Ép buộc một tool | `tool_choice: {type: "function", function: {name}}` | `tool_choice: {type: "tool", name}` | `tool_config: {function_calling_config: {mode: "ANY"}}` |
| Cấm dùng tool | `tool_choice: "none"` | `tool_choice: {type: "none"}` | `mode: "NONE"` |
| Strict schema | `strict: true` | schema chính là hợp đồng (luôn được enforce) | `responseSchema` ở cấp request |

### Các giới hạn bạn sẽ thực sự gặp phải

- **OpenAI.** 128 tool mỗi request. Độ sâu schema là 5. Chuỗi argument <= 8192 byte. Strict mode yêu cầu không có `$ref`, không có `oneOf`/`anyOf`/`allOf` chồng lấn nhau, mọi property phải được liệt kê trong `required`.
- **Anthropic.** 64 tool mỗi request. Độ sâu schema về lý thuyết là không giới hạn nhưng giới hạn thực tế là 10. Không có cờ strict-mode; schema là một hợp đồng và model có xu hướng tuân thủ.
- **Gemini.** 64 function mỗi request. Kiểu schema là một tập con của OpenAPI 3.0 (có sai khác nhỏ so với JSON Schema 2020-12). Các call song song có unique-id kể từ Gemini 3.

### Hành vi của `tool_choice`

Ba chế độ mà mọi provider đều hỗ trợ, chỉ khác tên gọi.

- **Auto.** Model tự chọn tool hoặc trả lời bằng text. Đây là mặc định.
- **Required / Any.** Model bắt buộc phải gọi ít nhất một tool.
- **None.** Model không được phép gọi tool.

Cộng thêm một chế độ riêng của mỗi provider:

- **OpenAI.** Ép buộc gọi một tool cụ thể theo tên.
- **Anthropic.** Ép buộc gọi một tool cụ thể theo tên; cờ `disable_parallel_tool_use` phân biệt giữa chế độ đơn (single) và đa (multi) call.
- **Gemini.** `mode: "VALIDATED"` cho phép mọi response đi qua một schema validator bất kể ý định của model là gì.

### Các call song song (parallel calls)

`parallel_tool_calls: true` của OpenAI (mặc định) phát ra nhiều call trong cùng một assistant message. Bạn chạy tất cả các call đó rồi phản hồi bằng một message role `tool` theo lô (batch), mỗi entry ứng với một `tool_call_id`. Trước đây Anthropic chỉ hỗ trợ single-call; `disable_parallel_tool_use: false` (mặc định kể từ Claude 3.5) mới cho phép multi-call. Gemini 2 cho phép call song song nhưng không cấp id ổn định; Gemini 3 bổ sung UUID để các response trả về không theo thứ tự vẫn có thể đối chiếu chính xác.

### Streaming

Cả ba provider đều hỗ trợ stream tool call, nhưng định dạng truyền tải (wire format) khác nhau:

- **OpenAI.** Các delta chunk của `tool_calls[i].function.arguments` đến dần từng phần. Bạn tích lũy (accumulate) cho đến khi gặp `finish_reason: "tool_calls"`.
- **Anthropic.** Các sự kiện block-start / block-delta / block-stop. Các chunk `input_json_delta` mang theo argument từng phần.
- **Gemini.** `streamFunctionCallArguments` (mới có từ Gemini 3) phát ra các chunk kèm `functionCallId` để nhiều call song song có thể xen kẽ (interleave) với nhau.

Phase 13 · 03 đi sâu vào việc ráp lại (reassembly) khi vừa song song vừa streaming. Bài học này chỉ tập trung vào shape của declaration và single-call.

### Lỗi và cách sửa

Các lỗi argument không hợp lệ cũng có hình dạng khác nhau.

- **OpenAI (non-strict).** Model trả về `arguments: "{bad json}"`, việc parse JSON của bạn thất bại, bạn chèn một thông báo lỗi và gọi lại.
- **OpenAI (strict).** Việc validate diễn ra ngay trong lúc decode; JSON không hợp lệ là điều không thể xảy ra, nhưng có thể xuất hiện `refusal`.
- **Anthropic.** `input` có thể chứa các field không mong đợi; schema chỉ mang tính khuyến nghị (advisory). Bạn phải validate ở phía server.
- **Gemini.** Một điểm kỳ lạ của OpenAPI 3.0: `enum` trên các field kiểu object bị âm thầm bỏ qua; bạn phải tự validate.

### Pattern của translator

Một tool declaration chuẩn (canonical) trong code của bạn trông như sau (bạn tự chọn shape):

```python
Tool(
    name="get_weather",
    description="Use when ...",
    input_schema={"type": "object", "properties": {...}, "required": [...]},
    strict=True,
)
```

Ba hàm nhỏ chuyển đổi nó sang ba shape của ba provider. Harness trong `code/main.py` làm chính xác điều này, sau đó round-trip một tool call giả qua từng shape response của mỗi provider. Không cần mạng, bài học này dạy về shape, không phải HTTP.

Các team production thường bọc translator này trong `AbstractToolset` (Pydantic AI), `UniversalToolNode` (LangGraph), hoặc `BaseTool` (LlamaIndex). Phase 13 · 17 xây dựng một gateway lộ ra một API dạng OpenAI đứng trước cả ba provider.

## Thực hành

`code/main.py` định nghĩa một dataclass `Tool` chuẩn duy nhất và ba translator phát ra JSON declaration của OpenAI, Anthropic, và Gemini. Sau đó nó parse một response giả (hand-crafted) theo từng shape của mỗi provider thành cùng một call object chuẩn, chứng minh rằng ngữ nghĩa bên dưới là giống hệt nhau. Hãy chạy nó và so sánh (diff) ba declaration song song.

Những điều cần chú ý:

- Ba block declaration chỉ khác nhau ở envelope và tên field.
- Ba block response khác nhau ở chỗ call nằm ở đâu (`tool_calls` cấp cao nhất, block `content[]`, hay entry `parts[]`).
- Một hàm `canonical_call()` duy nhất trích xuất `{id, name, args}` từ cả ba shape response.

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-provider-portability-audit.md`. Cho một tích hợp function-calling đang chạy trên một provider, skill này tạo ra một portability audit (kiểm toán khả năng chuyển đổi): nó phụ thuộc vào những giới hạn nào của provider, những field nào cần đổi tên, và điều gì sẽ hỏng khi port sang mỗi provider còn lại.

## Bài tập

1. Chạy `code/main.py` và xác nhận rằng ba JSON declaration của ba provider đều serialize cùng một `Tool` object bên dưới. Sửa tool chuẩn để thêm một tham số enum và xác nhận rằng chỉ có translator của Gemini cần xử lý điểm kỳ lạ của OpenAPI.

2. Viết thêm một parser `ListToolsResponse` cho mỗi provider, trích xuất danh sách tool mà một model trả về sau một lệnh gọi `list_tools` hoặc discovery. OpenAI vốn không có sẵn cơ chế này, hãy ghi chú lại sự bất đối xứng này.

3. Cài đặt việc chuyển đổi `tool_choice`: ánh xạ một `ToolChoice(mode="force", tool_name="x")` chuẩn sang cả ba shape của ba provider. Sau đó ánh xạ tiếp `mode="any"` và `mode="none"`. Đối chiếu lại với bảng diff trong bài học.

4. Chọn một trong ba provider và đọc trọn vẹn tài liệu function-calling của họ. Tìm một field trong đặc tả schema của họ mà hai provider còn lại không hỗ trợ. Các ứng viên: `strict` của OpenAI, `disable_parallel_tool_use` của Anthropic, `function_calling_config.allowed_function_names` của Gemini.

5. Viết một test vector: một tool call có argument vi phạm schema đã khai báo. Chạy nó qua validator của từng provider (validator stdlib ở Lesson 01 có thể dùng làm proxy) và ghi lại lỗi nào được phát ra. Ghi chú lại bạn sẽ chọn provider nào cho production nếu xét về mức độ nghiêm ngặt (strictness).

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Function calling | "Tool use" | API ở cấp provider để phát ra tool-call có cấu trúc |
| Tool declaration | "Tool spec" | Tên + mô tả + payload input dạng JSON Schema |
| `tool_choice` | "Ép buộc / cấm" | Các chế độ auto / required / none / chỉ định tên cụ thể |
| Strict mode | "Schema enforcement" | Cờ của OpenAI ràng buộc quá trình decode phải khớp schema |
| Block `tool_use` | "Shape call của Anthropic" | Content block nội tuyến gồm id, name, input |
| Part `functionCall` | "Shape call của Gemini" | Một entry trong `parts[]` chứa name, args, và id |
| Arguments-as-string | "JSON dạng chuỗi" | OpenAI trả args dưới dạng chuỗi JSON, không phải object |
| Parallel tool calls | "Fan-out trong một lượt" | Nhiều tool call trong cùng một assistant message |
| Refusal | "Model từ chối" | Block refusal chỉ xuất hiện ở strict-mode thay vì một call |
| OpenAPI 3.0 subset | "Điểm kỳ lạ schema của Gemini" | Gemini dùng một phương ngữ (dialect) giống JSON Schema nhưng có khác biệt nhỏ |

## Đọc thêm

- [OpenAI, Function calling guide](https://platform.openai.com/docs/guides/function-calling), tài liệu tham khảo chuẩn bao gồm strict mode và parallel calls
- [Anthropic, Tool use overview](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/overview), ngữ nghĩa của các block `tool_use` và `tool_result`
- [Google, Gemini function calling](https://ai.google.dev/gemini-api/docs/function-calling), parallel calls, unique id, và tập con OpenAPI
- [Vertex AI, Function calling reference](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/function-calling), bề mặt enterprise của Gemini
- [OpenAI, Structured outputs](https://platform.openai.com/docs/guides/structured-outputs), chi tiết về schema enforcement của strict-mode
