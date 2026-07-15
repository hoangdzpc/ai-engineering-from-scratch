# Structured Output - JSON Schema, Pydantic, Zod, Constrained Decoding

> Việc "yêu cầu model lịch sự trả về JSON" thất bại 5 đến 15 phần trăm số lần, ngay cả trên các model frontier. Structured output thu hẹp khoảng cách đó bằng constrained decoding: model bị ngăn chặn về mặt kỹ thuật, không thể sinh ra một token vi phạm schema. Strict mode của OpenAI, schema-typed tool use của Anthropic, `responseSchema` của Gemini, `output_type` của Pydantic AI, và `.parse` của Zod là năm hình thức bề mặt của cùng một ý tưởng. Bài học này xây dựng một schema validator và hợp đồng strict-mode mà người học sẽ dùng cho mọi pipeline extraction production.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, tập con JSON Schema 2020-12)
**Điều kiện tiên quyết:** Phase 13 · 02 (function calling deep dive)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Viết một JSON Schema 2020-12 cho một extraction target, sử dụng đúng ràng buộc (enum, min/max, required, pattern).
- Giải thích tại sao strict mode và constrained decoding đưa ra bảo đảm khác với "validate sau khi generate".
- Phân biệt ba failure mode: parse error, schema violation, model refusal.
- Triển khai một extraction pipeline có typed repair và typed refusal handling.

## Vấn đề

Một agent đọc email purchase-order cần chuyển văn bản tự do thành `{customer, line_items, total_usd}`. Có ba cách tiếp cận.

**Cách một: prompt yêu cầu JSON.** "Trả lời bằng JSON với các field customer, line_items, total_usd." Hoạt động 85 đến 95 phần trăm số lần trên các model frontier. Thất bại theo sáu kiểu: thiếu dấu ngoặc nhọn, dấu phẩy thừa cuối, sai kiểu dữ liệu, field ảo (hallucinated), bị cắt cụt do giới hạn token, lẫn văn xuôi kiểu "Đây là JSON của bạn:".

**Cách hai: validate sau khi generate.** Generate tự do, parse, validate theo schema, retry nếu thất bại. Đáng tin cậy nhưng tốn kém, bạn phải trả phí cho mỗi lần retry, và lỗi truncation tốn thêm một lượt mỗi lần xảy ra.

**Cách ba: constrained decoding.** Provider thực thi schema ngay tại thời điểm decode. Các token không hợp lệ bị che (mask) khỏi phân phối sampling. Output được đảm bảo parse được và đảm bảo validate được. Failure thu hẹp lại chỉ còn một kiểu: refusal (model quyết định input không khớp với schema).

Mọi provider frontier năm 2026 đều triển khai một dạng nào đó của cách ba.

- **OpenAI.** `response_format: {type: "json_schema", strict: true}` cùng với `refusal` trong response nếu model từ chối.
- **Anthropic.** Thực thi schema trên input của `tool_use`; không có `stop_reason: "refusal"`, nhưng `end_turn` mà không có tool call chính là tín hiệu.
- **Gemini.** `responseSchema` ở cấp request; năm 2026 Gemini có thêm ràng buộc ngữ pháp (grammar constraint) ở cấp token cho một số kiểu dữ liệu nhất định.
- **Pydantic AI.** `output_type=InvoiceModel` sinh ra một `RunResult` có cấu trúc, đúng kiểu `InvoiceModel`.
- **Zod (TypeScript).** Một runtime parser validate output của provider theo Zod schema; kết hợp với `beta.chat.completions.parse` của OpenAI.

Điểm chung: khai báo schema một lần, thực thi nó xuyên suốt từ đầu đến cuối.

## Khái niệm

### JSON Schema 2020-12, ngôn ngữ chung

Mọi provider đều chấp nhận JSON Schema 2020-12. Các cấu trúc bạn dùng nhiều nhất:

- `type`: một trong các giá trị `object`, `array`, `string`, `number`, `integer`, `boolean`, `null`.
- `properties`: map từ tên field sang subschema.
- `required`: danh sách tên field bắt buộc phải xuất hiện.
- `enum`: tập giá trị hợp lệ đóng (closed set).
- `minimum` / `maximum` (cho số), `minLength` / `maxLength` / `pattern` (cho chuỗi).
- `items`: subschema áp dụng cho mọi phần tử array.
- `additionalProperties`: `false` cấm các field thừa (giá trị mặc định tùy theo chế độ).

Strict mode của OpenAI thêm ba yêu cầu: mọi property phải được liệt kê trong `required`, `additionalProperties: false` ở mọi nơi, và không có `$ref` chưa được resolve. Nếu vi phạm những điều này, API trả về lỗi 400 ngay tại thời điểm gửi request.

### Pydantic, binding cho Python

Pydantic v2 sinh JSON Schema từ các model dạng dataclass thông qua `model_json_schema()`. Pydantic AI bọc điều này lại để bạn chỉ cần viết:

```python
class Invoice(BaseModel):
    customer: str
    line_items: list[LineItem]
    total_usd: Decimal
```

và agent framework sẽ dịch schema này thành strict mode của OpenAI, `input_schema` của Anthropic, hoặc `responseSchema` của Gemini ngay ở lớp biên (edge). Output của model trả về dưới dạng một instance `Invoice` có kiểu rõ ràng (typed). Lỗi validation sẽ raise `ValidationError` kèm error path có kiểu rõ ràng.

### Zod, binding cho TypeScript

Zod (`z.object({customer: z.string(), ...})`) là đối tác tương đương bên phía TS. Node SDK của OpenAI cung cấp `zodResponseFormat(Invoice)`, dịch sang payload JSON Schema của API.

### Refusal (từ chối)

Strict mode không thể ép model trả lời. Nếu input không thể khớp với schema ("email này là một bài thơ, không phải hóa đơn"), model sẽ sinh ra một field `refusal` chứa lý do. Code của bạn phải xử lý điều này như một outcome hạng nhất (first-class), không phải một thất bại. Refusal cũng hữu ích như một tín hiệu an toàn (safety signal): một model được yêu cầu trích xuất số thẻ tín dụng từ email chứa nội dung được bảo vệ sẽ trả về refusal kèm lý do an toàn đi cùng.

### Constrained decoding trong các hệ open-weights

Các triển khai open-weights dùng ba kỹ thuật.

1. **Grammar-based decoding** (`outlines`, `guidance`, `lm-format-enforcer`): xây dựng một automaton hữu hạn xác định (deterministic finite automaton) từ schema; ở mỗi bước, che (mask) logit của các token sẽ vi phạm FSM.
2. **Logit masking với JSON parser**: chạy một streaming JSON parser song song từng bước với model; ở mỗi bước, tính tập token hợp lệ tiếp theo.
3. **Speculative decoding với verifier**: một draft model rẻ tiền đề xuất token, verifier thực thi schema.

Các provider thương mại chọn một trong số này ở phía sau hậu trường. Trạng thái công nghệ hiện tại (2026) nhanh hơn generate thông thường đối với structured output ngắn, và tốc độ tương đương đối với output dài.

### Ba failure mode

1. **Parse error.** Output không phải JSON hợp lệ. Không thể xảy ra dưới strict mode. Vẫn có thể xảy ra ở các provider không strict.
2. **Schema violation.** Output parse được nhưng vi phạm schema. Không thể xảy ra dưới strict mode. Phổ biến ở ngoài strict mode.
3. **Refusal.** Model từ chối. Phải được xử lý như một outcome có kiểu rõ ràng.

### Chiến lược retry

Khi bạn ở ngoài strict mode (tool use của Anthropic, OpenAI không strict, Gemini phiên bản cũ), mô hình phục hồi là:

```
generate -> parse -> validate -> nếu thất bại, chèn lỗi và retry, tối đa 3 lần
```

Một lần retry thường là đủ. Ba lần retry bắt được các lỗi ngẫu nhiên (flake) của model yếu. Quá ba lần là dấu hiệu của một schema tồi: model không thể thỏa mãn nó với một số input nhất định, và prompt hoặc schema cần được sửa.

### Hỗ trợ model nhỏ

Constrained decoding hoạt động tốt trên các model nhỏ. Một open model 3 tỷ tham số với grammar enforcement vượt trội hơn một model 70 tỷ tham số dùng raw prompting trên các tác vụ structured. Đây là lý do chính khiến structured output quan trọng với production: nó tách rời độ tin cậy khỏi kích thước model.

## Thực hành

`code/main.py` triển khai một JSON Schema 2020-12 validator tối giản bằng stdlib (types, required, enum, min/max, pattern, items, additionalProperties). Nó bọc một schema `Invoice` và chạy một output LLM giả qua validator, minh họa các đường parse error, schema violation, và refusal. Trong production, hãy thay output giả bằng response thật của bất kỳ provider nào.

Những điều cần quan sát:

- Validator trả về một danh sách `[ValidationError]` có kiểu rõ ràng, kèm path và message. Đây chính là hình dạng bạn muốn đưa vào retry prompt.
- Nhánh refusal KHÔNG retry. Nó chỉ ghi log và trả về một refusal có kiểu rõ ràng. Phase 14 · 09 dùng refusal như một tín hiệu an toàn.
- Kiểm tra `additionalProperties: false` kích hoạt trên input test đối kháng (adversarial), cho thấy tại sao strict mode đóng cửa với các field bị hallucinate.

## Triển khai

Bài học này tạo ra `outputs/skill-structured-output-designer.md`. Cho một extraction target dạng văn bản tự do (hóa đơn, ticket hỗ trợ, resume, v.v.), skill này sinh ra một JSON Schema 2020-12 tương thích strict-mode và một Pydantic model phản chiếu schema đó, kèm typed refusal và retry handling được stub sẵn.

## Bài tập

1. Chạy `code/main.py`. Thêm test case thứ tư có `total_usd` là một số âm. Xác nhận validator từ chối nó với path của ràng buộc `minimum`.

2. Mở rộng validator để hỗ trợ `oneOf` với một discriminator. Trường hợp phổ biến: `line_item` là hoặc là product hoặc là service, được gắn tag bằng `kind`. Strict mode có các quy tắc khá tinh tế ở đây; hãy kiểm tra hướng dẫn structured outputs của OpenAI.

3. Viết cùng schema Invoice dưới dạng một Pydantic BaseModel và so sánh output của `model_json_schema()` với schema bạn tự viết tay. Xác định field duy nhất mà Pydantic đặt mặc định mà phiên bản viết tay bỏ sót.

4. Đo tỷ lệ refusal. Xây dựng mười input không nên trích xuất được (lời bài hát, một chứng minh toán học, một email trống) và chạy chúng qua một provider thật với strict mode. Đếm số refusal so với số output bị hallucinate. Đây là ground truth của bạn cho refusal-aware retry.

5. Đọc hướng dẫn structured outputs của OpenAI từ đầu đến cuối. Xác định cấu trúc duy nhất mà nó cấm rõ ràng trong strict mode nhưng JSON Schema thông thường cho phép. Sau đó thiết kế một schema dùng cấu trúc bị cấm đó theo cách không thiết yếu, rồi tái cấu trúc để tương thích strict mode.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Nó thực sự nghĩa là gì |
|------|----------------|------------------------|
| JSON Schema 2020-12 | "Bản đặc tả schema" | Phương ngữ schema dạng IETF-draft mà mọi provider hiện đại đều dùng |
| Strict mode | "Schema được đảm bảo" | Cờ (flag) của OpenAI thực thi schema qua constrained decoding |
| Constrained decoding | "Logit masking" | Cơ chế thực thi tại thời điểm decode, che các token tiếp theo không hợp lệ |
| Refusal | "Model từ chối" | Outcome có kiểu rõ ràng khi input không khớp schema |
| Parse error | "JSON không hợp lệ" | Output không parse được thành JSON; không thể xảy ra dưới strict mode |
| Schema violation | "Sai hình dạng" | Parse được nhưng vi phạm type / required / enum / range |
| `additionalProperties: false` | "Không cho phép field thừa" | Cấm các field không xác định; bắt buộc trong OpenAI strict |
| Pydantic BaseModel | "Output có kiểu rõ ràng" | Class Python vừa sinh vừa validate JSON Schema |
| Zod schema | "Kiểu output TypeScript" | Schema runtime của TS để validate output của provider |
| Grammar enforcement | "Constrained decode kiểu open-weights" | Logit masking dựa trên FSM, như trong outlines / guidance |

## Đọc thêm

- [OpenAI - Structured outputs](https://platform.openai.com/docs/guides/structured-outputs), strict mode, refusal, và các yêu cầu schema
- [OpenAI - Introducing structured outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/), bài viết ra mắt tháng 8 năm 2024 giải thích bảo đảm về decoding
- [Pydantic AI - Output](https://ai.pydantic.dev/output/), các binding output_type có kiểu rõ ràng, tuần tự hóa theo từng provider
- [JSON Schema - 2020-12 release notes](https://json-schema.org/draft/2020-12/release-notes), đặc tả chuẩn
- [Microsoft - Structured outputs in Azure OpenAI](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/structured-outputs), ghi chú triển khai doanh nghiệp và các lưu ý về strict mode
