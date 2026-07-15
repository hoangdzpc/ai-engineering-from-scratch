# Structured Outputs: JSON, Schema Validation, Constrained Decoding

> LLM của bạn trả về một string. Ứng dụng của bạn cần JSON. Khoảng cách đó đã làm sập nhiều hệ thống production hơn bất kỳ hallucination nào của model. Structured output chính là cây cầu nối giữa ngôn ngữ tự nhiên và dữ liệu có kiểu (typed data). Làm đúng, LLM của bạn trở thành một API đáng tin cậy. Làm sai, bạn sẽ ngồi parse free-text bằng regex lúc 3 giờ sáng.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 10, Lesson 01-05 (LLMs from Scratch)
**Thời lượng:** ~90 phút
**Liên quan:** Phase 5 · 20 (Structured Outputs & Constrained Decoding) đi sâu vào lý thuyết ở tầng decoder (FSM/CFG logit processor, Outlines, XGrammar). Bài học này tập trung vào bề mặt SDK dùng trong production (OpenAI `response_format`, Anthropic tool use, Instructor) -- nếu muốn hiểu chuyện gì đang xảy ra bên dưới API, hãy đọc Phase 5 · 20 trước.

## Mục tiêu học tập

- Triển khai JSON mode và schema-constrained output bằng các tham số API của OpenAI và Anthropic
- Xây dựng một lớp validation bằng Pydantic để loại bỏ các output sai định dạng từ LLM và retry kèm phản hồi lỗi
- Giải thích cách constrained decoding buộc JSON phải hợp lệ ở cấp độ token mà không cần post-processing
- Thiết kế các prompt extraction chắc chắn để chuyển đổi tin cậy từ văn bản phi cấu trúc sang cấu trúc dữ liệu có kiểu

## Vấn đề

Bạn hỏi một LLM: "Trích xuất tên sản phẩm, giá, và tình trạng còn hàng từ đoạn văn này." Nó trả lời:

```
The product is the Sony WH-1000XM5 headphones, which cost $348.00 and are currently in stock.
```

Đó là một câu trả lời hoàn toàn đúng. Nhưng nó lại hoàn toàn vô dụng với ứng dụng của bạn. Hệ thống inventory của bạn cần `{"product": "Sony WH-1000XM5", "price": 348.00, "in_stock": true}`. Bạn cần một JSON object với các key cụ thể, kiểu dữ liệu cụ thể, và ràng buộc giá trị cụ thể. Bạn không cần một câu văn.

Giải pháp ngây thơ: thêm "Respond in JSON" vào prompt. Cách này đúng 90% thời gian. 10% còn lại, model sẽ bọc JSON trong markdown code fence, hoặc thêm phần mở đầu kiểu "Here's the JSON:", hoặc tạo ra JSON không hợp lệ về cú pháp vì đóng ngoặc sớm. JSON parser của bạn crash. Pipeline của bạn hỏng. Bạn thêm try/except và một retry loop. Retry đôi khi lại cho ra dữ liệu khác. Giờ bạn có thêm vấn đề về tính nhất quán chồng lên vấn đề parsing.

Đây không phải vấn đề về prompt engineering. Đây là vấn đề về decoding. Model sinh token từ trái sang phải. Ở mỗi vị trí, nó chọn token tiếp theo có xác suất cao nhất trong một vocabulary hơn 100K lựa chọn. Phần lớn các lựa chọn đó sẽ tạo ra JSON không hợp lệ tại vị trí đang xét. Nếu model vừa sinh ra `{"price":`, token tiếp theo bắt buộc phải là một chữ số, một dấu ngoặc kép (cho string), `null`, `true`, `false`, hoặc dấu trừ. Bất kỳ thứ gì khác cũng tạo ra JSON không hợp lệ. Không có ràng buộc, model hoàn toàn có thể chọn một từ tiếng Anh nghe rất hợp lý nhưng sai cú pháp một cách thảm hại.

## Khái niệm

### Phổ (spectrum) của structured output

Có bốn mức độ kiểm soát structured output, mức sau đáng tin cậy hơn mức trước.

```mermaid
graph LR
    subgraph Spectrum["Structured Output Spectrum"]
        direction LR
        A["Prompt-based\n'Return JSON'\n~90% valid"] --> B["JSON Mode\nGuaranteed valid JSON\nNo schema guarantee"]
        B --> C["Schema Mode\nJSON + matches schema\nGuaranteed compliance"]
        C --> D["Constrained Decoding\nToken-level enforcement\n100% compliance"]
    end

    style A fill:#1a1a2e,stroke:#ff6b6b,color:#fff
    style B fill:#1a1a2e,stroke:#ffa500,color:#fff
    style C fill:#1a1a2e,stroke:#51cf66,color:#fff
    style D fill:#1a1a2e,stroke:#0f3460,color:#fff
```

**Prompt-based** ("Respond in valid JSON"): không có sự ép buộc nào. Model thường tuân theo nhưng đôi khi không. Độ tin cậy: ~90%. Kiểu lỗi thường gặp: markdown fence, đoạn văn mở đầu, output bị cắt cụt, cấu trúc sai.

**JSON mode**: API đảm bảo output là JSON hợp lệ. `response_format: { type: "json_object" }` của OpenAI kích hoạt chế độ này. Output sẽ parse được mà không lỗi. Nhưng nó có thể không khớp schema bạn mong muốn -- thừa key, sai kiểu, thiếu field.

**Schema mode**: API nhận một JSON Schema và đảm bảo output khớp với nó. Vào năm 2026, mọi nhà cung cấp lớn đều hỗ trợ tính năng này một cách native: `response_format: { type: "json_schema", json_schema: {...} }` của OpenAI (cũng có dạng `tool_choice="required"`), tool use với `input_schema` của Anthropic, và `response_schema` + `response_mime_type: "application/json"` của Gemini. Output sẽ có đúng các key, kiểu dữ liệu, và ràng buộc mà bạn đã chỉ định.

**Constrained decoding**: tại mỗi vị trí token trong quá trình generation, decoder che (mask) tất cả các token có thể tạo ra output không hợp lệ. Nếu schema yêu cầu một con số mà model sắp sinh ra một chữ cái, token đó bị đặt xác suất về 0. Model chỉ có thể sinh ra các token dẫn tới output hợp lệ. Đây chính là cơ chế bên dưới của structured output mode của OpenAI và các thư viện như Outlines và Guidance.

### JSON Schema: Ngôn ngữ của hợp đồng (contract)

JSON Schema là cách bạn nói cho model (hoặc lớp validation) biết output phải có hình dạng như thế nào. Mọi hệ thống structured output lớn đều dùng nó.

```json
{
  "type": "object",
  "properties": {
    "product": { "type": "string" },
    "price": { "type": "number", "minimum": 0 },
    "in_stock": { "type": "boolean" },
    "categories": {
      "type": "array",
      "items": { "type": "string" }
    }
  },
  "required": ["product", "price", "in_stock"]
}
```

Schema này nói rằng: output phải là một object với `product` kiểu string, `price` kiểu number không âm, `in_stock` kiểu boolean, và một mảng `categories` kiểu string là tùy chọn. Bất kỳ output nào không khớp sẽ bị từ chối.

Schema xử lý được các trường hợp khó: nested object, array với item có kiểu, enum (ràng buộc một string chỉ nhận vài giá trị cụ thể), pattern matching (regex trên string), và các combinator (oneOf, anyOf, allOf cho các output đa hình).

### Pydantic Pattern

Trong Python, bạn không viết JSON Schema thủ công. Bạn định nghĩa một Pydantic model và nó tự sinh ra schema cho bạn.

```python
from pydantic import BaseModel

class Product(BaseModel):
    product: str
    price: float
    in_stock: bool
    categories: list[str] = []
```

Đoạn này tạo ra đúng JSON Schema như ở trên. Thư viện Instructor (và SDK của OpenAI) chấp nhận Pydantic model trực tiếp: truyền class model vào, nhận về một instance đã được validate. Nếu output của LLM không khớp, Instructor tự động retry.

### Function Calling / Tool Use

Một giao diện khác cho cùng một vấn đề. Thay vì yêu cầu model sinh ra JSON trực tiếp, bạn định nghĩa các "tool" (function) với tham số có kiểu. Model xuất ra một lời gọi function với các argument có cấu trúc. OpenAI gọi đây là "function calling". Anthropic gọi là "tool use". Kết quả thì giống nhau: dữ liệu có cấu trúc.

```mermaid
graph TD
    subgraph ToolUse["Tool Use Flow"]
        U["User: Extract product info\nfrom this review text"] --> M["Model processes input"]
        M --> TC["Tool Call:\nextract_product(\n  product='Sony WH-1000XM5',\n  price=348.00,\n  in_stock=true\n)"]
        TC --> V["Validate against\nfunction schema"]
        V --> R["Structured Result:\n{product, price, in_stock}"]
    end

    style U fill:#1a1a2e,stroke:#0f3460,color:#fff
    style TC fill:#1a1a2e,stroke:#e94560,color:#fff
    style V fill:#1a1a2e,stroke:#ffa500,color:#fff
    style R fill:#1a1a2e,stroke:#51cf66,color:#fff
```

Tool use được ưu tiên khi model cần chọn function nào để gọi, chứ không chỉ điền tham số. Nếu bạn có 10 schema trích xuất khác nhau và model phải chọn đúng schema dựa trên input, tool use cho bạn cả việc chọn schema lẫn structured output.

### Các kiểu lỗi thường gặp

Ngay cả khi đã có schema enforcement, structured output vẫn có thể lỗi theo những cách tinh vi.

**Hallucinated values**: output khớp schema nhưng chứa dữ liệu bịa đặt. Model sinh ra `{"price": 299.99}` trong khi văn bản nói $348. Schema validation không thể bắt được lỗi này -- kiểu dữ liệu đúng, nhưng giá trị sai.

**Enum confusion**: bạn ràng buộc một field chỉ nhận `["in_stock", "out_of_stock", "preorder"]`. Model xuất ra `"available"` -- đúng về mặt ngữ nghĩa, nhưng không nằm trong tập giá trị cho phép. Constrained decoding tốt sẽ ngăn được điều này. Cách tiếp cận prompt-based thì không.

**Độ sâu của nested object**: các schema lồng nhau sâu (4 cấp trở lên) sinh ra nhiều lỗi hơn. Mỗi cấp lồng thêm là một chỗ nữa mà model có thể mất dấu cấu trúc.

**Độ dài array**: model có thể sinh ra quá nhiều hoặc quá ít item trong một array. Schema hỗ trợ `minItems` và `maxItems` nhưng không phải nhà cung cấp nào cũng enforce chúng ở tầng decoding.

**Bỏ sót optional field**: model bỏ qua các field về mặt kỹ thuật là optional nhưng lại quan trọng về mặt ngữ nghĩa với use case của bạn. Hãy đặt chúng là required trong schema ngay cả khi dữ liệu đôi khi bị thiếu -- ép model phải sinh ra `null` một cách tường minh.

## Thực hành xây dựng (Build It)

### Bước 1: JSON Schema Validator

Xây dựng từ đầu một validator kiểm tra xem một Python object có khớp với một JSON Schema hay không. Đây là thứ chạy ở phía output để xác minh sự tuân thủ.

```python
import json

def validate_schema(data, schema):
    errors = []
    _validate(data, schema, "", errors)
    return errors

def _validate(data, schema, path, errors):
    schema_type = schema.get("type")

    if schema_type == "object":
        if not isinstance(data, dict):
            errors.append(f"{path}: expected object, got {type(data).__name__}")
            return
        for key in schema.get("required", []):
            if key not in data:
                errors.append(f"{path}.{key}: required field missing")
        properties = schema.get("properties", {})
        for key, value in data.items():
            if key in properties:
                _validate(value, properties[key], f"{path}.{key}", errors)

    elif schema_type == "array":
        if not isinstance(data, list):
            errors.append(f"{path}: expected array, got {type(data).__name__}")
            return
        min_items = schema.get("minItems", 0)
        max_items = schema.get("maxItems", float("inf"))
        if len(data) < min_items:
            errors.append(f"{path}: array has {len(data)} items, minimum is {min_items}")
        if len(data) > max_items:
            errors.append(f"{path}: array has {len(data)} items, maximum is {max_items}")
        items_schema = schema.get("items", {})
        for i, item in enumerate(data):
            _validate(item, items_schema, f"{path}[{i}]", errors)

    elif schema_type == "string":
        if not isinstance(data, str):
            errors.append(f"{path}: expected string, got {type(data).__name__}")
            return
        enum_values = schema.get("enum")
        if enum_values and data not in enum_values:
            errors.append(f"{path}: '{data}' not in allowed values {enum_values}")

    elif schema_type == "number":
        if not isinstance(data, (int, float)):
            errors.append(f"{path}: expected number, got {type(data).__name__}")
            return
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and data < minimum:
            errors.append(f"{path}: {data} is less than minimum {minimum}")
        if maximum is not None and data > maximum:
            errors.append(f"{path}: {data} is greater than maximum {maximum}")

    elif schema_type == "boolean":
        if not isinstance(data, bool):
            errors.append(f"{path}: expected boolean, got {type(data).__name__}")

    elif schema_type == "integer":
        if not isinstance(data, int) or isinstance(data, bool):
            errors.append(f"{path}: expected integer, got {type(data).__name__}")
```

### Bước 2: Chuyển Model kiểu Pydantic thành Schema

Xây dựng một bộ chuyển đổi class-to-schema tối giản. Định nghĩa một Python class và tự động sinh ra JSON Schema của nó.

```python
class SchemaField:
    def __init__(self, field_type, required=True, default=None, enum=None, minimum=None, maximum=None):
        self.field_type = field_type
        self.required = required
        self.default = default
        self.enum = enum
        self.minimum = minimum
        self.maximum = maximum

def python_type_to_schema(field):
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
    }

    schema = {}

    if field.field_type in type_map:
        schema["type"] = type_map[field.field_type]
    elif field.field_type == list:
        schema["type"] = "array"
        schema["items"] = {"type": "string"}
    elif isinstance(field.field_type, dict):
        schema = field.field_type

    if field.enum:
        schema["enum"] = field.enum
    if field.minimum is not None:
        schema["minimum"] = field.minimum
    if field.maximum is not None:
        schema["maximum"] = field.maximum

    return schema

def model_to_schema(name, fields):
    properties = {}
    required = []

    for field_name, field in fields.items():
        properties[field_name] = python_type_to_schema(field)
        if field.required:
            required.append(field_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }
```

### Bước 3: Bộ lọc Token bị ràng buộc (Constrained Token Filter)

Mô phỏng constrained decoding. Cho một chuỗi JSON chưa hoàn chỉnh và một schema, xác định những nhóm token nào hợp lệ tại vị trí hiện tại.

```python
def next_valid_tokens(partial_json, schema):
    stripped = partial_json.strip()

    if not stripped:
        return ["{"]

    try:
        json.loads(stripped)
        return ["<EOS>"]
    except json.JSONDecodeError:
        pass

    last_char = stripped[-1] if stripped else ""

    if last_char == "{":
        return ['"', "}"]
    elif last_char == '"':
        if stripped.endswith('":'):
            return ['"', "0-9", "true", "false", "null", "[", "{"]
        return ["a-z", '"']
    elif last_char == ":":
        return [" ", '"', "0-9", "true", "false", "null", "[", "{"]
    elif last_char == ",":
        return [" ", '"', "{", "["]
    elif last_char in "0123456789":
        return ["0-9", ".", ",", "}", "]"]
    elif last_char == "}":
        return [",", "}", "]", "<EOS>"]
    elif last_char == "]":
        return [",", "}", "<EOS>"]
    elif last_char == "[":
        return ['"', "0-9", "true", "false", "null", "{", "[", "]"]
    else:
        return ["any"]

def demonstrate_constrained_decoding():
    partial_states = [
        '',
        '{',
        '{"product"',
        '{"product":',
        '{"product": "Sony"',
        '{"product": "Sony",',
        '{"product": "Sony", "price":',
        '{"product": "Sony", "price": 348',
        '{"product": "Sony", "price": 348}',
    ]

    print(f"{'Partial JSON':<45} {'Valid Next Tokens'}")
    print("-" * 80)
    for state in partial_states:
        valid = next_valid_tokens(state, {})
        display = state if state else "(empty)"
        print(f"{display:<45} {valid}")
```

### Bước 4: Extraction Pipeline

Kết hợp mọi thứ vào một pipeline trích xuất: định nghĩa một schema, mô phỏng một LLM tạo ra structured output, validate output, và xử lý retry.

```python
def simulate_llm_extraction(text, schema, attempt=0):
    if "headphones" in text.lower() or "sony" in text.lower():
        if attempt == 0:
            return '{"product": "Sony WH-1000XM5", "price": 348.00, "in_stock": true, "categories": ["audio", "headphones"]}'
        return '{"product": "Sony WH-1000XM5", "price": 348.00, "in_stock": true}'

    if "laptop" in text.lower():
        return '{"product": "MacBook Pro 16", "price": 2499.00, "in_stock": false, "categories": ["computers"]}'

    return '{"product": "Unknown", "price": 0, "in_stock": false}'

def extract_with_retry(text, schema, max_retries=3):
    for attempt in range(max_retries):
        raw = simulate_llm_extraction(text, schema, attempt)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"  Attempt {attempt + 1}: JSON parse error -- {e}")
            continue

        errors = validate_schema(data, schema)
        if not errors:
            return data

        print(f"  Attempt {attempt + 1}: Schema validation errors -- {errors}")

    return None

product_schema = {
    "type": "object",
    "properties": {
        "product": {"type": "string"},
        "price": {"type": "number", "minimum": 0},
        "in_stock": {"type": "boolean"},
        "categories": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["product", "price", "in_stock"],
}
```

### Bước 5: Chạy toàn bộ Pipeline

```python
def run_demo():
    print("=" * 60)
    print("  Structured Output Pipeline Demo")
    print("=" * 60)

    print("\n--- Schema Definition ---")
    product_fields = {
        "product": SchemaField(str),
        "price": SchemaField(float, minimum=0),
        "in_stock": SchemaField(bool),
        "categories": SchemaField(list, required=False),
    }
    generated_schema = model_to_schema("Product", product_fields)
    print(json.dumps(generated_schema, indent=2))

    print("\n--- Schema Validation ---")
    test_cases = [
        ({"product": "Test", "price": 10.0, "in_stock": True}, "Valid object"),
        ({"product": "Test", "price": -5.0, "in_stock": True}, "Negative price"),
        ({"product": "Test", "in_stock": True}, "Missing price"),
        ({"product": "Test", "price": "ten", "in_stock": True}, "String as price"),
        ("not an object", "String instead of object"),
    ]

    for data, label in test_cases:
        errors = validate_schema(data, product_schema)
        status = "PASS" if not errors else f"FAIL: {errors}"
        print(f"  {label}: {status}")

    print("\n--- Constrained Decoding Simulation ---")
    demonstrate_constrained_decoding()

    print("\n--- Extraction Pipeline ---")
    texts = [
        "The Sony WH-1000XM5 headphones are priced at $348 and currently available.",
        "The new MacBook Pro 16-inch laptop costs $2499 but is sold out.",
        "This is a random sentence with no product info.",
    ]

    for text in texts:
        print(f"\n  Input: {text[:60]}...")
        result = extract_with_retry(text, product_schema)
        if result:
            print(f"  Output: {json.dumps(result)}")
        else:
            print(f"  Output: FAILED after retries")
```

## Áp dụng thực tế (Use It)

### OpenAI Structured Outputs

```python
# from openai import OpenAI
# from pydantic import BaseModel
#
# client = OpenAI()
#
# class Product(BaseModel):
#     product: str
#     price: float
#     in_stock: bool
#
# response = client.beta.chat.completions.parse(
#     model="gpt-5-mini",
#     messages=[
#         {"role": "system", "content": "Extract product information."},
#         {"role": "user", "content": "Sony WH-1000XM5, $348, in stock"},
#     ],
#     response_format=Product,
# )
#
# product = response.choices[0].message.parsed
# print(product.product, product.price, product.in_stock)
```

Structured output mode của OpenAI dùng constrained decoding bên dưới. Mọi token mà model sinh ra được đảm bảo tạo ra output khớp với Pydantic schema. Không cần retry. Không cần validation. Ràng buộc đã được tích hợp sẵn vào quá trình decoding.

### Anthropic Tool Use

```python
# import anthropic
#
# client = anthropic.Anthropic()
#
# response = client.messages.create(
#     model="claude-opus-4-7",
#     max_tokens=1024,
#     tools=[{
#         "name": "extract_product",
#         "description": "Extract product information from text",
#         "input_schema": {
#             "type": "object",
#             "properties": {
#                 "product": {"type": "string"},
#                 "price": {"type": "number"},
#                 "in_stock": {"type": "boolean"},
#             },
#             "required": ["product", "price", "in_stock"],
#         },
#     }],
#     messages=[{"role": "user", "content": "Extract: Sony WH-1000XM5, $348, in stock"}],
# )
```

Anthropic đạt được structured output thông qua tool use. Model xuất ra một tool call với các argument có cấu trúc khớp với `input_schema`. Cùng kết quả, khác bề mặt API.

### Thư viện Instructor

```python
# pip install instructor
# import instructor
# from openai import OpenAI
# from pydantic import BaseModel
#
# client = instructor.from_openai(OpenAI())
#
# class Product(BaseModel):
#     product: str
#     price: float
#     in_stock: bool
#
# product = client.chat.completions.create(
#     model="gpt-5-mini",
#     response_model=Product,
#     messages=[{"role": "user", "content": "Sony WH-1000XM5, $348, in stock"}],
# )
```

Instructor bọc quanh bất kỳ LLM client nào và thêm cơ chế retry tự động kèm validation. Nếu lần thử đầu tiên không qua validation, nó gửi các lỗi đó trở lại cho model như context và yêu cầu model sửa output. Cách này hoạt động với mọi provider, không chỉ riêng OpenAI.

## Đưa vào sản phẩm (Ship It)

Bài học này tạo ra `outputs/prompt-structured-extractor.md` -- một prompt template có thể tái sử dụng để trích xuất dữ liệu có cấu trúc từ bất kỳ văn bản nào dựa trên một định nghĩa schema. Đưa vào đó một JSON Schema và văn bản phi cấu trúc, nó sẽ trả về JSON đã được validate.

Nó cũng tạo ra `outputs/skill-structured-outputs.md` -- một khung quyết định (decision framework) để chọn chiến lược structured output phù hợp dựa trên provider, yêu cầu độ tin cậy, và độ phức tạp của schema.

## Bài tập

1. Mở rộng schema validator để hỗ trợ `oneOf` (dữ liệu phải khớp đúng một trong nhiều schema). Điều này xử lý các output đa hình -- ví dụ, một field có thể là object `Product` hoặc `Service` với hình dạng khác nhau.

2. Xây dựng một công cụ "schema diff" so sánh hai schema và xác định các thay đổi mang tính breaking (xóa required field, đổi kiểu dữ liệu) so với các thay đổi không breaking (thêm optional field, nới lỏng ràng buộc). Điều này cực kỳ cần thiết cho việc versioning các schema trích xuất trong production.

3. Triển khai một bộ mô phỏng constrained decoding thực tế hơn. Cho một JSON Schema và một vocabulary gồm 100 token (chữ cái, chữ số, dấu câu, từ khóa), duyệt qua quá trình generation từng bước, che các token không hợp lệ ở mỗi vị trí. Đo xem bao nhiêu phần trăm vocabulary là hợp lệ ở mỗi bước.

4. Xây dựng một bộ eval cho extraction. Tạo 50 mô tả sản phẩm với JSON output đã được gán nhãn thủ công. Chạy pipeline trích xuất của bạn trên cả 50 mẫu và đo exact match, độ chính xác ở cấp field, và mức độ tuân thủ kiểu dữ liệu. Xác định field nào khó trích xuất chính xác nhất.

5. Thêm "điểm tin cậy" (confidence score) vào pipeline trích xuất của bạn. Với mỗi field được trích xuất, ước lượng mức độ tự tin của model (dựa trên xác suất token, hoặc bằng cách chạy extraction 3 lần và đo tính nhất quán). Đánh dấu các field có độ tin cậy thấp để con người xem xét lại.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| JSON mode | "Trả về JSON" | Cờ API đảm bảo output là JSON hợp lệ về cú pháp, nhưng không ép buộc bất kỳ schema cụ thể nào |
| Structured output | "JSON có kiểu" | Output khớp với một JSON Schema cụ thể, với đúng key, kiểu dữ liệu, và ràng buộc |
| Constrained decoding | "Sinh có hướng dẫn" | Ở mỗi vị trí token, che các token có thể tạo ra output không hợp lệ -- đảm bảo tuân thủ schema 100% |
| JSON Schema | "Một template JSON" | Một ngôn ngữ khai báo để mô tả cấu trúc, kiểu dữ liệu, và ràng buộc của dữ liệu JSON (được OpenAPI, JSON Forms, v.v. sử dụng) |
| Pydantic | "Python dataclasses+" | Thư viện Python định nghĩa data model kèm validation kiểu dữ liệu, được FastAPI và Instructor dùng để sinh JSON Schema |
| Function calling | "Tool use" | LLM xuất ra một lời gọi function có cấu trúc (tên + argument có kiểu) thay vì văn bản tự do -- cả OpenAI và Anthropic đều hỗ trợ |
| Instructor | "Pydantic cho LLM" | Thư viện Python bọc quanh các LLM client để trả về instance Pydantic đã validate, tự động retry khi validation thất bại |
| Token masking | "Lọc vocabulary" | Đặt xác suất của những token cụ thể về 0 trong quá trình generation để model không thể sinh ra chúng |
| Schema compliance | "Khớp với hình dạng" | Output có đủ mọi required field, đúng kiểu dữ liệu, giá trị nằm trong ràng buộc, và không có field thừa không được phép |
| Retry loop | "Thử lại đến khi được" | Gửi lỗi validation trở lại cho model và yêu cầu nó sửa output -- Instructor tự động làm điều này, tối đa theo một số lần cấu hình được |

## Đọc thêm

- [OpenAI Structured Outputs Guide](https://platform.openai.com/docs/guides/structured-outputs) -- tài liệu chính thức về constrained decoding dựa trên JSON Schema trong OpenAI API
- [Willard & Louf, 2023 -- "Efficient Guided Generation for Large Language Models"](https://arxiv.org/abs/2307.09702) -- bài báo về Outlines, mô tả cách biên dịch JSON Schema thành finite state machine để ràng buộc ở cấp độ token
- [Instructor documentation](https://python.useinstructor.com/) -- thư viện chuẩn để lấy structured output từ bất kỳ LLM nào với Pydantic validation và retry
- [Anthropic Tool Use Guide](https://docs.anthropic.com/en/docs/tool-use) -- cách Claude triển khai structured output qua tool use với JSON Schema `input_schema`
- [JSON Schema specification](https://json-schema.org/) -- toàn bộ spec của ngôn ngữ schema được mọi hệ thống structured output lớn sử dụng
- [Outlines library](https://github.com/outlines-dev/outlines) -- constrained generation mã nguồn mở dùng regex và JSON Schema biên dịch thành finite state machine
- [Dong et al., "XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models" (MLSys 2025)](https://arxiv.org/abs/2411.15100) -- grammar engine tiên tiến nhất hiện nay; biên dịch pushdown-automaton giúp che token ở tốc độ ~100 ns/token.
- [Beurer-Kellner et al., "Prompting Is Programming: A Query Language for Large Language Models" (LMQL)](https://arxiv.org/abs/2212.06094) -- bài báo về LMQL, đóng khung constrained decoding như một query language với các ràng buộc về kiểu và giá trị.
- [Microsoft Guidance (framework docs)](https://github.com/guidance-ai/guidance) -- constrained generation dựa trên template; giải pháp bổ trợ, không phụ thuộc vendor cụ thể, đi kèm Outlines và XGrammar.
