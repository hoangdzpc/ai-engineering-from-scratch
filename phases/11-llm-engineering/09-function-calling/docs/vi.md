# Function Calling & Tool Use

> LLM không thể tự làm gì cả. Chúng chỉ sinh ra văn bản. Đó là toàn bộ năng lực của chúng. Chúng không thể kiểm tra thời tiết, truy vấn database, gửi email, chạy code, hay đọc file. Mọi "AI agent" bạn từng thấy thực chất là một LLM sinh ra JSON cho biết cần gọi function nào, rồi code của bạn thực sự gọi function đó. Model là bộ não. Tool là đôi tay. Function calling chính là hệ thần kinh kết nối hai thứ này lại.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 11 Lesson 03 (Structured Outputs)
**Thời gian:** ~75 phút
**Liên quan:** Phase 11 · 14 (Model Context Protocol), khi một tool được chia sẻ giữa nhiều host, hãy nâng cấp từ function-calling inline lên MCP server. Bài học này chỉ đề cập đến trường hợp inline; MCP đề cập đến trường hợp giao thức (protocol).

## Mục tiêu học tập

- Triển khai một vòng lặp function calling: định nghĩa tool schema, parse JSON tool-call của model, thực thi function, và trả kết quả về
- Thiết kế tool schema với mô tả rõ ràng và tham số có kiểu dữ liệu (typed parameters) mà model có thể gọi một cách đáng tin cậy
- Xây dựng một vòng lặp agent nhiều lượt (multi-turn) nối chuỗi nhiều lần gọi function để trả lời các truy vấn phức tạp
- Xử lý các trường hợp biên của function calling: gọi tool song song, lan truyền lỗi (error propagation), và ngăn vòng lặp tool vô hạn

## Vấn đề

Bạn xây dựng một chatbot. Người dùng hỏi: "Thời tiết ở Tokyo hiện giờ thế nào?"

Model trả lời: "Tôi không có quyền truy cập dữ liệu thời tiết theo thời gian thực, nhưng dựa trên mùa hiện tại, Tokyo có lẽ đang khoảng 15 độ C..."

Đó là một ảo giác (hallucination) được khoác lên bằng một lời cảnh báo miễn trừ trách nhiệm. Model không biết thời tiết. Nó sẽ không bao giờ biết. Thời tiết thay đổi từng giờ. Dữ liệu huấn luyện của model đã cũ đến vài tháng.

Câu trả lời đúng đòi hỏi phải gọi API của OpenWeatherMap, lấy nhiệt độ hiện tại, và trả về con số thật. Model không thể gọi API. Code của bạn thì có thể. Mảnh ghép còn thiếu: một giao thức có cấu trúc cho phép model nói "tôi cần gọi weather API với các tham số này", và cho phép code của bạn thực thi nó rồi đưa kết quả trở lại.

Đây chính là function calling. Model xuất ra JSON có cấu trúc mô tả function nào cần gọi với tham số gì. Ứng dụng của bạn thực thi function đó. Kết quả được đưa trở lại vào cuộc hội thoại. Model dùng kết quả đó để tạo ra câu trả lời cuối cùng.

Không có function calling, LLM chỉ là những cuốn bách khoa toàn thư. Có nó, chúng trở thành agent.

## Khái niệm

### Vòng lặp Function Calling

Mọi tương tác sử dụng tool đều theo cùng một vòng lặp 5 bước.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Application
    participant M as Model
    participant T as Tool

    U->>A: "What's the weather in Tokyo?"
    A->>M: messages + tool definitions
    M->>A: tool_call: get_weather(city="Tokyo")
    A->>T: Execute get_weather("Tokyo")
    T->>A: {"temp": 18, "condition": "cloudy"}
    A->>M: tool_result + conversation
    M->>A: "It's 18C and cloudy in Tokyo."
    A->>U: Final response
```

Bước 1: người dùng gửi một tin nhắn. Bước 2: model nhận tin nhắn cùng với các định nghĩa tool (JSON Schema mô tả các function khả dụng). Bước 3: thay vì trả lời bằng văn bản, model xuất ra một tool call, một object JSON có cấu trúc chứa tên function và tham số. Bước 4: code của bạn thực thi function và ghi lại kết quả. Bước 5: kết quả được đưa trở lại cho model, và giờ model đã có dữ liệu thật để tạo ra câu trả lời cuối cùng.

Model không bao giờ tự thực thi bất cứ điều gì. Nó chỉ quyết định cái gì cần gọi và gọi với tham số nào. Code của bạn mới là bên thực thi.

### Định nghĩa Tool: Hợp đồng JSON Schema

Mỗi tool được định nghĩa bằng một JSON Schema cho model biết function đó làm gì, nhận tham số nào, và các tham số đó phải thuộc kiểu dữ liệu gì.

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Get current weather for a city. Returns temperature in Celsius and conditions.",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {
          "type": "string",
          "description": "City name, e.g. 'Tokyo' or 'San Francisco'"
        },
        "units": {
          "type": "string",
          "enum": ["celsius", "fahrenheit"],
          "description": "Temperature units"
        }
      },
      "required": ["city"]
    }
  }
}
```

Các trường `description` cực kỳ quan trọng. Model đọc chúng để quyết định khi nào và cách nào để dùng tool. Một mô tả mơ hồ như "lấy thời tiết" sẽ khiến model chọn tool kém chính xác hơn so với "Get current weather for a city. Returns temperature in Celsius and conditions." Mô tả chính là một prompt cho việc chọn tool.

### So sánh giữa các Provider

Mọi provider lớn đều hỗ trợ function calling, nhưng bề mặt API lại khác nhau.

| Provider | Tham số API | Định dạng Tool Call | Gọi song song | Ép buộc gọi (Forced Calling) |
|----------|--------------|-----------------|---------------|----------------|
| OpenAI (GPT-5, o4) | `tools` | `tool_calls[].function` | Có (nhiều lần trong một lượt) | `tool_choice="required"` |
| Anthropic (Claude 4.6/4.7) | `tools` | `content[].type="tool_use"` | Có (nhiều block) | `tool_choice={"type":"any"}` |
| Google (Gemini 3) | `function_declarations` | `functionCall` | Có | `function_calling_config` |
| Open-weight (Llama 4, Qwen3, DeepSeek-V3) | Trường `tools` gốc trên Llama 4; Hermes hoặc ChatML trên các model khác | Hỗn hợp | Tùy model | Dựa trên prompt hoặc `tool_choice` nếu được hỗ trợ |

Tính đến 2026, ba provider đóng nguồn đã hội tụ về các định dạng dựa trên JSON Schema gần như giống hệt nhau. Llama 4 đi kèm trường `tools` gốc khớp với hình dạng của OpenAI. Các bản fine-tune open-weight vẫn khác biệt nhau, định dạng Hermes (của NousResearch) là phổ biến nhất cho các bản fine-tune bên thứ ba. Với các tool được chia sẻ giữa nhiều host, hãy ưu tiên dùng MCP (Phase 11 · 14) thay vì function-calling inline, vì server sẽ giống nhau cho tất cả các host đó.

### Tool Choice: Auto, Required, Specific

Bạn kiểm soát khi nào model dùng tool.

**Auto** (mặc định): model tự quyết định có gọi tool hay trả lời trực tiếp. "2+2 bằng bao nhiêu?" thì trả lời trực tiếp. "Thời tiết thế nào?" thì gọi tool.

**Required**: model bắt buộc phải gọi ít nhất một tool. Dùng khi bạn biết chắc ý định của người dùng đòi hỏi phải dùng tool. Điều này ngăn model đoán mò thay vì tra cứu dữ liệu thật.

**Specific function**: ép model gọi một function cụ thể. `tool_choice={"type":"function", "function": {"name": "get_weather"}}` đảm bảo tool thời tiết luôn được gọi, bất kể câu hỏi là gì. Dùng cho việc routing, khi logic ở tầng trên đã xác định trước tool nào cần dùng.

### Gọi Function song song

GPT-4o và Claude có thể gọi nhiều function trong cùng một lượt. Người dùng hỏi: "Thời tiết ở Tokyo và New York thế nào?" Model xuất ra hai tool call cùng lúc:

```json
[
  {"name": "get_weather", "arguments": {"city": "Tokyo"}},
  {"name": "get_weather", "arguments": {"city": "New York"}}
]
```

Code của bạn thực thi cả hai (lý tưởng nhất là chạy đồng thời), trả về cả hai kết quả, và model tổng hợp chúng thành một câu trả lời duy nhất. Cách này giảm số lượt trao đổi (round trip) từ 2 xuống còn 1. Với các agent thực hiện 5-10 lần gọi tool trong mỗi truy vấn, gọi song song giúp giảm độ trễ (latency) từ 60-80%.

### Structured Outputs so với Function Calling

Lesson 03 đã đề cập đến structured outputs. Function calling dùng chung bộ máy JSON Schema, nhưng phục vụ mục đích khác.

**Structured outputs**: ép model tạo ra dữ liệu theo một hình dạng cụ thể. Đầu ra chính là sản phẩm cuối cùng. Ví dụ: trích xuất thông tin sản phẩm từ văn bản thành `{name, price, in_stock}`.

**Function calling**: model công bố ý định thực hiện một hành động. Đầu ra chỉ là một bước trung gian. Ví dụ: `get_weather(city="Tokyo")`, model đang yêu cầu thực hiện một hành động, không phải đang tạo ra câu trả lời cuối cùng.

Dùng structured outputs khi bạn muốn trích xuất dữ liệu. Dùng function calling khi bạn muốn model tương tác với các hệ thống bên ngoài.

### Bảo mật: Những quy tắc không thể thương lượng

Function calling là năng lực nguy hiểm nhất mà bạn có thể trao cho một LLM. Model chọn cái gì sẽ được thực thi. Nếu bộ tool của bạn bao gồm truy vấn database, model sẽ tự xây dựng các truy vấn đó. Nếu bao gồm shell command, model sẽ tự viết chúng.

**Quy tắc 1: Không bao giờ đưa SQL do model sinh ra trực tiếp vào database.** Model có thể và sẽ sinh ra DROP TABLE, các injection kiểu UNION, hoặc các truy vấn trả về toàn bộ dữ liệu. Luôn tham số hóa (parameterize). Luôn xác thực (validate). Luôn dùng danh sách cho phép (allowlist) các thao tác.

**Quy tắc 2: Allowlist các function.** Model chỉ được gọi những function bạn định nghĩa rõ ràng. Đừng bao giờ xây dựng một tool kiểu "thực thi bất kỳ function nào theo tên" chung chung. Nếu bạn có 50 function nội bộ, chỉ nên phơi bày (expose) 5 function mà người dùng thực sự cần.

**Quy tắc 3: Xác thực tham số.** Model có thể truyền vào một tên thành phố kiểu `"; DROP TABLE users; --"`. Hãy xác thực mọi tham số theo đúng kiểu dữ liệu, phạm vi, và định dạng mong đợi trước khi thực thi.

**Quy tắc 4: Làm sạch (sanitize) kết quả tool.** Nếu một tool trả về dữ liệu nhạy cảm (API key, thông tin cá nhân, lỗi nội bộ), hãy lọc bỏ chúng trước khi gửi lại cho model. Model sẽ đưa nguyên văn kết quả tool vào câu trả lời của nó.

**Quy tắc 5: Giới hạn tốc độ (rate limit) các lần gọi tool.** Một model bị kẹt trong vòng lặp có thể gọi tool hàng trăm lần. Hãy đặt một mức tối đa (10-20 lần gọi mỗi cuộc hội thoại là hợp lý). Phải chặn các vòng lặp vô hạn.

### Xử lý lỗi

Tool có thể thất bại. API có thể timeout. Database có thể sập. File có thể không tồn tại. Model cần biết khi nào một tool thất bại và tại sao.

Hãy trả lỗi dưới dạng kết quả tool có cấu trúc, không phải exception:

```json
{
  "error": true,
  "message": "City 'Toky' not found. Did you mean 'Tokyo'?",
  "code": "CITY_NOT_FOUND"
}
```

Model đọc thông tin này, điều chỉnh tham số, và thử lại. Model rất giỏi trong việc tự sửa lỗi từ các thông báo lỗi có cấu trúc. Nhưng chúng lại kém trong việc phục hồi từ các phản hồi rỗng hoặc các lỗi chung chung kiểu "đã có lỗi xảy ra".

### MCP: Model Context Protocol

MCP là chuẩn mở của Anthropic dành cho khả năng tương tác (interoperability) giữa các tool. Thay vì mỗi ứng dụng tự định nghĩa tool riêng, MCP cung cấp một giao thức phổ quát: tool được phục vụ (served) bởi các MCP server, và được tiêu thụ (consumed) bởi các MCP client (như Claude Code, Cursor, hoặc ứng dụng của bạn).

Một MCP server có thể phơi bày tool cho bất kỳ client tương thích nào. Một Postgres MCP server cho phép bất kỳ agent tương thích MCP nào truy cập database. Một GitHub MCP server cho phép bất kỳ agent nào truy cập repository. Tool chỉ cần được định nghĩa một lần và có thể dùng ở khắp mọi nơi.

MCP đối với function calling cũng giống như HTTP đối với networking vậy. Nó chuẩn hóa tầng vận chuyển (transport layer) để các tool trở nên có tính di động (portable).

## Xây dựng nó

### Bước 1: Định nghĩa Tool Registry

Xây dựng một registry lưu trữ các định nghĩa tool và phần triển khai (implementation) của chúng. Mỗi tool có một định nghĩa JSON Schema (cái model nhìn thấy) và một Python function (cái code của bạn thực thi).

```python
import json
import math
import time
import hashlib


TOOL_REGISTRY = {}


def register_tool(name, description, parameters, function):
    TOOL_REGISTRY[name] = {
        "definition": {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        },
        "function": function,
    }
```

### Bước 2: Triển khai 5 Tool

Xây dựng một máy tính (calculator), một tool tra cứu thời tiết, một tool mô phỏng tìm kiếm web, một tool đọc file, và một tool chạy code.

```python
def calculator(expression, precision=2):
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return {"error": True, "message": f"Invalid characters in expression: {expression}"}
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return {"result": round(float(result), precision), "expression": expression}
    except Exception as e:
        return {"error": True, "message": str(e)}


WEATHER_DB = {
    "tokyo": {"temp_c": 18, "condition": "cloudy", "humidity": 72, "wind_kph": 14},
    "new york": {"temp_c": 22, "condition": "sunny", "humidity": 45, "wind_kph": 8},
    "london": {"temp_c": 12, "condition": "rainy", "humidity": 88, "wind_kph": 22},
    "san francisco": {"temp_c": 16, "condition": "foggy", "humidity": 80, "wind_kph": 18},
    "sydney": {"temp_c": 25, "condition": "sunny", "humidity": 55, "wind_kph": 10},
}


def get_weather(city, units="celsius"):
    key = city.lower().strip()
    if key not in WEATHER_DB:
        suggestions = [c for c in WEATHER_DB if c.startswith(key[:3])]
        return {
            "error": True,
            "message": f"City '{city}' not found.",
            "suggestions": suggestions,
            "code": "CITY_NOT_FOUND",
        }
    data = WEATHER_DB[key].copy()
    if units == "fahrenheit":
        data["temp_f"] = round(data["temp_c"] * 9 / 5 + 32, 1)
        del data["temp_c"]
    data["city"] = city
    return data


SEARCH_DB = {
    "python function calling": [
        {"title": "OpenAI Function Calling Guide", "url": "https://platform.openai.com/docs/guides/function-calling", "snippet": "Learn how to connect LLMs to external tools."},
        {"title": "Anthropic Tool Use", "url": "https://docs.anthropic.com/en/docs/tool-use", "snippet": "Claude can interact with external tools and APIs."},
    ],
    "MCP protocol": [
        {"title": "Model Context Protocol", "url": "https://modelcontextprotocol.io", "snippet": "An open standard for connecting AI models to data sources."},
    ],
    "weather API": [
        {"title": "OpenWeatherMap API", "url": "https://openweathermap.org/api", "snippet": "Free weather API with current, forecast, and historical data."},
    ],
}


def web_search(query, max_results=3):
    key = query.lower().strip()
    for db_key, results in SEARCH_DB.items():
        if db_key in key or key in db_key:
            return {"query": query, "results": results[:max_results], "total": len(results)}
    return {"query": query, "results": [], "total": 0}


FILE_SYSTEM = {
    "data/config.json": '{"model": "gpt-4o", "temperature": 0.7, "max_tokens": 4096}',
    "data/users.csv": "name,email,role\nAlice,alice@example.com,admin\nBob,bob@example.com,user",
    "README.md": "# My Project\nA tool-use agent built from scratch.",
}


def read_file(path):
    if ".." in path or path.startswith("/"):
        return {"error": True, "message": "Path traversal not allowed.", "code": "FORBIDDEN"}
    if path not in FILE_SYSTEM:
        available = list(FILE_SYSTEM.keys())
        return {"error": True, "message": f"File '{path}' not found.", "available_files": available, "code": "NOT_FOUND"}
    content = FILE_SYSTEM[path]
    return {"path": path, "content": content, "size_bytes": len(content), "lines": content.count("\n") + 1}


def run_code(code, language="python"):
    if language != "python":
        return {"error": True, "message": f"Language '{language}' not supported. Only 'python' is available."}
    forbidden = ["import os", "import sys", "import subprocess", "exec(", "eval(", "__import__", "open("]
    for pattern in forbidden:
        if pattern in code:
            return {"error": True, "message": f"Forbidden operation: {pattern}", "code": "SECURITY_VIOLATION"}
    try:
        local_vars = {}
        exec(code, {"__builtins__": {"print": print, "range": range, "len": len, "str": str, "int": int, "float": float, "list": list, "dict": dict, "sum": sum, "min": min, "max": max, "abs": abs, "round": round, "sorted": sorted, "enumerate": enumerate, "zip": zip, "map": map, "filter": filter, "math": math}}, local_vars)
        result = local_vars.get("result", None)
        return {"success": True, "result": result, "variables": {k: str(v) for k, v in local_vars.items() if not k.startswith("_")}}
    except Exception as e:
        return {"error": True, "message": f"{type(e).__name__}: {e}"}
```

### Bước 3: Đăng ký tất cả các Tool

```python
def register_all_tools():
    register_tool(
        "calculator", "Evaluate a mathematical expression. Supports +, -, *, /, parentheses, and decimals. Returns the numeric result.",
        {"type": "object", "properties": {"expression": {"type": "string", "description": "Math expression, e.g. '(10 + 5) * 3'"}, "precision": {"type": "integer", "description": "Decimal places in result", "default": 2}}, "required": ["expression"]},
        calculator,
    )
    register_tool(
        "get_weather", "Get current weather for a city. Returns temperature, condition, humidity, and wind speed.",
        {"type": "object", "properties": {"city": {"type": "string", "description": "City name, e.g. 'Tokyo' or 'San Francisco'"}, "units": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature units, defaults to celsius"}}, "required": ["city"]},
        get_weather,
    )
    register_tool(
        "web_search", "Search the web for information. Returns a list of results with title, URL, and snippet.",
        {"type": "object", "properties": {"query": {"type": "string", "description": "Search query"}, "max_results": {"type": "integer", "description": "Maximum results to return", "default": 3}}, "required": ["query"]},
        web_search,
    )
    register_tool(
        "read_file", "Read the contents of a file. Returns the file content, size, and line count.",
        {"type": "object", "properties": {"path": {"type": "string", "description": "Relative file path, e.g. 'data/config.json'"}}, "required": ["path"]},
        read_file,
    )
    register_tool(
        "run_code", "Execute Python code in a sandboxed environment. Set a 'result' variable to return output.",
        {"type": "object", "properties": {"code": {"type": "string", "description": "Python code to execute"}, "language": {"type": "string", "enum": ["python"], "description": "Programming language"}}, "required": ["code"]},
        run_code,
    )
```

### Bước 4: Xây dựng vòng lặp Function Calling

Đây là engine cốt lõi. Nó mô phỏng việc model quyết định gọi tool nào, thực thi tool đó, và đưa kết quả trở lại.

```python
def simulate_model_decision(user_message, tools, conversation_history):
    msg = user_message.lower()

    if any(word in msg for word in ["weather", "temperature", "forecast"]):
        cities = []
        for city in WEATHER_DB:
            if city in msg:
                cities.append(city)
        if not cities:
            for word in msg.split():
                if word.capitalize() in [c.title() for c in WEATHER_DB]:
                    cities.append(word)
        if not cities:
            cities = ["tokyo"]
        calls = []
        for city in cities:
            calls.append({"name": "get_weather", "arguments": {"city": city.title()}})
        return calls

    if any(word in msg for word in ["calculate", "compute", "math", "what is", "how much"]):
        for token in msg.split():
            if any(c in token for c in "+-*/"):
                return [{"name": "calculator", "arguments": {"expression": token}}]
        if "+" in msg or "-" in msg or "*" in msg or "/" in msg:
            expr = "".join(c for c in msg if c in "0123456789+-*/.() ")
            if expr.strip():
                return [{"name": "calculator", "arguments": {"expression": expr.strip()}}]
        return [{"name": "calculator", "arguments": {"expression": "0"}}]

    if any(word in msg for word in ["search", "find", "look up", "google"]):
        query = msg.replace("search for", "").replace("look up", "").replace("find", "").strip()
        return [{"name": "web_search", "arguments": {"query": query}}]

    if any(word in msg for word in ["read", "file", "open", "cat", "show"]):
        for path in FILE_SYSTEM:
            if path.split("/")[-1].split(".")[0] in msg:
                return [{"name": "read_file", "arguments": {"path": path}}]
        return [{"name": "read_file", "arguments": {"path": "README.md"}}]

    if any(word in msg for word in ["run", "execute", "code", "python"]):
        return [{"name": "run_code", "arguments": {"code": "result = 'Hello from the sandbox!'", "language": "python"}}]

    return []


def execute_tool_call(tool_call):
    name = tool_call["name"]
    args = tool_call["arguments"]

    if name not in TOOL_REGISTRY:
        return {"error": True, "message": f"Unknown tool: {name}", "code": "UNKNOWN_TOOL"}

    tool = TOOL_REGISTRY[name]
    func = tool["function"]
    start = time.time()

    try:
        result = func(**args)
    except TypeError as e:
        result = {"error": True, "message": f"Invalid arguments: {e}"}

    elapsed_ms = round((time.time() - start) * 1000, 2)
    return {"tool": name, "result": result, "execution_time_ms": elapsed_ms}


def run_function_calling_loop(user_message, max_iterations=5):
    conversation = [{"role": "user", "content": user_message}]
    tool_definitions = [t["definition"] for t in TOOL_REGISTRY.values()]
    all_tool_results = []

    for iteration in range(max_iterations):
        tool_calls = simulate_model_decision(user_message, tool_definitions, conversation)

        if not tool_calls:
            break

        results = []
        for call in tool_calls:
            result = execute_tool_call(call)
            results.append(result)

        conversation.append({"role": "assistant", "content": None, "tool_calls": tool_calls})

        for result in results:
            conversation.append({"role": "tool", "content": json.dumps(result["result"]), "tool_name": result["tool"]})

        all_tool_results.extend(results)
        break

    return {"conversation": conversation, "tool_results": all_tool_results, "iterations": iteration + 1 if tool_calls else 0}
```

### Bước 5: Xác thực tham số

Xây dựng một bộ xác thực (validator) kiểm tra tham số của tool call theo JSON Schema trước khi thực thi.

```python
def validate_tool_arguments(tool_name, arguments):
    if tool_name not in TOOL_REGISTRY:
        return [f"Unknown tool: {tool_name}"]

    schema = TOOL_REGISTRY[tool_name]["definition"]["function"]["parameters"]
    errors = []

    if not isinstance(arguments, dict):
        return [f"Arguments must be an object, got {type(arguments).__name__}"]

    for required_field in schema.get("required", []):
        if required_field not in arguments:
            errors.append(f"Missing required argument: {required_field}")

    properties = schema.get("properties", {})
    for arg_name, arg_value in arguments.items():
        if arg_name not in properties:
            errors.append(f"Unknown argument: {arg_name}")
            continue

        prop_schema = properties[arg_name]
        expected_type = prop_schema.get("type")

        type_checks = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
        if expected_type in type_checks:
            if not isinstance(arg_value, type_checks[expected_type]):
                errors.append(f"Argument '{arg_name}': expected {expected_type}, got {type(arg_value).__name__}")

        if "enum" in prop_schema and arg_value not in prop_schema["enum"]:
            errors.append(f"Argument '{arg_name}': '{arg_value}' not in {prop_schema['enum']}")

    return errors
```

### Bước 6: Chạy Demo

```python
def run_demo():
    register_all_tools()

    print("=" * 60)
    print("  Function Calling & Tool Use Demo")
    print("=" * 60)

    print("\n--- Registered Tools ---")
    for name, tool in TOOL_REGISTRY.items():
        desc = tool["definition"]["function"]["description"][:60]
        params = list(tool["definition"]["function"]["parameters"].get("properties", {}).keys())
        print(f"  {name}: {desc}...")
        print(f"    params: {params}")

    print(f"\n--- Argument Validation ---")
    validation_tests = [
        ("get_weather", {"city": "Tokyo"}, "Valid call"),
        ("get_weather", {}, "Missing required arg"),
        ("get_weather", {"city": "Tokyo", "units": "kelvin"}, "Invalid enum value"),
        ("calculator", {"expression": 123}, "Wrong type (int for string)"),
        ("unknown_tool", {"x": 1}, "Unknown tool"),
    ]
    for tool_name, args, label in validation_tests:
        errors = validate_tool_arguments(tool_name, args)
        status = "VALID" if not errors else f"ERRORS: {errors}"
        print(f"  {label}: {status}")

    print(f"\n--- Tool Execution ---")
    direct_tests = [
        {"name": "calculator", "arguments": {"expression": "(10 + 5) * 3 / 2"}},
        {"name": "get_weather", "arguments": {"city": "Tokyo"}},
        {"name": "get_weather", "arguments": {"city": "Mars"}},
        {"name": "web_search", "arguments": {"query": "python function calling"}},
        {"name": "read_file", "arguments": {"path": "data/config.json"}},
        {"name": "read_file", "arguments": {"path": "../etc/passwd"}},
        {"name": "run_code", "arguments": {"code": "result = sum(range(1, 101))"}},
        {"name": "run_code", "arguments": {"code": "import os; os.system('rm -rf /')"}},
    ]
    for call in direct_tests:
        result = execute_tool_call(call)
        print(f"\n  {call['name']}({json.dumps(call['arguments'])})")
        print(f"    -> {json.dumps(result['result'], indent=None)[:100]}")
        print(f"    time: {result['execution_time_ms']}ms")

    print(f"\n--- Full Function Calling Loop ---")
    test_queries = [
        "What's the weather in Tokyo?",
        "Calculate (100 + 250) * 0.15",
        "Search for MCP protocol",
        "Read the config file",
        "Run some Python code",
        "Tell me a joke",
    ]
    for query in test_queries:
        print(f"\n  User: {query}")
        result = run_function_calling_loop(query)
        if result["tool_results"]:
            for tr in result["tool_results"]:
                print(f"    Tool: {tr['tool']} ({tr['execution_time_ms']}ms)")
                print(f"    Result: {json.dumps(tr['result'], indent=None)[:90]}")
        else:
            print(f"    [No tool called -- direct response]")
        print(f"    Iterations: {result['iterations']}")

    print(f"\n--- Parallel Tool Calls ---")
    multi_city_query = "What's the weather in tokyo and london?"
    print(f"  User: {multi_city_query}")
    result = run_function_calling_loop(multi_city_query)
    print(f"  Tool calls made: {len(result['tool_results'])}")
    for tr in result["tool_results"]:
        city = tr["result"].get("city", "unknown")
        temp = tr["result"].get("temp_c", "N/A")
        print(f"    {city}: {temp}C, {tr['result'].get('condition', 'N/A')}")

    print(f"\n--- Security Checks ---")
    security_tests = [
        ("read_file", {"path": "../../etc/passwd"}),
        ("run_code", {"code": "import subprocess; subprocess.run(['ls'])"}),
        ("calculator", {"expression": "__import__('os').system('ls')"}),
    ]
    for tool_name, args in security_tests:
        result = execute_tool_call({"name": tool_name, "arguments": args})
        blocked = result["result"].get("error", False)
        print(f"  {tool_name}({list(args.values())[0][:40]}): {'BLOCKED' if blocked else 'ALLOWED'}")
```

## Sử dụng nó

### OpenAI Function Calling

```python
# from openai import OpenAI
#
# client = OpenAI()
#
# tools = [{
#     "type": "function",
#     "function": {
#         "name": "get_weather",
#         "description": "Get current weather for a city",
#         "parameters": {
#             "type": "object",
#             "properties": {
#                 "city": {"type": "string"},
#                 "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}
#             },
#             "required": ["city"]
#         }
#     }
# }]
#
# response = client.chat.completions.create(
#     model="gpt-4o",
#     messages=[{"role": "user", "content": "Weather in Tokyo?"}],
#     tools=tools,
#     tool_choice="auto",
# )
#
# tool_call = response.choices[0].message.tool_calls[0]
# args = json.loads(tool_call.function.arguments)
# result = get_weather(**args)
#
# final = client.chat.completions.create(
#     model="gpt-4o",
#     messages=[
#         {"role": "user", "content": "Weather in Tokyo?"},
#         response.choices[0].message,
#         {"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result)},
#     ],
# )
# print(final.choices[0].message.content)
```

OpenAI trả về tool call dưới dạng `response.choices[0].message.tool_calls`. Mỗi lời gọi có một `id` mà bạn phải đưa vào khi trả kết quả về. Model dùng ID này để khớp kết quả với đúng lời gọi. GPT-4o có thể trả về nhiều tool call trong cùng một phản hồi, hãy lặp qua và thực thi tất cả.

### Anthropic Tool Use

```python
# import anthropic
#
# client = anthropic.Anthropic()
#
# response = client.messages.create(
#     model="claude-sonnet-4-20250514",
#     max_tokens=1024,
#     tools=[{
#         "name": "get_weather",
#         "description": "Get current weather for a city",
#         "input_schema": {
#             "type": "object",
#             "properties": {
#                 "city": {"type": "string"},
#                 "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}
#             },
#             "required": ["city"]
#         }
#     }],
#     messages=[{"role": "user", "content": "Weather in Tokyo?"}],
# )
#
# tool_block = next(b for b in response.content if b.type == "tool_use")
# result = get_weather(**tool_block.input)
#
# final = client.messages.create(
#     model="claude-sonnet-4-20250514",
#     max_tokens=1024,
#     tools=[...],
#     messages=[
#         {"role": "user", "content": "Weather in Tokyo?"},
#         {"role": "assistant", "content": response.content},
#         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_block.id, "content": json.dumps(result)}]},
#     ],
# )
```

Anthropic trả về tool call dưới dạng các content block với `type: "tool_use"`. Kết quả tool được đặt trong một user message với `type: "tool_result"`. Lưu ý điểm khác biệt then chốt: Anthropic dùng `input_schema` để định nghĩa tham số tool, trong khi OpenAI dùng `parameters`.

### Tích hợp MCP

```python
# MCP servers expose tools over a standardized protocol.
# Any MCP-compatible client can discover and call these tools.
#
# Example: connecting to a Postgres MCP server
#
# from mcp import ClientSession, StdioServerParameters
# from mcp.client.stdio import stdio_client
#
# server_params = StdioServerParameters(
#     command="npx",
#     args=["-y", "@modelcontextprotocol/server-postgres", "postgresql://localhost/mydb"],
# )
#
# async with stdio_client(server_params) as (read, write):
#     async with ClientSession(read, write) as session:
#         await session.initialize()
#         tools = await session.list_tools()
#         result = await session.call_tool("query", {"sql": "SELECT count(*) FROM users"})
```

MCP tách rời việc triển khai tool khỏi việc tiêu thụ (consumption) tool. Postgres server biết SQL. GitHub server biết API của nó. Agent của bạn chỉ cần khám phá (discover) và gọi tool, không cần viết code riêng cho từng tích hợp theo từng provider.

## Đưa vào thực tế

Bài học này tạo ra `outputs/prompt-tool-designer.md`, một mẫu prompt tái sử dụng được để thiết kế các định nghĩa tool. Đưa cho nó mô tả về việc bạn muốn một tool làm gì, nó sẽ tạo ra định nghĩa JSON Schema hoàn chỉnh với mô tả, kiểu dữ liệu, và ràng buộc.

Nó cũng tạo ra `outputs/skill-function-calling-patterns.md`, một khung quyết định (decision framework) để triển khai function calling trong môi trường production, bao gồm thiết kế tool, xử lý lỗi, bảo mật, và các pattern đặc thù theo từng provider.

## Bài tập

1. **Thêm tool thứ 6: truy vấn database.** Triển khai một tool SQL mô phỏng với một bảng dữ liệu trong bộ nhớ (in-memory table). Tool này nhận tên bảng và các điều kiện lọc (không phải raw SQL). Xác thực rằng tên bảng nằm trong danh sách cho phép (allowlist) và các toán tử lọc chỉ giới hạn ở `=`, `>`, `<`, `>=`, `<=`. Trả về các dòng khớp điều kiện dưới dạng JSON.

2. **Triển khai retry với phản hồi lỗi (error feedback).** Khi một tool call thất bại (ví dụ: không tìm thấy thành phố), đưa thông báo lỗi trở lại cho function quyết định của model và để nó tự sửa tham số. Theo dõi số lần thử lại của mỗi lời gọi. Đặt mức tối đa 3 lần retry cho mỗi tool call.

3. **Xây dựng một agent nhiều bước (multi-step).** Một số truy vấn đòi hỏi phải nối chuỗi nhiều lời gọi tool: "Đọc file config và cho tôi biết model nào đang được cấu hình, sau đó tìm kiếm trên web giá của model đó." Triển khai một vòng lặp chạy cho đến khi model quyết định không cần thêm tool nào nữa, đưa kết quả tích lũy vào mỗi bước quyết định. Giới hạn 10 vòng lặp để ngăn vòng lặp vô hạn.

4. **Đo độ chính xác của việc chọn tool.** Tạo 30 truy vấn thử nghiệm kèm tên tool kỳ vọng. Chạy function quyết định của bạn trên cả 30 truy vấn và đo tỷ lệ phần trăm thời gian nó chọn đúng tool. Xác định những truy vấn nào gây nhầm lẫn nhiều nhất giữa các tool.

5. **Triển khai caching cho tool call.** Nếu cùng một tool được gọi với tham số giống hệt nhau trong vòng 60 giây, hãy trả về kết quả đã cache thay vì thực thi lại. Dùng một dictionary với khóa là `(tool_name, frozenset(args.items()))`. Đo tỷ lệ cache hit trong một cuộc hội thoại có 20 truy vấn.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Function calling | "Tool use" | Model xuất ra JSON có cấu trúc mô tả một function cần gọi cùng các tham số cụ thể, code của bạn thực thi nó, không phải model |
| Tool definition | "Function schema" | Một object JSON Schema mô tả tên, mục đích, tham số, và kiểu dữ liệu của một tool, model đọc thông tin này để quyết định khi nào và cách nào dùng tool |
| Tool choice | "Calling mode" | Kiểm soát việc model bắt buộc phải gọi tool (required), có thể gọi tool (auto), hay bắt buộc gọi một tool cụ thể (named) |
| Parallel calling | "Multi-tool" | Model xuất ra nhiều tool call trong cùng một lượt, giảm số round trip, cả GPT-4o và Claude đều hỗ trợ điều này |
| Tool result | "Function output" | Giá trị trả về từ việc thực thi một tool, được gửi lại cho model dưới dạng một message để nó có thể dùng dữ liệu thật trong câu trả lời |
| Argument validation | "Input checking" | Kiểm tra rằng các tham số do model sinh ra khớp với kiểu dữ liệu, phạm vi, và ràng buộc mong đợi trước khi thực thi tool |
| MCP | "Tool protocol" | Model Context Protocol, chuẩn mở của Anthropic để phơi bày tool qua các server mà bất kỳ client tương thích nào cũng có thể khám phá và gọi |
| Agent loop | "ReAct loop" | Chu trình lặp lại: model-quyết-định-tool, code-thực-thi-tool, kết-quả-đưa-về, cho đến khi model có đủ thông tin để trả lời |
| Tool poisoning | "Prompt injection via tools" | Một kiểu tấn công trong đó kết quả tool chứa các chỉ dẫn nhằm thao túng hành vi của model, phải làm sạch (sanitize) mọi đầu ra của tool |
| Rate limiting | "Call budget" | Đặt một số lượng lời gọi tool tối đa cho mỗi cuộc hội thoại để ngăn vòng lặp vô hạn và chi phí API vượt tầm kiểm soát |

## Đọc thêm

- [OpenAI Function Calling Guide](https://platform.openai.com/docs/guides/function-calling), tài liệu tham khảo chính thức về tool use với GPT-4o, bao gồm gọi song song, ép buộc gọi (forced calling), và tham số có cấu trúc
- [Anthropic Tool Use Guide](https://docs.anthropic.com/en/docs/tool-use), triển khai tool use của Claude với input_schema, phản hồi multi-tool, và cấu hình tool_choice
- [Model Context Protocol Specification](https://modelcontextprotocol.io), chuẩn mở cho khả năng tương tác của tool trên các ứng dụng AI, với kiến trúc server/client
- [Schick et al., 2023, "Toolformer: Language Models Can Teach Themselves to Use Tools"](https://arxiv.org/abs/2302.04761), bài báo nền tảng về việc huấn luyện LLM tự quyết định khi nào và cách nào gọi tool bên ngoài
- [Patil et al., 2023, "Gorilla: Large Language Model Connected with Massive APIs"](https://arxiv.org/abs/2305.15334), fine-tune LLM để gọi API chính xác trên 1.645 API kèm giảm ảo giác (hallucination)
- [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html), benchmark theo thời gian thực so sánh độ chính xác function calling giữa GPT-4o, Claude, Gemini, và các model open-weight
- [Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (ICLR 2023)](https://arxiv.org/abs/2210.03629), vòng lặp Thought-Action-Observation chính là vòng lặp agent bên ngoài bao quanh mỗi lần gọi tool; nơi bài học này kết thúc, Phase 14 sẽ tiếp tục.
- [Anthropic, Building effective agents (Dec 2024)](https://www.anthropic.com/research/building-effective-agents), năm pattern có thể kết hợp (prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer) được xây dựng từ một nguyên thủy (primitive) duy nhất là tool-use.
