# APIs & Keys

> Mọi API AI đều hoạt động theo cùng một cách: gửi request, nhận response. Chi tiết có thể khác nhau, nhưng pattern thì không đổi.

**Loại:** Build
**Ngôn ngữ:** Python, TypeScript
**Yêu cầu trước:** Phase 0, Lesson 01
**Thời gian:** ~30 phút

## Mục tiêu học tập

- Lưu trữ API key an toàn bằng environment variables và file `.env`
- Thực hiện một lệnh gọi LLM API bằng cả Anthropic Python SDK lẫn raw HTTP
- So sánh định dạng request/response giữa cách dùng SDK và raw HTTP để phục vụ debug
- Nhận diện và xử lý các lỗi API thường gặp, bao gồm lỗi authentication và rate limit

## Vấn đề

Bắt đầu từ Phase 11, bạn sẽ gọi các LLM API (Anthropic, OpenAI, Google). Ở Phase 13-16, bạn sẽ xây dựng các agent sử dụng những API này trong vòng lặp (loop). Vì vậy bạn cần hiểu API key hoạt động ra sao, cách lưu trữ chúng an toàn, và cách thực hiện lệnh gọi API đầu tiên của mình.

## Khái niệm

```mermaid
sequenceDiagram
    participant C as Your Code
    participant S as API Server
    C->>S: HTTP Request (with API key)
    S->>C: HTTP Response (JSON)
```

Mỗi lệnh gọi API đều bao gồm:
1. Một endpoint (URL)
2. Một API key (dùng để authentication)
3. Một request body (thứ bạn muốn gửi đi)
4. Một response body (thứ bạn nhận về)

## Thực hành

### Bước 1: Lưu trữ API key an toàn

Không bao giờ đặt API key trực tiếp trong code. Hãy dùng environment variables.

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
```

Hoặc dùng file `.env` (nhớ thêm nó vào `.gitignore`):

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

### Bước 2: Lệnh gọi API đầu tiên (Python)

```python
import anthropic

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=256,
    messages=[{"role": "user", "content": "What is a neural network in one sentence?"}]
)

print(response.content[0].text)
```

### Bước 3: Lệnh gọi API đầu tiên (TypeScript)

```typescript
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();

const response = await client.messages.create({
  model: "claude-sonnet-4-20250514",
  max_tokens: 256,
  messages: [{ role: "user", content: "What is a neural network in one sentence?" }],
});

console.log(response.content[0].text);
```

### Bước 4: Raw HTTP (không dùng SDK)

```python
import os
import urllib.request
import json

url = "https://api.anthropic.com/v1/messages"
headers = {
    "Content-Type": "application/json",
    "x-api-key": os.environ["ANTHROPIC_API_KEY"],
    "anthropic-version": "2023-06-01",
}
body = json.dumps({
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is a neural network in one sentence?"}],
}).encode()

req = urllib.request.Request(url, data=body, headers=headers, method="POST")
with urllib.request.urlopen(req) as resp:
    result = json.loads(resp.read())
    print(result["content"][0]["text"])
```

Đây chính là những gì các SDK thực hiện ở bên dưới (under the hood). Hiểu được lệnh gọi raw HTTP sẽ giúp ích rất nhiều khi debug.

## Ứng dụng

Trong khóa học này:

| API | Khi nào bạn cần | Free tier |
|-----|-----------------|-----------|
| Anthropic (Claude) | Phase 11-16 (agents, tools) | $5 credit khi đăng ký |
| OpenAI | Phase 11 (so sánh) | $5 credit khi đăng ký |
| Hugging Face | Phase 4-10 (models, datasets) | Miễn phí |

Bạn không cần thiết lập tất cả ngay bây giờ. Hãy thiết lập khi bài học nào đó yêu cầu đến.

## Sản phẩm đầu ra

Bài học này tạo ra:
- `outputs/prompt-api-troubleshooter.md` - chẩn đoán các lỗi API thường gặp

## Bài tập

1. Lấy một Anthropic API key và thực hiện lệnh gọi API đầu tiên của bạn
2. Thử phiên bản raw HTTP và so sánh định dạng response với phiên bản dùng SDK
3. Cố tình dùng sai API key và đọc thông báo lỗi trả về

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| API key | "Mật khẩu của API" | Một chuỗi ký tự duy nhất dùng để định danh tài khoản của bạn và cấp quyền cho các request |
| Rate limit | "Họ đang giới hạn tốc độ (throttle) của tôi" | Số lượng request tối đa mỗi phút/giờ nhằm ngăn chặn lạm dụng và đảm bảo công bằng khi sử dụng |
| Token | "Một từ" (trong ngữ cảnh API) | Một đơn vị tính phí: input token và output token được đếm và tính phí riêng biệt |
| Streaming | "Phản hồi theo thời gian thực" | Nhận response từng từ một thay vì phải chờ toàn bộ response hoàn tất |
