# Prompt Caching và Context Caching

> System prompt của bạn dài 4.000 token. RAG context của bạn dài 20.000 token. Bạn gửi cả hai trong mỗi request. Bạn cũng trả tiền cho cả hai, mỗi lần như vậy. Prompt caching cho phép provider giữ prefix đó "ấm" (warm) ở phía họ và tính phí bạn chỉ 10% mức giá thông thường khi tái sử dụng. Nếu dùng đúng cách, nó cắt giảm 50-90% chi phí inference và giảm 40-85% độ trễ token đầu tiên.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 11 · 01 (Prompt Engineering), Phase 11 · 05 (Context Engineering), Phase 11 · 11 (Caching and Cost)
**Thời gian:** ~60 phút

## Vấn Đề

Một coding agent gửi cùng một system prompt dài 15.000 token tới Claude ở mỗi lượt (turn) của một cuộc hội thoại. Hai mươi lượt với giá $3/triệu input token là $0.90 chi phí input, chỉ riêng cho phần đó, chưa tính bất kỳ tin nhắn thực nào của người dùng. Nhân với 10.000 cuộc hội thoại mỗi ngày, hóa đơn lên tới $9.000/ngày cho phần nội dung không hề thay đổi.

Bạn không thể rút gọn prompt mà không ảnh hưởng đến chất lượng. Bạn cũng không thể tránh gửi nó, vì model cần nó ở mọi lượt. Cách duy nhất là ngừng trả giá đầy đủ cho một prefix mà provider đã từng thấy rồi.

Đó chính là prompt caching. Anthropic ra mắt tính năng này vào tháng 8 năm 2024 (kèm biến thể extended-TTL 1 giờ vào năm 2025), OpenAI tự động hóa nó sau đó cùng năm, Google ra mắt context caching tường minh cùng với Gemini 1.5, và cả ba hiện đều cung cấp nó như một tính năng hạng nhất trên các model đầu bảng của mình.

## Khái Niệm

![Prompt caching: ghi một lần, đọc rẻ](../assets/prompt-caching.svg)

**Cơ chế.** Khi prefix của một request khớp với prefix của một request gần đây, provider sẽ phục vụ KV-cache từ lần chạy trước thay vì mã hóa lại các token. Bạn trả một khoản phụ phí nhỏ cho lần ghi đầu tiên, và được giảm giá lớn cho mọi lần đọc sau đó.

**Ba biến thể của provider vào năm 2026.**

| Provider | Kiểu API | Mức giảm khi hit | Phụ phí khi write | TTL mặc định | Ngưỡng tối thiểu có thể cache |
|---------|-----------|--------------|---------------|-------------|---------------|
| Anthropic | Đánh dấu `cache_control` tường minh trên các content block | Giảm 90% input | Phụ phí 25% | 5 phút (có thể mở rộng lên 1 giờ) | 1.024 token (Sonnet/Opus), 2.048 (Haiku) |
| OpenAI | Tự động phát hiện prefix | Giảm 50% input | Không có | Tối đa 1 giờ (best-effort) | 1.024 token |
| Google (Gemini) | API `CachedContent` tường minh | Tính phí theo lưu trữ; đọc với ~25% giá thông thường | Phí lưu trữ theo token·giờ | Người dùng tự đặt (mặc định 1 giờ) | 4.096 token (Flash), 32.768 (Pro) |

**Bất biến số (invariant).** Cả ba provider đều chỉ cache prefix. Nếu bất kỳ token nào khác biệt giữa các request, mọi thứ sau token khác biệt đầu tiên đều bị miss. Hãy đặt các phần *ổn định* lên trên, các phần *thay đổi* xuống dưới.

### Bố cục thân thiện với cache

```
[system prompt]          <-- cache phần này
[tool definitions]       <-- cache phần này
[few-shot examples]      <-- cache phần này
[retrieved documents]    <-- cache nếu được tái sử dụng, ngược lại thì không
[conversation history]   <-- cache đến hết lượt trước đó
[current user message]   <-- không bao giờ cache (khác nhau mỗi lần)
```

Vi phạm thứ tự này, ví dụ đặt tin nhắn người dùng lên trên system prompt, hoặc xen kẽ dữ liệu retrieval động giữa các few-shot, cache sẽ không bao giờ hit.

### Cách tính điểm hòa vốn (break-even)

Phụ phí write 25% của Anthropic nghĩa là một block được cache phải được đọc ít nhất hai lần thì mới có lãi. 1 lần write + 1 lần read cho chi phí trung bình 0.675x (tiết kiệm 32%); 1 lần write + 10 lần read cho chi phí trung bình 0.205x (tiết kiệm 80%). Quy tắc chung: hãy cache bất cứ thứ gì bạn kỳ vọng sẽ tái sử dụng ít nhất 3 lần trong thời gian TTL.

## Xây Dựng

### Bước 1: Prompt caching của Anthropic với marker tường minh

```python
import anthropic

client = anthropic.Anthropic()

SYSTEM = [
    {
        "type": "text",
        "text": "You are a senior Python reviewer. Follow the rubric exactly.\n\n" + RUBRIC_15K_TOKENS,
        "cache_control": {"type": "ephemeral"},
    }
]

def review(code: str):
    return client.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system=SYSTEM,
        messages=[{"role": "user", "content": code}],
    )
```

Marker `cache_control` báo cho Anthropic biết cần lưu trữ block này trong 5 phút. Tái sử dụng trong khoảng thời gian đó sẽ hit; tái sử dụng sau khi hết hạn sẽ write lại từ đầu.

**Các trường usage trong response:**

```python
response = review(code_a)
response.usage
# InputTokensUsage(
#     input_tokens=120,
#     cache_creation_input_tokens=15023,   # tính phí ở mức 1.25x
#     cache_read_input_tokens=0,
#     output_tokens=340,
# )

response_b = review(code_b)
response_b.usage
# cache_creation_input_tokens=0
# cache_read_input_tokens=15023           # tính phí ở mức 0.1x
```

Hãy kiểm tra cả hai trường này trong CI, nếu `cache_read_input_tokens` luôn bằng 0 qua các request, nghĩa là cache key của bạn đang bị trôi (drift).

### Bước 2: TTL mở rộng một giờ

Đối với các batch job chạy lâu, TTL mặc định 5 phút sẽ hết hạn giữa các job. Hãy đặt `ttl`:

```python
{"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
```

TTL 1 giờ có phụ phí write gấp 2 lần (50% so với mức nền, thay vì 25%), nhưng hoàn vốn nhanh cho bất kỳ batch nào tái sử dụng prefix hơn 5 lần.

### Bước 3: Caching tự động của OpenAI

OpenAI không cho bạn cấu hình gì cả. Bất kỳ prefix nào dài hơn 1.024 token và khớp với một request gần đây sẽ tự động được giảm giá 50%.

```python
from openai import OpenAI
client = OpenAI()

resp = client.chat.completions.create(
    model="gpt-5",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},   # dài và ổn định
        {"role": "user", "content": user_msg},
    ],
)
resp.usage.prompt_tokens_details.cached_tokens  # phần được giảm giá
```

Cùng quy tắc bố cục thân thiện với cache vẫn áp dụng. Có hai điều làm hỏng cache của OpenAI nhưng không làm hỏng cache của Anthropic: thay đổi trường `user` (được dùng như một thành phần của cache key) và sắp xếp lại thứ tự tools.

### Bước 4: Context caching tường minh của Gemini

Gemini coi cache như một đối tượng hạng nhất mà bạn tự tạo và đặt tên:

```python
from google import genai
from google.genai import types

client = genai.Client()

cache = client.caches.create(
    model="gemini-3-pro",
    config=types.CreateCachedContentConfig(
        display_name="rubric-v3",
        system_instruction=RUBRIC,
        contents=[FEW_SHOT_EXAMPLES],
        ttl="3600s",
    ),
)

resp = client.models.generate_content(
    model="gemini-3-pro",
    contents=["Review this code:\n" + code],
    config=types.GenerateContentConfig(cached_content=cache.name),
)
```

Gemini tính phí lưu trữ theo token·giờ trong suốt thời gian cache tồn tại, và tính phí đọc ở mức ~25% giá input thông thường. Đây là hình thức phù hợp khi bạn tái sử dụng cùng một prompt khổng lồ qua nhiều phiên (session) trong nhiều ngày.

### Bước 5: đo lường tỷ lệ hit trong production

Xem `code/main.py` để có một "accountant" mô phỏng ba provider, theo dõi số lần write/read/miss và tính chi phí bình quân gia quyền (blended cost) trên mỗi 1.000 request. Hãy gate việc deploy dựa trên một mục tiêu tỷ lệ hit, phần lớn các thiết lập Anthropic trong production nên đạt tỷ lệ đọc (read fraction) trên 80% sau khi đã "làm nóng" (warmup).

## Những Cạm Bẫy Vẫn Còn Tồn Tại Vào Năm 2026

- **Timestamp động ở đầu prompt.** Ví dụ `"Current time: 2026-04-22 15:30:02"` ở đầu system prompt. Mọi request đều bị miss. Hãy di chuyển timestamp xuống dưới điểm ngắt cache (cache breakpoint).
- **Sắp xếp lại thứ tự tools.** Hãy serialize tools theo một thứ tự ổn định, việc xáo trộn lại một dict giữa các lần deploy sẽ phá vỡ mọi lần hit.
- **Các đoạn văn bản tự do gần giống nhau.** "You are helpful." so với "You are a helpful assistant.", chỉ khác một byte cũng đủ khiến miss toàn bộ.
- **Block quá nhỏ.** Anthropic áp đặt ngưỡng tối thiểu 1.024 token (2.048 cho Haiku). Các block nhỏ hơn sẽ âm thầm không được cache.
- **Dashboard chi phí "mù".** Hãy tách "input tokens" thành hai loại đã cache và chưa cache. Nếu không, một đợt sụt giảm lưu lượng truy cập sẽ trông giống như một chiến thắng từ cache.

## Ứng Dụng Thực Tế

Bộ giải pháp caching năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Agent với system prompt ổn định trên 10k token, nhiều lượt | `cache_control` của Anthropic với TTL 5 phút |
| Batch job tái sử dụng một prefix trong hơn 30 phút | Anthropic với `ttl: "1h"` |
| Endpoint serverless trên GPT-5, không có hạ tầng tùy biến | Chế độ tự động của OpenAI (chỉ cần giữ prefix ổn định và đủ dài) |
| Tái sử dụng nhiều ngày cho một kho code/tài liệu khổng lồ | `CachedContent` tường minh của Gemini |
| Fallback giữa các provider | Giữ bố cục prefix có thể cache giống hệt nhau giữa các provider để bất kỳ lần hit nào cũng phát huy tác dụng |

Kết hợp với semantic caching (Phase 11 · 11) cho lớp tin nhắn người dùng: prompt caching xử lý việc tái sử dụng *giống hệt về token*, semantic caching xử lý việc tái sử dụng *giống hệt về ý nghĩa*.

## Triển Khai

Lưu `outputs/skill-prompt-caching-planner.md`:

```markdown
---
name: prompt-caching-planner
description: Design a cache-friendly prompt layout and pick the right provider caching mode.
version: 1.0.0
phase: 11
lesson: 15
tags: [llm-engineering, caching, cost]
---

Given a prompt (system + tools + few-shot + retrieval + history + user) and a usage profile (requests per hour, TTL needed, provider), output:

1. Layout. Reordered sections with a single cache breakpoint marked; explain which sections are stable, which are volatile.
2. Provider mode. Anthropic cache_control, OpenAI automatic, or Gemini CachedContent. Justify from TTL and reuse pattern.
3. Break-even. Expected reads per write within TTL; net cost vs no-cache with math.
4. Verification plan. CI assertion that cache_read_input_tokens > 0 on the second identical request; dashboard split by cached vs uncached tokens.
5. Failure modes. List the three most likely reasons the cache will miss in this setup (dynamic timestamp, tool reorder, near-duplicate text) and how you will prevent each.

Refuse to ship a cache plan that places a dynamic field above the breakpoint. Refuse to enable 1h TTL without a reuse count that makes the 2x write premium pay back.
```

## Bài Tập

1. **Dễ.** Lấy một cuộc hội thoại 10 lượt với system prompt 5.000 token gửi tới Claude. Chạy nó không có `cache_control`, sau đó chạy lại có sử dụng. Báo cáo hóa đơn input-token cho từng trường hợp.
2. **Trung bình.** Viết một test harness mà, cho trước một prompt template và một log request, tính toán tỷ lệ hit dự kiến và số tiền tiết kiệm được cho từng provider (Anthropic 5 phút, Anthropic 1 giờ, OpenAI tự động, Gemini tường minh).
3. **Khó.** Xây dựng một bộ tối ưu hóa bố cục (layout optimizer): cho trước một prompt và danh sách các trường được đánh dấu `stable=True/False`, viết lại prompt để đặt một điểm ngắt cache duy nhất ở vị trí thân thiện nhất với cache mà không làm mất thông tin nào. Kiểm chứng trên một endpoint Anthropic thực tế.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Prompt caching | "Làm cho prompt dài trở nên rẻ" | Tái sử dụng một KV-cache phía provider cho các prefix khớp nhau; giảm 50-90% cho các input token lặp lại. |
| `cache_control` | "Marker của Anthropic" | Thuộc tính content-block khai báo "mọi thứ tính đến đây đều có thể cache được"; `{"type": "ephemeral"}`. |
| Cache write | "Trả phụ phí" | Request đầu tiên khởi tạo cache; tính phí ở mức ~1.25x giá input trên Anthropic, miễn phí trên OpenAI. |
| Cache read | "Khoản giảm giá" | Các request tiếp theo khớp với prefix; tính phí 10% (Anthropic), 50% (OpenAI), ~25% (Gemini). |
| TTL | "Nó sống được bao lâu" | Số giây cache còn "ấm"; Anthropic mặc định 5 phút (có thể mở rộng lên 1 giờ), OpenAI best-effort tối đa 1 giờ, Gemini do người dùng tự đặt. |
| Extended TTL | "Cache 1 giờ của Anthropic" | `{"type": "ephemeral", "ttl": "1h"}`; phụ phí write gấp 2 lần nhưng đáng giá cho việc tái sử dụng trong batch. |
| Prefix match | "Lý do cache của tôi bị miss" | Cache chỉ hit khi mọi token từ đầu đến điểm ngắt đều giống hệt nhau từng byte. |
| Context caching (Gemini) | "Loại tường minh" | Đối tượng cache được đặt tên, tính phí theo lưu trữ của Google; phù hợp nhất cho việc tái sử dụng nhiều ngày với kho dữ liệu lớn. |

## Đọc Thêm

- [Anthropic, Prompt caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching), `cache_control`, TTL 1 giờ, bảng break-even.
- [OpenAI, Prompt caching](https://platform.openai.com/docs/guides/prompt-caching), khớp prefix tự động.
- [Google, Context caching](https://ai.google.dev/gemini-api/docs/caching), API `CachedContent` và giá lưu trữ.
- [Anthropic engineering, Prompt caching for long-context workloads](https://www.anthropic.com/news/prompt-caching), bài đăng ra mắt gốc kèm số liệu độ trễ.
- Phase 11 · 05 (Context Engineering), nơi cắt lát prompt sao cho cache có thể áp dụng được.
- Phase 11 · 11 (Caching and Cost), kết hợp prompt caching với semantic cache trên tin nhắn người dùng.
- [Pope et al., "Efficiently Scaling Transformer Inference" (2022)](https://arxiv.org/abs/2211.05102), mô hình bộ nhớ KV-cache mà prompt caching đưa đến cho người dùng; giải thích tại sao đọc lại một prefix đã cache rẻ hơn ~10 lần so với tính toán lại.
- [Agrawal et al., "SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills" (2023)](https://arxiv.org/abs/2308.16369), prefill là giai đoạn mà prompt caching giúp rút gọn; bài báo này giải thích tại sao TTFT giảm mạnh khi cache hit trong khi TPOT không bị ảnh hưởng.
- [Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (2023)](https://arxiv.org/abs/2211.17192), prompt caching song hành cùng speculative decoding, Flash Attention, và MQA/GQA như những đòn bẩy giúp bẻ cong đường cong chi phí inference; hãy đọc bài này để biết thêm ba đòn bẩy còn lại.
