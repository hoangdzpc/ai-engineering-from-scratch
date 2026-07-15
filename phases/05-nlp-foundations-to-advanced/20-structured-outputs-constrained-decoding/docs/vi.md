# Structured Outputs & Constrained Decoding

> Yêu cầu một LLM trả về JSON. Đa phần thời gian bạn sẽ nhận được JSON. Trong production, "đa phần" chính là vấn đề. Constrained decoding biến "đa phần" thành "luôn luôn" bằng cách chỉnh sửa logits trước khi sampling.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 5 · 17 (Chatbots), Phase 5 · 19 (Subword Tokenization)
**Thời gian:** ~60 phút

## Vấn Đề

Một classifier prompt một LLM: "Trả về một trong {positive, negative, neutral}." Model trả về "The sentiment is positive, this review is overwhelmingly favorable because the customer explicitly states that they ...". Parser của bạn crash. F1 của classifier bằng 0.0.

Free-form generation không phải là một hợp đồng (contract). Nó chỉ là một gợi ý. Một hệ thống production cần một hợp đồng thực sự.

Có ba lớp giải pháp tồn tại vào năm 2026.

1. **Prompting.** Yêu cầu lịch sự. "Chỉ trả về JSON object." Hiệu quả ~80% trên các frontier model, kém hơn trên các model nhỏ.
2. **Native structured output APIs.** OpenAI `response_format`, Anthropic tool use, Gemini JSON mode. Đáng tin cậy với các schema được hỗ trợ. Nhưng bị khóa vào một vendor cụ thể.
3. **Constrained decoding.** Sửa đổi logits ở mỗi bước generation để model *không thể* sinh ra token không hợp lệ. Hợp lệ 100% theo cấu trúc (by construction). Hoạt động trên bất kỳ model local nào.

Bài học này xây dựng trực giác cho cả ba cách tiếp cận và chỉ ra khi nào nên dùng cách nào.

## Khái Niệm

![Constrained decoding masking invalid tokens at each step](../assets/constrained-decoding.svg)

**Constrained decoding hoạt động như thế nào.** Ở mỗi bước generation, LLM sinh ra một vector logit trên toàn bộ vocabulary (~100 nghìn token). Một *logit processor* nằm giữa model và sampler. Nó tính toán xem token nào là hợp lệ dựa trên vị trí hiện tại trong grammar mục tiêu (JSON Schema, regex, context-free grammar), rồi đặt logits của tất cả các token không hợp lệ về âm vô cực. Softmax trên các logits còn lại chỉ đặt xác suất lên những phần tiếp theo hợp lệ.

Các implementation vào năm 2026:

- **Outlines.** Biên dịch JSON Schema hoặc regex thành một finite-state machine (FSM). Mỗi token được tra cứu O(1) để biết token tiếp theo hợp lệ là gì. Vì dựa trên FSM nên các schema đệ quy (recursive) cần được làm phẳng (flatten).
- **XGrammar / llguidance.** Các engine context-free grammar. Xử lý được JSON Schema đệ quy. Overhead decoding gần như bằng không. OpenAI đã ghi công llguidance trong triển khai structured output năm 2025 của họ.
- **vLLM guided decoding.** Tích hợp sẵn `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar` thông qua các backend Outlines, XGrammar, hoặc lm-format-enforcer.
- **Instructor.** Wrapper dựa trên Pydantic cho bất kỳ LLM nào. Retry khi validation thất bại. Hoạt động đa provider, nhưng không chỉnh sửa logits, nó dựa vào retry cộng với các prompt nhận biết structured-output.

### Kết quả trái ngược trực giác

Constrained decoding thường *nhanh hơn* unconstrained generation. Có hai lý do. Thứ nhất, nó thu hẹp không gian tìm kiếm next-token. Thứ hai, các implementation thông minh bỏ qua hoàn toàn việc sinh token cho các token bị ép buộc (scaffolding như `{"name": "`, mỗi byte đều đã được xác định trước).

### Cái bẫy khiến bạn phải trả giá

Thứ tự field quan trọng. Đặt `answer` trước `reasoning`, và model sẽ cam kết vào một câu trả lời trước khi nó kịp suy nghĩ. JSON vẫn hợp lệ. Nhưng câu trả lời sai. Không có validation nào bắt được lỗi này.

```json
// BAD
{"answer": "yes", "reasoning": "because ..."}

// GOOD
{"reasoning": "... therefore ...", "answer": "yes"}
```

Thứ tự field trong schema là logic, không phải formatting.

## Thực Hành

### Bước 1: regex-constrained generation từ đầu

Xem `code/main.py` để có một implementation FSM độc lập. Ý tưởng cốt lõi trong 30 dòng:

```python
def mask_logits(logits, valid_token_ids):
    mask = [float("-inf")] * len(logits)
    for tid in valid_token_ids:
        mask[tid] = logits[tid]
    return mask


def generate_constrained(model, tokenizer, prompt, fsm):
    ids = tokenizer.encode(prompt)
    state = fsm.initial_state
    while not fsm.is_accept(state):
        logits = model.next_token_logits(ids)
        valid = fsm.valid_tokens(state, tokenizer)
        logits = mask_logits(logits, valid)
        tok = sample(logits)
        ids.append(tok)
        state = fsm.transition(state, tok)
    return tokenizer.decode(ids)
```

FSM theo dõi những phần nào của grammar đã được thỏa mãn cho đến thời điểm hiện tại. `valid_tokens(state, tokenizer)` tính toán những token nào trong vocabulary có thể đưa FSM tiến lên mà không rời khỏi một đường dẫn được chấp nhận (accepting path).

### Bước 2: Outlines cho JSON Schema

```python
from pydantic import BaseModel
from typing import Literal
import outlines


class Review(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    evidence_span: str


model = outlines.models.transformers("meta-llama/Llama-3.2-3B-Instruct")
generator = outlines.generate.json(model, Review)

result = generator("Classify: 'The wait staff was attentive and the food arrived hot.'")
print(result)
# Review(sentiment='positive', confidence=0.93, evidence_span='attentive ... hot')
```

Không có lỗi validation nào. Không bao giờ. FSM khiến output không hợp lệ trở nên không thể sinh ra được.

### Bước 3: Instructor cho Pydantic bất khả tri provider

```python
import instructor
from anthropic import Anthropic
from pydantic import BaseModel, Field


class Invoice(BaseModel):
    vendor: str
    total_usd: float = Field(ge=0)
    line_items: list[str]


client = instructor.from_anthropic(Anthropic())
invoice = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=1024,
    response_model=Invoice,
    messages=[{"role": "user", "content": "Extract from: 'Acme Corp $420. Widget, Gizmo.'"}],
)
```

Cơ chế khác biệt. Instructor không đụng vào logits. Nó định dạng schema vào trong prompt, parse output, rồi retry khi validation thất bại (mặc định 3 lần). Hoạt động với bất kỳ provider nào. Retry làm tăng latency và chi phí. Khả năng chuyển đổi giữa các provider chính là điểm bán hàng của nó.

### Bước 4: native vendor API

```python
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-5",
    input=[{"role": "user", "content": "Classify: 'The food was cold.'"}],
    text={"format": {"type": "json_schema", "name": "sentiment",
          "schema": {"type": "object", "required": ["sentiment"],
                     "properties": {"sentiment": {"type": "string",
                                                  "enum": ["positive", "negative", "neutral"]}}}}},
)
print(response.output_parsed)
```

Constrained decoding phía server. Độ tin cậy ngang bằng với Outlines đối với các schema được hỗ trợ. Không cần quản lý model local. Nhưng khóa bạn vào vendor.

## Những Cái Bẫy Cần Tránh

- **Schema đệ quy.** Outlines làm phẳng đệ quy thành một độ sâu cố định. Các output dạng cây (nested comment, AST) cần XGrammar hoặc llguidance (dựa trên CFG).
- **Enum quá lớn.** Một enum với 10.000 lựa chọn sẽ biên dịch chậm hoặc timeout. Hãy chuyển sang dùng retriever: dự đoán top-k ứng viên trước, rồi mới constrain vào tập đó.
- **Grammar quá chặt.** Ép buộc regex `date: "YYYY-MM-DD"` thì model không thể trả về `"unknown"` cho các ngày bị thiếu. Model sẽ bù đắp bằng cách bịa ra một ngày. Hãy cho phép `null` hoặc một giá trị sentinel.
- **Cam kết quá sớm.** Xem cái bẫy về thứ tự field ở trên. Luôn đặt reasoning lên trước.
- **Vendor JSON mode mà không có schema.** JSON mode thuần túy chỉ đảm bảo JSON hợp lệ về cú pháp, không đảm bảo hợp lệ *cho use case của bạn*. Luôn cung cấp một schema đầy đủ.

## Ứng Dụng Thực Tế

Bộ công cụ năm 2026:

| Tình huống | Lựa chọn |
|-----------|----------|
| Model OpenAI/Anthropic/Google, schema đơn giản | Native vendor structured output |
| Bất kỳ provider nào, workflow Pydantic, chấp nhận được retry | Instructor |
| Model local, cần hợp lệ 100%, schema phẳng | Outlines (FSM) |
| Model local, schema đệ quy | XGrammar hoặc llguidance |
| Inference server tự host | vLLM guided decoding |
| Xử lý batch, chấp nhận được retry | Instructor + model rẻ nhất |

## Triển Khai

Lưu thành `outputs/skill-structured-output-picker.md`:

```markdown
---
name: structured-output-picker
description: Choose a structured output approach, schema design, and validation plan.
version: 1.0.0
phase: 5
lesson: 20
tags: [nlp, llm, structured-output]
---

Given a use case (provider, latency budget, schema complexity, failure tolerance), output:

1. Mechanism. Native vendor structured output, Instructor retries, Outlines FSM, or XGrammar CFG. One-sentence reason.
2. Schema design. Field order (reasoning first, answer last), nullable fields for "unknown", enum vs regex, required fields.
3. Failure strategy. Max retries, fallback model, graceful `null` handling, out-of-distribution refusal.
4. Validation plan. Schema compliance rate (target 100%), semantic validity (LLM-judge), field-coverage rate, latency p50/p99.

Refuse any design that puts `answer` or `decision` before reasoning fields. Refuse to use bare JSON mode without a schema. Flag recursive schemas behind an FSM-only library.
```

## Bài Tập

1. **Dễ.** Prompt một model open-weights nhỏ (ví dụ Llama-3.2-3B) mà không dùng constrained decoding để lấy `Review(sentiment, confidence, evidence_span)`. Đo tỷ lệ output parse được thành JSON hợp lệ trên 100 review.
2. **Trung bình.** Cùng bộ dữ liệu đó nhưng dùng Outlines JSON mode. So sánh tỷ lệ tuân thủ (compliance rate), latency, và độ chính xác ngữ nghĩa (semantic accuracy).
3. **Khó.** Triển khai một regex-constrained decoder từ đầu cho số điện thoại (`\d{3}-\d{3}-\d{4}`). Xác nhận có 0 output không hợp lệ trên 1000 mẫu.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Constrained decoding | Ép buộc output hợp lệ | Che (mask) logits của các token không hợp lệ ở mỗi bước generation. |
| Logit processor | Thứ thực hiện việc constrain | Hàm: `(logits, state) -> masked_logits`. |
| FSM | Finite-state machine | Biểu diễn grammar đã được biên dịch; tra cứu O(1) cho token tiếp theo hợp lệ. |
| CFG | Context-free grammar | Grammar xử lý được đệ quy; chậm hơn nhưng biểu đạt (expressive) tốt hơn FSM. |
| Schema field order | Có quan trọng không? | Có, field đầu tiên tạo ra cam kết; luôn đặt reasoning trước answer. |
| Guided decoding | Tên gọi của vLLM cho khái niệm này | Cùng một khái niệm, được tích hợp vào inference server. |
| JSON mode | Phiên bản đầu tiên của OpenAI | Đảm bảo cú pháp JSON; KHÔNG đảm bảo khớp schema. |

## Đọc Thêm

- [Willard, Louf (2023). Efficient Guided Generation for LLMs](https://arxiv.org/abs/2307.09702), bài báo về Outlines.
- [XGrammar paper (2024)](https://arxiv.org/abs/2411.15100), constrained decoding dựa trên CFG với tốc độ nhanh.
- [vLLM — Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs.html), tích hợp inference server.
- [OpenAI — Structured Outputs guide](https://platform.openai.com/docs/guides/structured-outputs), tài liệu tham khảo API cùng các lưu ý.
- [Instructor library](https://python.useinstructor.com/), Pydantic cộng với retry trên nhiều provider.
- [JSONSchemaBench (2025)](https://arxiv.org/abs/2501.10868), benchmark 6 framework constrained decoding.
