# Chatbots, Từ Rule-Based Đến Neural Đến LLM Agents

> ELIZA trả lời bằng pattern matching. DialogFlow ánh xạ intent. GPT trả lời dựa trên weights. Claude chạy tools và verify. Mỗi thời kỳ giải quyết lỗi tệ nhất của thời kỳ trước.

**Loại:** Learn
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 5 · 13 (Question Answering), Phase 5 · 14 (Information Retrieval)
**Thời gian:** ~75 phút

## Vấn Đề

Một user nói "I want to change my flight." Hệ thống phải hiểu họ muốn gì, thông tin nào còn thiếu, làm sao để lấy thông tin đó, và làm sao để hoàn tất hành động. Rồi user nói "wait, what if I cancel instead?" và hệ thống phải nhớ context, chuyển task, và giữ nguyên state.

Conversation là bài toán khó đối với một hệ thống ML. Input là open-ended (không giới hạn). Output phải mạch lạc qua nhiều lượt (turns). Hệ thống có thể cần tác động lên thế giới thực (đổi vé máy bay, charge thẻ). Mọi bước sai đều hiện rõ trước mắt user.

Kiến trúc chatbot đã trải qua bốn paradigm, mỗi paradigm ra đời vì paradigm trước thất bại quá lộ liễu. Bài học này sẽ đi qua từng cái theo thứ tự. Bức tranh production năm 2026 là sự lai (hybrid) của hai paradigm cuối.

## Khái Niệm

![Chatbot evolution: rule-based → retrieval → neural → agent](../assets/chatbot.svg)

**Rule-based (ELIZA, AIML, DialogFlow).** Các pattern được viết tay để match với input của user và tạo ra response. Intent classifier định tuyến vào các flow định sẵn. Slot-filling state machine thu thập thông tin bắt buộc. Hoạt động cực tốt trong phạm vi hẹp mà nó được thiết kế cho. Thất bại ngay khi ra ngoài phạm vi đó. Vẫn được dùng trong các lĩnh vực an toàn cao (xác thực ngân hàng, đặt vé máy bay) nơi hallucination không được phép xảy ra.

**Retrieval-based.** Một hệ thống kiểu FAQ. Encode từng cặp (utterance, response). Lúc chạy, encode tin nhắn của user và tìm response gần nhất đã lưu. Hãy nghĩ đến tính năng "similar articles" kinh điển của Zendesk. Xử lý các cách diễn đạt khác nhau (paraphrase) tốt hơn rule. Không có generation, nên không có hallucination.

**Neural (seq2seq).** Kiến trúc encoder-decoder được train trên log hội thoại. Sinh (generate) response từ đầu. Trôi chảy nhưng dễ cho ra output chung chung ("I don't know") và bị trôi (drift) về mặt sự thật. Không bao giờ giữ được on-topic một cách đáng tin cậy. Đây là lý do Google, Facebook, và Microsoft đều có những chatbot đáng thất vọng trong giai đoạn 2016-2019.

**LLM agents.** Một language model được bọc trong một loop có khả năng plan, gọi tool, và verify kết quả. Không phải là chatbot với một prompt dài. Đây là một agent loop: plan → call tool → observe result → decide next step. Retrieval-first grounding (RAG) giúp nó không bị hallucinate. Tool calls cho phép nó thực sự làm được việc. Đây là kiến trúc của năm 2026.

Bốn paradigm này không phải là các bản thay thế tuần tự cho nhau. Một chatbot production năm 2026 định tuyến qua cả bốn: rule-based cho xác thực và các hành động mang tính phá hủy (destructive), retrieval cho FAQ, neural generation cho cách diễn đạt tự nhiên, LLM agent cho các câu hỏi mơ hồ, open-ended.

## Xây Dựng

### Bước 1: rule-based pattern matching

```python
import re


class RulePattern:
    def __init__(self, pattern, response_template):
        self.regex = re.compile(pattern, re.IGNORECASE)
        self.template = response_template


PATTERNS = [
    RulePattern(r"my name is (\w+)", "Nice to meet you, {0}."),
    RulePattern(r"i (need|want) (.+)", "Why do you {0} {1}?"),
    RulePattern(r"i feel (.+)", "Why do you feel {0}?"),
    RulePattern(r"(.*)", "Tell me more about that."),
]


def rule_based_respond(user_input):
    for pattern in PATTERNS:
        m = pattern.regex.match(user_input.strip())
        if m:
            return pattern.template.format(*m.groups())
    return "I don't understand."
```

ELIZA trong 20 dòng. Chiêu "phản chiếu" (reflection trick) ("I feel sad" → "Why do you feel sad") là demo kinh điển về nhà tâm lý trị liệu từ Weizenbaum 1966. Vẫn rất đáng học hỏi.

### Bước 2: retrieval-based (FAQ)

Đoạn code minh họa này cần `pip install sentence-transformers` (kéo theo torch). File `code/main.py` chạy được của bài học này dùng Jaccard similarity từ stdlib thay thế, nên bài học chạy được mà không cần dependency ngoài.

```python
from sentence_transformers import SentenceTransformer
import numpy as np


FAQ = [
    ("how do i reset my password", "Go to Settings > Security > Reset Password."),
    ("how do i cancel my order", "Go to Orders, find the order, click Cancel."),
    ("what is your return policy", "30-day returns on unused items, original packaging."),
]


encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
faq_questions = [q for q, _ in FAQ]
faq_embeddings = encoder.encode(faq_questions, normalize_embeddings=True)


def faq_respond(user_input, threshold=0.5):
    q_emb = encoder.encode([user_input], normalize_embeddings=True)[0]
    sims = faq_embeddings @ q_emb
    best = int(np.argmax(sims))
    if sims[best] < threshold:
        return None
    return FAQ[best][1]
```

Từ chối dựa trên threshold (threshold-based refusal) là lựa chọn thiết kế then chốt. Nếu match tốt nhất không đủ gần, trả về `None` và để hệ thống escalate (chuyển lên cấp xử lý khác).

### Bước 3: neural generation (baseline)

Dùng một encoder-decoder nhỏ đã instruction-tuned (FLAN-T5) hoặc một conversational model đã fine-tune. Không dùng được cho production một mình vào năm 2026 (mâu thuẫn, trôi khỏi chủ đề, nói sai sự thật), nhưng vẫn được đưa vào các hệ thống hybrid để tạo cách diễn đạt tự nhiên. Các model decoder-only kiểu DialoGPT cần turn separator và xử lý EOS rõ ràng để tạo ra reply mạch lạc; một pipeline text2text FLAN-T5 thì hoạt động ngay không cần chỉnh gì cho một ví dụ giảng dạy.

```python
from transformers import pipeline

chatbot = pipeline("text2text-generation", model="google/flan-t5-small")

response = chatbot("Respond politely to: Hi there!", max_new_tokens=40)
print(response[0]["generated_text"])
```

### Bước 4: LLM agent loop

Hình dạng production của năm 2026:

```python
def agent_loop(user_message, tools, llm, max_steps=5):
    history = [{"role": "user", "content": user_message}]
    for _ in range(max_steps):
        response = llm(history, tools=tools)
        tool_call = response.get("tool_call")
        if tool_call:
            tool_name = tool_call.get("name")
            args = tool_call.get("arguments")
            if not isinstance(tool_name, str) or tool_name not in tools:
                history.append({"role": "assistant", "tool_call": tool_call})
                history.append({"role": "tool", "name": str(tool_name), "content": f"error: unknown tool {tool_name!r}"})
                continue
            if not isinstance(args, dict):
                history.append({"role": "assistant", "tool_call": tool_call})
                history.append({"role": "tool", "name": tool_name, "content": f"error: arguments must be a dict, got {type(args).__name__}"})
                continue
            fn = tools[tool_name]
            result = fn(**args)
            history.append({"role": "assistant", "tool_call": tool_call})
            history.append({"role": "tool", "name": tool_name, "content": result})
        else:
            return response["content"]
    return "I could not complete the task in the step budget."
```

Ba điều cần chỉ rõ. Tools là các function có thể gọi được mà LLM có thể invoke. Loop kết thúc khi LLM trả về một câu trả lời cuối cùng thay vì một tool call. Step budget ngăn vòng lặp vô hạn xảy ra với các task mơ hồ.

Production thực tế còn thêm: retrieval-first grounding (chèn tài liệu liên quan trước mỗi lần gọi LLM), guardrails (từ chối các hành động phá hủy nếu chưa được confirm), observability (log lại từng bước), và evaluations (các kiểm tra tự động để đảm bảo hành vi của agent luôn đúng spec).

### Bước 5: hybrid routing

```python
def hybrid_chat(user_input):
    if is_destructive_action(user_input):
        return structured_flow(user_input)

    faq_answer = faq_respond(user_input, threshold=0.6)
    if faq_answer:
        return faq_answer

    return agent_loop(user_input, tools, llm)


def is_destructive_action(text):
    danger_words = ["delete", "cancel", "charge", "refund", "transfer"]
    return any(w in text.lower() for w in danger_words)
```

Mẫu hình (pattern) này là: dùng rule tất định (deterministic) cho bất cứ gì mang tính phá hủy, retrieval cho các FAQ có sẵn, LLM agent cho mọi thứ còn lại. Đây là những gì đang chạy trong các hệ thống customer-support năm 2026.

## Ứng Dụng

Stack năm 2026:

| Use case | Kiến trúc |
|---------|---------------|
| Booking, payment, authentication | Rule-based state machines + slot filling |
| Customer support FAQs | Retrieval trên các câu trả lời đã được biên soạn |
| Open-ended help chat | LLM agent với RAG + tool calls |
| Internal tools / IDE assistants | LLM agent với tool calls (search, read, write) |
| Companion / character chatbots | LLM đã tune với persona system prompt, retrieval trên knowledge |

Luôn dùng hybrid routing trong production. Không có kiến trúc đơn lẻ nào xử lý tốt mọi loại request. Bản thân routing layer thường chỉ là một intent classifier nhỏ.

## Các Failure Mode Vẫn Còn Tồn Tại

- **Bịa đặt một cách tự tin (confident fabrication).** LLM agent tuyên bố đã hoàn thành một hành động mà nó chưa thực sự làm. Cách khắc phục: verify kết quả, log lại tool calls, không bao giờ để LLM tuyên bố đã làm gì đó mà không có kết quả trả về thành công từ tool.
- **Prompt injection.** User chèn text để ghi đè lên system prompt. Được xếp hạng LLM01 trong OWASP Top 10 for LLM Applications 2025. Có hai dạng: direct injection (dán trực tiếp vào chat) và indirect injection (ẩn trong documents, emails, hoặc tool outputs mà agent đọc phải).

  Tỷ lệ tấn công thành công khác nhau tùy kịch bản. Tỷ lệ thành công đo được dao động ~0.5-8.5% trên các model hàng đầu trong các benchmark về tool-use và coding nói chung. Một số setup rủi ro cao cụ thể (adaptive attack nhắm vào AI coding agent, orchestration dễ bị tổn thương) đã đạt tới ~84%. Các CVE production bao gồm EchoLeak (CVE-2025-32711, CVSS 9.3), một lỗ hổng rò rỉ dữ liệu zero-click trong Microsoft 365 Copilot bị kích hoạt bởi một email do kẻ tấn công kiểm soát.

  Cách khắc phục: coi user input là không đáng tin cậy (untrusted) trong suốt vòng lặp; sanitize (làm sạch) trước khi gọi tool; cô lập tool outputs khỏi prompt chính; dùng mẫu hình Plan-Verify-Execute (PVE), trong đó agent lập plan trước, sau đó verify từng hành động so với plan đó trước khi thực thi (điều này ngăn tool result chèn thêm các hành động ngoài kế hoạch); yêu cầu user xác nhận cho các hành động phá hủy; áp dụng least-privilege cho phạm vi tool.

  Không có lượng prompt engineering nào loại bỏ hoàn toàn rủi ro này. Cần có các lớp phòng thủ runtime bên ngoài (LLM Guard, allowlist validation, semantic anomaly detection).
- **Scope creep (lan phạm vi).** Agent đi chệch task vì một tool call trả về thông tin có liên quan lệch chủ đề. Cách khắc phục: thu hẹp tool contracts; giữ system prompt tập trung; thêm evaluation cho off-task rate.
- **Vòng lặp vô hạn.** Agent cứ gọi mãi cùng một tool. Cách khắc phục: step budget, tool-call deduplication, dùng LLM làm giám khảo (judge) để xét "chúng ta có đang tiến triển không."
- **Cạn kiệt context window.** Các hội thoại dài đẩy những lượt (turn) sớm nhất ra khỏi context. Cách khắc phục: tóm tắt các lượt cũ hơn, retrieve lại các lượt liên quan trong quá khứ theo độ tương đồng, hoặc dùng model có context dài.

## Đưa Vào Thực Tế

Lưu vào `outputs/skill-chatbot-architect.md`:

```markdown
---
name: chatbot-architect
description: Design a chatbot stack for a given use case.
version: 1.0.0
phase: 5
lesson: 17
tags: [nlp, agents, chatbot]
---

Given a product context (user need, compliance constraints, available tools, data volume), output:

1. Architecture. Rule-based, retrieval, neural, LLM agent, or hybrid (specify which paths go where).
2. LLM choice if applicable. Name the model family (Claude, GPT-4, Llama-3.1, Mixtral). Match to tool-use quality and cost.
3. Grounding strategy. RAG sources, retrieval method (see lesson 14), tool contracts.
4. Evaluation plan. Task success rate, tool-call correctness, off-task rate, hallucination rate on held-out dialogs.

Refuse to recommend a pure-LLM agent for any destructive action (payments, account deletion, data modification) without a structured confirmation flow. Refuse to skip the prompt-injection audit if the agent has write access to anything.
```

## Bài Tập

1. **Dễ.** Cài đặt rule-based respond ở trên với 10 pattern cho một bot đặt hàng quán cà phê. Test các edge case: đặt trùng đơn, chỉnh sửa đơn, hủy đơn, intent không rõ ràng.
2. **Trung bình.** Xây dựng một hybrid FAQ + LLM fallback. 50 mục FAQ có sẵn cho một sản phẩm SaaS, LLM fallback dùng retrieval trên trang tài liệu (docs site). Đo tỷ lệ refusal và độ chính xác trên 100 câu hỏi support thực tế.
3. **Khó.** Cài đặt agent loop ở trên với ba tool (search, read-user-data, send-email). Chạy đánh giá với 50 kịch bản test bao gồm cả các nỗ lực prompt injection. Báo cáo off-task rate, failed task rate, và bất kỳ trường hợp injection nào thành công.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Intent | Điều user muốn | Nhãn phân loại (categorical label) (book_flight, reset_password). Được định tuyến tới một handler. |
| Slot | Một mẩu thông tin | Tham số mà bot cần (date, destination). Slot filling là chuỗi các câu hỏi để thu thập. |
| RAG | Retrieval cộng với generation | Retrieve các tài liệu liên quan, sau đó ground response của LLM dựa trên đó. |
| Tool call | Lời gọi function | LLM phát ra một lời gọi có cấu trúc gồm tên + args. Runtime thực thi, trả về kết quả. |
| Agent loop | Plan, act, verify | Bộ điều khiển (controller) chạy các lời gọi LLM xen kẽ với tool calls cho đến khi task hoàn tất. |
| Prompt injection | User tấn công prompt | Input độc hại cố gắng ghi đè lên system prompt. |

## Đọc Thêm

- [Weizenbaum (1966). ELIZA, A Computer Program For the Study of Natural Language Communication](https://web.stanford.edu/class/cs124/p36-weizenabaum.pdf), bài báo về chatbot rule-based nguyên bản.
- [Thoppilan et al. (2022). LaMDA: Language Models for Dialog Applications](https://arxiv.org/abs/2201.08239), bài báo về chatbot neural cuối cùng của Google, ngay trước khi LLM agent lên ngôi.
- [Yao et al. (2022). ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), bài báo đặt tên cho mẫu hình agent loop.
- [Hướng dẫn của Anthropic về xây dựng effective agents](https://www.anthropic.com/research/building-effective-agents), hướng dẫn production năm 2024 vẫn còn đúng cho đến 2026.
- [Greshake et al. (2023). Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/abs/2302.12173), bài báo về prompt-injection.
- [OWASP Top 10 for LLM Applications 2025, LLM01 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/), bảng xếp hạng đã đưa prompt injection trở thành mối lo bảo mật hàng đầu.
- [AWS, Securing Amazon Bedrock Agents against Indirect Prompt Injections](https://aws.amazon.com/blogs/machine-learning/securing-amazon-bedrock-agents-a-guide-to-safeguarding-against-indirect-prompt-injections/), các biện pháp phòng thủ ở tầng orchestration trong thực tế, bao gồm Plan-Verify-Execute và các luồng xác nhận từ user.
- [EchoLeak (CVE-2025-32711)](https://www.vectra.ai/topics/prompt-injection), CVE kinh điển về rò rỉ dữ liệu zero-click từ indirect prompt injection. Ca tham chiếu cho lý do tại sao các agent có quyền ghi cần có phòng thủ runtime.
