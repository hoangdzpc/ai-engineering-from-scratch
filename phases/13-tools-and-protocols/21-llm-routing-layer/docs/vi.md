# LLM Routing Layer — LiteLLM, OpenRouter, Portkey

> Việc lệ thuộc vào một provider duy nhất (provider lock-in) rất tốn kém. Các workload tool-calling khác nhau phù hợp với các model khác nhau. Routing gateway cung cấp một API surface duy nhất, cùng với retry, failover, cost tracking và guardrails. Ba archetype thống trị năm 2026: LiteLLM (open-source, tự host), OpenRouter (managed SaaS), Portkey (production-grade, open-source hóa vào tháng 3/2026). Bài học này nêu rõ các tiêu chí quyết định và đi qua một routing gateway viết bằng stdlib.

**Loại:** Learn
**Ngôn ngữ:** Python (stdlib, routing + failover + cost tracker)
**Kiến thức cần có trước:** Phase 13 · 02 (function calling), Phase 13 · 17 (gateways)
**Thời lượng:** ~45 phút

## Mục tiêu học tập

- Phân biệt các lựa chọn routing tự host, managed, và production-grade.
- Cài đặt một fallback chain tự động retry khi provider gặp lỗi, theo thứ tự ưu tiên đã định.
- Theo dõi cost và token usage cho từng request trên nhiều provider.
- Quyết định chọn LiteLLM, OpenRouter, hay Portkey cho một ràng buộc production cụ thể.

## Vấn đề

Các tình huống mà việc routing provider trở nên quan trọng:

1. **Chi phí.** Claude Sonnet đắt gấp 3 lần Haiku. Với một task triage, Haiku là đủ; với một task synthesis, Sonnet đáng giá tiền hơn. Cần route theo từng request.

2. **Failover.** OpenAI gặp sự cố trong một giờ. Mọi request đều fail. Bạn muốn tự động fallback sang Anthropic mà không cần redeploy.

3. **Độ trễ (latency).** Một live chat UI cần time-to-first-token nhanh. Một batch summarizer thì không. Route theo latency SLA.

4. **Tuân thủ (compliance).** Người dùng EU phải ở lại trong khu vực EU. Route theo region.

5. **Thử nghiệm (experimentation).** A/B hai model trên cùng một workload. Route theo test bucket.

Tự viết tay tất cả những điều này cho từng integration là công việc lặp đi lặp lại. Một routing gateway cung cấp một API tương thích OpenAI duy nhất và xử lý phần còn lại.

## Khái niệm

### Hình dạng proxy tương thích OpenAI

Mọi thứ đều nói theo "hình dạng" (shape) của OpenAI. Routing gateway expose endpoint `/v1/chat/completions`, chấp nhận schema của OpenAI, và bên trong tự proxy sang Anthropic / Gemini / Cohere / Ollama / bất cứ provider nào. Client không cần quan tâm.

### Model alias

Thay vì viết `claude-3-5-sonnet-20251022`, code của bạn chỉ cần nói `our_smart_model`. Gateway ánh xạ (map) alias sang model thật. Khi Anthropic ra mắt Claude 4, bạn chỉ cần đổi alias ở phía server; code của bạn không cần đụng vào gì cả.

### Fallback chain

```
primary: openai/gpt-4o
on 5xx: anthropic/claude-3-5-sonnet
on 5xx: google/gemini-1.5-pro
on 5xx: refuse
```

Các gateway định nghĩa điều này trong config. Số lần retry được tính vào một budget để chuỗi fallback không làm chi phí bùng nổ.

### Semantic caching

Các prompt giống hệt hoặc gần giống hệt nhau sẽ trúng cache thay vì gọi đến provider. Mức tiết kiệm trên các agent loop lặp lại có thể đạt 30 đến 60 phần trăm. Key được tạo dựa trên embedding; các prompt gần giống nhau sẽ dùng chung một cache slot.

### Guardrails

Ở tầng gateway:

- **Redact PII.** Một bước xử lý bằng regex hoặc ML trước khi gửi prompt đi.
- **Vi phạm chính sách (policy violations).** Từ chối các prompt chứa nội dung bị cấm.
- **Output filter.** Rà soát completion để loại bỏ rò rỉ thông tin.

Cả Portkey lẫn Kong đều đi kèm sẵn guardrails theo quan điểm riêng của họ. LiteLLM để guardrails là tùy chọn.

### Rate limit theo từng key

Một API key tương ứng một team. Budget theo từng key giúp ngăn một team tiêu hết quota chung. Hầu hết gateway đều hỗ trợ điều này.

### Đánh đổi giữa self-hosted và managed

| Yếu tố | LiteLLM (self-hosted) | OpenRouter (managed) | Portkey (production) |
|--------|----------------------|----------------------|----------------------|
| Code | Open source, Python | Managed SaaS | Open source (03/2026) + managed |
| Setup | Deploy một proxy | Đăng ký tài khoản | Cả hai |
| Providers | 100+ | 300+ | 100+ |
| Billing | Key của riêng bạn | Credit của OpenRouter | Key của riêng bạn |
| Observability | OpenTelemetry | Dashboard | Full OTel + redact PII |
| Phù hợp nhất cho | Team muốn toàn quyền kiểm soát | Prototyping nhanh | Production cần compliance |

LiteLLM thắng thế khi bạn có một đội SRE và muốn chủ quyền dữ liệu (data sovereignty). OpenRouter thắng thế khi bạn muốn một gói subscription duy nhất và không cần hạ tầng riêng. Portkey thắng thế khi bạn cần guardrails và compliance có sẵn ngay từ đầu.

### Cost tracking

Mỗi request mang theo `provider`, `model`, `input_tokens`, `output_tokens`. Nhân với đơn giá theo từng token của từng model (lấy từ một bảng giá mà gateway duy trì). Từ đó tổng hợp theo từng người dùng / từng team / từng project.

### MCP kết hợp routing

Một gateway có thể route cả LLM call LẪN MCP sampling request. Khi `modelPreferences` của một sampling request ưu tiên một model cụ thể, gateway sẽ dịch sang backend phù hợp. Đây là điểm mà Phase 13 · 17 (MCP gateway) và routing gateway của bài học này đôi khi hợp nhất thành một service duy nhất.

### Các chiến lược routing

- **Static priority.** Provider đầu tiên trong danh sách; fallback khi lỗi.
- **Load balancing.** Round-robin hoặc theo trọng số (weighted).
- **Cost-aware.** Chọn model rẻ nhất đáp ứng được latency / chất lượng yêu cầu.
- **Latency-aware.** Chọn model nhanh nhất trong N phút gần nhất.
- **Task-aware.** Một bộ phân loại prompt (classifier) route task coding sang một model, task summarization sang model khác.

## Thực hành

`code/main.py` cài đặt một routing gateway trong khoảng 150 dòng: nhận request theo hình dạng OpenAI, dịch sang các stub riêng cho từng provider, chạy một fallback chain theo thứ tự ưu tiên, theo dõi cost cho từng request, và áp một bước redact PII trên input. Chạy nó với ba kịch bản: request bình thường, provider chính bị outage kích hoạt fallback, và trường hợp rò rỉ PII bị redaction bắt được.

Những điểm cần chú ý:

- Dict `ROUTES`: alias -> danh sách các provider cụ thể theo thứ tự ưu tiên.
- Vòng lặp fallback retry khi gặp lỗi 5xx.
- Cost tracker nhân token usage với đơn giá theo từng model.
- PII redactor rà soát và xóa các pattern giống số SSN trước khi forward đi.

## Đóng gói thành sản phẩm

Bài học này tạo ra `outputs/skill-routing-config-designer.md`. Với một workload profile cho trước (latency, cost, compliance), skill này sẽ chọn LiteLLM / OpenRouter / Portkey và tạo ra một routing config.

## Bài tập

1. Chạy `code/main.py`. Kích hoạt kịch bản outage; xác nhận fallback rơi đúng vào provider thứ hai và cost được ghi nhận (attribute) chính xác.

2. Thêm semantic caching: SHA256 của prompt là một lookup key; cache hit trả về ngay lập tức. Đo mức tiết kiệm chi phí trên một call lặp lại.

3. Thêm một bộ phân loại prompt (prompt classifier) để route các prompt "code ..." sang một alias ưu tiên độ thông minh, và các prompt "summarize ..." sang một alias ưu tiên tốc độ.

4. Thiết kế budget theo từng team: mỗi team có một mức chi tiêu tối đa hàng tháng; gateway từ chối request khi đạt mức trần đó. Chọn một mức độ chi tiết (granularity) để thực thi (theo từng request hoặc theo cửa sổ thời gian).

5. Đọc tài liệu của LiteLLM, OpenRouter, và Portkey song song với nhau. Nêu tên một tính năng riêng biệt mà mỗi cái sở hữu mà hai cái còn lại không có.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Routing gateway | "LLM proxy" | Tầng cung cấp một API surface duy nhất đứng trước nhiều provider |
| OpenAI-compatible | "Nói theo schema của OpenAI" | Chấp nhận hình dạng `/v1/chat/completions`, dịch sang bất kỳ backend nào |
| Model alias | "our_smart_model" | Tên trong code của bạn mà gateway ánh xạ sang một model cụ thể |
| Fallback chain | "Danh sách retry" | Danh sách provider được thử theo thứ tự khi gặp lỗi |
| Semantic caching | "Cache theo embedding của prompt" | Key là embedding của prompt; các bản gần giống nhau dùng chung một cache hit |
| Guardrails | "Input/output filter" | Redact PII, từ chối các vi phạm chính sách |
| Per-key rate limit | "Budget của team" | Quota giới hạn theo một API key |
| Cost tracking | "Chi phí theo từng request" | Tổng hợp token usage nhân với đơn giá của từng model |
| LiteLLM | "Proxy mã nguồn mở" | Routing gateway mã nguồn mở, tự host được |
| OpenRouter | "SaaS được quản lý" | Gateway được host sẵn, billing theo credit |
| Portkey | "Lựa chọn cho production" | Open source + managed, có sẵn guardrails |

## Đọc thêm

- [LiteLLM — docs](https://docs.litellm.ai/) — routing gateway tự host
- [OpenRouter — quickstart](https://openrouter.ai/docs/quickstart) — routing SaaS được quản lý
- [Portkey — docs](https://portkey.ai/docs) — routing cho production kèm guardrails
- [TrueFoundry — LiteLLM vs OpenRouter](https://www.truefoundry.com/blog/litellm-vs-openrouter) — hướng dẫn ra quyết định
- [Relayplane — LLM gateway comparison 2026](https://relayplane.com/blog/llm-gateway-comparison-2026) — khảo sát các vendor
