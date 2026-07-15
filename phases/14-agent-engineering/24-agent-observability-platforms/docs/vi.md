# Agent Observability: Langfuse, Phoenix, Opik

> Ba nền tảng agent observability mã nguồn mở thống trị năm 2026. Langfuse (MIT), 6 triệu+ lượt cài đặt/tháng, có tracing + prompt management + evals + session replay. Arize Phoenix (Elastic 2.0), evals chuyên sâu cho agent, đánh giá độ liên quan của RAG, tự động instrumentation qua OpenInference. Comet Opik (Apache 2.0), tối ưu prompt tự động, guardrails, phát hiện hallucination bằng LLM-judge.

**Loại:** Học
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần trước:** Phase 14 · 23 (OTel GenAI)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Nêu tên ba nền tảng agent observability mã nguồn mở hàng đầu và giấy phép của chúng.
- Phân biệt điểm mạnh nhất của từng nền tảng: Langfuse (prompt mgmt + sessions), Phoenix (RAG + tự động instrumentation), Opik (tối ưu hóa + guardrails).
- Giải thích lý do 89% tổ chức báo cáo đã triển khai agent observability tính đến năm 2026.
- Xây dựng một pipeline stdlib từ trace đến dashboard kèm đánh giá bằng LLM-judge.

## Vấn đề

OTel GenAI (Bài 23) cho bạn schema. Bạn vẫn cần nền tảng để ingest các span, chạy evaluation, lưu trữ phiên bản prompt, và phát hiện các regression. Ba ứng viên dưới đây mỗi cái nhấn mạnh một phần khác nhau trong vòng đời quan sát này.

## Khái niệm

### Langfuse (MIT)

- 6 triệu+ lượt cài SDK/tháng, 19k+ sao trên GitHub.
- Các tính năng: tracing, prompt management với versioning + playground, evaluations (LLM-as-judge, phản hồi người dùng, custom), session replay.
- Tháng 6/2025: các module trước đây thuộc bản trả phí (LLM-as-a-judge, annotation queues, prompt experiments, Playground) đã được mã nguồn mở hóa dưới giấy phép MIT.
- Mạnh nhất ở: observability đầu cuối kết hợp chặt chẽ với vòng lặp quản lý prompt.

### Arize Phoenix (Elastic License 2.0)

- Evaluation chuyên sâu hơn cho agent: trace clustering, phát hiện bất thường (anomaly detection), đánh giá độ liên quan truy xuất (retrieval relevancy) cho RAG.
- Hỗ trợ tự động instrumentation qua OpenInference.
- Kết hợp với Arize AX (bản managed) cho môi trường production.
- Không có prompt versioning, được định vị như một công cụ phát hiện drift/behavioral regression bên cạnh các nền tảng rộng hơn.
- Mạnh nhất ở: đánh giá độ liên quan RAG, drift hành vi, phát hiện bất thường.

### Comet Opik (Apache 2.0)

- Tối ưu prompt tự động thông qua các thử nghiệm A/B.
- Guardrails (ẩn dữ liệu PII, ràng buộc theo chủ đề).
- Phát hiện hallucination bằng LLM-judge.
- Benchmark do chính Comet đo đạc: Opik ghi log + eval trong 23.44 giây so với 327.15 giây của Langfuse (chênh lệch khoảng 14 lần), nên xem các con số benchmark từ nhà cung cấp chỉ mang tính tham khảo định hướng.
- Mạnh nhất ở: vòng lặp tối ưu hóa, thử nghiệm tự động, thực thi guardrail.

### Dữ liệu ngành

Theo Maxim (phân tích thực địa năm 2026): 89% tổ chức đã triển khai agent observability; vấn đề chất lượng là rào cản hàng đầu trong production (32% người được khảo sát nêu ra).

### Chọn nền tảng nào

| Nhu cầu | Chọn |
|------|------|
| Tất cả trong một, có prompt management | Langfuse |
| Đánh giá RAG chuyên sâu + drift | Phoenix |
| Tối ưu hóa tự động + guardrails | Opik |
| Giấy phép mở, không dùng ELv2 | Langfuse (MIT) hoặc Opik (Apache 2.0) |
| Tích hợp Datadog / New Relic | Cả ba đều được, vì chúng đều export OTel |

### Những sai lầm thường gặp với pattern này

- **Không có chiến lược eval.** Tracing mà không có evaluation chỉ là logging tốn kém.
- **Tự viết LLM-judge mà không có grounding.** Pattern CRITIC (Bài 05) áp dụng ở đây, judge cần các công cụ bên ngoài để xác minh sự thật.
- **Phiên bản prompt không gắn với trace.** Khi production bị regress, bạn không thể bisect ra prompt nào là nguyên nhân.

## Thực hành

`code/main.py` xây dựng một trace collector bằng stdlib kèm một LLM-judge evaluator:

- Ingest các span có định dạng GenAI.
- Nhóm theo session, đánh dấu các lượt chạy thất bại (guardrail bị kích hoạt, eval có độ tin cậy thấp).
- Một LLM-judge được viết sẵn để chấm điểm phản hồi của agent theo một rubric.
- Một bản tóm tắt kiểu dashboard: tỷ lệ thất bại, các lý do thất bại phổ biến nhất, phân bố điểm eval.

Chạy nó:

```
python3 code/main.py
```

Kết quả: điểm eval theo từng session và phân loại thất bại, tương tự những gì Langfuse/Phoenix/Opik sẽ hiển thị.

## Áp dụng

- **Langfuse** tự host hoặc dùng bản cloud; kết nối qua OTel hoặc SDK của họ.
- **Arize Phoenix** tự host; tự động instrument bằng OpenInference.
- **Comet Opik** tự host hoặc dùng bản cloud; vòng lặp tối ưu hóa tự động.
- **Datadog LLM Observability** dành cho các đội vừa làm ops vừa làm ML đã sẵn dùng Datadog.

## Triển khai

`outputs/skill-obs-platform-wiring.md` chọn một nền tảng và kết nối traces + evals + prompt versions vào một agent đã có sẵn.

## Bài tập

1. Export một tuần trace OTel lên Langfuse cloud (gói miễn phí). Những session nào thất bại? Vì sao?
2. Viết một rubric LLM-judge cho lĩnh vực của bạn (độ chính xác về mặt sự thật, giọng điệu, tuân thủ phạm vi). Kiểm thử trên 50 trace.
3. So sánh prompt versioning của Langfuse với trace clustering của Phoenix. Cái nào cho bạn biết điều gì bị hỏng nhanh hơn?
4. Đọc tài liệu guardrail của Opik. Kết nối một guardrail ẩn dữ liệu PII vào một trong các lượt chạy agent của bạn.
5. Benchmark cả ba trên bộ dữ liệu của riêng bạn. Bỏ qua các con số do nhà cung cấp công bố, hãy tự đo.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Tracing | "Bộ thu thập span" | Ingest các span OTel / SDK; đánh chỉ mục theo session |
| Prompt management | "CMS cho prompt" | Các prompt có phiên bản, gắn liền với trace |
| LLM-as-judge | "Eval tự động" | Một LLM riêng chấm điểm output của agent theo một rubric |
| Session replay | "Phát lại trace" | Đi từng bước qua các lượt chạy trước để debug |
| RAG relevancy | "Chất lượng truy xuất" | Ngữ cảnh được truy xuất có khớp với truy vấn hay không |
| Trace clustering | "Nhóm theo hành vi" | Gom nhóm các lượt chạy tương tự nhau để phát hiện drift |
| Guardrail enforcement | "Áp chính sách tại thời điểm log" | Kiểm tra PII/độc hại/phạm vi trên nội dung được log |

## Đọc thêm

- [Tài liệu Langfuse](https://langfuse.com/), tracing, evals, prompt mgmt
- [Tài liệu Arize Phoenix](https://docs.arize.com/phoenix), tự động instrumentation, drift
- [Comet Opik](https://www.comet.com/site/products/opik/), tối ưu hóa + guardrails
- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), schema mà cả ba nền tảng đều sử dụng
