# Inference Platform Economics — Fireworks, Together, Baseten, Modal, Replicate, Anyscale

> Thị trường inference năm 2026 không còn đơn thuần là thuê GPU theo giờ nữa. Nó phân tách thành ba nhánh: silicon tùy biến (Groq, Cerebras, SambaNova), các nền tảng GPU (Baseten, Together, Fireworks, Modal), và các marketplace API-first (Replicate, DeepInfra). Fireworks tăng giá thuê GPU thêm $1/giờ kể từ 1/5/2026, đạt định giá $4B với hơn 10 nghìn tỷ token/ngày, cho thấy mô hình vận hành theo volume thực sự hiệu quả. Baseten chốt vòng Series E $300M ở định giá $5B vào tháng 1/2026. Quy tắc định vị cạnh tranh khá đơn giản: Fireworks tối ưu latency, Together tối ưu độ rộng catalog, Baseten tối ưu độ hoàn thiện cho enterprise, Modal tối ưu trải nghiệm dev thuần Python, Replicate tối ưu độ phủ multimodal, Anyscale tối ưu Python phân tán. Bài học này cho bạn một ma trận có thể đưa thẳng cho một founder tham khảo.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, công cụ so sánh chi phí per-call đơn giản)
**Kiến thức cần có trước:** Phase 17 · 01 (Managed LLM Platforms), Phase 17 · 04 (vLLM Serving Internals)
**Thời lượng:** ~60 phút

## Mục tiêu học tập

- Gọi tên được ba phân khúc thị trường (custom silicon, GPU platforms, API-first) và xếp từng vendor vào đúng phân khúc.
- Giải thích được vì sao mô hình định giá API "theo token" bị nén dần về đường chi phí của serving engine, chứ không phải của phần cứng.
- Tính được chi phí hiệu dụng trên mỗi request ở ít nhất ba vendor và giải thích khi nào định giá theo phút (Baseten, Modal) thắng định giá theo token.
- Xác định được nền tảng nào là lựa chọn mặc định phù hợp cho một loại workload cụ thể (serverless dạng burst, throughput cao ổn định, các biến thể fine-tune, đa phương tiện).

## Vấn đề

Bạn đã đánh giá các nền tảng hyperscaler managed. Bạn quyết định cần một nhà cung cấp hẹp hơn, nhanh hơn, Fireworks cho latency, Together cho độ rộng catalog, Baseten cho một model fine-tune riêng. Giờ bạn có sáu lựa chọn thực tế và các trang giá của chúng không hề khớp nhau. Fireworks hiển thị $/triệu token; Baseten hiển thị $/phút; Modal hiển thị $/giây; Replicate hiển thị $/prediction. Bạn không thể so sánh trực tiếp giữa các nền tảng này nếu không mô hình hóa workload cụ thể.

Tệ hơn, mô hình kinh doanh đằng sau mỗi trang giá lại khác nhau. Fireworks chạy engine tùy biến riêng (FireAttention) trên GPU dùng chung; mức giá theo token phản ánh đường cong utilization của họ. Baseten cung cấp Truss cùng GPU riêng (dedicated); giá theo phút phản ánh tính độc quyền tài nguyên. Modal là serverless Python đúng nghĩa, tính phí theo giây với cold start dưới một giây. Cùng một output (một câu trả lời của LLM), nhưng ba hàm chi phí khác nhau hoàn toàn.

Bài học này mô hình hóa cả sáu nền tảng và cho bạn biết khi nào từng nền tảng thắng.

## Khái niệm

### Ba phân khúc

**Custom silicon** — Groq (LPU), Cerebras (WSE), SambaNova (RDU). Thường nhanh hơn 5-10 lần so với cluster dựa trên GPU khi decode cùng một model. Giá theo token cao hơn (Groq khoảng $0.99/triệu token trên Llama-70B cuối 2025) nhưng vô đối cho các use case nhạy cảm với latency. Groq là lựa chọn production cho voice agent và dịch thuật thời gian thực.

**GPU platforms** — Baseten, Together, Fireworks, Modal, Anyscale. Chạy trên NVIDIA (H100, H200, B200 vào năm 2026) hoặc đôi khi AMD. Đây là lớp kinh tế nằm giữa "thuê GPU thô" (RunPod, Lambda) và "dịch vụ managed của hyperscaler" (Bedrock).

**API-first marketplaces** — Replicate, DeepInfra, OpenRouter, Fal. Catalog rộng, tính phí theo prediction hoặc theo giây, nhấn mạnh vào time-to-first-call (thời gian từ lúc đăng ký đến lúc gọi API thành công đầu tiên).

### Fireworks — nền tảng GPU tối ưu latency

- Engine FireAttention (tùy biến riêng); được quảng bá là latency thấp hơn 4 lần so với vLLM trên cấu hình tương đương.
- Có tier batch với giá khoảng 50% mức serverless, dành cho workload không tương tác thời gian thực.
- Model fine-tune được phục vụ với cùng mức giá như model gốc, một điểm khác biệt thực sự so với các provider tính phí cao hơn cho LoRA của bạn.
- Giữa 2026: tăng giá thuê GPU on-demand thêm $1/giờ, hiệu lực từ 1/5/2026. Giá theo volume có thể thương lượng ở quy mô lớn.
- Tín hiệu tài chính: định giá $4B, xử lý hơn 10 nghìn tỷ token/ngày.

### Together — tối ưu độ rộng catalog

- Hơn 200 model, bao gồm các bản open-source được thêm vào chỉ vài ngày sau khi upstream công bố.
- Rẻ hơn Replicate 50-70% trên các model LLM tương đương, định vị "AI Native Cloud" của họ dựa vào volume và độ rộng catalog.
- Inference, fine-tuning và training gộp chung trong một API.

### Baseten — tối ưu độ hoàn thiện cho enterprise

- Framework Truss: đóng gói model cùng dependencies, secrets, cấu hình serving trong một manifest duy nhất.
- Dải GPU từ T4 đến B200. Tính phí theo phút với cơ chế giảm thiểu cold-start hợp lý.
- Đạt chuẩn SOC 2 Type II, sẵn sàng cho HIPAA. Lựa chọn phổ biến trong lĩnh vực fintech và y tế.
- Định giá $5B, vòng Series E tháng 1/2026 ($300M từ CapitalG, IVP, NVIDIA).

### Modal — tối ưu trải nghiệm dev thuần Python

- Infrastructure-as-code hoàn toàn bằng Python. Chỉ cần gắn decorator `@modal.function(gpu="A100")` lên một function và deploy bằng một lệnh duy nhất.
- Tính phí theo giây. Cold start 2-4 giây với cơ chế pre-warming; dưới 1 giây với các model nhỏ.
- Vòng Series B $87M ở định giá $1.1B (2025). Điểm trải nghiệm nhà phát triển (DX) cao nhất trong các khảo sát độc lập.

### Replicate — độ phủ đa phương tiện (multimodal)

- Tính phí theo mỗi prediction. Nền tảng mặc định cho các model xử lý hình ảnh, video, và âm thanh.
- Hệ sinh thái tích hợp phong phú (Zapier, Vercel, plugin CMS).
- Kém cạnh tranh hơn về giá per-token cho LLM nhưng thắng thế nhờ sự đa dạng multimodal.

### Anyscale — nền tảng thuần Ray

- Xây dựng trên Ray; RayTurbo là engine inference độc quyền của Anyscale (cạnh tranh trực tiếp với vLLM).
- Phù hợp nhất cho các workload Python phân tán, nơi bước inference chỉ là một node trong một đồ thị xử lý lớn hơn.
- Managed Ray cluster; tích hợp chặt chẽ với Ray AIR và Ray Serve.

### Per-token so với per-minute, khi nào thì cái nào thắng

Định giá theo token hợp lý khi workload không nhạy cảm với latency và có tính burst (bùng nổ ngắt quãng), bạn chỉ trả tiền cho phần thực dùng. Định giá theo phút hợp lý khi mức utilization cao và ổn định, bạn sẽ tiết kiệm hơn per-token một khi đã khai thác gần hết công suất GPU.

Quy tắc ước lượng: với workload có mức sustained utilization trên khoảng 30% trên một GPU dedicated, định giá theo phút (Baseten, Modal) bắt đầu thắng định giá theo token (Fireworks, Together). Dưới mức đó, per-token thắng vì bạn tránh phải trả tiền cho thời gian GPU nhàn rỗi (idle).

### Custom engine mới là moat (rào cản cạnh tranh) thực sự

Mọi nền tảng nói trên đều tự nhận có một custom engine "vượt trội hơn" vLLM và SGLang. FireAttention, RayTurbo, hay inference stack riêng của Baseten. Các tuyên bố về custom engine phần nhiều mang tính marketing, cách nhìn thẳng thắn hơn là vLLM và SGLang chiếm khoảng 80% inference open-source trong production, và các yếu tố khác biệt thực sự ở tầng nền tảng nằm ở DX (trải nghiệm dev), khả năng attribution (truy vết chi phí/sử dụng), và các cam kết SLA.

### Những con số cần nhớ

- Giá thuê GPU của Fireworks: tăng thêm $1/giờ, hiệu lực từ 1/5/2026.
- Tuyên bố của Fireworks: latency thấp hơn 4 lần so với vLLM trên cấu hình tương đương.
- Together: rẻ hơn Replicate 50-70% trên các model LLM.
- Định giá Baseten: $5B (Series E, tháng 1/2026, vòng gọi vốn $300M).
- Định giá Modal: $1.1B (Series B, 2025).
- Định giá theo phút thắng định giá theo token khi sustained utilization vượt khoảng 30%.

```figure
cost-per-token
```

## Thực hành

`code/main.py` so sánh sáu vendor trên một workload tổng hợp qua các mô hình định giá khác nhau. Báo cáo $/ngày và $/triệu token hiệu dụng. Chạy thử để tìm điểm hòa vốn (break-even) giữa định giá theo token và theo phút.

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-inference-platform-picker.md`. Với hồ sơ workload, SLA, và ngân sách cho trước, công cụ này chọn ra nền tảng inference chính và gọi tên ứng viên dự phòng (runner-up).

## Bài tập

1. Chạy `code/main.py`. Tại mức sustained utilization nào thì Baseten (per-minute) vượt qua Fireworks (per-token) đối với một model 70B chạy trên một H100? Tự suy ra điểm giao cắt (crossover) và so sánh với quy tắc ước lượng ở trên.
2. Sản phẩm của bạn phục vụ đồng thời sinh ảnh, chat và speech-to-text. Hãy chọn nền tảng cho từng phương thức và gọi tên pattern gateway giúp thống nhất chúng.
3. Fireworks tăng giá thêm $1/giờ trên model chính của bạn. Hãy mô hình hóa tác động chi phí pha trộn (blended cost) nếu 40% lưu lượng của bạn chuyển sang tier batch (giảm 50%).
4. Một khách hàng thuộc lĩnh vực có quy định chặt yêu cầu SOC 2 Type II, HIPAA, và GPU dedicated. Ba nền tảng nào khả thi và nền tảng nào thắng về FinOps (quản trị chi phí tài chính)?
5. So sánh chi phí trên mỗi 1.000 prediction cho Llama 3.1 70B trên Fireworks serverless, Together on-demand, Baseten dedicated, và Replicate API. Nền tảng nào rẻ nhất ở mức 10 prediction/ngày? Ở mức 10.000?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Custom silicon | "chip không phải GPU" | Groq LPU, Cerebras WSE, SambaNova RDU, tối ưu cho decode |
| FireAttention | "engine của Fireworks" | Kernel attention tùy biến; quảng bá là latency thấp hơn 4 lần so với vLLM |
| Truss | "định dạng của Baseten" | Manifest đóng gói model; gồm dependencies + secrets + cấu hình serving |
| Per-token | "định giá API" | Tính phí theo số token tiêu thụ; không trả tiền cho phần idle |
| Per-minute | "định giá dedicated" | Tính phí theo thời gian thực (wall-clock) sử dụng GPU; thắng thế khi utilization cao |
| Per-prediction | "định giá của Replicate" | Tính phí theo mỗi lần gọi model; phổ biến cho hình ảnh/video |
| RayTurbo | "engine của Anyscale" | Inference độc quyền chạy trên Ray; cạnh tranh với vLLM trên các cluster Ray |
| Batch tier | "giảm 50%" | Hàng đợi xử lý không tương tác với mức giá thấp hơn; phổ biến ở Fireworks, OpenAI |
| Fine-tuned at base rate | "LoRA của Fireworks" | Tính phí các request phục vụ bằng LoRA theo mức giá của model gốc (điểm khác biệt) |

## Đọc thêm

- [Fireworks Pricing](https://fireworks.ai/pricing) — mức giá per-token, tier batch, giá thuê GPU.
- [Baseten Pricing](https://www.baseten.co/pricing/) — mức giá per-minute, dung lượng cam kết, các gói enterprise.
- [Modal Pricing](https://modal.com/pricing) — mức giá GPU per-second và gói miễn phí.
- [Together AI Pricing](https://www.together.ai/pricing) — catalog model và mức giá per-token.
- [Anyscale Pricing](https://www.anyscale.com/pricing) — giá RayTurbo và managed Ray.
- [Northflank — Fireworks AI Alternatives](https://northflank.com/blog/7-best-fireworks-ai-alternatives-for-inference) — đánh giá so sánh.
- [Infrabase — AI Inference API Providers 2026](https://infrabase.ai/blog/ai-inference-api-providers-compared) — bức tranh toàn cảnh vendor.
