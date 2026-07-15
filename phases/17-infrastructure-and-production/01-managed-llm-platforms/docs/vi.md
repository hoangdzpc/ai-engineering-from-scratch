# Managed LLM Platforms - Bedrock, Vertex AI, Azure OpenAI

> Ba hyperscaler, ba chiến lược hoàn toàn khác nhau. AWS Bedrock là một marketplace mô hình - Claude, Llama, Titan, Stability, Cohere đều nằm sau một API duy nhất. Azure OpenAI là quan hệ đối tác độc quyền với OpenAI cộng thêm Provisioned Throughput Units (PTU) cho dung lượng dành riêng. Vertex AI thì đặt Gemini lên hàng đầu, với câu chuyện long-context và multimodal tốt nhất. Năm 2026, Artificial Analysis đo được Azure OpenAI có độ trễ trung vị khoảng 50 ms, còn Bedrock khoảng 75 ms trên các deployment tương đương Llama 3.1 405B, PTU chính là lý do tạo ra khoảng cách này vì dung lượng dành riêng luôn nhanh hơn dung lượng on-demand dùng chung. Quy tắc quyết định không phải là "cái nào nhanh nhất" mà là "catalog mô hình và bề mặt FinOps nào khớp với sản phẩm của bạn." Bài học này giúp bạn lựa chọn dựa trên các đánh đổi được viết rõ ràng, chứ không phải cảm tính.

**Loại:** Learn
**Ngôn ngữ:** Python (thư viện chuẩn, một công cụ so sánh chi phí và độ trễ đơn giản)
**Kiến thức cần có trước:** Phase 11 (LLM Engineering), Phase 13 (Tools & Protocols)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Gọi tên được ba chiến lược nền tảng (marketplace, độc quyền, hay Gemini-first) và gắn từng chiến lược với một use case sản phẩm phù hợp.
- Giải thích được Provisioned Throughput Units (PTU) trong Azure OpenAI mang lại điều gì, và tại sao Bedrock on-demand thường chậm hơn khoảng 25 ms ở quy mô 405B.
- Vẽ được sơ đồ bề mặt attribution FinOps của từng nền tảng (Bedrock Application Inference Profiles so với Vertex project-per-team so với Azure scopes + PTU reservations).
- Viết ra được chính sách "tối thiểu hai nhà cung cấp" và giải thích tại sao việc khóa chặt vào một vendor duy nhất là sai lầm tốn kém nhất năm 2026.

## Vấn đề

Bạn đã chọn Claude 3.7 Sonnet cho sản phẩm của mình. Giờ bạn cần phục vụ nó. Bạn có thể gọi trực tiếp Anthropic API, hoặc gọi qua AWS Bedrock, hoặc đi qua một gateway. API trực tiếp là đơn giản nhất; Bedrock thêm vào BAA, VPC endpoint, IAM, và attribution qua CloudWatch. Gateway thì thêm failover, billing hợp nhất, và rate limit trên nhiều provider cùng lúc.

Câu hỏi sâu hơn nằm ở catalog. Nếu bạn cần Claude, Llama, và Gemini cùng trong một sản phẩm, bạn không thể mua tất cả từ một nơi duy nhất, trừ khi nơi đó vừa là Bedrock, vừa là Vertex, vừa là Azure OpenAI cùng lúc. Các hyperscaler không thể thay thế lẫn nhau, mỗi bên đã đặt cược theo một cách khác nhau về việc ai sẽ sở hữu lớp mô hình.

Bài học này lập bản đồ ba canh bạc đó, khoảng cách độ trễ, khoảng cách FinOps, và rủi ro lock-in.

## Khái niệm

### Ba chiến lược

**AWS Bedrock** - marketplace. Bao gồm Claude (Anthropic), Llama (Meta), Titan (tự phát triển của AWS), Stability (image), Cohere (embedding), Mistral, cộng thêm các sub-catalog cho hình ảnh và embedding. Một API, một bề mặt IAM, một luồng export CloudWatch duy nhất. Canh bạc của Bedrock là khách hàng muốn có nhiều lựa chọn hơn là muốn một mô hình duy nhất.

**Azure OpenAI** - quan hệ đối tác độc quyền. Bạn được dùng GPT-4 / 4o / 5 / dòng o-series, DALL·E, Whisper, và fine-tuning các mô hình OpenAI ngay trong datacenter của Azure. Không có mô hình nào ngoài OpenAI trong catalog "Azure OpenAI Service", những mô hình đó thuộc về Azure AI Foundry (một sản phẩm riêng biệt). Canh bạc của Azure là OpenAI sẽ tiếp tục dẫn đầu và khách hàng muốn có các kiểm soát doanh nghiệp trên chính mối quan hệ này.

**Vertex AI** - Gemini là ưu tiên số một, mọi thứ khác xếp sau. Gồm Gemini 1.5 / 2.0 / 2.5 Flash và Pro, cộng thêm Model Garden (mô hình bên thứ ba). Canh bạc của Vertex là multimodal long-context, ngữ cảnh 1 triệu token của Gemini chính là điểm khác biệt.

### Khoảng cách độ trễ ở quy mô lớn

Artificial Analysis chạy các benchmark liên tục. Trên các deployment Llama 3.1 405B tương đương (on-demand dùng chung), độ trễ first-token trung vị của Azure OpenAI vào khoảng 50 ms; Bedrock vào khoảng 75 ms. Khoảng cách này không phải do AWS làm kém, mà là do sự khác biệt trong mô hình dung lượng. Azure bán PTU (Provisioned Throughput Units), giúp dành riêng dung lượng GPU cho tenant của bạn. Bedrock cũng có lựa chọn tương đương (Provisioned Throughput) nhưng giá khởi điểm khoảng 21 đô la một giờ cho mỗi unit, và phần lớn khách hàng vẫn dùng on-demand dùng chung.

Dung lượng on-demand dùng chung phải cạnh tranh với traffic của mọi khách hàng khác. Dung lượng dành riêng thì không. Nếu SLA sản phẩm của bạn yêu cầu TTFT dưới 100 ms ở P99, bạn hoặc phải mua PTU trên Azure, mua Bedrock Provisioned Throughput, hoặc chấp nhận độ biến động mặc định.

### Kinh tế học của Provisioned Throughput

Azure PTU: một khối compute inference được đặt trước. Tiết kiệm tới khoảng 70% so với on-demand cho các workload dự đoán được. Chi phí cố định theo giờ bất kể lưu lượng, bạn vẫn phải trả tiền cho phần đã đặt trước ngay cả khi không dùng đến. Điểm hòa vốn thường rơi vào khoảng 40 đến 60% mức sử dụng liên tục.

Bedrock Provisioned Throughput: từ 21 đến 50 đô la mỗi giờ tùy mô hình và khu vực. Bài toán tương tự, điểm hòa vốn rơi vào khoảng một nửa mức sử dụng đỉnh. Yêu cầu cam kết theo tháng.

Dung lượng đặt trước của Vertex được bán theo từng Gemini SKU; giá cả thay đổi theo mô hình và khu vực, và ít được công khai hơn.

### Bề mặt FinOps, yếu tố khác biệt thực sự

**Bedrock Application Inference Profiles** là cách attribution rõ ràng nhất trong cả marketplace. Gắn tag `team`, `product`, `feature` vào một profile; định tuyến toàn bộ lời gọi mô hình qua profile đó; CloudWatch sẽ tách chi phí theo từng profile mà không cần xử lý hậu kỳ. Được bổ sung năm 2025, vẫn là tính năng native chi tiết nhất trong số các hyperscaler.

**Vertex** thực hiện attribution theo mô hình project-per-team cộng với việc gắn label ở mọi nơi. Bạn mô hình hóa mỗi team thành một GCP project, gắn label lên mọi resource, rồi dùng BigQuery Billing Export cùng DataStudio để tổng hợp. Tốn công hơn, nhưng đổi lại BigQuery cho phép bạn chạy SQL tùy ý trên dữ liệu chi phí.

**Azure** dựa vào scope subscription/resource-group cộng với tag, với PTU reservation được coi là một đối tượng chi phí hạng nhất. Tag được kế thừa từ resource group chứ không phải từ từng request, nên việc attribution theo từng request đòi hỏi Application Insights custom metrics hoặc một gateway biết đóng dấu header.

Mô hình chung: Bedrock native rõ ràng nhất, Vertex linh hoạt nhất nhờ BigQuery, Azure mờ nhạt nhất nếu bạn không tự đo đạc thêm.

### Lock-in là rủi ro của năm 2026

Cam kết chỉ dùng một hyperscaler từng là ổn khi một mô hình duy nhất thống trị thị trường. Năm 2026, đường biên công nghệ dịch chuyển hàng tháng, quý này Claude 3.7, quý sau Gemini 2.5, quý sau nữa GPT-5. Khóa chặt vào một nền tảng đồng nghĩa với việc bạn tự loại mình khỏi hai phần ba những gì tiên tiến nhất.

Mô hình mà các team làm việc hiệu quả áp dụng: tối thiểu hai nhà cung cấp cho bất kỳ lời gọi LLM nào then chốt với sản phẩm. Cặp Bedrock cộng Azure OpenAI là lựa chọn phổ biến, Claude từ bên này, GPT từ bên kia, failover giữa hai bên, cùng một gateway. Chi phí tăng thêm gần như không đáng kể vì gateway định tuyến tối ưu; còn mức tăng về khả năng sẵn sàng trong các đợt sự cố (như sự cố Azure OpenAI tháng 1/2025, hay sự cố mất điện us-east-1 của AWS) lại mang tính quyết định.

### Nơi lưu trữ dữ liệu, BAA, và các ngành có quy định

Bedrock: có BAA ở hầu hết các khu vực; VPC endpoint; guardrail. Lựa chọn mặc định phổ biến trong ngành fintech.
Azure OpenAI: HIPAA, SOC 2, ISO 27001; lưu trữ dữ liệu tại EU; lựa chọn mặc định cho các doanh nghiệp chịu quy định chặt chẽ.
Vertex: HIPAA, GDPR, lưu trữ dữ liệu theo từng khu vực; bộ tuân thủ của Google Cloud.

Cả ba đều đáp ứng các yêu cầu cơ bản. Khác biệt nằm ở chính sách lưu giữ dữ liệu, cách xử lý log, và việc theo dõi lạm dụng (abuse-monitoring) có đọc traffic của bạn hay không (mặc định là opt-in ở hầu hết các trường hợp; có thể opt-out cho gói doanh nghiệp).

### Những con số cần nhớ

- TTFT trung vị của Azure OpenAI trên các deployment tương đương Llama 3.1 405B: khoảng 50 ms (dùng PTU).
- TTFT trung vị của Bedrock on-demand: khoảng 75 ms.
- Bedrock Provisioned Throughput: 21 đến 50 đô la/giờ cho mỗi unit.
- Điểm hòa vốn của Azure PTU: khoảng 40 đến 60% mức sử dụng liên tục.
- Mức tiết kiệm của PTU so với on-demand khi sử dụng cao: lên tới 70%.

## Thực hành

`code/main.py` so sánh ba nền tảng trên một workload giả lập, nó mô hình hóa kinh tế học on-demand so với PTU, độ biến động TTFT, và độ chính xác của việc attribution chi phí. Chạy nó để xem PTU đáng giá ở đâu và ở đâu thì độ đa dạng mô hình của marketplace lại quan trọng hơn khoảng cách TTFT.

## Triển khai

Bài học này tạo ra `outputs/skill-managed-platform-picker.md`. Với một hồ sơ workload (các mô hình cần dùng, SLA TTFT, khối lượng hàng ngày, yêu cầu tuân thủ), nó sẽ đề xuất một nền tảng chính, một phương án dự phòng, và một kế hoạch đo đạc FinOps.

## Bài tập

1. Chạy `code/main.py`. Ở mức sử dụng liên tục nào thì Azure PTU vượt qua on-demand cho một mô hình cỡ 70B? Tính điểm hòa vốn và so sánh với dải 40 đến 60% được quảng cáo.
2. Sản phẩm của bạn cần cả Claude 3.7 Sonnet và GPT-4o. Thiết kế một deployment hai nhà cung cấp, mô hình nào đưa sang hyperscaler nào, gateway nào đứng ở phía trước, chính sách failover là gì?
3. Một khách hàng y tế chịu quy định pháp lý yêu cầu BAA, lưu trữ dữ liệu tại US-East, và TTFT dưới 100 ms ở P99. Chọn một nền tảng và giải thích bằng ba tính năng cụ thể.
4. Bạn phát hiện hóa đơn Bedrock của mình tăng gấp 4 lần trong tháng này mà lưu lượng không thay đổi. Nếu không có Application Inference Profiles, bạn sẽ tìm ra thủ phạm bằng cách nào? Nếu có profile, việc đó mất bao lâu?
5. Đọc trang giá của Azure OpenAI và Bedrock. Với một workload Claude 100 triệu token mỗi tháng, phương án nào rẻ hơn, gọi trực tiếp Anthropic API, Bedrock on-demand, hay Bedrock Provisioned Throughput?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Bedrock | "dịch vụ LLM của AWS" | Marketplace mô hình gồm Claude, Llama, Titan, Mistral, Cohere |
| Azure OpenAI | "ChatGPT của Azure" | Các mô hình OpenAI độc quyền trong datacenter Azure với các kiểm soát doanh nghiệp |
| Vertex AI | "LLM của Google" | Nền tảng lấy Gemini làm trọng tâm, có Model Garden cho mô hình bên thứ ba |
| PTU | "dung lượng dành riêng" | Provisioned Throughput Unit, GPU inference được đặt trước, tính giá theo giờ |
| Application Inference Profile | "gắn tag của Bedrock" | Profile chi phí/sử dụng theo từng sản phẩm, có tag, native trên CloudWatch |
| Model Garden | "catalog của Vertex" | Phần mô hình bên thứ ba của Vertex AI, tách biệt với Gemini |
| Two-provider minimum | "dự phòng LLM" | Chính sách chạy mọi luồng LLM then chốt trên ít nhất 2 hyperscaler |
| BAA | "giấy tờ HIPAA" | Business Associate Agreement, bắt buộc khi xử lý PHI, cả ba nền tảng đều cung cấp |
| Abuse monitoring | "bộ theo dõi log" | Quét an toàn phía provider trên prompt/output, có thể opt-out với gói doanh nghiệp |

## Đọc thêm

- [AWS Bedrock Pricing](https://aws.amazon.com/bedrock/pricing/) - bảng giá chính thức và giá Provisioned Throughput.
- [Azure OpenAI Service Pricing](https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/) - kinh tế học PTU và bảng giá.
- [Vertex AI Generative AI Pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing) - các tier Gemini và phụ phí Model Garden.
- [Artificial Analysis LLM Leaderboard](https://artificialanalysis.ai/) - benchmark liên tục về độ trễ và throughput trên các provider.
- [The AI Journal - AWS Bedrock vs Azure OpenAI CTO Guide 2026](https://theaijournal.co/2026/03/aws-bedrock-vs-azure-openai/) - khung ra quyết định cho doanh nghiệp.
- [Finout - Bedrock vs Vertex vs Azure FinOps](https://www.finout.io/blog/bedrock-vs.-vertex-vs.-azure-cognitive-a-finops-comparison-for-ai-spend) - so sánh cơ chế attribution song song.
