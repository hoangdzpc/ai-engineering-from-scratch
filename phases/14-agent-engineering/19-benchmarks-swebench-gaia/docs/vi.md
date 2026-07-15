# Benchmark: SWE-bench, GAIA, AgentBench

> Ba benchmark làm điểm neo cho việc đánh giá agent năm 2026. SWE-bench kiểm tra khả năng vá code (code patching). GAIA kiểm tra khả năng sử dụng tool tổng quát (generalist tool use). AgentBench kiểm tra khả năng suy luận đa môi trường (multi-environment reasoning). Cần nắm rõ thành phần của chúng, câu chuyện về nhiễm dữ liệu (contamination), và những gì chúng không đo lường được.

**Loại:** Học (Learn)
**Ngôn ngữ:** Python (thư viện chuẩn)
**Kiến thức cần có trước:** Phase 14 · 06 (Tool Use)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Nêu tên bộ kiểm thử (test harness) của SWE-bench (FAIL_TO_PASS) và giải thích vì sao nó dùng unit test làm điều kiện chặn (gate).
- Giải thích vì sao SWE-bench Verified (của OpenAI, 500 task) ra đời và nó loại bỏ những gì.
- Mô tả thiết kế của GAIA: đơn giản với con người, khó với AI; ba mức độ khó.
- Nêu tên tám môi trường của AgentBench và điểm nghẽn chính đối với các LLM mã nguồn mở.
- Tóm tắt phát hiện về nhiễm dữ liệu của SWE-bench+ và các hệ quả của nó.

## Vấn đề

Bảng xếp hạng (leaderboard) cho bạn biết model nào thắng trên một benchmark. Nhưng chúng không cho bạn biết:

- Benchmark đó có bị nhiễm dữ liệu hay không (lời giải đã nằm trong dữ liệu huấn luyện, rò rỉ dữ liệu test).
- Benchmark đó có đo đúng thứ bạn quan tâm hay không (code, hay browsing, hay khả năng tổng quát).
- Bộ đánh giá (evaluator) có đáng tin cậy hay không (so khớp AST, kiểm tra trạng thái, hay con người review).

Hãy nắm rõ ba benchmark neo chốt này cùng các kiểu thất bại (failure mode) của chúng trước khi trích dẫn một con số nào đó.

## Khái niệm

### SWE-bench (Jimenez và cộng sự, ICLR 2024 oral)

- 2.294 issue thật lấy từ GitHub, thuộc 12 repo Python phổ biến.
- Agent nhận được: codebase tại commit trước khi sửa lỗi + mô tả issue bằng ngôn ngữ tự nhiên.
- Agent tạo ra: một patch.
- Bộ đánh giá: áp dụng patch, chạy bộ test suite của repo. Patch phải khiến các test FAIL_TO_PASS chuyển từ fail sang pass (trước đó fail, giờ pass) mà không làm hỏng các test PASS_TO_PASS.

SWE-agent (Yang và cộng sự, 2024) đạt 12,5% khi ra mắt nhờ tập trung vào giao diện tương tác agent-máy tính (agent-computer interface: các lệnh sửa file, cú pháp tìm kiếm mà model hiểu được).

### SWE-bench Verified

Của OpenAI, tháng 8/2024. Một tập con 500 task được con người tuyển chọn thủ công. Loại bỏ các issue mơ hồ, các test không đáng tin cậy, và các task mà hướng sửa lỗi không rõ ràng. Đây là benchmark chính để trả lời câu hỏi "agent của bạn có thực sự ship được patch đúng hay không?"

### Nhiễm dữ liệu (Contamination)

- Hơn 94% các issue của SWE-bench có thời điểm sớm hơn mốc cutoff dữ liệu huấn luyện của phần lớn model.
- **SWE-bench+** phát hiện 32,67% các patch thành công có lời giải bị rò rỉ ngay trong nội dung issue (model nhìn thấy cách sửa lỗi ngay trong phần mô tả), và 31,08% bị nghi ngờ do độ phủ test (test coverage) quá yếu.
- Verified sạch hơn nhưng không hoàn toàn không bị nhiễm dữ liệu.

Hệ quả thực tế: một model đạt 50% trên SWE-bench có thể chỉ đạt 35% trên SWE-bench+. Luôn báo cáo cả hai con số nếu bạn công bố kết quả SWE-bench.

### GAIA (Mialon và cộng sự, tháng 11/2023)

- 466 câu hỏi; 300 câu được giữ lại cho bảng xếp hạng riêng tư (private leaderboard) tại huggingface.co/gaia-benchmark.
- Triết lý thiết kế: "về mặt khái niệm thì đơn giản với con người (92%) nhưng khó với AI (GPT-4 kèm plugin: 15%)."
- Kiểm tra khả năng suy luận, đa phương thức (multi-modality), duyệt web, và sử dụng tool.
- Ba mức độ khó; Level 3 đòi hỏi chuỗi sử dụng tool dài trải qua nhiều phương thức (modality).

GAIA là thứ bạn chạy để đo "năng lực tổng quát" (generalist capability). Đừng nhầm lẫn nó với các benchmark chuyên về code.

### AgentBench (Liu và cộng sự, ICLR 2024)

- 8 môi trường trải khắp các mảng: code (Bash, DB, KG), game (Alfworld, LTP), web (WebShop, Mind2Web), và sinh nội dung mở (open-ended generation).
- Nhiều lượt (multi-turn), khoảng 4 nghìn đến 13 nghìn lượt cho mỗi split.
- Phát hiện chính: khả năng suy luận dài hạn (long-term reasoning), ra quyết định, và tuân theo chỉ dẫn (instruction following) chính là các điểm nghẽn khiến LLM mã nguồn mở (OSS) chưa bắt kịp các model thương mại.

### Những gì các benchmark này không đo lường được

- Chi phí vận hành thực tế (số token, thời gian thực thi).
- Hành vi an toàn trong điều kiện đối kháng (adversarial conditions).
- Hiệu năng trên chính domain của bạn (hãy dùng bộ eval riêng, xem Bài học 30).
- Các thất bại ở phần đuôi phân phối (tail failure) - benchmark chỉ tính trung bình, trong khi người vận hành production quan tâm đến 1% trường hợp tệ nhất.

### Những sai lầm thường gặp khi benchmark

- **Ám ảnh với một con số duy nhất.** SWE-bench 50% cho bạn biết ít thông tin hơn nhiều so với phân phối P50/P75/P95 của chi phí cộng số bước thực hiện.
- **Trích dẫn dữ liệu bị nhiễm.** Báo cáo kết quả SWE-bench mà không nhắc đến Verified hay SWE-bench+ là gây hiểu lầm.
- **Biến benchmark thành mục tiêu phát triển.** Việc tối ưu hóa để đạt điểm cao trên benchmark sẽ đi lệch khỏi tính hữu dụng thực tế trong production.

## Thực hành xây dựng

`code/main.py` triển khai một bộ kiểm thử (harness) mô phỏng kiểu SWE-bench thu nhỏ:

- Các task sửa lỗi (bug-fix) tổng hợp (3 task).
- Một "agent" được lập trình sẵn (scripted) để đề xuất patch.
- Một trình chạy test kiểm tra FAIL_TO_PASS (lỗi giờ đã được sửa) và PASS_TO_PASS (không có gì bị hỏng).
- Một bộ phân loại độ khó kiểu GAIA dựa trên độ sâu phân rã câu hỏi (question decomposition depth).

Chạy nó:

```
python3 code/main.py
```

Kết quả đầu ra hiển thị tỷ lệ giải quyết thành công (resolution rate) theo từng task và theo từng mức độ khó, giúp cụ thể hóa các quy tắc của bộ đánh giá.

## Áp dụng

- **SWE-bench Verified** dành cho agent viết code. Luôn báo cáo điểm số Verified.
- **GAIA** dành cho agent tổng quát. Sử dụng split bảng xếp hạng riêng tư.
- **AgentBench** để so sánh đa môi trường.
- **Bộ eval tùy chỉnh** (Bài học 30) cho đúng hình dạng thực tế của sản phẩm bạn.

## Đưa vào sản phẩm

`outputs/skill-benchmark-harness.md` xây dựng một bộ kiểm thử kiểu SWE-bench cho bất kỳ cặp codebase-task nào, với điều kiện chặn FAIL_TO_PASS / PASS_TO_PASS.

## Bài tập

1. Chuyển bộ kiểm thử thu nhỏ này để chạy trên một repo thật (chọn một trong các repo của bạn). Viết 3 test FAIL_TO_PASS cho các lỗi đã biết.
2. Thêm một chỉ số đếm số bước (step-count metric). Trên 3 task của bạn, mỗi lần giải quyết thành công cần trung bình bao nhiêu bước agent?
3. Đọc paper về SWE-bench+. Triển khai một cơ chế kiểm tra rò rỉ lời giải (solution-leakage check) (so khớp mẫu giữa nội dung issue và diff).
4. Tải một câu hỏi GAIA từ split công khai. Vẽ lại quy trình mà một agent cỡ GPT-4 sẽ thực hiện. Nó cần những tool nào?
5. Đọc phần phân tích chi tiết theo từng môi trường của AgentBench. Môi trường nào phản ánh đúng bề mặt sản phẩm của bạn? "SOTA" (state of the art) ở môi trường đó trông như thế nào?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| SWE-bench | "Benchmark cho agent viết code" | 2.294 issue GitHub; patch phải khiến test chuyển từ FAIL_TO_PASS |
| SWE-bench Verified | "SWE-bench đã được làm sạch" | 500 task được con người tuyển chọn, bởi OpenAI |
| FAIL_TO_PASS | "Điều kiện chặn để xác nhận đã sửa lỗi" | Các test trước đó fail, phải pass sau khi có patch |
| PASS_TO_PASS | "Điều kiện chặn chống hồi quy" | Các test đã pass trước đó và phải tiếp tục pass |
| GAIA | "Benchmark tổng quát" | 466 câu hỏi dễ với người, khó với AI, cần nhiều tool |
| AgentBench | "Benchmark đa môi trường" | 8 môi trường; nhiều lượt, tầm nhìn xa (long-horizon) |
| Contamination (nhiễm dữ liệu) | "Rò rỉ tập huấn luyện" | Các task của benchmark đã xuất hiện trong dữ liệu huấn luyện model |
| SWE-bench+ | "Kiểm toán mức độ nhiễm dữ liệu" | Phát hiện 32,67% patch thành công của SWE-bench bị rò rỉ lời giải |

## Đọc thêm

- [Jimenez và cộng sự, SWE-bench (arXiv:2310.06770)](https://arxiv.org/abs/2310.06770) - benchmark gốc
- [OpenAI, SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) - tập con đã được tuyển chọn
- [Mialon và cộng sự, GAIA (arXiv:2311.12983)](https://arxiv.org/abs/2311.12983) - benchmark tổng quát
- [Liu và cộng sự, AgentBench (arXiv:2308.03688)](https://arxiv.org/abs/2308.03688) - bộ công cụ đa môi trường
