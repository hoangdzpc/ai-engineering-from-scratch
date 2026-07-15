# AI Scientist v2, Nghiên cứu Tự động ở Cấp độ Workshop

> AI Scientist v2 của Sakana (Yamada et al., arXiv:2504.08066) chạy toàn bộ vòng lặp nghiên cứu: đặt giả thuyết, viết code, chạy thí nghiệm, tạo hình vẽ, viết bài báo, nộp bài. Đây là hệ thống đầu tiên có một bài báo do nó tạo ra vượt qua peer review tại một workshop của ICLR 2025. Đánh giá độc lập (Beel et al.) phát hiện 42% thí nghiệm thất bại do lỗi code, và bước rà soát tài liệu (literature review) thường xuyên gán nhãn "mới" cho những khái niệm vốn đã được thiết lập từ trước. Chính tài liệu của Sakana cũng cảnh báo rằng codebase này thực thi code do LLM viết ra và khuyến nghị cô lập bằng Docker. Cả hai mặt của bức tranh này đều là trọng tâm của bài học.

**Loại:** Học (Learn)
**Ngôn ngữ:** Python (thư viện chuẩn, mô hình máy trạng thái mô phỏng vòng lặp nghiên cứu)
**Kiến thức nền:** Phase 15 · 03 (AlphaEvolve), Phase 15 · 04 (DGM)
**Thời lượng:** ~60 phút

## Vấn đề

Nghiên cứu là một tác vụ mở (open-ended). Không giống như tìm kiếm thuật toán của AlphaEvolve hay tự chỉnh sửa có giới hạn bởi benchmark của DGM, kết quả nghiên cứu không có một tiêu chí đúng/sai mà máy có thể kiểm tra được. Một bài báo được đánh giá bởi reviewer, không phải bởi unit test. Điều đó khiến vòng lặp này khó khép kín hơn, và cũng có giá trị hơn nếu khép kín được, vì nghiên cứu chính là nơi tiến bộ tích lũy dồn lại.

AI Scientist v1 (Sakana, 2024) khép kín vòng lặp bằng cách xuất phát từ các template do con người viết sẵn. LLM chỉ điền các thí nghiệm vào trong một khung cố định. AI Scientist v2 (Yamada et al., 2025) bỏ yêu cầu template bằng cách dùng agentic tree search kết hợp với vòng lặp phản biện của một mô hình vision-language (VLM). Hệ thống tự sinh ý tưởng, triển khai thí nghiệm, tạo hình vẽ, viết bài báo, và lặp lại dựa trên phản hồi của reviewer.

Kết quả peer review: một bài báo do v2 tạo ra đã được chấp nhận tại một workshop của ICLR 2025 (có công bố rõ nguồn gốc). Kết quả đánh giá độc lập: hệ thống này còn lâu mới đáng tin cậy. Cả hai điều đều đúng.

## Khái niệm

### Kiến trúc

1. **Sinh ý tưởng.** LLM đề xuất ý tưởng nghiên cứu dựa trên một chủ đề và tài liệu đã có. v1 dùng template; v2 dùng agentic search trên không gian giả thuyết.
2. **Kiểm tra tính mới (novelty check).** Một bước rà soát tài liệu (literature retrieval) kiểm tra xem ý tưởng đã được công bố hay chưa. Đây chính là bước mà đánh giá của Beel et al. phát hiện tình trạng gán nhãn sai, các phương pháp đã được thiết lập từ trước thường xuyên bị phân loại nhầm là mới.
3. **Lập kế hoạch thí nghiệm.** Agent phác thảo giao thức thí nghiệm và viết code.
4. **Thực thi.** Code chạy trong sandbox. Các lỗi được đưa ngược lại vòng lặp thử lại (retry). Theo số liệu đo được của Beel et al., 42% thí nghiệm thất bại do lỗi code ở bước này.
5. **Tạo hình vẽ.** Một mô hình vision-language đọc các hình vẽ được tạo ra và viết lại chúng cho rõ ràng hơn. Đây là bổ sung kỹ thuật then chốt của v2.
6. **Viết bài.** LLM soạn thảo bài báo, lặp lại cùng một reviewer nội bộ.
7. **Tùy chọn: nộp bài.** Bài báo được nộp cho một venue (hội nghị/workshop).

### Ý nghĩa của việc được chấp nhận tại workshop

Một bài báo do v2 tạo ra đã vượt qua peer review tại một workshop của ICLR 2025. Các tác giả đã công bố rõ nguồn gốc bài báo cho program committee. Việc được chấp nhận là một điểm dữ liệu, không phải giấy phép để tuyên bố hệ thống "biết làm nghiên cứu".

Bối cảnh quan trọng cần lưu ý: bài báo workshop có ngưỡng chấp nhận thấp hơn nhiều so với bài báo hội nghị chính (main-conference). Peer review vốn có nhiễu; chỉ một phần nhỏ số bài nộp được chấp nhận vào bất kỳ ngày nào. Một lần thành công là bằng chứng khái niệm (proof of concept), không phải khẳng định về độ tin cậy. Bài báo trên Nature năm 2026 ghi lại toàn bộ vòng lặp end-to-end và bản thân nó cũng do các nhà nghiên cứu con người đồng tác giả; đây không phải là trường hợp "hệ thống tự viết một bài báo Nature".

### Những gì đánh giá độc lập phát hiện

Beel et al. (arXiv:2502.14297) đã thực hiện một đánh giá độc lập từ bên ngoài. Các phát hiện chính:

- **Thất bại thí nghiệm.** 42% thí nghiệm thất bại do lỗi code (import sai, sai lệch shape, biến chưa được định nghĩa). Vòng lặp retry bắt được một số lỗi, không phải tất cả.
- **Gán nhãn "mới" sai.** Bước rà soát tài liệu (literature retrieval) thường xuyên gắn cờ những khái niệm đã được thiết lập từ trước là mới. Đây là dạng tương đương của hallucination trong lĩnh vực nghiên cứu.
- **Khoảng cách chất lượng trình bày.** Phần phản biện hình vẽ bằng vision-language tạo ra hình ảnh chất lượng xuất bản, che giấu những điểm yếu thực chất trong thí nghiệm.

Phát hiện cuối cùng mới là điều quan trọng nhất đối với phase này. Một hệ thống tạo ra kết quả đầu ra thuyết phục mà không thực sự làm nghiên cứu thuyết phục thì nguy hiểm hơn, chứ không an toàn hơn, so với một hệ thống thất bại một cách rõ ràng. Việc đánh giá phải chạm đến các khẳng định cốt lõi, không dừng lại ở hình vẽ.

### Mối lo về sandbox escape

README của chính repository Sakana cảnh báo:

> Due to the nature of this software, which executes LLM-generated code, we cannot guarantee safety. There are risks of dangerous packages, uncontrolled web access, and spawning of unintended processes. Use at your own risk and consider Docker isolation.

Đây chính là hình dạng vận hành của tính tự động trong một lĩnh vực chưa được xác thực. LLM viết code; code chạy; code có thể làm bất cứ điều gì mà process được phép làm. Nếu không có một sandbox giới hạn cứng về filesystem, mạng, và các thao tác process, bất kỳ agent nghiên cứu tự định hướng nào cũng có thể lấy trộm dữ liệu (exfiltrate), tiêu tốn compute, hoặc tự viết lại chính nó.

Câu chuyện sandbox của AlphaEvolve dễ dàng hơn vì evaluator của nó rất chặt chẽ. Vòng lặp của AI Scientist v2 chạy code mở với mục tiêu mở. Đó là lý do nó cần cách ly mạnh hơn (Docker là mức tối thiểu; seccomp / gVisor là lựa chọn ưu tiên) và cần con người rà soát thủ công mọi kết quả nộp trước khi nó rời khỏi hệ thống.

### Vị trí của v2 trong bức tranh frontier

| Hệ thống | Mục tiêu | Loại đầu ra | Evaluator | Thất bại đã biết |
|---|---|---|---|---|
| AlphaEvolve | thuật toán | code | unit test + benchmark | bị giới hạn bởi độ chặt chẽ của evaluator |
| DGM | agent scaffolding | code | SWE-bench | reward hacking |
| AI Scientist v2 | bài báo nghiên cứu | text + code + hình vẽ | peer review (yếu) | thí nghiệm thất bại, gán nhãn sai, đánh bóng che giấu điểm yếu |

v2 có evaluator tự động yếu nhất trong ba hệ thống, bề mặt đầu ra rộng nhất, và con đường ngắn nhất đến các artifact công khai. Các biện pháp kiểm soát vận hành (sandbox, rà soát, công bố nguồn gốc) đang gánh phần lớn công việc đảm bảo an toàn.

## Thực hành

`code/main.py` mô phỏng vòng lặp v2 dưới dạng máy trạng thái: idea, kiểm tra tính mới, thí nghiệm, hình vẽ, viết bài, review, chấp nhận hoặc lặp lại. Mỗi trạng thái có một xác suất thất bại có thể cấu hình, lấy từ các phát hiện của Beel et al. Chạy bộ mô phỏng N vòng lặp và đếm:

- Bao nhiêu ý tưởng đi đến được bước nộp bài.
- Bao nhiêu bài nộp có một lỗi thí nghiệm nghiêm trọng mà bài báo đã được đánh bóng che giấu đi.
- Ngân sách retry đánh đổi giữa chất lượng và sản lượng (yield) như thế nào.

## Triển khai

`outputs/skill-ai-scientist-sandbox-review.md` là một checklist rà soát hai cổng (two-gate) dành cho bất kỳ thứ gì được tạo ra bởi một agent vòng lặp nghiên cứu trước khi nó rời khỏi sandbox.

## Bài tập

1. Chạy `code/main.py` với tham số mặc định. Bao nhiêu phần trăm số lần chạy vòng lặp tạo ra một bài báo "sạch"? Bao nhiêu phần trăm tạo ra một bài báo có lỗi thí nghiệm mà phần phản biện hình vẽ đã đánh bóng che đi?

2. Giá trị mặc định đã dùng con số 42% / 25% của Beel et al. Chạy lại với `--experiment-failure 0.20 --novelty-mislabel 0.10`, rồi sau đó với `--experiment-failure 0.60 --novelty-mislabel 0.40`. Tỷ lệ bài báo đánh bóng nhưng có lỗi (polished-but-flawed) thay đổi ra sao giữa hai lần chạy?

3. Đọc phần README của repo AI Scientist v2 của Sakana về yêu cầu sandbox. Nêu tên hai giới hạn bổ sung (ngoài Docker) mà bạn sẽ áp dụng cho một lần chạy tự động kéo dài nhiều ngày.

4. Đọc phần 4 của Beel et al. về khoảng cách chất lượng trình bày. Thiết kế một evaluator bổ sung để bắt được những bài báo trông đánh bóng nhưng có lỗi thí nghiệm thực chất.

5. Đề xuất một quy trình rà soát của con người (human-review protocol) cho kết quả đầu ra của research agent, có khả năng mở rộng tốt hơn cách "một tiến sĩ đọc từng bài báo một". Xác định điểm nghẽn (bottleneck) và thiết kế xoay quanh nó.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|---|---|---|
| AI Scientist v1 | "research agent theo template của Sakana" | Điền thí nghiệm vào một khung cố định |
| AI Scientist v2 | "research agent không cần template" | Agentic tree search kết hợp phản biện hình vẽ bằng VLM |
| Agentic tree search | "research agent phân nhánh" | Mở rộng song song nhiều kế hoạch thí nghiệm; cắt tỉa (prune) dựa trên critic nội bộ |
| Vision-language critique | "VLM đánh bóng hình vẽ" | Mô hình đa phương thức đọc hình vẽ và viết lại cho rõ ràng hơn |
| Literature retrieval | "Kiểm tra tính mới" | Tra cứu công trình trước đó để xác nhận tính mới của ý tưởng, đã được ghi nhận là gán nhãn sai |
| Polish masking | "Bài báo đẹp, nghiên cứu hỏng" | Chất lượng trình bày vượt quá chất lượng thí nghiệm; che giấu điểm yếu |
| Sandbox escape | "Code của LLM thoát ra ngoài" | Code do agent thực thi làm những việc mà người thiết kế vòng lặp không hề chủ ý |

## Đọc thêm

- [Yamada et al. (2025). The AI Scientist-v2](https://arxiv.org/abs/2504.08066), bài báo gốc.
- [Sakana blog on the Nature 2026 publication](https://sakana.ai/ai-scientist-nature/), bài tóm tắt của nhà cung cấp kèm bối cảnh peer review.
- [Beel et al. (2025). Independent evaluation of The AI Scientist](https://arxiv.org/abs/2502.14297), số liệu đánh giá độc lập từ bên ngoài.
- [Sakana AI Scientist v1 paper](https://arxiv.org/abs/2408.06292), phiên bản tiền nhiệm dùng template.
- [Anthropic, Measuring AI agent autonomy](https://www.anthropic.com/research/measuring-agent-autonomy), khung nhìn rộng hơn về các research agent mở.
