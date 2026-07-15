# Bối Cảnh Coding Agent Tự Trị (2026)

> SWE-bench Verified đã tăng từ 4% lên 80.9% trong chưa đầy ba năm. Cùng một Claude Sonnet 4.5 nhưng đạt 43.2% trên SWE-agent v1 và 59.8% trên Cline autonomous, cho thấy scaffolding (bộ khung điều phối) xung quanh model giờ đây quan trọng không kém gì chính model. OpenHands (trước đây là OpenDevin) là nền tảng mã nguồn mở giấy phép MIT hoạt động tích cực nhất, với vòng lặp CodeAct thực thi trực tiếp các Python action trong sandbox thay vì dùng JSON tool call. Những con số nổi bật này che giấu một vấn đề về phương pháp luận: 161 trong số 500 task của SWE-bench Verified chỉ cần thay đổi 1 đến 2 dòng code, trong khi SWE-bench Pro (các task cần sửa từ 10 dòng trở lên) chỉ đạt 23 đến 59% với cùng các model hàng đầu.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, so sánh CodeAct với JSON tool-call)
**Điều kiện tiên quyết:** Phase 14 · 07 (Tool use), Phase 15 · 01 (Long-horizon agents)
**Thời gian:** ~45 phút

## Vấn Đề

"Coding agent nào tốt nhất" là câu hỏi sai. Câu hỏi đúng phải là: với một phân bố task giống với công việc của tôi, và scaffolding mà tôi sẽ chạy trong production, độ tin cậy end-to-end tôi nhận được là bao nhiêu?

Từ 2022 đến 2026, cả ngành đã nhận ra rằng scaffolding, tức lớp retrieval, planner, sandbox, vòng lặp edit-verify, định dạng feedback, là yếu tố chịu tải chính (load-bearing). Claude Sonnet 4.5 chạy trên SWE-agent v1 đạt 43.2% trên SWE-bench Verified; cùng model đó nhưng chạy trong scaffold tự trị của Cline đạt 59.8%. Chênh lệch 16.6 điểm phần trăm tuyệt đối, cùng một bộ trọng số. Base model chỉ là một thành phần; vòng lặp (loop) mới là sản phẩm.

Vấn đề đi kèm là việc benchmark đã bão hòa che giấu các sự thoái lui (regression). SWE-bench Verified gần như đã bão hòa, và phần đuôi các task dễ (161 trong 500 task chỉ cần ≤2 dòng) kéo điểm số cao lên. Chất lượng thực tế được đo tốt hơn trên các phân bố như SWE-bench Pro (thay đổi từ 10 dòng trở lên), nơi các model dẫn đầu vẫn chỉ đạt 23 đến 59%.

## Khái Niệm

### SWE-bench, tóm gọn trong một đoạn

SWE-bench (Jimenez và cộng sự) lấy các issue thật trên GitHub kèm patch chuẩn (ground-truth), rồi yêu cầu agent tạo ra một patch làm cho bộ test suite pass. SWE-bench Verified (OpenAI, 2024) là một tập con 500 task được con người tuyển chọn thủ công, đã loại bỏ các task mơ hồ hoặc bị lỗi. SWE-bench Pro là phiên bản kế nhiệm khó hơn, gồm các task cần thay đổi từ 10 dòng trở lên, nơi các agent hàng đầu hiện tại chỉ đạt 23 đến 59%.

### Đường cong 2022 → 2026 thực sự cho thấy điều gì

- **2022**: các model nghiên cứu đạt khoảng 4% trên SWE-bench thô.
- **2024**: GPT-4 kết hợp scaffolding kiểu Devin đạt khoảng 14%; SWE-agent đạt khoảng 12%.
- **2025**: Claude 3.5/3.7 Sonnet chạy trong Aider và SWE-agent vươn lên khoảng 40 đến 55%.
- **2026**: Claude Sonnet 4.5 và các đối thủ hàng đầu đạt 70 đến 80%+ trên SWE-bench Verified. Bảng xếp hạng của Epoch AI theo dõi liên tục các con số này.

Độ dốc của đường cong này đến từ ba nguồn cộng hưởng: base model tốt hơn, scaffolding tốt hơn (CodeAct, reflection, vòng lặp verifier), và benchmark tốt hơn (Verified loại bỏ nhiễu).

### CodeAct so với JSON tool call

OpenHands (All-Hands-AI, arXiv:2407.16741, trước đây là OpenDevin) đặt cược vào một lựa chọn kiến trúc cụ thể: thay vì model phát ra JSON tool call để host giải mã rồi thực thi, model phát ra mã Python và một kernel kiểu Jupyter chạy nó trong sandbox. Agent có thể lặp qua nhiều file, xâu chuỗi các tool, và tự bắt exception của chính nó trong một action duy nhất.

Sự đánh đổi:

- **JSON tool call**: mỗi action là một lượt (turn) riêng; dễ audit; khả năng kết hợp (compositionality) hạn chế; an toàn theo mặc định vì mỗi lệnh gọi đều đi qua một validator tường minh.
- **CodeAct**: một action có thể là cả một chương trình; có khả năng kết hợp cao; đòi hỏi sandbox được gia cố (OpenHands dùng cách ly Docker); các kiểu lỗi bao gồm bất cứ điều gì mà runtime của sandbox cho phép.

Cả hai kiến trúc đều đang được dùng trong production. CodeAct chiếm ưu thế trong các nền tảng mã nguồn mở (OpenHands, smolagents). JSON tool call vẫn chiếm ưu thế trong các dịch vụ được quản lý (Anthropic Managed Agents, OpenAI Assistants), nơi nhà cung cấp kiểm soát bộ thực thi (executor).

### Các scaffold trong bối cảnh 2026

| Scaffold | Giấy phép | Mô hình thực thi | Đặc điểm nổi bật |
|---|---|---|---|
| OpenHands (OpenDevin) | MIT | CodeAct trong Docker | Nền tảng mã nguồn mở hoạt động tích cực nhất; có thể replay lại event-stream |
| SWE-agent | MIT | Agent-Computer Interface (ACI) | Scaffold SWE-bench end-to-end đầu tiên |
| Aider | Apache-2 | edit-via-diff trong repo cục bộ | Scaffold tối giản, độ ổn định chống thoái lui cao |
| Cline | Apache-2 | Agent VS Code với chính sách tool | Scaffold mã nguồn mở đạt điểm cao nhất trên Sonnet 4.5 |
| Devin (Cognition) | Độc quyền | VM được quản lý + planner | Danh mục sản phẩm "AI software engineer" đầu tiên |
| Claude Code | Độc quyền | Chế độ phân quyền + routine | Lesson 10 trình bày chi tiết vòng lặp agent |

### Vì sao scaffolding lại quan trọng đến vậy

Một lượt chạy coding là một quỹ đạo dài hạn (long-horizon trajectory) (xem Lesson 1). Độ tin cậy được cộng dồn qua từng bước. Có ba chỗ mà scaffolding mang lại điểm số:

1. **Retrieval**: tìm đúng file để đọc là điểm nghẽn thầm lặng. ACI của SWE-agent, file-index của OpenHands, và repo-map của Aider đều nhắm vào vấn đề này.
2. **Vòng lặp verifier**: chạy test, đọc stack trace, rồi thử lại là một khoản chênh lệch hơn 10 điểm trên SWE-bench.
3. **Ngăn chặn lỗi lan rộng (failure containment)**: một sandbox có thể rollback khi gặp lỗi sẽ ngăn thiệt hại cộng dồn. Cùng một model nhưng có và không có vòng lặp verifier trông như hai sản phẩm khác nhau.

### Sự bão hòa của benchmark và phân bố thực tế

Cả tác giả của OpenHands lẫn Epoch AI đều chỉ ra rằng SWE-bench Verified có một phần đuôi dễ: 161 trong số 500 task chỉ cần thay đổi 1 đến 2 dòng. Điểm số cao một phần được đẩy lên bởi phần đuôi này. SWE-bench Pro giới hạn chỉ ở các thay đổi từ 10 dòng trở lên, và cho ra điểm số trong khoảng 23 đến 59% ngay cả với các hệ thống hàng đầu. Phân bố trong production của bạn gần như chắc chắn gần với Pro hơn là với Verified.

Hàm ý cho việc chọn agent: hãy chạy thử trên một tập con giống Pro lấy từ chính backlog bug của bạn. Điểm số quan trọng là điểm số trên các task đại diện cho những gì bạn thực sự ship.

## Thực Hành

`code/main.py` so sánh hai scaffold agent mẫu trên một phân bố mini-task cố định:

1. Một scaffold **JSON tool-call**, thực hiện một action mỗi lượt.
2. Một scaffold **CodeAct**, có thể phát ra một đoạn Python nhỏ cho mỗi action.

Cả hai đều dùng một "model" giả lập (stub, theo quy tắc tất định) để việc so sánh chỉ tách riêng yếu tố scaffold khỏi chất lượng model. Kết quả cho thấy scaffold CodeAct giải được nhiều task hơn trong ít lượt hơn, đổi lại là bán kính ảnh hưởng (blast radius) lớn hơn cho mỗi action.

## Vận Dụng

`outputs/skill-scaffold-audit.md` giúp bạn kiểm tra (audit) một scaffold coding-agent được đề xuất trước khi áp dụng: chất lượng retrieval, sự hiện diện của verifier, mức độ cách ly của sandbox, và độ khớp giữa benchmark với phân bố thực tế.

## Bài Tập

1. Chạy `code/main.py`. Mỗi scaffold cần bao nhiêu lượt trên cùng một tập task? Bán kính ảnh hưởng cho mỗi action của từng scaffold là bao nhiêu?

2. Đọc bài báo OpenHands (arXiv:2407.16741). Bài báo lập luận rằng CodeAct vượt trội hơn JSON tool call trên các task phức tạp. Hãy xác định một kiểu lỗi mà bài báo thừa nhận, và viết một câu về khi nào kiểu lỗi đó sẽ chiếm ưu thế trong production.

3. Chọn một task từ backlog bug của bạn cần thay đổi từ 10 dòng trở lên trên hai file. Ước lượng xác suất thành công end-to-end của một model hàng đầu khi dùng (a) JSON tool call và (b) CodeAct. Giải thích vì sao có sự chênh lệch đó.

4. SWE-bench Verified có 161 task chỉ trong một file, thay đổi 1 đến 2 dòng. Hãy xây dựng một điểm số loại trừ các task này. Bảng xếp hạng sẽ xáo trộn như thế nào?

5. Đọc bài "Introducing SWE-bench Verified" (OpenAI). Giải thích phương pháp cụ thể được dùng để loại bỏ các task mơ hồ, và nêu tên một loại task mà quá trình tuyển chọn này có thể bỏ sót.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|---|---|---|
| SWE-bench | "Benchmark coding" | Các issue GitHub thật kèm patch chuẩn và bộ test suite |
| SWE-bench Verified | "Tập con đã làm sạch" | 500 task được con người tuyển chọn, vẫn còn phần đuôi dễ |
| SWE-bench Pro | "Tập con khó hơn" | Thay đổi từ 10 dòng trở lên; các model hàng đầu chỉ đạt 23 đến 59% |
| CodeAct | "Code như một action" | Agent phát ra mã Python; kernel kiểu Jupyter thực thi trong sandbox |
| JSON tool call | "Function calling" | Mỗi action là một payload JSON có cấu trúc, được kiểm định trước khi thực thi |
| Scaffold | "Framework của agent" | Retrieval + planner + executor + vòng lặp verifier bao quanh base model |
| ACI (Agent-Computer Interface) | "Định dạng của SWE-agent" | Bộ lệnh được thiết kế cho tính tiện dụng (ergonomics) của LLM, không phải cho shell của con người |
| Vòng lặp verifier | "Test rồi thử lại" | Chạy test, đọc kết quả đầu ra, chỉnh sửa patch; cải thiện độ tin cậy lớn nhất không đến từ model |

## Đọc Thêm

- [Jimenez và cộng sự, SWE-bench](https://www.swebench.com/), benchmark gốc và phương pháp luận.
- [OpenAI, Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/), cách tập con được tuyển chọn xây dựng.
- [Wang và cộng sự, OpenHands: An Open Platform for AI Software Developers](https://arxiv.org/abs/2407.16741), kiến trúc CodeAct và thiết kế event-stream.
- [Epoch AI, Bảng xếp hạng SWE-bench](https://epoch.ai/benchmarks), điểm số được theo dõi liên tục.
- [Anthropic, Measuring agent autonomy](https://www.anthropic.com/research/measuring-agent-autonomy), khung tư duy về độ tin cậy của coding agent dài hạn.
