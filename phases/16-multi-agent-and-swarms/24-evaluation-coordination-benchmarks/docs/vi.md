# Evaluation and Coordination Benchmarks (Đánh giá và các Benchmark điều phối)

> Năm benchmark trong giai đoạn 2025-2026 bao phủ không gian đánh giá multi-agent. **MultiAgentBench / MARBLE** (ACL 2025, arXiv:2503.01935) đánh giá các topology star/chain/tree/graph bằng các KPI theo milestone; **graph là lựa chọn tốt nhất cho nghiên cứu**, cognitive planning giúp tăng thêm khoảng 3% tỷ lệ đạt milestone. **COMMA** đánh giá phối hợp thông tin bất đối xứng đa phương thức (multimodal asymmetric-information coordination); các model tiên tiến nhất kể cả GPT-4o vẫn chật vật để vượt qua baseline ngẫu nhiên. **MedAgentBoard** (arXiv:2505.12371) bao phủ bốn nhóm tác vụ y tế và thường cho thấy multi-agent không vượt trội hơn single-LLM. **AgentArch** (arXiv:2509.10769) benchmark các kiến trúc agent doanh nghiệp kết hợp tool-use + memory + orchestration. **SWE-bench Pro** ([arXiv:2509.16941](https://arxiv.org/abs/2509.16941)) có 1865 bài toán trải trên 41 repo, bao gồm business app, dịch vụ B2B, và công cụ cho developer; các model tiên tiến chỉ đạt khoảng 23% trên Pro so với hơn 70% trên Verified, một hồi chuông cảnh tỉnh về vấn đề contamination (dữ liệu benchmark lọt vào tập huấn luyện). Claude Opus 4.7 (tháng 4/2026) được báo cáo đạt **64.3%** trên Pro với sự phối hợp agent-teams tường minh (chưa có nguồn chính thức nào từ Anthropic công bố, nên xem đây là thông tin sơ bộ); Verdent (agent scaffold) đạt **76.1% pass@1** trên Verified ([báo cáo kỹ thuật Verdent](https://www.verdent.ai/blog/swe-bench-verified-technical-report)). **AAAI 2026 Bridge Program WMAC** (https://multiagents.org/2026/) là điểm hội tụ của cộng đồng năm 2026. Bài học này xây dựng trên các metric của MARBLE, chạy một sweep so sánh topology với metric, và chốt lại nguyên tắc "chỉ vượt qua SWE-bench Verified không phải là bằng chứng của khả năng tổng quát hóa."

**Loại:** Học (Learn)
**Ngôn ngữ:** Python (thư viện chuẩn)
**Kiến thức cần có trước:** Phase 16 · 15 (Voting and Debate Topology), Phase 16 · 23 (Failure Modes)
**Thời gian:** ~75 phút

## Vấn đề

Khi một bài báo tuyên bố "hệ thống multi-agent của chúng tôi tốt hơn," câu hỏi đặt ra là: tốt hơn cái gì, đo trên tác vụ nào, đo bằng cách nào? Giai đoạn 2023-2024 của việc đánh giá multi-agent là một mớ hỗn loạn, ai cũng tự chọn metric riêng, baseline riêng, và bộ tác vụ riêng của mình. Các benchmark giai đoạn 2025-2026 đã áp đặt một cấu trúc chung.

Không có benchmark chung, bạn không thể so sánh hai hệ thống multi-agent một cách có ý nghĩa. Tệ hơn, nếu không có benchmark hold-out (dữ liệu giữ lại không dùng để train), các model tiên tiến nhất có thể bị contamination (nhiễm dữ liệu). SWE-bench Verified đã bị contamination một phần trong corpus huấn luyện vào giữa năm 2025; điểm số của các model tiên tiến bị thổi phồng; Pro được thiết kế ra như một phép thử thực tế không bị nhiễm (uncontaminated).

Bài học này liệt kê năm benchmark kinh điển của năm 2026, chỉ ra mỗi benchmark đo cái gì, và dạy bạn cách đọc các tuyên bố về benchmark với con mắt hoài nghi.

## Khái niệm

### MultiAgentBench (MARBLE), ACL 2025

arXiv:2503.01935. Đánh giá bốn topology điều phối (star, chain, tree, graph) trên các tác vụ nghiên cứu, coding, và lập kế hoạch. Các KPI dựa trên milestone theo dõi tiến độ từng phần thay vì chỉ xét thành công cuối cùng.

Các kết quả đo được:

- Topology **Graph** tốt nhất cho các kịch bản nghiên cứu; hỗ trợ phản biện any-to-any (mọi agent phản biện mọi agent khác).
- **Chain** tốt nhất cho coding kiểu tinh chỉnh từng bước (stepwise-refinement).
- **Star** tốt nhất cho việc tổng hợp thông tin thực tế nhanh (fast-factual consolidation).
- **Chi phí điều phối (coordination tax)** xuất hiện khi vượt quá khoảng 4 agent trên graph.
- **Cognitive planning** giúp tăng thêm khoảng 3% tỷ lệ đạt milestone trên tất cả các topology.

Dùng khi nào: khi bạn muốn so sánh các topology điều phối một cách công bằng (apples-to-apples). Repo MARBLE (https://github.com/ulab-uiuc/MARBLE) cung cấp bộ evaluator.

### COMMA, phối hợp thông tin bất đối xứng đa phương thức

Bao phủ các tác vụ mà agent có các modality quan sát khác nhau và phải phối hợp mà không chia sẻ đầy đủ thông tin. Kết quả được báo cáo khá khó chịu: các model tiên tiến kể cả GPT-4o đều chật vật để vượt qua **baseline ngẫu nhiên** trong việc cộng tác agent-agent trên COMMA. Tín hiệu ở đây là các modality multi-agent chưa được huấn luyện và đánh giá đầy đủ, LLM xử lý hợp tác đơn phương thức khá ổn nhưng phối hợp đa phương thức thì sụp đổ.

Dùng khi nào: khi hệ thống của bạn có phối hợp đa phương thức hoặc thông tin bất đối xứng. Kết quả null (không có ý nghĩa thống kê) từ COMMA là một lời cảnh báo, hãy đo trước khi tuyên bố.

### MedAgentBoard, bài kiểm tra stress theo lĩnh vực

arXiv:2505.12371. Bốn nhóm tác vụ y tế: chẩn đoán, lập kế hoạch điều trị, tạo báo cáo, giao tiếp với bệnh nhân. So sánh multi-agent với single-LLM và với hệ thống rule-based truyền thống.

Phát hiện: multi-agent KHÔNG vượt trội hơn single-LLM ở hầu hết các nhóm tác vụ. Lợi thế của multi-agent khá hẹp, việc phân rã tác vụ (task decomposition) có ích khi các subtask tách biệt rõ ràng (chẩn đoán + điều trị); nó gây hại khi chi phí điều phối vượt quá lợi ích chuyên môn hóa (tạo báo cáo).

Dùng khi nào: khi lĩnh vực của bạn có baseline single-LLM rõ ràng. Nếu bài học của MedAgentBoard được tổng quát hóa, nhiều hệ thống multi-agent được đề xuất đang bị over-engineering (thiết kế quá phức tạp so với nhu cầu).

### AgentArch, các kiến trúc doanh nghiệp

arXiv:2509.10769. Bối cảnh doanh nghiệp với tool use, memory, và orchestration được xếp chồng lên nhau. Benchmark tách riêng đóng góp của từng lớp: thêm tool giúp ích bao nhiêu? Thêm memory? Thêm orchestration multi-agent?

Dùng khi nào: khi bạn đang thiết kế một stack agent doanh nghiệp và cần chứng minh giá trị của từng lớp. AgentArch giúp tránh việc mua các tính năng mà bạn không thể đo được giá trị của chúng.

### SWE-bench Pro, phép thử thực tế

arXiv:2509.16941. 1865 bài toán trải trên 41 repository, bao gồm business app, dịch vụ B2B, và công cụ cho developer. Được thiết kế để **không bị nhiễm (uncontaminated)** với các mốc training cutoff sau này. Các model tiên tiến chỉ đạt khoảng 23% trên Pro so với hơn 70% trên Verified. Khoảng cách này chính là tín hiệu của contamination.

Điểm số tháng 4/2026:
- Claude Opus 4.7 trên Pro: **64.3%** (được báo cáo với sự phối hợp agent-teams tường minh; chưa có nguồn chính thức nào từ Anthropic công bố, nên xem là thông tin sơ bộ).
- Verdent (agent scaffold) trên Verified: **76.1% pass@1** ([báo cáo kỹ thuật](https://www.verdent.ai/blog/swe-bench-verified-technical-report)).
- Điểm số thô của các model tiên tiến trên Pro khi không có agent scaffolding: khoảng 23-35% ([bài báo SWE-bench Pro](https://arxiv.org/abs/2509.16941)).

Bài học rút ra: "chúng tôi vượt qua SWE-bench Verified" không còn là bằng chứng của năng lực nữa. Pro là bài kiểm tra gating hiện tại. Agent-team scaffolding tạo ra mức tăng đo được rõ ràng trên Pro (chênh lệch khoảng 30-40 điểm), đây là một trong những lập luận thực nghiệm mạnh nhất cho việc phối hợp multi-agent trong năm 2026.

### AAAI 2026 WMAC

AAAI 2026 Bridge Program, Workshop on Multi-Agent Coordination (https://multiagents.org/2026/). Đây là điểm hội tụ của cộng đồng nghiên cứu multi-agent AI năm 2026. Các bài báo được chấp nhận và kỷ yếu workshop là nơi kinh điển để đánh giá các phương pháp mới; hãy ưu tiên các tuyên bố được WMAC chấp nhận hơn các bản preprint trên arXiv khi ra quyết định cho production.

### Đọc các tuyên bố benchmark một cách hoài nghi, checklist cho năm 2026

Khi ai đó tuyên bố một kết quả multi-agent:

1. **Benchmark nào, split nào?** SWE-bench Verified khác Pro rất nhiều. Một con số được báo cáo trên sai split thì vô giá trị.
2. **Kiểm tra contamination.** Benchmark có được phát hành sau training cutoff của model không? Nếu không, hãy thận trọng.
3. **So sánh với baseline.** So với baseline single-LLM, so với ngẫu nhiên, so với công trình multi-agent trước đó. Không phải "so với phiên bản chưa tinh chỉnh của cùng hệ thống."
4. **Ý nghĩa thống kê.** Số lần chạy (N), p-value, khoảng tin cậy. Các model tiên tiến có độ biến thiên cao; chạy một lần duy nhất sẽ gây hiểu lầm.
5. **Đa dạng tác vụ.** Một tác vụ hay nhiều tác vụ? Khả năng tổng quát hóa rất quan trọng cho production.
6. **Công khai chi phí.** Số token trên mỗi tác vụ, thời gian thực (wall-clock). Một giải pháp đạt 90% với chi phí gấp 20 lần là một quyết định kinh doanh, không phải một tuyên bố về năng lực.

### Những gì không benchmark nào đo tốt

- **Phối hợp trong khoảng thời gian dài (long-horizon coordination).** Tương tác kéo dài nhiều ngày. Tất cả các benchmark hiện tại đều chạy trong thời gian ngắn.
- **Khả năng chống chịu đối kháng (adversarial resilience).** Điều gì xảy ra khi một agent bị độc hại hoặc bị xâm nhập?
- **Drift khi triển khai.** Benchmark là tĩnh; phân phối dữ liệu production thì thay đổi theo thời gian.
- **Hiệu năng chuẩn hóa theo chi phí.** Hầu hết benchmark báo cáo độ chính xác thô, không phải độ chính xác trên mỗi đô la.

Việc tự xây dựng benchmark nội bộ cho khía cạnh bạn thực sự quan tâm thường là hướng đi đúng đắn.

## Thực hành (Build It)

`code/main.py` là một bài đi qua từng bước, không tương tác (non-interactive walk-through):

- Mô phỏng 3 hệ thống multi-agent trên một tác vụ đơn giản.
- Tính các metric milestone kiểu MARBLE cho từng hệ thống.
- Chạy một bước kiểm tra contamination bằng cách giữ lại (withhold) một số tác vụ khỏi tập "training".
- So sánh tường minh với một baseline ngẫu nhiên.
- In ra bảng điểm (scorecard) cho các tuyên bố benchmark.

Chạy:

```bash
python3 code/main.py
```

Kết quả kỳ vọng: bảng điểm hệ thống gồm độ chính xác thô, tỷ lệ đạt milestone, chi phí trên mỗi tác vụ, chênh lệch so với baseline ngẫu nhiên, và một ghi chú kiểm tra contamination.

## Ứng dụng (Use It)

`outputs/skill-benchmark-reader.md` đọc bất kỳ tuyên bố benchmark multi-agent nào và áp dụng checklist xem xét kỹ lưỡng. Kết quả: một điểm số (grade) kèm các lưu ý.

## Đưa vào sản xuất (Ship It)

Kỷ luật đánh giá cho production:

- **Xây dựng một benchmark nội bộ** phản ánh đúng phân phối dữ liệu production thực tế của bạn. Các benchmark công khai chỉ mang tính tham khảo, không thể thay thế.
- **Luôn có một baseline ngẫu nhiên** trong mọi phép so sánh. Nếu bạn không thể vượt qua ngẫu nhiên với biên độ lớn trên một tác vụ điều phối, có thể tác vụ đó được đặt ra chưa hợp lý.
- **Báo cáo chi phí cùng với độ chính xác.** Chi phí token và thời gian thực. Đội vận hành (ops) cần cả hai.
- **Xây dựng lại benchmark theo quý.** Phân phối dữ liệu production thay đổi theo thời gian; benchmark cũ sẽ gây hiểu lầm.
- **Tránh overfitting vào các benchmark đã công bố.** Nếu đội của bạn đang tối ưu hóa riêng cho con số của SWE-bench Pro, bạn sẽ bị thụt lùi trên production.

## Bài tập

1. Chạy `code/main.py`. Xác định hệ thống nào trong ba hệ thống mô phỏng có chi phí trên mỗi milestone tốt nhất. Nó có trùng với hệ thống có độ chính xác thô cao nhất không?
2. Đọc MultiAgentBench (arXiv:2503.01935). Đối với lĩnh vực tác vụ của riêng bạn, hãy quyết định MARBLE sẽ khuyến nghị topology nào trong bốn topology. Lý giải dựa trên kết quả của bài báo.
3. Đọc bài báo SWE-bench Pro. Điều gì cụ thể khiến nó chống được contamination? Kỹ thuật tương tự có thể áp dụng cho các benchmark khác mà bạn quan tâm không?
4. Đọc phát hiện của COMMA về phối hợp đa phương thức. Thiết kế một tác vụ phối hợp đa phương thức đơn giản mà bạn có thể thêm vào benchmark nội bộ của mình. Điều gì sẽ được xem là một tín hiệu hữu ích?
5. Áp dụng checklist tuyên bố benchmark cho kết quả nổi bật của một bài báo multi-agent gần đây. Bạn sẽ chấm điểm gì cho tuyên bố đó?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| MARBLE | "MultiAgentBench" | ACL 2025; các topology star/chain/tree/graph với KPI theo milestone. |
| COMMA | "Benchmark đa phương thức" | Phối hợp thông tin bất đối xứng đa phương thức; các model tiên tiến chật vật so với ngẫu nhiên. |
| MedAgentBoard | "Bài kiểm tra stress theo lĩnh vực" | Bốn nhóm y tế; thường thấy multi-agent không vượt trội hơn single-LLM. |
| AgentArch | "Benchmark doanh nghiệp" | Tool + memory + orchestration được xếp chồng. |
| SWE-bench Pro | "Chống contamination" | 1865 bài toán, 41 repo; khoảng 23% so với hơn 70% trên Verified (tín hiệu contamination). |
| Milestone achievement | "Điểm từng phần" | Các benchmark thưởng điểm cho tiến độ, không chỉ thành công cuối cùng. |
| Contamination | "Benchmark bị lọt vào training" | Sau khi phát hành, benchmark trôi dạt vào corpus huấn luyện; điểm số bị thổi phồng. |
| WMAC | "AAAI 2026 Bridge Program" | Workshop on Multi-Agent Coordination; điểm hội tụ của cộng đồng. |

## Đọc thêm

- [MultiAgentBench / MARBLE](https://arxiv.org/abs/2503.01935), benchmark topology với KPI theo milestone
- [Repo MARBLE](https://github.com/ulab-uiuc/MARBLE), triển khai tham chiếu
- [MedAgentBoard](https://arxiv.org/abs/2505.12371), bài kiểm tra stress theo lĩnh vực; multi-agent thường không vượt trội
- [AgentArch](https://arxiv.org/abs/2509.10769), các kiến trúc agent doanh nghiệp
- [Bảng xếp hạng SWE-bench](https://www.swebench.com/), điểm Verified và Pro cho các model tiên tiến
- [AAAI 2026 WMAC](https://multiagents.org/2026/), điểm hội tụ của cộng đồng năm 2026
