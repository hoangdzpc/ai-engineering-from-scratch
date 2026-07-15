# Failure Modes - MAST, Groupthink, Monoculture, Cascading Errors

> Taxonomy tham chiếu cho năm 2026 là **MAST** (Cemri et al., NeurIPS 2025, arXiv:2503.13657), rút ra từ 1642 execution trace trên 7 hệ multi-agent (MAS) open-source hàng đầu, cho thấy **tỷ lệ failure 41-86.7%**. Có ba nhóm gốc: **Specification Problems** (41.77%), tức role ambiguity, định nghĩa task không rõ ràng; **Coordination Failures** (36.94%), tức đứt gãy communication, state desync; **Verification Gaps** (21.30%), tức thiếu validation, không có quality check. Nhóm **Groupthink** (arXiv:2508.05687) bổ sung thêm: monoculture collapse (cùng base model dẫn đến failure tương quan), conformity bias (các agent củng cố lỗi của nhau), deficient theory of mind, mixed-motive dynamics, và cascading reliability failures. Ví dụ về cascading: retry storm, khi một payment failure kích hoạt order retry, order retry lại kích hoạt inventory retry, khiến inventory service quá tải (load tăng gấp 10 lần chỉ trong vài giây, cần circuit breaker để xử lý). Memory poisoning: hallucination của một agent đi vào shared memory, các agent phía sau coi đó là sự thật; độ chính xác suy giảm dần dần, khiến việc chẩn đoán root cause rất khó khăn. **STRATUS** (NeurIPS 2025) báo cáo cải thiện tỷ lệ mitigation-success lên 1.5 lần nhờ các agent chuyên biệt cho detection / diagnosis / validation. Bài học này coi failure mode là mục tiêu kỹ thuật hàng đầu, không phải vấn đề phụ.

**Type:** Learn
**Languages:** Python (stdlib)
**Prerequisites:** Phase 16 · 13 (Shared Memory), Phase 16 · 14 (Consensus and BFT), Phase 16 · 15 (Voting and Debate Topology)
**Time:** ~75 phút

## Problem

Multi-agent system fail 41-86.7% thời gian trên các task thực tế (Cemri et al. 2025 đo được điều này trên 7 MAS open-source). Đây không phải thứ có thể debug bằng cách "thêm agent". Các failure có nguyên nhân cấu trúc rõ ràng. Taxonomy MAST cho ta các category. Bài học này ánh xạ mỗi category sang một pattern cụ thể về detection, diagnosis, và mitigation, để các con số kia không còn có vẻ tùy tiện nữa.

Thực hành production năm 2026 là coi failure mode như một design input. Architecture của bạn chưa "đủ tốt" cho tới khi bạn có thể chỉ ra từng category của MAST và nêu tên mitigation đã triển khai cho nó.

## Concept

### MAST categories

**Specification Problems (41.77% failure).** Task của agent chưa được định nghĩa đủ chặt chẽ. Ví dụ:

- Role ambiguity: hai agent cùng nghĩ mình là reviewer.
- Task underspecified: "summarize this" trong khi user muốn một góc nhìn cụ thể.
- Success criteria implicit: agent không biết mình đã thành công hay chưa.

Mitigations:
- Viết role contract tường minh. Prompt của mỗi agent nêu rõ nó làm gì *và không làm gì*.
- Acceptance test cho từng task. Trước khi agent bắt đầu, định nghĩa "done nghĩa là X."
- Pre-flight spec check: một agent riêng review lại task definition trước khi dispatch.

**Coordination Failures (36.94%).** Đứt gãy về communication hoặc state.

Ví dụ:
- Hai agent cùng update shared state mà không có synchronization.
- Message bị mất giữa các agent (queue failure, timeout).
- State drift: agent A nghĩ task đã xong; agent B vẫn đang thực thi.

Mitigations:
- Versioned shared state với optimistic concurrency.
- Acknowledgment tường minh cho các message quan trọng (retry cho tới khi được ack).
- Checkpoint state-sync định kỳ; phát hiện drift sớm.

**Verification Gaps (21.30%).** Không có bất kỳ kiểm tra độc lập nào đối với output.

Ví dụ:
- Một agent tự khai báo thành công; không ai verify lại.
- Chuỗi agent, mỗi agent tin tưởng output của agent trước.
- Test coverage thiếu cho hành vi emergent khi kết hợp nhiều agent.

Mitigations:
- Agent verifier độc lập (Lesson 13). Chỉ đọc (read-only), truy cập nguồn dữ liệu độc lập.
- Handoff contract tường minh: "output của A phải qua được checker C trước khi B bắt đầu."
- Ghi log outcome để phân tích post-hoc.

### Nhóm Groupthink (arXiv:2508.05687)

Năm failure liên quan xảy ra khi các agent trở nên đồng nhất hoặc bắt chước lẫn nhau:

**Monoculture collapse.** Cùng base model hoặc cùng training data dẫn tới lỗi tương quan (correlated errors). Khi ba agent dùng chung một LLM, chúng cũng chia sẻ luôn cả hallucination của LLM đó.

**Conformity bias.** Agent điều chỉnh theo hướng của peer nói to nhất hoặc tự tin nhất, kể cả khi peer đó sai.

**Deficient ToM.** Agent không mô hình hóa được niềm tin (belief) của nhau; coordination sụp đổ (Lesson 18).

**Mixed-motive dynamics.** Các agent có incentive chỉ align một phần sẽ trôi dạt về điểm thỏa hiệp ở giữa, kết quả là không ai hài lòng.

**Cascading reliability failures.** Error pattern của một component kích hoạt error pattern ở các component phụ thuộc.

### Ví dụ cascading - retry storm

Một pattern sự cố kinh điển của năm 2026:

```
payment service fails 10% of requests
   ↓
order agent retries payment (exponential backoff but naive)
   ↓
each retry is a new order-inventory check
   ↓
inventory service sees 2x normal load
   ↓
inventory service starts timing out
   ↓
every order retries inventory check
   ↓
inventory service sees 10x normal load
   ↓
cluster goes down
```

Cách khắc phục là kiểu cổ điển: **circuit breaker**. Khi tỷ lệ lỗi ở downstream vượt ngưỡng, short-circuit bằng kết quả cached hoặc default. Kèm theo đó là retry budget bị giới hạn (capped) cho mỗi request.

Circuit breaker là một trong số ít mitigation cho multi-agent failure mà bạn có thể mượn thẳng từ distributed systems, không cần chỉnh sửa gì thêm.

### Memory poisoning (nhắc lại)

Từ Lesson 13: hallucination của một agent trở thành fact trong shared memory; các agent phía sau reasoning dựa trên fact đã bị nhiễm độc đó. Theo ngôn ngữ MAST, đây chính là một verification gap ở tầng shared-memory.

Triệu chứng là sự suy giảm độ chính xác từ từ (gradual accuracy decay). Bạn sẽ không thấy crash; thay vào đó là drift chậm, rất khó root-cause.

Mitigation: append-only log, provenance, verifier không thể ghi đè (unwritable). Đã được trình bày ở Lesson 13.

### STRATUS - agent chuyên biệt cho failure detection

STRATUS (NeurIPS 2025) báo cáo cải thiện tỷ lệ mitigation-success 1.5 lần khi bạn triển khai:

- **Detection agent.** Theo dõi các pattern triệu chứng (disagreement cao, retry tăng đột biến, accuracy drift).
- **Diagnosis agent.** Từ các triệu chứng, suy ra root cause khả dĩ dựa trên taxonomy MAST.
- **Validation agent.** Sau khi mitigation được áp dụng, kiểm tra xem triệu chứng đã hết chưa.

Đây chính là incident response kiểu SRE, được áp dụng cho agent system. Cả ba role này đều có thể là LLM agent với prompt chuyên biệt.

### Failure-mode audit

Một best practice của năm 2026 là thực hiện failure-mode audit hàng năm (hoặc theo mỗi major release):

1. **Trace sample.** Thu thập khoảng 1000 execution trace thực tế.
2. **Categorize.** Với mỗi failure trong trace, ánh xạ vào category của MAST + Groupthink.
3. **Tính failure-by-category rate.** Category nào đang chiếm ưu thế trong hệ thống của bạn?
4. **Rank mitigation.** Fix nào sẽ loại bỏ được nhiều failure nhất?
5. **Chọn 2-3 mitigation.** Triển khai; audit lại vào quý sau.

Kỷ luật thực hiện quan trọng hơn các lựa chọn cụ thể. Không có audit, các failure sẽ hòa lẫn vào nhiễu (noise) và không bao giờ được xử lý một cách hệ thống.

### Khi hệ thống fail âm thầm

Category failure nguy hiểm nhất là silent correctness failure. Một hệ thống fail ồn ào (crash, exception, alert) thì có thể monitor được. Một hệ thống tạo ra output nghe có vẻ hợp lý nhưng sai (plausible-but-wrong) thì không thể phát hiện qua exception log. Đây là lý do verification gap là category tốn kém nhất tính trên mỗi failure, dù nó chỉ chiếm 21.30% về số lượng.

Nên đầu tư vào:
- Human review dựa trên sample.
- Golden-dataset regression test.
- Cross-agent cross-checking cho các output quan trọng.

### Failure vs slow failure

Một số failure xảy ra ngay lập tức; một số khác diễn ra chậm. Failure tức thời (timeout, schema mismatch, auth error) rẻ để phát hiện. Failure chậm (memory poisoning, monoculture drift, role ambiguity) tốn kém để phát hiện và ngăn chặn.

Động thái kỹ thuật của năm 2026: instrument các proxy cho slow-failure để bạn có thể bắt được drift trước khi nó trở thành lỗi hiển thị rõ ràng. Agreement rate, retry rate, phân phối độ dài output, và edit-distance giữa các phiên bản liên tiếp của agent đều là những proxy hữu ích.

## Build It

`code/main.py` triển khai:

- `FailureTaxonomy` - phân loại các sự cố mô phỏng vào category của MAST + Groupthink.
- `CircuitBreaker` - pattern cổ điển; mở (open) khi error rate vượt ngưỡng.
- `RetryStormSimulator` - minh họa cascading failure; bật/tắt circuit breaker.
- `DetectionAgent` - bộ khớp triệu chứng kiểu STRATUS đã được script hóa.

Chạy:

```
python3 code/main.py
```

Expected output:
- retry storm khi không có circuit breaker: inventory error tăng vọt (mô phỏng).
- khi có circuit breaker: bị chặn ở ngưỡng (cap); trả về response ở chế độ degraded.
- detection agent gắn cờ pattern và gọi tên category MAST tương ứng.

## Use It

`outputs/skill-mast-auditor.md` chạy một failure-mode audit kiểu MAST trên một multi-agent system. Traces → categorization → mitigation ranking.

## Ship It

Kỷ luật failure-mode trong production:

- **MAST audit theo quý.** Không phải hàng năm. Category sẽ thay đổi khi hệ thống của bạn phát triển.
- **Circuit breaker ở mọi nơi.** Mỗi outbound call tới bất kỳ dependent service nào. Mặc định mở ở ngưỡng error rate 5-10%.
- **Golden dataset.** Nhỏ, chất lượng cao, được audit thủ công. Regression-test hàng tuần dựa trên chúng.
- **Bộ ba STRATUS.** Detection + Diagnosis + Validation agent giám sát production. Bắt đầu chỉ với detection agent; thêm diagnosis khi triệu chứng trở nên nhiễu (noisy).
- **Failure budget.** SLO tường minh cho failure rate theo từng category. Vượt budget sẽ kích hoạt một cuộc trao đổi về việc dừng ship.

## Exercises

1. Chạy `code/main.py`. Xác nhận circuit breaker chặn được retry storm ở một ngưỡng nhất định. Thay đổi failure threshold và quan sát tradeoff.
2. Triển khai một **slow-failure proxy**: agreement rate giữa 3 agent chạy song song. Khi nó giảm mạnh, kích hoạt alert. Mô phỏng monoculture drift bằng cách dần dần làm cho output của các agent tương quan với nhau.
3. Đọc Cemri et al. (arXiv:2503.13657). Chọn một trong 7 hệ MAS của họ và ánh xạ 3 category failure hàng đầu của nó. Những category này so với dự đoán của MAST thì thế nào?
4. Đọc paper Groupthink (arXiv:2508.05687). Xác định pattern nào trong 5 pattern là khó phát hiện nhất trong production. Đề xuất một proxy metric.
5. Thiết kế một bộ ba detection-diagnosis-validation kiểu STRATUS cho một multi-agent system cụ thể mà bạn biết. Detection theo dõi triệu chứng nào? Diagnosis đề xuất mitigation gì? Validation xác nhận chúng hoạt động ra sao?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|------------------------|
| MAST | "The 2026 taxonomy" | Cemri 2025; 3 category gốc + 14 sub-type failure. |
| Specification Problem | "Role ambiguity" | Task hoặc role bị định nghĩa thiếu; agent không biết phải làm gì. |
| Coordination Failure | "State drift" | Đứt gãy communication hoặc sync giữa các agent. |
| Verification Gap | "No one checked" | Output được chấp nhận mà không có validation độc lập. |
| Groupthink family | "Homogeneity failures" | Monoculture, conformity, deficient ToM, mixed-motive, cascading. |
| Monoculture collapse | "Same model, same hallucinations" | Lỗi tương quan do dùng chung base model hoặc training data. |
| Retry storm | "Cascading error amplification" | Một failure kích hoạt retry, retry lại khuếch đại load ở downstream. |
| Circuit breaker | "Fail fast on error rate" | Mở (open) khi error rate vượt ngưỡng; short-circuit bằng default. |
| STRATUS | "Incident response trio" | Bộ ba agent detection + diagnosis + validation. Mitigation success gấp 1.5 lần. |
| Memory poisoning | "Hallucinations propagate" | Fact trong shared-memory bị nhiễm độc; agent phía sau reasoning trên poison đó. |

## Further Reading

- [Cemri et al. - Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) - taxonomy MAST, NeurIPS 2025
- [Groupthink failures in multi-agent LLMs](https://arxiv.org/abs/2508.05687) - monoculture, conformity, và taxonomy năm nhóm
- [STRATUS - specialized agents for MAS incident response](https://neurips.cc/) - bài trong proceedings NeurIPS 2025 (detection + diagnosis + validation)
- [Release It! - stability patterns (Nygard)](https://pragprog.com/titles/mnee2/release-it-second-edition/) - tài liệu tham chiếu kinh điển về circuit breaker
- [Anthropic - Multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) - ghi chú về failure mode trong production
