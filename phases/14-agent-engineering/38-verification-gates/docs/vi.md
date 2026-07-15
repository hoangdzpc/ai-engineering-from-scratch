# Verification Gates

> Agent không được phép tự đánh dấu công việc của mình là đã xong. Một verification gate đọc scope contract, feedback log, rule report, và diff, rồi trả lời đúng một câu hỏi: task này đã thực sự hoàn thành chưa? Nếu gate trả lời không, task chưa xong, bất kể chat nói gì.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 33 (Rules), Phase 14 · 36 (Scope), Phase 14 · 37 (Feedback)
**Thời gian:** ~55 phút

## Mục tiêu học tập

- Định nghĩa một verification gate như một hàm deterministic trên các artifact của workbench.
- Kết hợp rule report, scope report, các bản ghi feedback, và diff thành một verdict (phán quyết) duy nhất.
- Xuất ra một `verification_report.json` mà cả reviewer agent lẫn CI đều có thể đọc.
- Từ chối cho task tiến tiếp khi có bất kỳ lỗi block-severity nào, không có ngoại lệ.

## Vấn đề

Agent tuyên bố thành công quá dễ dàng. Có ba dạng lỗi thường gặp:

- "Looks good." Model đọc diff của chính nó rồi quyết định là đúng.
- "Tests passed." Nói với vẻ tự tin. Không có bằng chứng gì cho thấy test thực sự đã chạy.
- "Acceptance met." Acceptance criteria được diễn giải lỏng lẻo đến mức nghĩa là "trông giống như xong."

Cách khắc phục của workbench là một verification gate duy nhất, đọc các artifact mà agent đã tạo ra và tự đưa ra phán quyết. Gate này mang tính deterministic. Gate này nằm trong version control. Gate này được nối vào CI. Agent không thể "mua chuộc" nó.

## Khái niệm

```mermaid
flowchart TD
  Diff[Diff] --> Gate[verify_agent.py]
  Scope[scope_report.json] --> Gate
  Rules[rule_report.json] --> Gate
  Feedback[feedback_record.jsonl] --> Gate
  Gate --> Verdict[verification_report.json]
  Verdict --> Pass{passed?}
  Pass -- yes --> Review[Reviewer Agent]
  Pass -- no --> Refuse[refuse done + surface to human]
```

### Gate kiểm tra những gì

| Check | Nguồn artifact | Mức độ nghiêm trọng |
|-------|-----------------|------|
| Tất cả acceptance command đã chạy | `feedback_record.jsonl` | block |
| Tất cả acceptance command thoát với mã 0 | `feedback_record.jsonl` | block |
| Scope check không có ghi (write) bị cấm | `scope_report.json` | block |
| Scope check không có ghi ngoài phạm vi (off-scope) | `scope_report.json` | block hoặc warn |
| Tất cả rule mức block-severity đều pass | `rule_report.json` | block |
| Không có exit code `null` trong feedback | `feedback_record.jsonl` | block |
| Các file bị đụng chạm khớp với `scope.allowed_files` | cả hai | warn |

Một finding mức `warn` chỉ ghi chú vào verdict; một finding mức `block` sẽ ngăn `passed: true`.

### Deterministic, không phải probabilistic

Gate phải cho ra cùng một verdict với cùng một tập artifact, mỗi lần đều như vậy. Không có LLM phán xét ở đây. LLM judge thuộc về phía reviewer (Phase 14 · 39), nơi mục tiêu là đánh giá định tính, không phải xác định trạng thái.

### Một report, một đường dẫn

Gate xuất ra một `verification_report.json` cho mỗi lần đóng task, được ghi tại `outputs/verification/<task_id>.json`. CI cũng đọc chính đường dẫn này. Nhiều gate với các đường dẫn khác nhau sẽ làm phân tách nguồn sự thật (source of truth).

### Từ chối không ngoại lệ

Các finding mức block-severity không thể bị agent ghi đè (override). Chúng chỉ có thể bị con người ghi đè, kèm theo một `override_reason` được ghi lại và một `overridden_by` user id. Override là một thay đổi được ký (signed), không phải một quyết định của agent.

## Xây dựng nó

`code/main.py` triển khai:

- Một loader cho từng artifact đầu vào, tất cả đều được stub cục bộ để bài học tự chứa (self-contained).
- Một hàm thuần (pure function) `verify(task_id, artifacts) -> VerdictReport`.
- Một printer hiển thị kết quả của từng check và kết quả pass/fail cuối cùng.
- Một bản demo với ba kịch bản task: clean pass (qua sạch sẽ), scope creep (lấn phạm vi), missing acceptance (thiếu acceptance).

Chạy nó:

```
python3 code/main.py
```

Đầu ra: ba verification report, mỗi cái được lưu cạnh script.

## Các pattern thực chiến ngoài đời

Bốn pattern nâng verification gate từ "một lint job khác" lên thành "ranh giới quyết định."

**Defense-in-depth, không chỉ một gate duy nhất.** Pre-commit hook → CI status check → pre-tool authz hook → pre-merge gate. Mỗi lớp đều deterministic nên nếu một lớp bị lọt lỗi thì lớp tiếp theo sẽ bắt được. Playbook tháng 3/2026 của microservices.io nói rõ: pre-commit hook không thể bị bỏ qua vì, khác với một skill phía model, nó không phụ thuộc vào việc agent có tuân theo hướng dẫn hay không. Verification gate nằm ở lớp CI / pre-merge.

**Phòng thủ bằng check deterministic, model-judge chỉ dùng cho sắc thái tinh tế.** Cặp Hybrid Norm năm 2026 của Anthropic: verifiable reward (unit test, schema check, exit code) trả lời câu hỏi "code có giải quyết được vấn đề không?", còn LLM rubric trả lời "code có dễ đọc, an toàn, đúng style không?" Gate chạy nhóm thứ nhất; reviewer (Phase 14 · 39) chạy nhóm thứ hai. Trộn lẫn hai thứ này sẽ làm tín hiệu (signal) sụp đổ.

**Signed override log, không phải Slack thread.** Mỗi lần override sẽ tạo ra một dòng trong `outputs/verification/overrides.jsonl` với: timestamp, mã finding, lý do, người ký, commit HEAD hiện tại. Runtime từ chối bất kỳ override nào thiếu chữ ký; audit trail được theo dõi bởi git. Đây chính là ranh giới giữa một override policy thực sự và một "override theater" (làm màu cho có).

**Coverage floor là một check hạng nhất.** Một `coverage_report.json` đưa vào một check `coverage_floor` (mặc định 80%). Gate sẽ fail nếu coverage đo được tụt xuống dưới ngưỡng sàn, hoặc tụt hơn 1 điểm phần trăm so với ngưỡng sàn của lần merge trước. Không có check này, agent sẽ âm thầm xóa các test đang fail, và verification report vẫn cứ xanh (green).

**Chế độ `--strict` nâng warn thành block.** Đối với các nhánh release, các PR chặn ship, hoặc post-incident triage, `--strict` biến mọi warning thành hard fail. Cờ này là opt-in theo từng nhánh, không phải mặc định toàn cục, vì strict-on-everything sẽ làm mòn nhịp làm việc thường ngày.

## Sử dụng nó

Các pattern trong thực tế production:

- **CI step.** Một job `verify_agent` chạy gate trên các artifact cuối cùng của agent. Merge protection sẽ từ chối merge nếu không có `passed: true`.
- **Pre-handoff hook.** Agent runtime gọi gate trước khi tạo tài liệu bàn giao (handoff doc). Không có verdict xanh, không có bàn giao.
- **Manual triage.** Operator đọc report khi agent tuyên bố thành công nhưng con người nghi ngờ điều đó.

Gate là ranh giới quyết định trong luồng workbench. Mọi bề mặt khác đều nằm ở thượng nguồn của nó.

## Đưa vào sản xuất

`outputs/skill-verification-gate.md` nối gate này vào một dự án cụ thể: acceptance command nào cấp dữ liệu cho nó, rule nào ở mức block-severity, ghi ngoài phạm vi (off-scope write) nào được chấp nhận, log audit override được lưu trữ ra sao.

## Bài tập

1. Thêm một check `coverage_floor`: lệnh test phải tạo ra một coverage report với ít nhất 80%. Quyết định artifact nào mang thông tin ngưỡng sàn này.
2. Hỗ trợ một chế độ `--strict` nâng mọi `warn` thành `block`. Ghi lại các trường hợp mà strict mode nên là mặc định.
3. Làm cho gate xuất ra một bản tóm tắt Markdown bên cạnh JSON. Bảo vệ quan điểm về việc trường (field) nào nên thuộc về bản tóm tắt.
4. Thêm một check `time_since_last_human_touch`: bất kỳ file nào được sửa trong vòng 60 giây kể từ lần gõ phím của con người thì được miễn khỏi các cờ off-scope.
5. Chạy gate trên một diff thật của agent từ sản phẩm của bạn. Bao nhiêu finding là thật, bao nhiêu là nhiễu? Gate cần phát triển thêm ở đâu?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Verification gate | "Cái check ngăn mọi thứ lại" | Hàm deterministic trên các artifact của workbench, cho ra một verdict pass/fail |
| Block severity | "Fail cứng" | Một finding ngăn `passed: true` và đòi hỏi một override có chữ ký |
| Override log | "Lý do vì sao chúng ta cho qua" | Các mục có chữ ký kèm lý do và user id, được kiểm toán qua review |
| Acceptance command | "Bằng chứng" | Một shell command mà việc thoát với mã 0 chính là ý nghĩa của `done` |
| One report path | "Nguồn sự thật" | `outputs/verification/<task_id>.json`, được cả CI lẫn con người cùng đọc |

## Đọc thêm

- [Anthropic, Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- [OpenAI Agents SDK guardrails](https://platform.openai.com/docs/guides/agents-sdk/guardrails)
- [microservices.io, GenAI dev platform: guardrails](https://microservices.io/post/architecture/2026/03/09/genai-development-platform-part-1-development-guardrails.html), phòng thủ theo chiều sâu giữa pre-commit và CI
- [ICMD, The 2026 Playbook for Agentic AI Ops](https://icmd.app/article/the-2026-playbook-for-agentic-ai-ops-guardrails-costs-and-reliability-at-scale-1776661990431), bậc thang approval-gate (draft, approval, auto khi dưới ngưỡng)
- [Type-Checked Compliance: Deterministic Guardrails (arXiv 2604.01483)](https://arxiv.org/pdf/2604.01483), Lean 4 như cận trên của gating deterministic
- [logi-cmd/agent-guardrails, merge gate spec](https://github.com/logi-cmd/agent-guardrails), scope và mutation-testing gate
- [Guardrails AI x MLflow](https://guardrailsai.com/blog/guardrails-mlflow), validator deterministic đóng vai trò CI scorer
- [Akira, Real-Time Guardrails for Agentic Systems](https://www.akira.ai/blog/real-time-guardrails-agentic-systems), gate pre/post-tool
- Phase 14 · 27, các phòng thủ prompt injection (cặp đối kháng của gate này)
- Phase 14 · 36, scope contract mà gate này thực thi
- Phase 14 · 37, feedback log mà gate này chấm điểm
- Phase 14 · 39, reviewer agent mà gate này bàn giao công việc cho
