# Agent Instructions as Executable Constraints (Chỉ dẫn cho Agent dưới dạng ràng buộc thực thi được)

> Chỉ dẫn viết dưới dạng văn xuôi chỉ là những lời mong muốn. Chỉ dẫn viết dưới dạng constraint (ràng buộc) mới là những bài test thực sự. Workbench biến mỗi rule thành thứ mà agent có thể kiểm tra lúc runtime, và reviewer có thể xác minh lại sau đó.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Yêu cầu trước:** Phase 14 · 32 (Minimal Workbench)
**Thời gian:** ~50 phút

## Mục tiêu học tập

- Tách phần văn xuôi routing ra khỏi các operational rule (quy tắc vận hành thực sự).
- Diễn đạt startup rule, forbidden action, definition of done, cách xử lý uncertainty, và approval boundary thành các constraint mà máy có thể kiểm tra được.
- Triển khai một rule checker để chấm điểm một run dựa trên bộ rule.
- Làm cho bộ rule dễ theo dõi qua diff, để việc review có thể thấy rõ điều gì đã thay đổi.

## Vấn đề

Một file `AGENTS.md` điển hình đọc giống tài liệu onboarding. Nó bảo agent phải "cẩn thận", phải "test kỹ càng", và "hỏi nếu không chắc". Ba ngày sau, agent vẫn ship một thay đổi mà không có test nào, ghi đè vào một thư mục bị cấm, và chẳng bao giờ hỏi vì nó chưa từng biết ranh giới nằm ở đâu.

Chỉ dẫn chỉ thực sự mạnh khi nó mang tính vận hành (operational), và trở nên yếu ớt khi nó chỉ là mong muốn (aspirational). Cách khắc phục là viết ra những rule mà workbench có thể diễn giải được, và reviewer có thể chấm điểm được.

## Khái niệm

Rule nên nằm trong `docs/agent-rules.md`, tách riêng khỏi root router vốn cần ngắn gọn. Mỗi rule có một tên, một category (danh mục), và một check (bài kiểm tra).

```mermaid
flowchart LR
  Router[AGENTS.md] --> Rules[docs/agent-rules.md]
  Rules --> Checker[rule_checker.py]
  Checker --> Report[rule_report.json]
  Report --> Reviewer[Reviewer]
```

### Năm category bao quát phần lớn các rule

| Category | Câu hỏi mà rule trả lời | Ví dụ |
|----------|---------------------------|---------|
| Startup | Điều gì phải đúng trước khi bắt đầu công việc? | "state file tồn tại và còn mới" |
| Forbidden | Điều gì không bao giờ được phép xảy ra? | "không được sửa `scripts/release.sh`" |
| Definition of done | Điều gì chứng minh task đã hoàn thành? | "pytest exit 0 và dòng acceptance pass" |
| Uncertainty | Agent phải làm gì khi không chắc chắn? | "mở một question note thay vì đoán mò" |
| Approval | Điều gì cần con người phê duyệt? | "bất kỳ dependency mới nào, bất kỳ ghi dữ liệu nào vào prod" |

Một rule không khớp với một trong năm category này thường có nghĩa là nó nên được tách thành hai rule. Hãy ép buộc việc tách đó.

### Rule phải machine-readable (máy đọc được)

Mỗi rule có một slug, một category, một mô tả một dòng, và một trường `check` chỉ tên một hàm trong `rule_checker.py`. Thêm một rule nghĩa là thêm một check; checker sẽ lớn dần theo cùng nhịp với workbench.

### Rule phải diff-friendly (dễ theo dõi qua diff)

Rule nằm một cái mỗi heading, trong cùng một file markdown duy nhất. Việc đổi tên sẽ hiện rõ trong diff. Rule mới được đặt lên đầu category của nó. Rule đã lỗi thời thì bị xóa hẳn, chứ không comment lại, vì workbench mới là nguồn chân lý (source of truth), chứ không phải chat log ghi lại cảm nhận của team ở quý trước.

### Rule so với framework guardrail

Framework guardrail (OpenAI Agents SDK guardrails, LangGraph interrupts) thực thi rule ở tầng runtime. Bộ rule trong bài học này chính là bản hợp đồng dễ đọc, dễ review dành cho con người, mà các guardrail đó hiện thực hóa. Bạn cần cả hai: runtime bắt các vi phạm ngay trong một turn, còn bộ rule chứng minh rằng runtime đang làm đúng việc.

### Progressive disclosure (bộc lộ dần thông tin): một tấm bản đồ, không phải một bộ bách khoa toàn thư

Lý do `AGENTS.md` cứ phình to mãi là vì mỗi sự cố lại thêm một rule, và không có sự cố nào xóa bớt một rule. Một năm sau, file đã dài hai nghìn dòng, agent chỉ đọc màn hình đầu tiên, hết attention budget, và chỉ hành động theo một phần nhỏ trong những gì nó được dặn. Một file instruction khổng lồ thất bại vì cùng một lý do khiến một tài liệu onboarding bốn mươi trang thất bại: người đọc lướt qua một lần rồi không bao giờ quay lại đúng phần quan trọng.

Cách khắc phục không phải là làm file ngắn hơn. Mà là làm nó phân lớp (layered). Root router giữ đủ ngắn để đọc được mỗi phiên làm việc, và chỉ chứa các con trỏ (pointer) chứ không chứa gì khác. Phần chi tiết nằm trong các topic file mà agent chỉ tải khi task chạm tới chúng. Hãy đưa cho agent một tấm bản đồ, chứ không phải cả bộ bách khoa toàn thư, và để nó tự đi tới đúng trang nó cần.

```
AGENTS.md                  # router, < 50 dòng: repo này là gì, tìm ở đâu, 5 rule cứng
docs/
  agent-rules.md           # bộ rule đầy đủ (bài học này)
  architecture.md          # được tải khi task chạm tới ranh giới module
  testing.md               # được tải khi task viết hoặc chạy test
  deploy.md                # chỉ tải cho công việc release, được chặn sau một approval rule
feature_list.json          # backlog (Phase 14 · 36)
```

| Tier (tầng) | Nằm ở | Được đọc khi nào | Ngân sách dung lượng |
|------|----------|-----------|--------------|
| Router | `AGENTS.md` | Mọi phiên làm việc, luôn luôn | Dưới ~50 dòng |
| Rules | `docs/agent-rules.md` | Mọi phiên làm việc, lúc startup | Một màn hình cho mỗi category |
| Topic docs | `docs/<topic>.md` | Chỉ khi task chạm tới topic đó | Sâu bao nhiêu tùy cần |

Hai bài test giữ cho việc phân lớp này thực sự đúng đắn. Reachability test (test khả năng tiếp cận): agent phải chạm được tới bất kỳ rule nào trong tối đa hai bước nhảy kể từ router, nên router phải link tới mọi topic doc bằng đường dẫn cụ thể, chứ không mô tả bằng văn xuôi. Freshness test (test độ mới): router phải đủ ngắn để reviewer đọc lại mỗi lần có PR, đây là điều duy nhất ngăn nó âm thầm phình to trở lại thành bộ bách khoa toàn thư mà nó từng thay thế. Một pointer không còn resolve được là một lỗi tệ hơn cả việc thiếu rule, nên một broken link trong router tự nó đã là một vi phạm startup-check.

## Xây dựng nó

`code/main.py` cung cấp:

- Một parser cho `agent-rules.md`, tải các rule vào một dataclass.
- Các hàm style checker trong `rule_checker.py`, mỗi hàm ứng với một tham chiếu `check`.
- Một demo agent run vi phạm hai rule, và một lượt check phát hiện ra chúng.

Chạy nó:

```
python3 code/main.py
```

Output: bộ rule đã parse, run trace, pass/fail cho từng rule, và một file `rule_report.json` được lưu cạnh script.

## Các pattern trong thực tế production

Ba pattern phân biệt một bộ rule tồn tại được cả quý với một bộ rule rệu rã chỉ sau một tuần.

**Gắn severity (mức độ nghiêm trọng) ngay lúc viết.** Mỗi rule mang một trường `severity`: `block`, `warn`, hoặc `info`. Checker báo cáo cả ba mức, nhưng runtime chỉ từ chối khi gặp `block`. Phần lớn team ban đầu đánh giá severity quá cao rồi âm thầm hạ nó xuống khi áp lực deadline tới; việc gắn severity ngay lúc viết buộc việc hiệu chỉnh phải diễn ra từ đầu. Kết hợp với verification gate (Phase 14 · 38), nơi ký nhận mọi override của một rule `block` vào audit log `overrides.jsonl`.

**Rule expiry (hết hạn) như một cơ chế bắt buộc.** Mỗi rule mang một ngày `expires_at` (mặc định 90 ngày kể từ lúc soạn). Checker phát cảnh báo khi một rule chưa hết hạn nhưng không có vi phạm nào trong 60 ngày liên tiếp; đợt review hàng quý tiếp theo sẽ hoặc là biện minh cho việc giữ lại nó, hoặc hạ nó xuống `info`, hoặc xóa hẳn. Dữ liệu production AI Code Review của Cloudflare (tháng 4/2026, 131,246 lượt review trên 5,169 repo trong 30 ngày) cho thấy các bộ rule có expiry rõ ràng giữ được dưới 30 rule mỗi repo; các bộ không có expiry phình lên tới 80+ rule, mà phần lớn chưa từng kích hoạt lần nào.

**Markdown là nguồn (source), JSON là bộ nhớ đệm (cache).** `agent-rules.md` là file được con người soạn ra; `agent-rules.lock.json` là cache mà checker đọc trên hot path. Lock file được tái sinh bởi một pre-commit hook. Diff của markdown thì dễ review; việc parse JSON không xen vào mỗi turn. Cùng mô hình như `package.json` / `package-lock.json` và `Cargo.toml` / `Cargo.lock`.

## Sử dụng nó

Trong production:

- Claude Code, Codex, Cursor đọc rule lúc bắt đầu phiên làm việc và trích dẫn lại chúng khi từ chối một hành động. Checker chạy lại chúng trong CI để bắt các sai lệch âm thầm.
- OpenAI Agents SDK guardrails đăng ký cùng các check đó làm input và output guardrail. Markdown là bề mặt tài liệu; SDK là bề mặt runtime.
- LangGraph interrupts kích hoạt khi một node đang chạy vi phạm một rule. Interrupt handler đọc rule, hỏi con người, rồi tiếp tục chạy.

Bộ rule có thể mang đi dùng ở cả ba nơi vì nó chỉ đơn thuần là markdown cộng với tên hàm.

## Ship nó

`outputs/skill-rule-set-builder.md` phỏng vấn chủ sở hữu dự án, phân loại các chỉ dẫn văn xuôi sẵn có của họ vào năm category, rồi phát sinh ra một `agent-rules.md` có version, cùng một checker stub.

## Bài tập

1. Thêm một category thứ sáu nếu sản phẩm của bạn thực sự cần. Hãy bảo vệ lý do vì sao nó không thể gộp vào một trong năm category đã có.
2. Mở rộng checker để mỗi rule có thể mang một severity (`block`, `warn`, `info`), và báo cáo tổng hợp theo đó.
3. Nối checker vào CI: fail build nếu một rule severity `block` fail trên agent run mới nhất.
4. Thêm một trường "expiry" cho mỗi rule. Sau 90 ngày không có check nào fail, rule đó sẽ được đưa ra review.
5. Tìm một file `AGENTS.md` thực tế và viết lại nó thành các rule theo năm category. Bao nhiêu dòng trong đó là operational? Bao nhiêu dòng chỉ là aspirational?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Operational rule | "Một chỉ dẫn thực sự" | Một rule mà workbench có thể check được lúc runtime |
| Aspirational rule | "Hãy cẩn thận" | Một rule không có check; hoặc xóa đi hoặc nâng cấp nó |
| Definition of done | "Acceptance" | Một bằng chứng khách quan, có file backing, cho thấy task đã hoàn thành |
| Block severity | "Rule cứng" | Vi phạm khiến run dừng lại; không thể im lặng bỏ qua nếu không có operator can thiệp |
| Rule expiry | "Đợt dọn rule cũ" | Một rule không fail lần nào trong N ngày sẽ bị đưa vào diện xem xét loại bỏ |

## Đọc thêm

- [OpenAI Agents SDK guardrails](https://platform.openai.com/docs/guides/agents-sdk/guardrails)
- [LangGraph interrupts](https://langchain-ai.github.io/langgraph/how-tos/human_in_the_loop/breakpoints/)
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)
- [Rick Hightower, Agent RuleZ: A Deterministic Policy Engine](https://medium.com/@richardhightower/agent-rulez-a-deterministic-policy-engine-for-ai-coding-agents-9489e0561edf), severity block/warn/info trong production
- [Cloudflare, Orchestrating AI Code Review at Scale](https://blog.cloudflare.com/ai-code-review/), 131 nghìn lượt review, bài học về cách kết hợp rule
- [microservices.io, GenAI development platform, part 1: guardrails](https://microservices.io/post/architecture/2026/03/09/genai-development-platform-part-1-development-guardrails.html), phòng thủ theo chiều sâu giữa rule và CI
- [Type-Checked Compliance: Deterministic Guardrails (arXiv 2604.01483)](https://arxiv.org/pdf/2604.01483), Lean 4 như giới hạn trên của rule-as-check
- [logi-cmd/agent-guardrails](https://github.com/logi-cmd/agent-guardrails), triển khai merge-gate: scope, mutation testing, violation budget
- Phase 14 · 32, minimal workbench mà bộ rule này được gắn vào
- Phase 14 · 38, verification gate tiêu thụ rule report
- Phase 14 · 39, reviewer agent chấm điểm mức tuân thủ rule
