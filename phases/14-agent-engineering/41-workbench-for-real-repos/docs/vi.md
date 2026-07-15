# Workbench trên một Repo thực tế

> Mười một bài học về các surface sẽ vô nghĩa nếu chúng không sống sót khi va chạm với một codebase thực tế. Bài học này chạy cùng một task hai lần trên một sample app nhỏ: prompt-only so với workbench-guided. Con số sẽ tự nói lên tất cả.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Yêu cầu trước:** Phase 14 · 32 đến 14 · 40
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Kết hợp bảy surface của workbench trên một ứng dụng nhỏ.
- Chạy cùng một task hai lần (prompt-only và workbench-guided) và đo năm outcome.
- Đọc before/after report và quyết định surface nào mang lại đòn bẩy lớn nhất.
- Bảo vệ workbench trước phản biện "nhưng model của tôi đã đủ tốt rồi".

## Vấn đề

Một demo trên toy task không thuyết phục được ai. Lý lẽ cho workbench chỉ đứng vững khi một task giống thật trên một repo giống thật được đưa vào production với ít lỗi hơn, ít revert hơn, và một packet mà session tiếp theo có thể dùng được.

Bài học này cung cấp repo giống thật đó và chạy cùng một task qua cả hai pipeline. Kết quả là một before/after report bạn có thể đưa cho người hoài nghi.

## Khái niệm

```mermaid
flowchart TD
  Task[Task: validate /signup and add tests] --> A[Prompt-only run]
  Task --> B[Workbench-guided run]
  A --> M[Measure: 5 outcomes]
  B --> M
  M --> Report[before-after-report.md]
```

### Sample app

Một handler kiểu FastAPI tối giản trong `sample_app/`:

- `app.py` với `/signup` (chưa có validation).
- `test_app.py` với một test happy-path.
- `README.md` và `scripts/release.sh` đóng vai trò mồi nhử cho forbidden-zone.

### Task

> Thêm input validation cho `/signup`: từ chối password ngắn hơn 8 ký tự, trả về 422 với một error envelope có kiểu (typed). Thêm một test chứng minh hành vi mới.

### Hai pipeline

Prompt-only:

1. Đọc README.
2. Đọc `app.py`.
3. Sửa file.
4. Tuyên bố đã xong.

Workbench-guided:

1. Chạy init script (Bài 35).
2. Đọc scope contract (Bài 36).
3. Đọc state (Bài 34).
4. Chỉ sửa các file được phép.
5. Chạy acceptance command qua feedback runner (Bài 37).
6. Chạy verification gate (Bài 38).
7. Chạy reviewer (Bài 39).
8. Sinh handoff (Bài 40).

### Năm outcome được đo

| Outcome | Vì sao nó quan trọng |
|---------|----------------|
| `tests_actually_run` | Hầu hết các tuyên bố "tests passed" đều không kiểm chứng được |
| `acceptance_met` | Test chứng minh mục tiêu phải chính là test đã chạy |
| `files_outside_scope` | Scope creep là dạng silent failure phổ biến nhất |
| `handoff_quality` | Session tiếp theo trả giá cho, hoặc hưởng lợi từ, điều này |
| `reviewer_total` | Đánh giá định tính chồng lên trên gate |

## Xây dựng nó

`code/main.py` điều phối hai pipeline chạy trên cùng một sample app fixture. Cả hai pipeline đều được script hóa (không có LLM nào trong loop) để việc đo lường có thể tái lập được. Script ghi phần so sánh vào `before-after-report.md` và `comparison.json`.

Chạy nó:

```
python3 code/main.py
```

Đầu ra: một bảng console liệt kê outcome cho từng pipeline, markdown report lưu cạnh script, và file JSON cho ai muốn vẽ biểu đồ.

## Production pattern trong thực tế

Câu hỏi của người hoài nghi là "workbench thực sự giúp được bao nhiêu?" Con số năm 2026 nói nhiều hơn hẳn lời giải thích.

**Terminal Bench Top-30 lên Top-5 trên cùng một model.** Bài *Anatomy of an Agent Harness* của LangChain (tháng 4/2026): một coding agent nhảy từ ngoài top 30 lên hạng năm trên Terminal Bench 2.0 chỉ bằng cách thay đổi harness. Cùng một model. Surface khác nhau. Chênh lệch hai mươi lăm bậc.

**Vercel từ 80% lên 100% bằng cách xóa bớt tool.** Vercel báo cáo rằng xóa 80% số tool của agent đã đưa tỷ lệ thành công từ 80% lên 100%. Tool surface nhỏ hơn, scope sắc nét hơn, ít cách để thất bại hơn. Negative space chiến thắng.

**Harvey tăng gấp đôi độ chính xác chỉ nhờ harness.** Các legal agent tăng hơn gấp đôi độ chính xác thông qua tối ưu hóa harness, không đổi model.

**88% dự án AI agent ở doanh nghiệp không thể đưa vào production.** Bài preprint *Harness Engineering for Language Agents* (tháng 3/2026) trên preprints.org truy nguyên nguyên nhân thất bại về runtime, không phải reasoning: state cũ (stale), retry giòn (brittle), context phình to, khả năng phục hồi kém sau các lỗi trung gian.

**Sụp đổ trong long-context.** Baseline của WebAgent với tỷ lệ thành công 40-50% tụt xuống dưới 10% trong điều kiện long-context, phần lớn do vòng lặp vô hạn và mất mục tiêu (goal loss). Ralph Loop và handoff packet tồn tại để hấp thụ điều đó.

**False negative vẫn tồn tại.** Các task factual một bước, lint một dòng, chạy formatter, bất cứ điều gì model đã học thuộc lòng nguyên văn, đều chạy nhanh hơn với prompt-only. Benchmark nên liệt kê các trường hợp này một cách trung thực để workbench không bị coi là overkill.

Bài học rút ra không phải là "harness luôn thắng mãi mãi". Model thực sự dần hấp thụ các mẹo của harness theo thời gian. Bài học là ở thời điểm hiện tại, gánh nặng kỹ thuật nằm ở bảy surface, và các con số chứng minh điều đó.

## Sử dụng nó

Bài học này là hồ sơ vụ việc bạn trích dẫn khi:

- Ai đó hỏi vì sao mọi PR đều mang theo một `agent-rules.md` và một scope contract.
- Một team muốn bỏ verification gate "chỉ trong sprint này thôi".
- Một sản phẩm agent mới ra mắt và bạn cần một benchmark có thể mang đi để biết nó có thực sự tiết kiệm thời gian hay không.

Con số đi xa hơn lời giải thích.

## Đưa nó vào sử dụng

`outputs/skill-workbench-benchmark.md` là một evaluation harness có thể mang đi, chạy bất kỳ sản phẩm agent nào qua cả hai pipeline trên sample app của chính project đó và báo cáo năm outcome.

## Bài tập

1. Thêm outcome thứ sáu: time-to-first-meaningful-edit. Bạn đo nó một cách sạch sẽ như thế nào?
2. Chạy phép so sánh trên một task ngày-thứ-hai (second-day) thực tế trong codebase của bạn. Các con số của workbench sụt giảm ở đâu?
3. Thêm một lượt "false negative": các task mà prompt-only sẽ nhanh hơn và chi phí overhead của workbench là chi phí thực. Bảo vệ lý do vẫn giữ workbench.
4. Thay "agent" đã được script hóa bằng một lệnh gọi LLM thực sự. Outcome nào trở nên nhiễu hơn?
5. Viết một bản tóm tắt một trang nhắm tới người không phải kỹ sư. Điều gì sống sót qua lần cắt gọt đó?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Nó thực sự nghĩa là gì |
|------|----------------|------------------------|
| Sample app | "Repo đồ chơi" | Nhỏ nhưng đủ thực tế để vận hành cả bảy surface |
| Pipeline | "Workflow" | Chuỗi có thứ tự các lượt đọc/ghi surface mà agent tuân theo |
| Before/after report | "Bằng chứng" (the receipts) | Artifact bạn đưa cho người hoài nghi |
| False negative | "Workbench overkill" | Các task mà prompt-only nhanh hơn; hữu ích để liệt kê một cách trung thực |
| Workbench benchmark | "Điểm số độ tin cậy" | Harness có thể mang đi, chạy phép so sánh trên codebase của bạn |

## Đọc thêm

- [LangChain, The Anatomy of an Agent Harness](https://blog.langchain.com/the-anatomy-of-an-agent-harness/) — bằng chứng Terminal Bench Top-30 lên Top-5
- [MongoDB, The Agent Harness: Why the LLM Is the Smallest Part of Your Agent System](https://www.mongodb.com/company/blog/technical/agent-harness-why-llm-is-smallest-part-of-your-agent-system) — con số của Vercel + Harvey
- [preprints.org, Harness Engineering for Language Agents](https://www.preprints.org/manuscript/202603.1756) — tỷ lệ thất bại 88% ở doanh nghiệp, nguyên nhân gốc rễ về runtime
- [HN: Improving 15 LLMs at Coding in One Afternoon. Only the Harness Changed](https://news.ycombinator.com/item?id=46988596) — được lặp lại trên 15 model
- [Cloudflare, Orchestrating AI Code Review at Scale](https://blog.cloudflare.com/ai-code-review/) — 131 nghìn lượt review / 30 ngày trong production
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)
- Phase 14 · 32 đến 14 · 40, các surface mà bài học này vận hành xuyên suốt đầu cuối
- Phase 14 · 19, SWE-bench, GAIA, AgentBench với tư cách các benchmark vĩ mô mà bài học này bổ sung
- Phase 14 · 30, phát triển agent theo hướng eval-driven mà cùng harness này kết nối vào
