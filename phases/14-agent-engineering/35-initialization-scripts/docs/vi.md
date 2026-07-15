# Initialization Scripts cho Agent

> Mỗi session khởi động lạnh đều phải trả một khoản "thuế". Agent đọc lại đúng những file đó, thử lại đúng những probe đó, và khám phá lại đúng những đường dẫn đó. Một init script trả khoản thuế này đúng một lần, rồi ghi câu trả lời vào state.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Yêu cầu trước:** Phase 14 · 32 (Minimal Workbench), Phase 14 · 34 (Repo Memory)
**Thời gian:** ~45 phút

## Mục Tiêu Học Tập

- Xác định những việc mà agent không bao giờ nên phải làm lại mỗi session.
- Xây dựng một init script mang tính deterministic để probe (dò kiểm) runtime, dependency, và tình trạng sức khỏe của repo.
- Lưu lại kết quả probe để agent đọc thẳng thay vì chạy lại các bước kiểm tra.
- Fail loud, fail fast, và chỉ có một nơi duy nhất cần nhìn vào khi initialization thất bại.

## Vấn Đề

Mở một session. Agent đoán mò phiên bản Python. Đoán mò test command. Liệt kê repo root năm lần chỉ để tìm entry point. Thử import một package chưa được cài. Hỏi user config file nằm ở đâu. Đến lúc thực hiện một edit thật sự, mười nghìn token đã bị đốt cho việc setup, trong khi lẽ ra chỉ cần một script duy nhất.

Cách khắc phục là một initialization script chạy trước khi agent làm bất cứ việc gì khác, và ghi ra một file `init_report.json` mà agent đọc ngay lúc khởi động.

## Khái Niệm

```mermaid
flowchart TD
  Start[Session Start] --> Init[init_agent.py]
  Init --> Probes[probe runtime / deps / paths / env / tests]
  Probes --> Report[init_report.json]
  Report --> Decision{healthy?}
  Decision -- yes --> Agent[Agent Loop]
  Decision -- no --> Halt[fail loud, halt, surface to human]
```

### Init script probe những gì

| Probe | Vì sao quan trọng |
|-------|----------------|
| Phiên bản runtime | Sai phiên bản Python hoặc Node nghĩa là những bug âm thầm do chạy sai version |
| Sự sẵn có của dependency | Một package bị thiếu phát hiện muộn tốn gấp mười lần chi phí phát hiện ngay từ đầu |
| Test command | Agent phải biết cách verify; nếu command bị thiếu thì workbench coi như hỏng |
| Repo path | Đường dẫn hard-code sẽ trôi dần theo thời gian; resolve một lần và ghim (pin) lại |
| Environment variable | Thiếu `OPENAI_API_KEY` là một bề mặt lỗi (failure surface) cần biết trước, không phải một bí ẩn phát sinh lúc runtime |
| Độ tươi mới của state + board | State cũ còn sót lại từ một session bị crash là một cái bẫy tự bắn vào chân |
| Commit last-known-good gần nhất | Điểm neo cho handoff diff ở cuối session |

### Fail loud, fail fast, fail ở một nơi duy nhất

Một probe thất bại nghĩa là dừng lại và báo ngay cho con người biết. Không có chuyện "để agent tự xoay xở". Toàn bộ ý nghĩa của init là từ chối khởi động khi workbench đang hỏng.

### Idempotent

Chạy nó hai lần liên tiếp. Lần chạy thứ hai phải là no-op, ngoại trừ timestamp mới. Idempotency chính là thứ cho phép bạn gắn script này vào CI, vào hooks, hoặc vào một pre-task slash command.

### Init so với startup rules

Rules (Phase 14 · 33) mô tả điều gì phải đúng thì mới được hành động. Init là script thiết lập nền tảng để những rule đó có thể được kiểm tra. Rules mà không có init sẽ chỉ còn là "hãy cẩn thận". Init mà không có rules sẽ chỉ là một kiểu thất bại được đánh bóng cho đẹp.

## Xây Dựng

`code/main.py` triển khai `init_agent.py`:

- Năm probe: phiên bản Python, các dependency đã khai báo thông qua `importlib.util.find_spec`, khả năng resolve test command, các env var bắt buộc, độ tươi mới của state file.
- Mỗi probe trả về `(name, status, detail)`.
- Script ghi ra `init_report.json` với toàn bộ tập probe, và exit với mã khác 0 nếu bất kỳ probe nào ở mức độ nghiêm trọng "block" bị fail.

Chạy nó:

```
python3 code/main.py
```

Script in ra bảng các probe, ghi `init_report.json`, và exit 0 ở kịch bản suôn sẻ, hoặc exit khác 0 kèm danh sách các probe đã fail.

## Các Pattern Thực Chiến Trong Production

Ba pattern phân biệt một init script thực sự hữu ích với một init script chỉ mang tính hình thức.

**Neo theo commit last-known-good.** Đối chiếu commit hiện tại với một file `LKG` được ghi lại từ lần merge thành công gần nhất. Nếu diff vượt quá một ngân sách cho phép (mặc định 50 file), từ chối khởi động và yêu cầu con người phê chuẩn baseline mới. Đây chính là cách Cloudflare's AI Code Review dùng để giới hạn phạm vi cho reviewer agent: mọi review session đều neo vào cùng một last-known-good, và drift không bao giờ cộng dồn qua các session.

**Lock file có TTL.** Ghi một file `prereqs.lock` sau lần probe thành công đầu tiên. Các lần chạy sau tin tưởng lock này trong N giờ (mặc định 24h) và bỏ qua các probe tốn kém. Init script đọc lock trước; nếu lock còn mới và hash của dependency manifest khớp, nó sẽ short-circuit (bỏ qua luôn phần còn lại). Đây cùng một pattern mà Docker dùng cho layer cache: probe idempotent + content hash = bỏ qua được.

**Không network, không LLM, không bất ngờ trên hot path.** Init probe là công việc plumbing (hạ tầng nền) mang tính deterministic. Một probe gọi LLM để phân loại lỗi, hoặc gọi ra một service ngoài để kiểm tra license, không phải là một probe; đó là một workflow. Nếu một probe chạy lâu hơn ba giây trong một lần dry run, hãy coi đó là dấu hiệu bất ổn (workbench smell) của workbench và hoặc chuyển nó ra khỏi init, hoặc cache lại kết quả của nó.

## Sử Dụng

Trong production:

- **Claude Code hooks.** Hook `pre-task` gọi init script và từ chối khởi chạy agent nếu nó fail.
- **GitHub Actions.** Một job `setup-agent` chạy init script; job của agent phụ thuộc vào job này.
- **Docker entrypoint.** Container của agent chạy init script trước khi exec agent runtime; log sẽ hiện ra khi có lỗi.

Init script mang tính portable vì nó không gọi đến bất kỳ framework cụ thể nào. Bash, Make, hay một tasks file đều có thể bọc quanh nó được.

## Đóng Gói

`outputs/skill-init-script.md` phỏng vấn dự án, phân loại các công việc setup của nó thành các probe, và sinh ra một `init_agent.py` riêng cho dự án đó cùng một CI workflow chạy nó trước bất kỳ bước agent nào.

## Bài Tập

1. Thêm một probe diff commit hiện tại với commit last-known-good, và từ chối khởi động nếu có hơn 50 file thay đổi.
2. Gắn script để ghi ra một file `prereqs.lock`, và từ chối khởi động nếu lock cũ hơn bảy ngày.
3. Thêm một flag `--fix` tự động cài các dev dependency còn thiếu, nhưng không bao giờ chỉnh sửa runtime dependency mà chưa có sự phê duyệt.
4. Chuyển các probe từ các function hard-code sang một YAML registry. Bảo vệ luận điểm cho sự đánh đổi (trade-off) này.
5. Thêm một ngân sách thời gian (timing budget) cho mỗi probe. Một probe chạy lâu hơn ba giây là dấu hiệu bất ổn của workbench.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Probe | "Một bước kiểm tra" | Một function mang tính deterministic, trả về `(name, status, detail)` |
| Init report | "Output của setup" | File JSON được ghi cạnh state, chứa kết quả các probe |
| Idempotent | "Chạy lại vẫn an toàn" | Hai lần chạy liên tiếp cho ra kết quả giống hệt nhau, chỉ khác timestamp |
| Fail loud | "Đừng nuốt lỗi" | Dừng lại và báo ngay cho con người; không có fallback âm thầm |
| Setup tax | "Chi phí bootstrap" | Số token agent tiêu tốn mỗi session để khám phá lại những điều hiển nhiên |

## Đọc Thêm

- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [GitHub Actions, composite actions for setup](https://docs.github.com/en/actions/sharing-automations/creating-actions/creating-a-composite-action)
- [microservices.io, GenAI dev platform: guardrails](https://microservices.io/post/architecture/2026/03/09/genai-development-platform-part-1-development-guardrails.html) - pre-commit + CI checks như một dạng init
- [Augment Code, How to Build Your AGENTS.md (2026)](https://www.augmentcode.com/guides/how-to-build-agents-md) - kỳ vọng dành cho init
- [Codex Blog, Codex CLI Context Compaction](https://codex.danielvaughan.com/2026/03/31/codex-cli-context-compaction-architecture/) - session start như một init biết nhận thức về compaction
- Phase 14 · 33 - tập rule mà script này giúp kích hoạt
- Phase 14 · 34 - state file mà script này khởi tạo
- Phase 14 · 38 - cổng verification mà init script cấp dữ liệu đầu vào
- Phase 14 · 40 - bước handoff tiêu thụ last-known-good từ init report
