# Skills and Agent SDKs, Anthropic Skills, AGENTS.md, OpenAI Apps SDK

> MCP nói "những tool nào tồn tại". Skills nói "làm sao để thực hiện một task". Stack năm 2026 xếp chồng cả hai. Anthropic's Agent Skills (chuẩn mở, tháng 12/2025) được đóng gói dưới dạng SKILL.md với progressive disclosure. OpenAI's Apps SDK là MCP cộng thêm widget metadata. AGENTS.md (hiện đã có mặt trong hơn 60.000 repo) nằm ở root của repo như context cấp dự án cho agent. Bài học này chỉ rõ mỗi thứ bao phủ phạm vi nào, và xây dựng một bundle SKILL.md + AGENTS.md tối giản có thể mang đi dùng ở nhiều agent khác nhau.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, parser và loader cho SKILL.md)
**Kiến thức cần trước:** Phase 13 · 07 (MCP server)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Phân biệt ba lớp: AGENTS.md (context dự án), SKILL.md (know-how tái sử dụng), MCP (tools).
- Viết một SKILL.md với YAML frontmatter và progressive disclosure.
- Nạp skills theo kiểu filesystem vào một agent runtime.
- Kết hợp một skill với một MCP server và một AGENTS.md để một package duy nhất chạy được trên Claude Code, Cursor và Codex.

## Vấn đề

Một kỹ sư chắt lọc một quy trình viết release notes thành một prompt nhiều bước: "Đọc các PR mới merge gần nhất. Nhóm theo khu vực (area). Tóm tắt từng nhóm. Viết một changelog entry theo phong cách của team. Đăng bản nháp lên Slack." Họ lưu nó trong một Notion doc cho team mình.

Giờ họ muốn dùng quy trình này từ Claude Code, Cursor, và Codex CLI. Mỗi agent có một cách nạp instructions khác nhau: Claude Code dùng slash-commands, Cursor dùng rules, Codex dùng `.codex.md`. Kỹ sư này phải sao chép quy trình ba lần và duy trì ba bản sao.

AGENTS.md và SKILL.md kết hợp lại giải quyết vấn đề này:

- **AGENTS.md** nằm ở root của repo. Mọi agent tương thích đọc nó khi bắt đầu session. "Dự án này hoạt động thế nào? Các quy ước là gì? Lệnh nào để chạy test?"
- **SKILL.md** là một bundle di động: YAML frontmatter (name, description) + phần thân markdown + tài nguyên tùy chọn. Các agent hỗ trợ skills sẽ nạp chúng theo tên khi cần.
- **MCP** (Phase 13 · 06-14) xử lý các tool mà skill cần gọi.

Ba lớp, một artifact di động duy nhất.

## Khái niệm

### AGENTS.md (agents.md)

Ra mắt cuối năm 2025, được hơn 60.000 repo áp dụng tính đến tháng 4/2026. Một file duy nhất ở root của repo. Định dạng:

```markdown
# Project: my-service

## Conventions
- TypeScript with strict mode.
- Use Pydantic for models on the Python side.
- Tests run with `pnpm test`.

## Build and run
- `pnpm dev` for local dev server.
- `pnpm build` for production bundle.
```

Các agent đọc file này khi bắt đầu session và dùng nó để tinh chỉnh hành vi cho phù hợp với dự án đó. Mọi coding agent năm 2026 đều hỗ trợ AGENTS.md: Claude Code, Cursor, Codex, Copilot Workspace, opencode, Windsurf, Zed.

### Định dạng SKILL.md

Anthropic's Agent Skills (phát hành như một chuẩn mở vào tháng 12/2025):

```markdown
---
name: release-notes-writer
description: Write a changelog entry for the latest merged PRs following this project's style.
---

# Release notes writer

When invoked, run these steps:

1. List PRs merged since the last tag. Use `gh pr list --base main --state merged`.
2. Group by label: feature, fix, chore, docs.
3. For each PR in each group, write one line: `- <title> (#<num>)`.
4. Draft the release notes and stage them in CHANGELOG.md.

If the user says "ship", run `git tag vX.Y.Z` and `gh release create`.

## Notes

- Never include commits without a PR.
- Skip "chore" entries from the public changelog.
```

Frontmatter khai báo danh tính của skill. Phần thân là prompt được hiển thị cho model khi skill được nạp.

### Progressive disclosure

Skills có thể tham chiếu đến các sub-resource mà agent chỉ tải về khi cần. Ví dụ:

```
skills/
  release-notes-writer/
    SKILL.md
    style-guide.md
    template.md
    scripts/
      generate.sh
```

SKILL.md nói "xem style-guide.md để biết các quy tắc về style." Agent chỉ kéo style-guide.md về khi skill đang thực sự chạy. Cách này tránh làm phình to prompt với những chi tiết mà model có thể không cần đến.

### Filesystem discovery

Agent runtime quét các thư mục đã biết để tìm file SKILL.md:

- `~/.anthropic/skills/*/SKILL.md`
- Project `./skills/*/SKILL.md`
- `~/.claude/skills/*/SKILL.md`

Việc nạp dựa trên tên thư mục và trường `name` trong frontmatter. Claude Code, Anthropic Claude Agent SDK, và SkillKit (cross-agent) đều tuân theo mẫu này.

### Anthropic Claude Agent SDK

`@anthropic-ai/claude-agent-sdk` (TypeScript) và `claude-agent-sdk` (Python) nạp skills khi bắt đầu session, đưa chúng ra dưới dạng "agent" có thể gọi được bên trong runtime. Vòng lặp agent sẽ dispatch đến một skill khi người dùng gọi nó.

### OpenAI Apps SDK

Ra mắt tháng 10/2025; được xây dựng trực tiếp trên nền MCP. Hợp nhất Connectors và Custom GPT Actions trước đây của OpenAI dưới một bề mặt phát triển (developer surface) duy nhất. Một app dùng Apps SDK bao gồm:

- Một MCP server (tools, resources, prompts).
- Cộng thêm widget metadata cho giao diện ChatGPT.
- Cộng thêm (tùy chọn) một MCP Apps `ui://` resource cho các bề mặt tương tác.

Cùng một protocol, trải nghiệm người dùng phong phú hơn.

### Tính di động giữa các agent qua SkillKit

Các công cụ như SkillKit và những lớp phân phối cross-agent tương tự sẽ dịch một SKILL.md duy nhất sang định dạng gốc của từng agent trong số hơn 32 AI agent (Claude Code, Cursor, Codex, Gemini CLI, OpenCode, v.v.). Một nguồn sự thật (source of truth) duy nhất, phục vụ nhiều bên tiêu thụ.

### Stack ba lớp

| Lớp | File | Được nạp khi | Mục đích |
|-------|------|-------------|---------|
| AGENTS.md | root của repo | bắt đầu session | quy ước cấp dự án |
| SKILL.md | thư mục skills | skill được gọi | quy trình tái sử dụng |
| MCP server | tiến trình bên ngoài | cần đến tool | hành động có thể gọi |

Cả ba lớp phối hợp với nhau: agent đọc AGENTS.md khi bắt đầu session, người dùng gọi một skill, instructions của skill bao gồm các lời gọi MCP tool, agent dispatch qua một MCP client.

## Thực hành

`code/main.py` cung cấp một parser và loader cho SKILL.md dùng thư viện chuẩn. Nó phát hiện các skill nằm dưới `./skills/`, phân tích YAML frontmatter cùng phần thân markdown, và tạo ra một dict được đánh khóa theo tên skill. Sau đó nó mô phỏng một vòng lặp agent gọi `release-notes-writer` theo tên.

Những điểm cần chú ý:

- YAML frontmatter được phân tích bằng một parser stdlib tối giản (không phụ thuộc `pyyaml`).
- Phần thân của skill được lưu nguyên văn; agent gắn nó vào đầu system prompt khi skill được gọi.
- Progressive disclosure được minh họa qua một hàm `read_subresource` kéo về các file được tham chiếu khi cần.

## Sản phẩm bàn giao

Bài học này tạo ra `outputs/skill-agent-bundle.md`. Với một quy trình cho trước, skill sẽ tạo ra bundle kết hợp SKILL.md + AGENTS.md + bản thiết kế (blueprint) MCP-server, có thể mang đi dùng ở nhiều agent khác nhau.

## Bài tập

1. Chạy `code/main.py`. Thêm một skill thứ hai vào dưới `skills/` và xác nhận loader nhận diện được nó.

2. Viết một AGENTS.md cho repo khóa học này. Bao gồm các lệnh test, quy ước về style, và mô hình tư duy (mental model) của Phase 13.

3. Chuyển một quy trình nhiều bước từ tài liệu nội bộ của team bạn thành một SKILL.md. Xác nhận nó nạp được trong Claude Code.

4. Dịch tay skill này sang định dạng rule gốc của Cursor và Codex. Đếm số khác biệt (diff) giữa các định dạng, đây chính là bề mặt dịch thuật mà SkillKit tự động hóa.

5. Đọc bài blog Anthropic Agent Skills. Xác định một tính năng trong Claude Agent SDK mà loader của bài học này chưa bao phủ. (Gợi ý: agent sub-invocation.)

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Nó thực sự nghĩa là gì |
|------|----------------|------------------------|
| SKILL.md | "File skill" | YAML frontmatter cộng phần thân markdown, được agent runtime nạp |
| AGENTS.md | "Context agent ở root repo" | File quy ước cấp dự án được đọc khi bắt đầu session |
| Progressive disclosure | "Lazy-load sub-resource" | Phần thân skill tham chiếu đến các file chỉ được kéo về khi cần |
| Frontmatter | "Khối YAML ở đầu file" | Metadata (name, description) nằm trong dấu phân cách `---` |
| Claude Agent SDK | "Runtime skill của Anthropic" | `@anthropic-ai/claude-agent-sdk`, nạp skills và điều hướng (route) |
| OpenAI Apps SDK | "MCP + widget meta" | Bề mặt phát triển của OpenAI xây trên MCP cộng thêm hook UI của ChatGPT |
| Skill discovery | "Quét filesystem" | Duyệt qua các thư mục đã biết để tìm SKILL.md, đánh khóa theo tên |
| Cross-agent portability | "Một skill, nhiều agent" | Dịch một SKILL.md sang hơn 32 agent qua các công cụ kiểu SkillKit |
| Agent Skill | "Know-how di động" | Mẫu task tái sử dụng, nằm ngoài khái niệm tool của MCP |
| Apps SDK | "MCP cộng UI của ChatGPT" | Connectors và Custom GPT được hợp nhất trên nền MCP |

## Đọc thêm

- [Anthropic, Thông báo Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills), ra mắt tháng 12/2025
- [Anthropic, Tài liệu Agent Skills](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview), tài liệu tham chiếu định dạng SKILL.md
- [OpenAI, Apps SDK](https://developers.openai.com/apps-sdk), nền tảng phát triển dựa trên MCP cho ChatGPT
- [agents.md](https://agents.md/), định dạng AGENTS.md và danh sách áp dụng
- [Anthropic, GitHub anthropics/skills](https://github.com/anthropics/skills), các ví dụ skill chính thức
