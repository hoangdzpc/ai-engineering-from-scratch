# Capstone: Đóng gói một Agent Workbench Pack tái sử dụng được

> Mini-track kết thúc bằng một pack mà bạn có thể thả vào bất kỳ repo nào. Mười một bài học về các surface được nén lại thành một directory mà bạn có thể `cp -r` và có ngay một agent hoạt động ổn định vào sáng hôm sau. Capstone chính là artifact mà chương trình học này đánh đổi lấy.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Yêu cầu trước:** Phase 14 · 31 đến 14 · 41
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Đóng gói bảy surface của workbench vào một directory duy nhất, sẵn sàng để drop-in.
- Pin các schema, script, và template để một repo mới có được baseline known-good.
- Thêm một installer script duy nhất, thả pack vào một cách idempotent.
- Quyết định cái gì ở trong pack, cái gì ở ngoài, và bảo vệ được lý do cắt bỏ cho từng trường hợp.

## Vấn đề

Một workbench sống trong một Google Doc, một lịch sử chat, và ba script nhớ mang máng là một workbench sẽ bị xây lại từ đầu mỗi quý. Cách chữa là một pack có versioning: một repo hoặc directory chứa các surface, các schema, các script, và một installer chạy một lệnh duy nhất.

Bạn sẽ kết thúc bài học này với `outputs/agent-workbench-pack/` được đóng gói sẵn trên đĩa và một `bin/install.sh` để thả nó vào bất kỳ repo đích nào.

## Khái niệm

```mermaid
flowchart TD
  Pack[agent-workbench-pack/] --> Docs[AGENTS.md + docs/]
  Pack --> Schemas[schemas/]
  Pack --> Scripts[scripts/]
  Pack --> Bin[bin/install.sh]
  Bin --> Repo[target repo]
  Repo --> Surfaces[all seven workbench surfaces wired]
```

### Cấu trúc pack

```
outputs/agent-workbench-pack/
├── AGENTS.md
├── docs/
│   ├── agent-rules.md
│   ├── reliability-policy.md
│   ├── handoff-protocol.md
│   └── reviewer-rubric.md
├── schemas/
│   ├── agent_state.schema.json
│   ├── task_board.schema.json
│   └── scope_contract.schema.json
├── scripts/
│   ├── init_agent.py
│   ├── run_with_feedback.py
│   ├── verify_agent.py
│   └── generate_handoff.py
├── bin/
│   └── install.sh
└── README.md
```

### Cái gì ở trong, cái gì ở ngoài

Ở trong:

- Các surface schema. Chúng là contract.
- Bốn script ở trên. Chúng là runtime.
- Bốn docs. Chúng là rules và rubric.

Ở ngoài:

- Các task đặc thù của project. Task thuộc về board của repo đích, không thuộc về pack.
- Các lệnh gọi vendor SDK. Pack phải framework-agnostic (không phụ thuộc framework cụ thể nào).
- Văn bản onboarding. Pack sống cạnh onboarding sẵn có của team, chứ không nằm bên trong nó.

### Installer

Một `bin/install.sh` (hoặc `bin/install.py`) ngắn gọn:

1. Từ chối cài đè lên một pack đã tồn tại nếu không có `--force`.
2. Copy pack vào repo đích.
3. Kết nối CI nếu đã có `.github/workflows/`.
4. In ra các bước tiếp theo: điền vào board, thiết lập các acceptance command, chạy init script.

### Versioning

Pack mang theo một file `VERSION`. Các thay đổi schema và script đòi hỏi migration sẽ tăng version major. Các thay đổi chỉ liên quan đến docs sẽ tăng version patch. File `agent_state.json` của repo đích ghi lại pack version mà nó được khởi tạo dựa trên.

## Xây dựng

`code/main.py` lắp ráp pack vào `outputs/agent-workbench-pack/` cạnh bài học này, được khởi tạo với các schema và script từ các bài học trước trong mini-track này cùng với các docs bạn đã viết.

Chạy nó:

```
python3 code/main.py
```

Script sẽ copy và pin các surface, viết README, in ra cây thư mục của pack, rồi exit với mã 0. Chạy lại nhiều lần vẫn idempotent (không gây tác dụng phụ khác biệt).

## Các pattern production ngoài thực tế

Một pack chỉ có giá trị nếu nó sống sót qua các lần fork, update, và một upstream không thân thiện. Bốn pattern sau giúp điều đó thành hiện thực.

**`VERSION` là contract, không phải chiêu marketing.** Các bump major đòi hỏi một state migration. Các bump minor đòi hỏi chạy lại checker. Các bump patch chỉ liên quan đến docs. Installer ghi `.workbench-version` vào repo đích ở mỗi lần cài đặt; `lint_pack.py` từ chối ship nếu lock của target không khớp với `VERSION` của pack. Đây là cách `npm`, `Cargo`, và `pyproject.toml` sống sót qua 10 năm biến động; không có gì về agent làm thay đổi các quy tắc này cả.

**Một nguồn duy nhất cho phân phối đa công cụ (cross-tool distribution).** Nx ship một lệnh `nx ai-setup` duy nhất, thả xuống `AGENTS.md`, `CLAUDE.md`, `.cursor/rules/`, `.github/copilot-instructions.md`, và một MCP server, tất cả từ một config duy nhất. Pack nên làm tương tự; installer tạo ra các symlink (`ln -s AGENTS.md CLAUDE.md`) để một nguồn sự thật duy nhất lan tỏa ra mọi coding agent. Fork pack để hỗ trợ riêng cho công cụ này thay vì công cụ kia là một failure mode.

**`uninstall.sh` từ chối chạy khi có state không tầm thường.** Gỡ cài đặt pack không được phép xóa `agent_state.json`, `task_board.json`, hay `outputs/` của người dùng. Uninstaller xóa các schema, script, docs, và `AGENTS.md` (có tùy chọn `--keep-agents-md` để bỏ qua) và từ chối tiếp tục nếu các state file có bất kỳ thay đổi chưa commit nào. State thuộc về người dùng; pack không sở hữu nó.

**Skill có thể publish được. Phân phối kiểu SkillKit.** Pack được ship như một SkillKit skill: `skillkit install agent-workbench-pack` thả nó xuống trên 32 AI agent từ một nguồn duy nhất. Repo của pack là nguồn sự thật; SkillKit là kênh phân phối. Vendor lock-in sụp đổ; bảy surface vẫn giữ nguyên.

## Sử dụng

Ba nơi pack được ship:

- **Như một directory bạn thả vào một repo.** `cp -r outputs/agent-workbench-pack /path/to/repo`.
- **Như một public template repo.** Fork rồi tùy chỉnh, với `VERSION` kiểm soát độ trôi (drift).
- **Như một SkillKit skill.** Được nối vào sản phẩm agent của bạn để một lệnh duy nhất thả nó xuống.

Pack là công thức. Mỗi lần cài đặt là một suất ăn.

## Ship nó

`outputs/skill-workbench-pack.md` sinh ra một pack được tinh chỉnh theo project: rules được mài sắc theo lịch sử của team, scope glob khớp với repo, các chiều rubric được mở rộng thêm một mục đặc thù cho domain.

## Bài tập

1. Quyết định doc tùy chọn thứ năm nào xứng đáng được đưa vào pack chính thức. Bảo vệ lý do cắt bỏ.
2. Viết lại installer bằng Python với một flag `--dry-run`. So sánh trải nghiệm sử dụng (ergonomics) so với bash.
3. Thêm một `bin/uninstall.sh` để gỡ pack an toàn và từ chối chạy nếu các state file có lịch sử không tầm thường. Cái gì được tính là không tầm thường?
4. Thêm một `lint_pack.py` để báo lỗi khi pack trôi khỏi `VERSION`. Nối nó vào CI cho chính repo của pack.
5. Viết runbook migration từ một workbench tự chế sang pack này. Thứ tự các bước nào giảm thiểu downtime?

## Thuật ngữ chính

| Thuật ngữ | Mọi người hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Workbench pack | "Bộ starter kit" | Một directory có versioning, mang theo cả bảy surface |
| Installer | "Script setup" | `bin/install.sh` thả pack xuống một cách idempotent |
| Pack version | "VERSION" | Bump major cho thay đổi schema/script, patch cho thay đổi chỉ liên quan docs |
| Drop-in pack | "cp -r là chạy" | Pack hoạt động ngay mà không cần tùy chỉnh riêng cho từng repo ngay từ ngày đầu |
| Forkable template | "GitHub template" | Public repo mà nút "Use this template" của GitHub có thể clone ra |

## Đọc thêm

- Phase 14 · 31 đến 14 · 41, mọi surface mà pack này đóng gói
- [SkillKit](https://github.com/rohitg00/skillkit), cài skill này trên 32 AI agent
- [Nx Blog, Teach Your AI Agent How to Work in a Monorepo](https://nx.dev/blog/nx-ai-agent-skills), generator một nguồn duy nhất cho sáu công cụ
- [agents.md, đặc tả mở](https://agents.md/), những gì router của pack bạn phải hiện thực
- [HKUDS/OpenHarness](https://github.com/HKUDS/OpenHarness), triển khai tham chiếu tương đương một pack
- [andrewgarst/agentic_harness](https://github.com/andrewgarst/agentic_harness), tham chiếu dựa trên Redis kèm bộ eval
- [Augment Code, A good AGENTS.md is a model upgrade](https://www.augmentcode.com/blog/how-to-write-good-agents-dot-md-files), tiêu chuẩn chất lượng docs của pack
- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [Anthropic, Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- Phase 14 · 30, phát triển agent theo hướng eval, tiêu thụ verification gate của pack
- Phase 14 · 41, benchmark trước/sau mà pack này cải thiện
