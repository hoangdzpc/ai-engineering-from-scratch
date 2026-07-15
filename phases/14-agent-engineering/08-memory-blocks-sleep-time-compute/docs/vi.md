# Memory Blocks và Sleep-Time Compute (Letta)

> MemGPT đã trở thành Letta vào năm 2024. Phiên bản 2026 bổ sung hai ý tưởng: các memory block chức năng rời rạc mà model có thể chỉnh sửa trực tiếp, và một sleep-time agent hợp nhất memory một cách bất đồng bộ trong lúc primary agent đang rảnh. Đây chính là cách bạn mở rộng memory vượt ra ngoài một cuộc hội thoại.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 07 (MemGPT)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Gọi tên ba tầng memory mà Letta sử dụng (core, recall, archival) và vai trò của từng tầng.
- Giải thích memory-block pattern: Human block, Persona block, và các block do user tự định nghĩa như những đối tượng có kiểu (typed) hạng nhất.
- Mô tả sleep-time compute là gì, tại sao nó nằm ngoài critical path, và tại sao nó có thể chạy một model mạnh hơn primary agent.
- Triển khai một vòng lặp hai agent theo kịch bản, trong đó primary agent phục vụ các response còn sleep-time agent hợp nhất block giữa các lượt (turn).

## Vấn đề

MemGPT (Lesson 07) đã giải quyết control flow của virtual memory. Ba vấn đề production nảy sinh:

1. **Latency.** Mọi thao tác memory đều nằm trên critical path. Nếu agent phải cắt tỉa (prune), tóm tắt, hoặc đối chiếu trong lúc user đang chờ, tail latency sẽ tăng vọt.
2. **Memory rot.** Các lần ghi (write) cứ chồng chất. Những fact đã bị mâu thuẫn vẫn còn tồn tại. Retrieval bị nhấn chìm trong nội dung đã cũ (stale).
3. **Mất cấu trúc.** Một archival store dạng phẳng (flat) không thể diễn đạt "Human block luôn nằm trong prompt; Persona block luôn nằm trong prompt; Task block thay đổi theo từng session."

Letta (letta.com) là bản viết lại năm 2026. Memory block làm cho cấu trúc trở nên tường minh; sleep-time compute đưa việc hợp nhất ra khỏi critical path.

## Khái niệm

### Ba tầng

| Tầng | Phạm vi | Nằm ở đâu | Được ghi bởi |
|------|-------|----------------|------------|
| Core | Luôn hiển thị | Bên trong prompt chính | Agent tool call + sleep-time rewrite |
| Recall | Lịch sử hội thoại | Có thể truy xuất (retrievable) | Tự động log theo từng turn |
| Archival | Fact tùy ý | Vector + KV + graph | Agent tool call + sleep-time ingest |

Core chính là core của MemGPT. Recall là buffer hội thoại cùng với phần đuôi (tail) bị đẩy ra (evicted). Archival là external store. Việc tách này giúp dọn dẹp tình trạng hai tầng bị chồng chéo (overloading) của MemGPT.

### Memory block

Một block là một phần (section) có kiểu (typed), bền vững (persistent), và có thể chỉnh sửa của tầng core. Bài báo gốc về MemGPT định nghĩa hai loại:

- **Human block** - các fact về user (tên, vai trò, sở thích, mục tiêu).
- **Persona block** - tự-nhận-thức (self-concept) của agent (identity, tone, các ràng buộc).

Letta tổng quát hóa thành các block tùy ý do user tự định nghĩa: một `Task` block cho mục tiêu hiện tại, một `Project` block cho các fact về codebase, một `Safety` block cho các ràng buộc cứng (hard constraint). Mỗi block có một `id`, `label`, `value`, `limit` (giới hạn số ký tự), `description` (để model biết khi nào nên chỉnh sửa nó).

Các block có thể chỉnh sửa thông qua tool surface:

- `block_append(label, text)`
- `block_replace(label, old, new)`
- `block_read(label)`
- `block_summarize(label)` - cô đọng một block đang gần chạm giới hạn.

### Sleep-time compute

Bổ sung của Letta năm 2025: chạy một agent thứ hai ở background, ngoài critical path. Sleep-time agent xử lý transcript hội thoại và context codebase, ghi `learned_context` vào các shared block, và hợp nhất hoặc vô hiệu hóa (invalidate) các bản ghi archival.

Các tính chất nảy sinh từ đó:

- **Không tốn chi phí latency.** Các response của primary không phải chờ các thao tác memory.
- **Cho phép dùng model mạnh hơn.** Sleep-time agent có thể là một model đắt hơn, chậm hơn vì nó không bị ràng buộc bởi latency.
- **Cửa sổ hợp nhất tự nhiên.** Dedup, tóm tắt, vô hiệu hóa các fact mâu thuẫn khi user không phải chờ.

Hình dạng này khớp với cách con người làm việc: bạn làm việc trong ngày, "ngủ một đêm nghĩ lại" (sleep on it), và long-term memory sẽ ổn định qua đêm.

### Letta V1 và native reasoning

Letta V1 (`letta_v1_agent`, 2026) loại bỏ (deprecate) `send_message`/heartbeat và các token `Thought:` chèn trong prompt, thay vào đó dùng native reasoning. Responses API (OpenAI) và Messages API với extended thinking (Anthropic) phát ra reasoning trên một kênh riêng, được truyền qua các turn (được mã hóa (encrypted) khi đi qua nhiều provider trong production). Control loop vẫn là ReAct. Thought trace giờ mang tính cấu trúc (structural), không còn phụ thuộc vào hình dạng của prompt nữa.

### Pattern này sai ở đâu

- **Block phình to (bloat).** `block_append` vô hạn sẽ nhanh chóng chạm giới hạn. Hãy nối (wire) một block summarizer trước bước ghi để xử lý khi vượt cap.
- **Trôi dạt âm thầm (silent drift).** Sleep-time agent viết lại một block mà primary agent không hề hay biết. Hãy version hóa các block và hiển thị diff trong trace.
- **Hợp nhất bị đầu độc (poisoned consolidation).** Sleep-time agent đưa nội dung mà attacker có thể chạm tới (attacker-reachable) vào core. Lesson 27 cũng áp dụng cho bề mặt (surface) của sleep-time.

## Thực hành xây dựng

`code/main.py` triển khai:

- `Block` - id, label, value, limit, description.
- `BlockStore` - CRUD + helper `near_limit(label)`.
- Hai agent theo kịch bản - `PrimaryAgent` phục vụ một turn, `SleepTimeAgent` hợp nhất giữa các turn.
- Một trace thể hiện một cuộc hội thoại ba turn với các lần ghi block, cộng thêm một lượt sleep-time tóm tắt một block và vô hiệu hóa một fact đã cũ.

Chạy nó:

```
python3 code/main.py
```

Transcript thể hiện rõ sự tách bạch: các turn của primary thì nhanh và tạo ra các bản ghi thô (raw write); còn lượt sleep thì nén lại và dọn dẹp.

## Ứng dụng thực tế

- **Letta** (letta.com) cho bản triển khai tham chiếu. Tự host hoặc dùng managed cloud.
- **Claude Agent SDK skills** như một dạng tri thức có hình dạng block - một skill là một block instruction có tên, có version, có thể truy xuất mà agent nạp khi cần.
- **Custom build** cho các team muốn kiểm soát storage backend. Hãy dùng Letta API contract để sau này có thể migrate.

## Đóng gói sản phẩm

`outputs/skill-memory-blocks.md` tạo ra một hệ thống block theo kiểu Letta với sleep-time hook cho bất kỳ runtime nào, bao gồm các quy tắc safety và cơ chế nối citation.

## Bài tập

1. Thêm một tool `block_summarize` thay thế giá trị của block bằng một bản tóm tắt do model sinh ra khi `near_limit` trả về true. Ngưỡng kích hoạt (trigger threshold) nào tối thiểu hóa đồng thời số lần gọi summarization và tình trạng tràn block?
2. Triển khai dedup ở sleep-time trên archival: hai bản ghi mà text trùng nhau hơn 90% token thì gộp thành một. Chỉ làm điều này ở lượt sleep, không bao giờ trên critical path.
3. Version hóa block. Ở mỗi lần ghi, lưu lại giá trị cũ và một diff. Expose `block_history(label)` để operator có thể debug "vì sao agent lại quên X."
4. Coi sleep-time agent là một writer không đáng tin cậy (untrusted). Khi chúng chạm vào Persona hoặc Safety block, yêu cầu một second-agent review trước khi commit.
5. Chuyển ví dụ này sang dùng Letta API (`letta_v1_agent`). Điều gì thay đổi trong block schema, và native reasoning làm thay đổi hình dạng của trace như thế nào?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Memory block | "Phần prompt có thể chỉnh sửa" | Một đoạn (segment) có kiểu, bền vững, LLM có thể chỉnh sửa trong core memory |
| Human block | "Memory của user" | Các fact về user, được ghim (pinned) trong core |
| Persona block | "Identity của agent" | Tự-nhận-thức, tone, ràng buộc, được ghim trong core |
| Sleep-time compute | "Công việc memory bất đồng bộ" | Agent thứ hai thực hiện hợp nhất ngoài critical path |
| Core / Recall / Archival | "Các tầng" | Cách chia memory ba tầng: luôn hiển thị / hội thoại / bên ngoài |
| Block limit | "Cap" | Giới hạn số ký tự trên mỗi block; buộc phải tóm tắt |
| Native reasoning | "Kênh suy nghĩ" | Output reasoning ở cấp provider, không phải kiểu `Thought:` ở cấp prompt |
| Learned context | "Output của sleep" | Các fact mà sleep-time agent ghi vào shared block |

## Đọc thêm

- [Letta, Memory Blocks blog](https://www.letta.com/blog/memory-blocks) - pattern về block
- [Letta, Sleep-time Compute blog](https://www.letta.com/blog/sleep-time-compute) - hợp nhất bất đồng bộ
- [Letta, Rearchitecting the Agent Loop](https://www.letta.com/blog/letta-v1-agent) - bản viết lại native reasoning
- [Packer et al., MemGPT (arXiv:2310.08560)](https://arxiv.org/abs/2310.08560) - nguồn gốc
