# Skill Libraries và Lifelong Learning (Voyager)

> Voyager (Wang et al., TMLR 2024) coi code có thể thực thi là một skill. Các skill được đặt tên, có thể truy xuất (retrievable), kết hợp được (composable), và được tinh chỉnh (refined) nhờ phản hồi từ environment. Đây là kiến trúc tham chiếu cho Claude Agent SDK skills, skillkit, và pattern skill-library năm 2026.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 14 · 07 (MemGPT), Phase 14 · 08 (Letta Blocks)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Nêu tên ba thành phần của Voyager, automatic curriculum, skill library, iterative prompting, và vai trò của từng thành phần.
- Giải thích vì sao Voyager biến action space thành code, thay vì các lệnh primitive.
- Triển khai một skill library bằng stdlib với đăng ký (registration), truy xuất (retrieval), kết hợp (composition), và tinh chỉnh dựa trên thất bại (failure-driven refinement).
- Ánh xạ pattern của Voyager vào Claude Agent SDK skills năm 2026 và hệ sinh thái skillkit.

## Vấn đề

Các agent phải xây dựng lại mọi capability từ đầu trong mỗi session sẽ gặp ba vấn đề:

1. **Lãng phí token.** Mỗi task lại phải suy luận lại từ đầu những điều tương tự.
2. **Mất tiến độ.** Một sửa lỗi (correction) học được ở session A không được chuyển giao sang session B.
3. **Thất bại với các bài toán kết hợp dài hơi (long-horizon composition).** Task phức tạp cần một hệ thống phân cấp capability (capability hierarchy); prompt một lần (one-shot) không thể diễn đạt được điều đó.

Câu trả lời của Voyager: coi mỗi capability có thể tái sử dụng là một đoạn code được đặt tên, lưu trong một library, có thể truy xuất theo độ tương đồng (similarity), kết hợp được với các skill khác, và tinh chỉnh dựa trên phản hồi từ việc thực thi (execution feedback).

## Khái niệm

### Ba thành phần

Voyager (arXiv:2305.16291) xây dựng agent xoay quanh:

1. **Automatic curriculum.** Một bộ đề xuất (proposer) dựa trên curiosity chọn task tiếp theo dựa trên tập skill hiện có của agent và trạng thái environment. Việc khám phá (exploration) diễn ra theo hướng bottom-up.
2. **Skill library.** Mỗi skill là code có thể thực thi. Skill mới được thêm vào khi một task thành công. Skill được truy xuất bằng độ tương đồng giữa query và description.
3. **Iterative prompting mechanism.** Khi thất bại, agent nhận về execution error, phản hồi từ environment, và kết quả tự kiểm chứng (self-verification), sau đó tinh chỉnh lại skill.

Đánh giá trên Minecraft (Wang et al., 2024): nhiều hơn 3.3 lần số item độc nhất, nhanh hơn 8.5 lần khi chế tạo công cụ đá (stone tools), nhanh hơn 6.4 lần với công cụ sắt (iron tools), di chuyển bản đồ xa hơn 2.3 lần so với baseline. Các con số này đặc thù cho Minecraft, nhưng pattern thì áp dụng được rộng hơn.

### Action space = code

Phần lớn agent phát ra các lệnh primitive. Voyager phát ra các hàm JavaScript. Một skill có dạng:

```
async function craftIronPickaxe(bot) {
  await mineIron(bot, 3);
  await mineStick(bot, 2);
  await placeCraftingTable(bot);
  await craft(bot, 'iron_pickaxe');
}
```

Được kết hợp (composed) từ các sub-skill. Được lưu trữ với key là description và embedding. Được truy xuất như một chương trình (program), không phải một prompt.

Đây chính là skill của Claude Agent SDK năm 2026: một đoạn code được đặt tên, có thể truy xuất, kèm theo instructions mà agent load theo yêu cầu (on demand).

### Truy xuất skill (skill retrieval)

Task mới là "make a diamond pickaxe" (làm cuốc kim cương). Agent:

1. Embed mô tả của task.
2. Truy vấn skill library để lấy top-k skill tương đồng nhất.
3. Truy xuất `craftIronPickaxe`, `mineDiamond`, `placeCraftingTable`, v.v.
4. Kết hợp skill mới từ các primitive đã truy xuất cộng với logic mới.

Đây là pattern mà MCP resources (Phase 13) và Agent SDK skills triển khai: retrieval trên một bề mặt kiến thức/code (knowledge/code surface), giới hạn phạm vi theo task hiện tại.

### Tinh chỉnh lặp lại (iterative refinement)

Vòng lặp phản hồi của Voyager:

1. Agent viết một skill.
2. Skill chạy trong environment.
3. Một trong ba tín hiệu được trả về: `success`, `error` (kèm stack trace), hoặc `self-verification failure`.
4. Agent viết lại skill dùng tín hiệu đó làm ngữ cảnh (context).
5. Lặp lại đến khi thành công hoặc đạt số vòng tối đa.

Đây chính là Self-Refine (Lesson 05) áp dụng cho việc sinh code, với bước kiểm chứng gắn liền với environment (environment-grounded verification). CRITIC (Lesson 05) là cùng một pattern nhưng dùng công cụ bên ngoài (external tools) làm verifier.

### Curriculum và exploration

Module curriculum của Voyager đề xuất các task như "build a shelter near the lake" (xây nơi trú ẩn gần hồ) dựa trên những gì agent đã có và chưa làm. Bộ đề xuất (proposer) dùng trạng thái environment cộng với danh mục skill hiện có để chọn một task cao hơn một chút so với năng lực hiện tại, tức điểm ngọt (sweet spot) của exploration.

Với các agent trong production, điều này chuyển thành một operator kiểu "cái gì đang thiếu": cho trước skill library hiện tại và một domain, những skill nào chúng ta chưa bao phủ? Các team thường triển khai việc này thủ công dưới dạng curriculum review.

### Những điểm pattern này dễ đi sai

- **Skill library rot (mục nát).** Cùng một skill được thêm vào 10 lần với mô tả (description) hơi khác nhau. Hãy thêm bước khử trùng lặp (deduplication) khi ghi; retrieval chỉ trả về một skill duy nhất.
- **Composed-skill drift (trôi dạt skill kết hợp).** Skill cha phụ thuộc vào một skill con đã được tinh chỉnh. Hãy đánh version cho skill; một skill cha bị pin ở v1 sẽ không tự động nhận v3.
- **Chất lượng retrieval.** Vector retrieval trên mô tả skill sẽ suy giảm chất lượng khi library phát triển vượt quá vài trăm skill. Hãy bổ sung bằng tag filter và ràng buộc cứng (hard constraint), ví dụ "chỉ lấy skill có `category=tooling`".

## Thực hành xây dựng

`code/main.py` triển khai một skill library bằng stdlib:

- `Skill`, gồm name, description, code (dưới dạng string), version, tags, dependencies.
- `SkillLibrary`, gồm register (đăng ký), search (truy vấn theo trùng lặp token, token overlap), compose (sắp xếp topo các dependency, topological sort of deps), và refine (tăng version khi cập nhật).
- Một agent kịch bản sẵn (scripted agent) đăng ký ba skill nguyên thủy (primitive), kết hợp thành một skill thứ tư, gặp thất bại, và tinh chỉnh lại.

Chạy nó:

```
python3 code/main.py
```

Trace hiển thị các lượt ghi vào library, retrieval, composition, một lần thực thi thất bại, và một bản tinh chỉnh v2, tức là toàn bộ vòng lặp của Voyager từ đầu đến cuối.

## Ứng dụng thực tế

- **Claude Agent SDK skills** (Anthropic), tham chiếu năm 2026: mỗi skill có một description, code, và instructions; được load theo yêu cầu (on demand) trong một agent session.
- **skillkit** (npm: skillkit), quản lý skill xuyên nhiều agent (cross-agent) cho hơn 32 AI coding agent.
- **Custom skill libraries**, đặc thù theo domain (SQL skills cho data agent, Terraform skills cho infra agent). Pattern của Voyager có thể thu nhỏ để áp dụng.
- **OpenAI Agents SDK `tools`**, ở mức đơn giản hơn; mỗi tool là một skill nhẹ.

## Triển khai sản phẩm

`outputs/skill-skill-library.md` sinh ra một skill library theo dạng Voyager, với đăng ký, truy xuất, đánh version, và tinh chỉnh được nối sẵn (wired in) cho bất kỳ runtime mục tiêu nào.

## Bài tập

1. Thêm bộ phát hiện chu trình phụ thuộc (dependency-cycle detector) vào `compose()`. Điều gì xảy ra khi skill A phụ thuộc vào B mà B lại phụ thuộc vào A? Nên báo lỗi (error) hay chỉ cảnh báo (warning)?
2. Triển khai việc ghim version (version pinning) cho từng skill. Khi một skill cha kết hợp skill con `crafting@1`, việc tinh chỉnh thành `crafting@2` không được tự động nâng cấp skill cha một cách âm thầm.
3. Thay retrieval theo trùng lặp token bằng embedding của sentence-transformers (hoặc một bản triển khai BM25 bằng stdlib). Đo retrieval@5 trên một skill library đồ chơi (toy library) gồm 50 skill.
4. Thêm một "curriculum" agent: cho trước library hiện tại và mô tả một domain, đề xuất 5 skill còn thiếu. Gọi nó hàng tuần.
5. Đọc tài liệu skill của Claude Agent SDK từ Anthropic. Chuyển (port) skill library đồ chơi sang skill schema của SDK. Điều gì thay đổi về khả năng được khám phá (discoverability)?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Skill | "Capability có thể tái sử dụng" | Một đoạn code được đặt tên kèm description, có thể truy xuất theo độ tương đồng |
| Skill library | "Bộ nhớ của agent về cách làm việc" | Kho lưu trữ bền vững các skill, có thể tìm kiếm và kết hợp |
| Curriculum | "Bộ đề xuất task" | Bộ sinh mục tiêu theo hướng bottom-up, dựa trên khoảng trống capability hiện tại |
| Composition | "Skill DAG" | Các skill gọi lẫn nhau; được sắp xếp theo thứ tự topo khi thực thi |
| Iterative refinement | "Vòng lặp tự sửa lỗi" | Phản hồi từ environment, error, và self-verification được gấp lại vào phiên bản kế tiếp |
| Action-space-as-code | "Hành động dạng lập trình" | Phát ra các hàm (function), không phải lệnh primitive, cho hành vi kéo dài theo thời gian |
| Dedup on write | "Sự sụp gộp skill" | Các mô tả gần trùng lặp được gộp lại thành một skill chuẩn duy nhất |

## Đọc thêm

- [Wang et al., Voyager (arXiv:2305.16291)](https://arxiv.org/abs/2305.16291), bài báo gốc về skill-library
- [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview), việc sản phẩm hóa skill năm 2026
- [Anthropic, Building agents with the Claude Agent SDK](https://www.anthropic.com/engineering/building-agents-with-the-claude-agent-sdk), skill và subagent trong thực tế
- [Madaan et al., Self-Refine (arXiv:2303.17651)](https://arxiv.org/abs/2303.17651), vòng lặp tinh chỉnh nằm bên dưới Voyager
